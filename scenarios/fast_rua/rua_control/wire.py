"""Duplex transport for the simulation gateway. No speculative feedback."""

import hashlib
import json
import os
import socket
import time

from rua_harness.runtime.llm import _lines, _sse_data


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def read(s, n):
    out = bytearray()
    while len(out) < n:
        x = s.recv(n - len(out))
        if not x:
            raise EOFError("model stream closed")
        out.extend(x)
    return bytes(out)


class Revoked(Exception):
    pass


def frames(s):
    while True:
        n = int.from_bytes(read(s, 4), "big")
        if n == 0:
            return
        assert n < 16000000
        x = read(s, n)
        if x.startswith(b"event: revoked"):
            assert read(s, 4) == bytes(4)
            raise Revoked()
        yield x


class Pipe:
    def __init__(self, agent, key):
        self.agent = agent
        self.g = agent.gateway
        self.key = key
        self.prev = []
        agent.pipe = self
        self.options = None
        self.used = 0
        self.s = socket.socket(socket.AF_UNIX)
        self.s.settimeout(15)
        self.s.connect(os.environ["RUA_RUN"] + "/work/duplex.sock")
        self.g._post_stream = self.send
        self.original = agent.conv.trim
        agent.conv.trim = self.trim

    def trim(self):
        c = self.agent.conv
        # Spend available context on retaining previously seen pictures. Keep the original low watermark.
        count, sz = c.live_counts()
        new = c.messages[len(self.prev) + 1 :] if self.prev else []
        estimate = self.used + 130
        for msg in new:
            p = msg.get("content", "")
            if isinstance(p, list):
                estimate += sum(
                    600 if i.get("type") == "image_url" else len(i.get("text", "")) // 2 + 10
                    for i in p
                )
            else:
                estimate += int(0.63 * len(p)) + 20
        c.images_max = 4 if estimate > 15100 else 10
        dropped = self.original()
        self.agent.rec.event(
            dict(
                kind="context_budget",
                limit=c.images_max,
                live=count,
                estimate=estimate,
                removed=dropped,
            )
        )
        return dropped

    def send(self, payload, timeout_s):
        t0 = time.monotonic()
        parts = self.g.pieces()
        obj = json.loads(payload)
        msgs = obj.pop("messages")
        reset = not self.prev or msgs[: len(self.prev)] != self.prev
        start = 0 if reset else len(self.prev)
        bundle = dict(
            key=self.key,
            at=start,
            reset=reset,
            full=len(payload),
            digest=hashlib.sha256(canonical(msgs)).hexdigest(),
            data=msgs[start:],
        )
        if self.options is None:
            self.options = obj
            bundle["options"] = obj
        else:
            assert self.options == obj
        self.prev = msgs
        b = canonical(bundle)
        self.s.settimeout(timeout_s)
        self.s.sendall(len(b).to_bytes(4, "big") + b)
        done = False
        for data in _sse_data(_lines(frames(self.s))):
            if data == "[DONE]":
                done = True
                continue
            if parts.first_s is None:
                parts.first_s = time.monotonic() - t0
            failed = parts.add(data)
            if failed:
                raise RuntimeError(str(failed)[:200])
        assert done
        response = parts.answer()
        usage = response[1]["usage"]
        self.used = usage["prompt_tokens"] + usage["completion_tokens"]
        return response

    def close(self):
        try:
            self.s.settimeout(8)
            self.s.sendall(bytes(4))
            n = int.from_bytes(read(self.s, 4), "big")
            assert n == 6 and read(self.s, n) == b"closed"
        finally:
            self.s.close()
