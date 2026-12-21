"""Walk an Ora streaming server through the protocol's turns, one episode, and print what it answered.

Any server that speaks the official MsgPack WebSocket protocol (the FlashRT backend of serve.py, the official
TensorRT-LLM and SGLang servers): the steps a server's hello does not declare are skipped.

  opening          the first observation: the episode's task prompt, a reasoning turn
  same frame       the frame sent again: an action chunk
  text sampling    a reasoning turn asked for with a text temperature / top-k of its own (decode_options_override)
  common options   one temperature for text and action together
  no state         an observation with proprioception off (proprioception_options)
  state noise      ... and with the training noise on its state
  chat             an operator's message on an observation: a text reply, never an action
  chat again       a second message: text alone on the server's side
  chat direct      a reply without reasoning (chat_reasoning_override)
  after chat       the message's frame as an observation: an action chunk

usage: protocol_probe.py --url ws://127.0.0.1:18371 [--prompt TEXT] [--seed 0] [--text-temperature 0.1]
Exit status 1 when a step did not get what the protocol promises."""
import argparse
import asyncio
import io
import sys
import time
import uuid

import msgpack
import numpy as np
import websockets

FLAGS = ("decode_options_override", "proprioception_options", "chat_reasoning_override", "chat_attachments",
         "assistant_prefill", "action_turn_override")


def frames(hello, seed):
    from PIL import Image
    rng = np.random.default_rng(seed)
    out = []
    for h, w, _ in hello["camera_shapes"]:
        a = np.kron(rng.integers(0, 256, (h // 30 + 1, w // 30 + 1, 3), dtype=np.uint8),
                    np.ones((30, 30, 1), np.uint8))[:h, :w]
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, "JPEG", quality=85)
        out.append(buf.getvalue())
    return out


def state(hello, k=0):
    x = np.zeros(hello["state_dim"], np.float32)
    if len(x) == 20:
        x[[3, 7, 13, 17]] = 1.0            # two end effectors: identity rotations
    x = (x + np.float32(0.002 * k)).astype("<f4")
    return {"__ndarray__": True, "data": x.tobytes(), "dtype": "<f4", "shape": [len(x)]}


class Probe:
    def __init__(self, ws, hello, a):
        self.ws, self.hello, self.a = ws, hello, a
        self.sid, self.seq, self.failed, self.closed = uuid.uuid4().hex, 0, [], False

    def message(self, kind, **p) -> dict:
        return {"protocol_version": 6, "type": kind, "session_id": self.sid, **p}

    async def send(self, kind, **p):
        await self.ws.send(msgpack.packb(self.message(kind, **p), use_bin_type=True))

    def observation(self, images, k, **options):
        self.seq += 1
        return dict(images=images, observation_seq=self.seq, capture_time_ns=time.time_ns(),
                    deadline_budget_ms=5000.0, image_encoding="jpeg", state=state(self.hello, k), manual=True,
                    **options)

    async def answer(self):
        """The events of one turn -> (kind, text, milliseconds): kind "action" | "text" | "done" | "error: ..."."""
        t0, text, route = time.perf_counter(), "", None
        while True:
            try:
                m = msgpack.unpackb(await asyncio.wait_for(self.ws.recv(), 180), raw=False)
            except websockets.ConnectionClosed as e:
                self.closed = True
                return ("done" if route is None else f"error: closed ({e})"), text, (time.perf_counter() - t0) * 1e3
            t = m.get("type")
            ms = (time.perf_counter() - t0) * 1e3
            if t == "route":
                route = m["route"]
            elif t == "text_delta":
                text += m["text"]
            elif t == "text_done":
                return "text", text, ms
            elif t == "action_chunk":
                return "action", text, ms
            elif t == "episode_closed":
                self.closed = True
                return "done", text, ms
            elif t == "error":
                self.closed = True
                return f"error: {m.get('code')}: {m.get('message')}", text, ms
            elif t == "observation_status" and m.get("status") in ("rejected", "stale"):
                return f"error: observation {m['status']}", text, ms

    def report(self, step, want, got):
        kind, text, ms = got
        ok = kind in want
        if not ok:
            self.failed.append(step)
        shown = (" | " + " ".join(text.split())[:150]) if text else ""
        print(f"{'ok  ' if ok else 'FAIL'} {step:<15} {kind:<7} {ms:7.1f} ms{shown}", flush=True)
        return ok

    async def turn(self, step, want, images, k, **options):
        await self.send("observation", **self.observation(images, k, **options))
        return self.report(step, want, await self.answer())

    async def to_action(self, step, images, k, **options):
        """Observations of one frame until the action chunk (a reasoning turn may come first)."""
        for _ in range(4):
            await self.send("observation", **self.observation(images, k, **options))
            got = await self.answer()
            if got[0] != "text":
                return self.report(step, ("action",), got)
        return self.report(step, ("action",), got)

    async def chat(self, step, text, images, k, options={}, **message):
        await self.send("user_chat", text=text, **message,       # the message carries a whole observation message
                        observation=self.message("observation", **self.observation(images, k, **options)))
        return self.report(step, ("text",), await self.answer())


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--prompt", default="turn the mug right side up")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text-temperature", type=float, default=0.1)
    ap.add_argument("--text-top-k", type=int, default=10)
    a = ap.parse_args()
    async with websockets.connect(a.url, max_size=None, open_timeout=120, ping_timeout=180) as ws:
        hello = msgpack.unpackb(await ws.recv(), raw=False)
        print("server:", {k: hello.get(k) for k in FLAGS}, "cameras", hello["camera_shapes"], flush=True)
        p = Probe(ws, hello, a)
        f0, f1, f2 = (frames(hello, a.seed + i) for i in range(3))
        await p.send("start_episode", prompt=a.prompt, robot_id="probe", action_space_id=hello["action_space_id"],
                     camera_shapes=[list(s) for s in hello["camera_shapes"]], debug_fields=True, seed=a.seed)
        await p.turn("opening", ("text", "action"), f0, 0)
        await p.to_action("same frame", f0, 0)
        if hello.get("decode_options_override"):
            sample = dict(text_temperature=a.text_temperature, text_top_k=a.text_top_k)
            await p.to_action("text sampling", f1, 1, **sample)
            await p.to_action("common options", f1, 2, temperature=0.3)
        if hello.get("proprioception_options"):
            await p.to_action("no state", f1, 3, proprioception_enabled=False)
            await p.to_action("state noise", f1, 4, proprioception_noise=True)
        await p.chat("chat", "What do you see in front of you?", f2, 5)
        await p.chat("chat again", "And what will you do next?", f2, 5)
        if hello.get("chat_reasoning_override"):
            await p.chat("chat direct", "Answer in one word: are you ready?", f2, 5, enable_thinking=False)
        if hello.get("decode_options_override"):
            await p.chat("chat sampled", "Describe the scene once more.", f2, 5,
                         options=dict(text_temperature=a.text_temperature, text_top_k=a.text_top_k))
        await p.to_action("after chat", f2, 5)
        await p.to_action("next frame", f0, 6)
        if not p.closed:
            await p.send("close_episode")
    print("PROBE", "FAILED: " + ", ".join(p.failed) if p.failed else "OK", flush=True)
    sys.exit(1 if p.failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
