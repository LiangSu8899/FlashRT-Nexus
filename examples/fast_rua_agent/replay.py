"""Replay recorded chat requests against an OpenAI-compatible server, in order, and time each one.

The same client times every server it is pointed at (this example's server, the official vLLM server), so their
numbers compare directly. Input: a directory of request bodies as the server saves them with
FRT_AGENT_DUMP_DIR (req_00001.json, ...), or a JSONL file with one body per line. Each body is sent as recorded,
streaming, with temperature 0 and the given model name; the output has one JSON line per request.

    python replay.py <requests-dir-or-jsonl> <out.jsonl> --url http://127.0.0.1:8000/v1 [--model rua] [--max N]
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # direct: a proxy would be timed too


def bodies(src: str) -> list[dict]:
    p = Path(src)
    if p.is_dir():
        return [json.loads(f.read_text()) for f in sorted(p.glob("req_*.json"))]
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def ask(url: str, model: str, body: dict) -> dict:
    body = {**body, "model": model, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first, usage, finish = None, {}, None
    with _OPENER.open(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if first is None and (d.get("content") or d.get("tool_calls")):
                    first = time.perf_counter()
                finish = ch.get("finish_reason") or finish
    t1 = time.perf_counter()
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {"seconds": t1 - t0, "first_s": (first or t1) - t0, "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"), "cached_tokens": cached, "finish": finish}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("requests")
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="rua")
    ap.add_argument("--max", type=int, default=0, help="at most this many requests")
    a = ap.parse_args()
    rows = bodies(a.requests)
    if a.max:
        rows = rows[: a.max]
    ms = []
    with open(a.out, "w") as f:
        for i, body in enumerate(rows):
            res = ask(a.url, a.model, body)
            f.write(json.dumps({"index": i, **res}) + "\n")
            ms.append(res["seconds"] * 1e3)
            print(f"{i:4d} {ms[-1]:8.1f} ms  first {res['first_s'] * 1e3:7.1f}  prompt {res['prompt_tokens']}  "
                  f"cached {res['cached_tokens']}  out {res['completion_tokens']}", flush=True)
    if ms:
        q = statistics.quantiles(ms, n=10, method="inclusive") if len(ms) > 1 else [ms[0]] * 9
        print(f"{len(ms)} requests: mean {statistics.fmean(ms):.1f} ms, p50 {statistics.median(ms):.1f}, "
              f"p90 {q[8]:.1f}")


if __name__ == "__main__":
    main()
