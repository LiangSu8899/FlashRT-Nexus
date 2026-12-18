"""OpenAI-compatible chat server for the Fast-RUA agent (FlashRT native RTX + Nexus resident-prefix session).

Drop-in for the official vLLM endpoint the Fast-RUA harness talks to: POST /v1/chat/completions (tools,
non-streaming or SSE), GET /health, GET /v1/models, GET /v1/session (counters). Requests run one at a time; the
session keeps the conversation resident, so a follow-up turn only prefills what changed.

    PYTHONPATH=<FlashRT>:<Nexus>:<Nexus>/examples python -m fast_rua_agent.server --model CKPT --drafter DFLASH2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def build_app(engine, served_name: str) -> FastAPI:
    app = FastAPI()
    lock = asyncio.Lock()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/session")
    async def session():
        return engine.stats()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": served_name, "object": "model", "owned_by": "flashrt"}]}

    dump = os.environ.get("FRT_AGENT_DUMP_DIR")   # debugging: every request body saved before it runs
    seq = [0]

    def run(body):
        if dump:
            seq[0] += 1
            with open(os.path.join(dump, f"req_{seq[0]:05d}.json"), "w") as f:
                json.dump(body, f)
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
        return engine.generate(body["messages"], body.get("tools"), max_tokens=max_tokens)

    def message_of(out):
        msg = {"role": "assistant", "content": out["content"]}
        if out["calls"]:
            msg["tool_calls"] = [{"id": f"chatcmpl-tool-{uuid.uuid4().hex[:16]}", "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in out["calls"]]
        return msg

    def usage_of(out):
        tm = out["timing"]
        return {"prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
                "total_tokens": out["prompt_tokens"] + out["completion_tokens"],
                "prompt_tokens_details": {"cached_tokens": out["cached_tokens"]},
                "flashrt_timing": {"render_ms": round(tm.render_ms, 2), "vision_ms": round(tm.vision_ms, 2),
                                   "prefill_ms": round(tm.prefill_ms, 2), "decode_ms": round(tm.decode_ms, 2),
                                   "prefill_tokens": tm.prefill_tokens, "cycles": tm.cycles}}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        rid = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        async with lock:
            out = await asyncio.get_running_loop().run_in_executor(None, run, body)
        if not body.get("stream"):
            return JSONResponse({"id": rid, "object": "chat.completion", "created": created, "model": served_name,
                                 "choices": [{"index": 0, "message": message_of(out), "finish_reason": out["finish"]}],
                                 "usage": usage_of(out)})

        def events():
            base = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": served_name}
            msg = message_of(out)
            delta = {"role": "assistant"}
            if msg.get("content"):
                delta["content"] = msg["content"]
            yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": delta}]}) + "\n\n"
            for i, tc in enumerate(msg.get("tool_calls") or []):
                d = {"tool_calls": [{"index": i, **tc}]}
                yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": d}]}) + "\n\n"
            yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {},
                                                               "finish_reason": out["finish"]}]}) + "\n\n"
            if (body.get("stream_options") or {}).get("include_usage"):
                yield "data: " + json.dumps({**base, "choices": [], "usage": usage_of(out)}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--draft-vocab", default=None, help="token ids (.pt / .npy) the drafter proposes from")
    ap.add_argument("--drafter-fp4", action="store_true", help="the drafter's large weights in NVFP4")
    ap.add_argument("--no-warm", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=19692)
    ap.add_argument("--served-name", default="rua")
    ap.add_argument("--max-seq", type=int, default=16384)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    a = ap.parse_args()
    import uvicorn
    from fast_rua_agent.agent import FastRuaAgent
    engine = FastRuaAgent(a.model, a.drafter, max_seq=a.max_seq, prefill_chunk=a.prefill_chunk,
                          draft_vocab=a.draft_vocab, drafter_fp4=a.drafter_fp4)
    if not a.no_warm:
        engine.warm()
    uvicorn.run(build_app(engine, a.served_name), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
