"""Ora robot episodes on a FlashRT native policy, behind the official Ora streaming protocol.

The official server (``ora.inference.streaming``) owns the wire protocol, admission and the session actor; this
module is the backend it drives. One episode = one resident model sequence (FlashRT ``OraRtx``): every observation
appends a turn, the route decides action (turn evicted from attention) or text (turn preserved), as the official
TRT backend. Session state that is not the model's own:

* vision candidate: the frames of the last encoded observation (host copy). The harness re-sends the same frame
  after a reasoning turn; byte-equal frames reuse the tower output (exact: same input, same buffers);
* adaptive action temperature, repeat guard and preserved lengths live in the model (device scalars).

Turns run on one worker thread (the model and its graphs belong to it); events cross to the event loop through
call_soon_threadsafe.
"""
from __future__ import annotations

import asyncio
import concurrent.futures as cf
import time

import numpy as np

from ora.inference.streaming.backend import (BackendActionResult, BackendDebugEvent, BackendRouteEvent,
                                             BackendTaskDoneEvent, BackendTextDeltaEvent, EpisodeContext, Route,
                                             StreamingChat, StreamingObservation)

_DONE = object()


class VisionCandidate:
    """Last encoded frames; an observation whose frames are byte-equal reuses the encoded tokens."""

    def __init__(self):
        self.frames = None
        self.hits = self.misses = 0

    def matches(self, images) -> bool:
        ok = self.frames is not None and len(images) == len(self.frames) and all(
            a.shape == b.shape and np.array_equal(a, b) for a, b in zip(images, self.frames))
        self.hits += ok
        self.misses += not ok
        return ok

    def keep(self, images):
        self.frames = [np.array(im, copy=True) for im in images]

    def clear(self):
        self.frames = None


class OraFlashRtSession:
    def __init__(self, model, context: EpisodeContext, executor: cf.ThreadPoolExecutor):
        self.m, self.ctx, self.ex = model, context, executor
        self.vision = VisionCandidate()
        self.physical = 0
        self.closed = False
        self.m.reset()

    # ------------------------------------------------------------------------------------------ official protocol
    async def infer(self, observation: StreamingObservation):
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        emit = lambda ev: loop.call_soon_threadsafe(q.put_nowait, ev)
        fut = loop.run_in_executor(self.ex, self._turn, observation, emit)
        while True:
            ev = await q.get()
            if ev is _DONE:
                break
            yield ev
        await fut   # re-raise worker failures

    async def infer_chat(self, chat: StreamingChat):
        raise NotImplementedError("operator chat is not served by the native backend")
        yield  # pragma: no cover

    async def reset(self) -> None:
        await asyncio.get_running_loop().run_in_executor(self.ex, self._reset)

    async def close(self) -> None:
        self.closed = True

    # ------------------------------------------------------------------------------------------ worker thread
    def _reset(self):
        self.m.reset()
        self.vision.clear()
        self.physical = 0

    def _turn(self, obs: StreamingObservation, emit):
        try:
            self._turn_body(obs, emit)
        finally:
            emit(_DONE)

    def _turn_body(self, obs: StreamingObservation, emit):
        m, L = self.m, self.m.L
        t0 = time.perf_counter()
        if obs.text_temperature not in (None, 0, 0.0):
            raise ValueError("native backend: text sampling at T > 0 is not implemented")
        if obs.action_temperature is not None:
            m.set_action_sampling(obs.action_temperature, obs.action_top_k)
        reuse = self.vision.matches(obs.images)
        prompt = self.ctx.prompt if m.opening else None
        tm = {}
        route = m.observe(obs.images, obs.state, prompt=prompt, timing=tm, reuse_vision=reuse)
        if not reuse:
            self.vision.keep(obs.images)
        self.physical += m.turn_rows
        prepare_ms = (time.perf_counter() - t0) * 1e3 - tm["vision_ms"] - tm["prefill_ms"] - tm["route_ms"]
        if L.is_action(route):
            emit(BackendRouteEvent(Route.ACTION, route))
            used_temp, used_slot = m.sampling_state()
            r = m.act(timing=tm)
            self.physical += 7
            total = (time.perf_counter() - t0) * 1e3
            timing = dict(prepare_ms=max(prepare_ms, 0.0), vision_ms=tm["vision_ms"], prefill_ms=tm["prefill_ms"],
                          route_ms=tm["route_ms"], action_ms=tm["action_ms"], decode_ms=tm["fsq_ms"],
                          graph_ms=tm["vision_ms"] + tm["prefill_ms"] + tm["route_ms"] + tm["action_ms"],
                          vision_reused=float(reuse), total_ms=total)
            emit(BackendActionResult(token_ids=tuple(r.tokens), actions=r.actions, timing=timing))
            next_temp, next_slot = m.sampling_state()
            emit(BackendDebugEvent(fields={
                "server.action_inference_ms": total, "server.turn_ms": (time.perf_counter() - t0) * 1e3,
                "server.resident_tokens": int(m.preserved_len), "server.physical_tokens": int(self.physical),
                "server.action_tokens": len(r.tokens), "server.vision_reused": reuse,
                "anti_stall.guard_enabled": True, "anti_stall.guard_position": used_slot + 1,
                "anti_stall.next_guard_position": next_slot + 1, "anti_stall.repeat_attempted": r.repeat_triggered,
                "anti_stall.adaptive_temperature_enabled": True, "anti_stall.base_action_temperature": m.t_base,
                "anti_stall.action_temperature": used_temp, "anti_stall.next_action_temperature": next_temp}))
            return
        if route == L.done:
            emit(BackendRouteEvent(Route.TEXT, route))
            emit(BackendTaskDoneEvent(route))
            m.finish_done()
            return
        emit(BackendRouteEvent(Route.TEXT, route))
        text_ids: list = []
        shown = [""]

        def on_tokens(new):
            text_ids.extend(t for t in new if t != L.done)
            txt = L.tok.decode(text_ids, skip_special_tokens=False)
            delta = txt[len(shown[0]):]
            if delta:
                emit(BackendTextDeltaEvent(token_ids=tuple(new), text=delta))
                shown[0] = txt

        r = m.think_spec(on_tokens=on_tokens, timing=tm) if m.drafter is not None else m.think(on_tokens=on_tokens,
                                                                                                timing=tm)
        self.physical += len(r.tokens)
        if r.route == "done":
            emit(BackendTaskDoneEvent(L.done))


class OraFlashRtBackend:
    """StreamingBackend over one resident OraRtx (one episode at a time on this GPU)."""

    supports_chat_attachments = False
    supports_decode_options_override = True   # per-observation action T / top-k; text is greedy (T = 0 only)

    def __init__(self, model):
        self.m = model
        self.ex = cf.ThreadPoolExecutor(1, thread_name_prefix="ora-turns")

    @property
    def action_temperature_max(self):
        return 1.0

    async def open_session(self, context: EpisodeContext) -> OraFlashRtSession:
        return await asyncio.get_running_loop().run_in_executor(
            self.ex, lambda: OraFlashRtSession(self.m, context, self.ex))
