"""Ora robot episodes on a FlashRT native policy, behind the official Ora streaming protocol.

The official server (``ora.inference.streaming``) owns the wire protocol, admission and the session actor; this
module is the backend it drives. One episode = one resident model sequence (FlashRT ``OraRtx``): every observation
appends a turn, the route decides action (turn evicted from attention) or text (turn preserved), as the official
TRT backend. Session state that is not the model's own:

* vision candidate: the frames of the last encoded observation (host copy). The harness re-sends the same frame
  after a reasoning turn; byte-equal frames reuse the tower output (exact: same input, same buffers);
* adaptive action temperature, repeat guard and preserved lengths live in the model (device scalars);
* speculative turn: after a reasoning turn (or a chat reply) the harness re-sends the same frame. Right after
  text_done the worker takes a capsule of the episode state and computes that turn ahead (observe with the reused
  tower output, route, action). When the observation arrives and its frames, state and decode options are byte-equal to the predicted
  one, the computed turn is the turn (same inputs, same state, same sampling distribution); otherwise the capsule is
  restored and the turn runs normally.

Operator chat (``infer_chat``): the operator's text is a turn of the same sequence whose reply is forced through the
text route, with or without reasoning; the first message of a chat stands on the observation it comes with, the
following ones are text alone until the next action turn (the official backend's rule). Decode options are resolved
as the official backend does (provider.decode_options); with proprioception off the turn has no state text.

Turns run on one worker thread (the model and its graphs belong to it); events cross to the event loop through
call_soon_threadsafe.
"""
from __future__ import annotations

import asyncio
import concurrent.futures as cf
import logging
import time

import numpy as np

from ora.inference.streaming.backend import (BackendActionResult, BackendDebugEvent, BackendRouteEvent,
                                             BackendTaskDoneEvent, BackendTextDeltaEvent, EpisodeContext, Route,
                                             StreamingChat, StreamingObservation)

if __package__:
    from .provider import TextDisplay, VisionCandidate, model_request, same_request
else:   # run as a file
    from provider import TextDisplay, VisionCandidate, model_request, same_request

_LOG = logging.getLogger(__name__)
_DONE = object()


def _same_observation(a: StreamingObservation, b: StreamingObservation) -> bool:
    """The two observations give the model the same inputs. With the training state noise they never do (the noise
    follows the observation's sequence number)."""
    noisy = lambda o: getattr(o, "proprioception_noise", False)
    return not noisy(a) and not noisy(b) and same_request(model_request(a), model_request(b))


class OraFlashRtSession:
    def __init__(self, model, context: EpisodeContext, executor: cf.ThreadPoolExecutor, speculate: bool = True):
        self.m, self.ctx, self.ex = model, context, executor
        self.vision = VisionCandidate()
        self.physical = 0
        self.closed = False
        self.speculate = speculate
        self.spec = None          # (predicted observation, capsule, route, result, timing, used/next sampling state)
        self.spec_fut = None
        self.counts = dict(spec_hits=0, spec_misses=0, spec_text=0)
        self.last_text = None
        self.chat_active = False  # an operator chat is under way: its next message is text alone
        self.m.reset()

    # ------------------------------------------------------------------------------------------ official protocol
    async def _events(self, work, *args):
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        emit = lambda ev: loop.call_soon_threadsafe(q.put_nowait, ev)
        fut = loop.run_in_executor(self.ex, work, *args, emit)
        while True:
            ev = await q.get()
            if ev is _DONE:
                break
            yield ev
        await fut   # re-raise worker failures

    async def infer(self, observation: StreamingObservation):
        async for ev in self._events(self._turn, observation, None):
            yield ev
        self._predict_next()

    async def infer_chat(self, chat: StreamingChat):
        if chat.observation is None or getattr(chat, "attachment", None) is not None:
            raise ValueError("native backend: operator chat needs a robot observation and takes no attachment")
        async for ev in self._events(self._turn, chat.observation, chat):
            yield ev
        self._predict_next()

    def _predict_next(self):
        if self.speculate and self.last_text is not None and not self.closed:
            # the generator ends now (text_done goes out); the worker computes the re-sent frame's turn meanwhile
            self.spec_fut = self.ex.submit(self._speculate, self.last_text)
            self.last_text = None

    async def reset(self) -> None:
        await asyncio.get_running_loop().run_in_executor(self.ex, self._reset)

    async def close(self) -> None:
        self.closed = True

    # ------------------------------------------------------------------------------------------ worker thread
    def _reset(self):
        # The single worker has finished any queued prediction. Its capsule belongs to the old episode.
        self.spec = None
        self.spec_fut = None
        self.last_text = None
        self.chat_active = False
        self.m.reset()
        self.vision.clear()
        self.physical = 0

    def _turn(self, obs: StreamingObservation, chat, emit):
        try:
            if self.spec_fut is not None:
                # The prediction ran earlier on this worker. Never continue after a failed rollback.
                self.spec_fut.result(timeout=0)
                self.spec_fut = None
            if chat is not None:
                self.last_text = None
                if self.spec is not None:             # a predicted action turn: an operator's message is not it
                    cap, self.spec = self.spec[1], None
                    self.m.restore(cap)
                    self.counts["spec_misses"] += 1
                self._turn_body(obs, emit, chat)
            elif not self._take_speculation(obs, emit):
                self._turn_body(obs, emit)
        finally:
            emit(_DONE)

    def _speculate(self, obs: StreamingObservation):
        """Compute the turn of the predicted re-sent observation under a capsule (worker thread)."""
        m = self.m
        t0 = time.perf_counter()
        cap = m.capsule()
        try:
            req = model_request(obs, self.ctx)
            m.set_action_sampling(m.t_base0 if req["action_temperature"] is None else req["action_temperature"],
                                  req["action_top_k"])
            used = m.sampling_state()
            tm = {}
            reuse = self.vision.matches(req["images"])     # (a chat message of text alone encoded no frames)
            route = m.observe(req["images"], req["state"], timing=tm, reuse_vision=reuse)
            if not reuse:
                self.vision.keep(req["images"])
            if m.L.is_action(route):
                r = m.act(timing=tm)
                self.spec = (obs, cap, route, r, tm, used, m.sampling_state(),
                             (time.perf_counter() - t0) * 1e3, m.turn_rows)
                return
            self.counts["spec_text"] += 1
        except Exception:
            _LOG.warning("Ora speculative turn failed, reverting to the last turn boundary", exc_info=True)
        m.restore(cap)

    def _take_speculation(self, obs: StreamingObservation, emit) -> bool:
        if self.spec is None:
            return False
        pred, cap, route, r, tm, used, nxt, spec_ms, rows = self.spec
        self.spec = None
        if not _same_observation(obs, pred):
            self.m.restore(cap)                   # the prediction was wrong: back to the turn boundary
            self.counts["spec_misses"] += 1
            return False
        self.counts["spec_hits"] += 1
        self.chat_active = False
        self.physical += rows + 7
        emit(BackendRouteEvent(Route.ACTION, route))
        timing = dict(prepare_ms=0.0, vision_ms=tm["vision_ms"], prefill_ms=tm["prefill_ms"], route_ms=tm["route_ms"],
                      action_ms=tm["action_ms"], decode_ms=tm["fsq_ms"], speculated_ms=spec_ms, speculative=1.0,
                      graph_ms=0.0, vision_reused=1.0, total_ms=0.0)
        emit(BackendActionResult(token_ids=tuple(r.tokens), actions=r.actions, timing=timing))
        self._debug(emit, r, used, nxt, 0.0, True)
        return True

    def _debug(self, emit, r, used, nxt, total, reused):
        m = self.m
        emit(BackendDebugEvent(fields={
            "server.action_inference_ms": total, "server.turn_ms": total,
            "server.resident_tokens": int(m.preserved_len), "server.physical_tokens": int(self.physical),
            "server.action_tokens": len(r.tokens), "server.vision_reused": reused,
            "server.speculative_hits": self.counts["spec_hits"], "server.speculative_misses": self.counts["spec_misses"],
            "anti_stall.guard_enabled": True, "anti_stall.guard_position": used[1] + 1,
            "anti_stall.next_guard_position": nxt[1] + 1, "anti_stall.repeat_attempted": r.repeat_triggered,
            "anti_stall.adaptive_temperature_enabled": True, "anti_stall.base_action_temperature": m.t_base,
            "anti_stall.action_temperature": used[0], "anti_stall.next_action_temperature": nxt[0]}))

    def _turn_body(self, obs: StreamingObservation, emit, chat: StreamingChat | None = None):
        m, L = self.m, self.m.L
        t0 = time.perf_counter()
        req = model_request(obs, self.ctx)
        m.set_action_sampling(m.t_base0 if req["action_temperature"] is None else req["action_temperature"],
                              req["action_top_k"])
        text_opts = {}
        if req["text_temperature"] is not None or req["text_top_k"] is not None or chat is not None:
            text_opts = dict(temperature=req["text_temperature"], top_k=req["text_top_k"], keep_done=chat is None)
        tm = {}
        if chat is not None and self.chat_active:     # a chat under way: the message is text alone
            reuse = False
            route = m.observe(None, None, timing=tm, text=chat.text,
                              reply="think" if chat.enable_thinking else "direct")
        else:
            reuse = self.vision.matches(req["images"])
            kw = {} if chat is None else dict(text=chat.text, reply="think" if chat.enable_thinking else "direct")
            route = m.observe(req["images"], req["state"], prompt=self.ctx.prompt if m.opening else None, timing=tm,
                              reuse_vision=reuse, **kw)
            if not reuse:
                self.vision.keep(req["images"])
        self.physical += m.turn_rows
        prepare_ms = (time.perf_counter() - t0) * 1e3 - tm["vision_ms"] - tm["prefill_ms"] - tm["route_ms"]
        if L.is_action(route):
            emit(BackendRouteEvent(Route.ACTION, route))
            used_temp, used_slot = m.sampling_state()
            r = m.act(timing=tm)
            self.physical += 7
            self.chat_active = False                  # an action turn ends an operator chat
            total = (time.perf_counter() - t0) * 1e3
            timing = dict(prepare_ms=max(prepare_ms, 0.0), vision_ms=tm["vision_ms"], prefill_ms=tm["prefill_ms"],
                          route_ms=tm["route_ms"], action_ms=tm["action_ms"], decode_ms=tm["fsq_ms"],
                          graph_ms=tm["vision_ms"] + tm["prefill_ms"] + tm["route_ms"] + tm["action_ms"],
                          vision_reused=float(reuse), total_ms=total)
            emit(BackendActionResult(token_ids=tuple(r.tokens), actions=r.actions, timing=timing))
            self._debug(emit, r, (used_temp, used_slot), m.sampling_state(), total, reuse)
            return
        if route == L.done:
            emit(BackendRouteEvent(Route.TEXT, route))
            emit(BackendTaskDoneEvent(route))
            m.finish_done()
            return
        emit(BackendRouteEvent(Route.TEXT, route))
        show = TextDisplay(L)

        def on_tokens(new):
            piece = show.feed(new)
            if piece is not None:
                emit(BackendTextDeltaEvent(token_ids=piece[0], text=piece[1]))

        think = m.think_spec if m.drafter is not None else m.think
        r = think(on_tokens=on_tokens, timing=tm, **text_opts)
        self.physical += len(r.tokens)
        print(f"{'CHAT' if chat is not None else 'TEXT'}_TURN tokens={len(r.tokens)} cycles={tm.get('cycles', 0)} "
              f"text_ms={tm.get('text_ms', 0):.1f} vision_ms={tm['vision_ms']:.1f} prefill_ms={tm['prefill_ms']:.1f} "
              f"turn_ms={(time.perf_counter() - t0) * 1e3:.1f} resident={m.preserved_len}", flush=True)
        if chat is not None:
            self.chat_active = True
        elif r.route == "done":
            emit(BackendTaskDoneEvent(L.done))
            return
        if not getattr(obs, "proprioception_noise", False):
            self.last_text = obs          # the harness sends this frame again next (after a chat reply too)


class OraFlashRtBackend:
    """StreamingBackend over one resident OraRtx (one episode at a time on this GPU)."""

    supports_chat_attachments = False         # chat stands on a robot observation: no uploads, no video
    supports_decode_options_override = True   # per-observation text / action temperature and top-k
    supports_proprioception_options = True    # the state text left out, or with the training noise
    supports_chat_reasoning_override = True   # a chat reply without reasoning

    def __init__(self, model, speculate: bool = True):
        self.m = model
        self.speculate = speculate
        self.ex = cf.ThreadPoolExecutor(1, thread_name_prefix="ora-turns")

    @property
    def action_temperature_max(self):
        return 1.0

    async def open_session(self, context: EpisodeContext) -> OraFlashRtSession:
        return await asyncio.get_running_loop().run_in_executor(
            self.ex, lambda: OraFlashRtSession(self.m, context, self.ex, self.speculate))
