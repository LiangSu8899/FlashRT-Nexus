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

A chat with an uploaded image or video, or without an observation, and an assistant turn written by someone else
(``prefill_assistant``) are lowered by the checkpoint's own adapter (media.py) and appended as the model's
``observe_prefix`` / ``append_assistant`` take them.

Turns run on one worker thread (the model and its graphs belong to it); events cross to the event loop through
call_soon_threadsafe.
"""
from __future__ import annotations

import asyncio
import concurrent.futures as cf
import logging
import threading
import time

import numpy as np

from ora.inference.streaming.backend import (BackendActionResult, BackendDebugEvent, BackendRouteEvent,
                                             BackendTaskDoneEvent, BackendTextDeltaEvent, EpisodeContext, Route,
                                             StreamingChat, StreamingObservation)

if __package__:
    from .media import media_tokens
    from .provider import (TextDisplay, VisionCandidate, check_text_top_k, model_frames, model_request,
                           request_text_options, same_request)
else:   # run as a file
    from media import media_tokens
    from provider import (TextDisplay, VisionCandidate, check_text_top_k, model_frames, model_request,
                          request_text_options, same_request)

_LOG = logging.getLogger(__name__)
_DONE = object()


def _same_observation(a: StreamingObservation, b: StreamingObservation) -> bool:
    """The two observations give the model the same inputs. With the training state noise they never do (the noise
    follows the observation's sequence number)."""
    noisy = lambda o: getattr(o, "proprioception_noise", False)
    return not noisy(a) and not noisy(b) and same_request(model_request(a), model_request(b))


def _is_media(chat) -> bool:
    """A chat the checkpoint's adapter lowers: with an uploaded image or video, or without a robot observation."""
    return chat.observation is None or getattr(chat, "attachment", None) is not None


def _noised(chat, context):
    """The chat with the training state noise on its observation when it asks for it (the official function)."""
    obs = chat.observation
    if obs is None or not getattr(obs, "proprioception_noise", False):
        return chat
    import dataclasses

    from ora.inference.streaming.proprioception import apply_training_state_noise
    return dataclasses.replace(chat, observation=apply_training_state_noise(obs, context))


def _own_k(m, req: dict) -> dict:
    """act()'s top_k argument when the request asks for another action top-k than the model's."""
    k = req.get("action_top_k")
    return {} if k in (None, getattr(m, "k_action", None)) else {"top_k": k}


class OraFlashRtSession:
    def __init__(self, model, context: EpisodeContext, executor: cf.ThreadPoolExecutor, speculate: bool = True,
                 host=None, text_top_k_max=None):
        self.m, self.ctx, self.ex, self.host = model, context, executor, host
        self.text_top_k_max = text_top_k_max
        self.vision = VisionCandidate()
        self.physical = 0
        self.closed = False
        self.speculate = speculate
        self.spec = None          # (predicted observation, capsule, route, result, timing, used/next sampling state)
        self.spec_fut = None
        self.counts = dict(spec_hits=0, spec_misses=0, spec_text=0)
        self.last_text = None
        self.chat_active = False  # an operator chat is under way: its next message is text alone
        self.ahead = None         # frames in the vision tower before their turn: (frames, the model's handle, start)
        self.act_ahead = bool(getattr(model, "host_ahead", False) is True)    # observe() launches the action program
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
        check_text_top_k(self.m, self.text_top_k_max, *request_text_options(observation))
        async for ev in self._events(self._turn, observation, None):
            yield ev
        self._predict_next()

    async def infer_chat(self, chat: StreamingChat):
        if _is_media(chat) and self.host is None:
            raise ValueError("native backend: chat attachments and chat without an observation need the "
                             "checkpoint's adapter (serve.py gives the backend one)")
        check_text_top_k(self.m, self.text_top_k_max, *request_text_options(chat.observation, chat))
        async for ev in self._events(self._turn, chat.observation, chat):
            yield ev
        self._predict_next()

    async def prefill_assistant(self, prefill) -> tuple:
        """Append an externally authored plan (its observation and a complete assistant turn) without decoding."""
        if self.host is None:
            raise ValueError("native backend: assistant prefill needs the checkpoint's adapter")
        return await asyncio.get_running_loop().run_in_executor(self.ex, self._prefill, prefill)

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
    def _encode_ahead(self, images):
        """An observation has arrived and its frames are being decoded (provider.FrameBatch): the rest of the decode
        and the vision tower on them, while the server takes the message to its turn. Nothing of the episode is
        touched; whether the turn comes, and with these frames, is seen in _frames_of."""
        v, m = self.vision, self.m
        if self.closed or [tuple(im.shape) for im in images] != [tuple(f.shape) for f in m.prep.frames]:
            return                                # (an episode with its own cameras: the model's general path)
        if v.holds(images):
            self.ahead = None                     # the frame sent again: its tower output is there, and a turn on it
            return                                # is timed from itself, not from a message that had no turn
        self.ahead = None
        v.clear()
        try:
            frames, t0 = model_frames(images), time.perf_counter()
            self.ahead = (images, m.encode_ahead(frames), t0)
            v.keep(images)
        except Exception:                         # the turn takes its frames itself, and raises what there is to raise
            _LOG.warning("Ora frames could not be encoded ahead of their turn", exc_info=True)

    def _frames_of(self, images) -> tuple:
        """(the frames are the tower's last ones, the handle of their run ahead of this turn, its start)."""
        held, self.ahead = self.ahead, None
        if held is not None and len(held[0]) == len(images) and all(a is b for a, b in zip(held[0], images)):
            return False, *held[1:]
        return self.vision.matches(images), None, None

    def _reset(self):
        # The single worker has finished any queued prediction. Its capsule belongs to the old episode.
        self.spec = None
        self.spec_fut = None
        self.last_text = None
        self.chat_active = False
        self.m.reset()
        self.vision.clear()
        self.ahead = None
        self.physical = 0

    def _drop_prediction(self):
        """Before a turn that is not the predicted frame's (a chat, an authored plan): the prediction is undone."""
        if self.spec_fut is not None:
            # The prediction ran earlier on this worker. Never continue after a failed rollback.
            self.spec_fut.result(timeout=0)
            self.spec_fut = None
        self.last_text = None
        if self.spec is not None:
            cap, self.spec = self.spec[1], None
            self.m.restore(cap)
            self.counts["spec_misses"] += 1

    def _turn(self, obs: StreamingObservation, chat, emit):
        try:
            if chat is not None:
                self._drop_prediction()
                self._turn_body(obs, emit, chat)
                return
            if self.spec_fut is not None:
                # The prediction ran earlier on this worker. Never continue after a failed rollback.
                self.spec_fut.result(timeout=0)
                self.spec_fut = None
            if not self._take_speculation(obs, emit):
                self._turn_body(obs, emit)
        finally:
            emit(_DONE)

    def _prefill(self, prefill) -> tuple:
        m = self.m
        self._drop_prediction()
        suffix = self.host.get().authored_suffix(prefill.reasoning, m.max_text)
        req = model_request(prefill.observation, self.ctx)
        reuse = self._frames_of(req["images"])[0]
        m.observe(model_frames(req["images"]), req["state"], prompt=self.ctx.prompt if m.opening else None, timing={},
                  reuse_vision=reuse, other_cameras=True)
        if not reuse:
            self.vision.keep(req["images"])
        m.append_assistant(suffix)
        self.physical += m.turn_rows + len(suffix)
        self.chat_active = False
        return tuple(suffix)

    def _speculate(self, obs: StreamingObservation):
        """Compute the turn of the predicted re-sent observation under a capsule (worker thread)."""
        m = self.m
        t0 = time.perf_counter()
        cap = m.capsule()
        try:
            req = model_request(obs, self.ctx)
            m.set_action_sampling(m.t_base0 if req["action_temperature"] is None else req["action_temperature"],
                                  None)
            used = m.sampling_state()
            tm = {}
            reuse = self._frames_of(req["images"])[0]      # (a chat message of text alone encoded no frames)
            route = m.observe(model_frames(req["images"]), req["state"], timing=tm, reuse_vision=reuse,
                              other_cameras=True)
            if not reuse:
                self.vision.keep(req["images"])
            if m.L.is_action(route):
                r = m.act(timing=tm, **_own_k(m, req))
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
        self._debug(emit, r, used, nxt, 0.0, True, timing)
        return True

    def _debug(self, emit, r, used, nxt, total, reused, timing):
        m = self.m
        emit(BackendDebugEvent(fields={
            "server.action_inference_ms": total, "server.turn_ms": total,
            "server.prepare_ms": timing["prepare_ms"], "server.decode_ms": timing["decode_ms"],
            "server.resident_tokens": int(m.preserved_len), "server.physical_tokens": int(self.physical),
            "server.action_tokens": len(r.tokens), "server.vision_reused": reused,
            "server.speculative_hits": self.counts["spec_hits"], "server.speculative_misses": self.counts["spec_misses"],
            "anti_stall.guard_enabled": True, "anti_stall.guard_position": used[1] + 1,
            "anti_stall.next_guard_position": nxt[1] + 1, "anti_stall.repeat_attempted": r.repeat_triggered,
            "anti_stall.adaptive_temperature_enabled": True, "anti_stall.base_action_temperature": m.t_base,
            "anti_stall.action_temperature": used[0], "anti_stall.next_action_temperature": nxt[0]}))

    def _turn_body(self, obs: StreamingObservation | None, emit, chat: StreamingChat | None = None):
        m, L = self.m, self.m.L
        t0 = time.perf_counter()
        media = chat is not None and _is_media(chat)
        if obs is None:                               # a chat without an observation: its own text options
            req = dict(images=(), state=None, action_temperature=None, action_top_k=None,
                       text_temperature=getattr(chat, "text_temperature", None),
                       text_top_k=getattr(chat, "text_top_k", None))
        else:
            req = model_request(obs, self.ctx)
        if chat is None:        # a chat reply samples no action: the adaptive temperature stays where the turns left it
            m.set_action_sampling(m.t_base0 if req["action_temperature"] is None else req["action_temperature"], None)
        text_opts = {}
        if req["text_temperature"] is not None or req["text_top_k"] is not None or chat is not None:
            text_opts = dict(temperature=req["text_temperature"], top_k=req["text_top_k"], keep_done=chat is None)
        tm = {}
        rows = None
        if media:                                     # uploaded media, or no observation: the adapter's lowering
            reuse = False
            prepared = self.host.get().prepare_media(_noised(chat, self.ctx), self.ctx.prompt if m.opening else None,
                                                     m.dec.max_seq - m.preserved_len - m.max_text - 4)
            tv = time.perf_counter()
            tokens = media_tokens(m, prepared)
            tm["vision_ms"] = (time.perf_counter() - tv) * 1e3
            route = m.observe_prefix(prepared["ids"], prepared["pos3"], prepared["segments"], tokens,
                                     prepared["forced"], timing=tm)
            rows = prepared["rows"]
        elif chat is not None and self.chat_active:   # a chat under way: the message is text alone
            reuse = False
            route = m.observe(None, None, timing=tm, text=chat.text,
                              reply="think" if chat.enable_thinking else "direct")
        else:
            reuse, ahead, t_ahead = self._frames_of(req["images"])
            kw = {} if chat is None else dict(text=chat.text, reply="think" if chat.enable_thinking else "direct")
            if ahead is not None:                     # the turn began when its frames went to the tower
                kw["ahead"], t0 = ahead, t_ahead
            if self.act_ahead and chat is None and not _own_k(m, req):
                kw["act"] = True
            route = m.observe(model_frames(req["images"]), req["state"], prompt=self.ctx.prompt if m.opening else None,
                              timing=tm,
                              reuse_vision=reuse, other_cameras=True, **kw)
            if not reuse:
                self.vision.keep(req["images"])
        self.physical += m.turn_rows if rows is None else rows
        prepare_ms = (time.perf_counter() - t0) * 1e3 - tm["vision_ms"] - tm["prefill_ms"] - tm["route_ms"]
        if L.is_action(route):
            emit(BackendRouteEvent(Route.ACTION, route))
            used = None if self.act_ahead else m.sampling_state()
            r = m.act(timing=tm, **_own_k(m, req))
            self.physical += 7
            self.chat_active = False                  # an action turn ends an operator chat
            total = (time.perf_counter() - t0) * 1e3
            timing = dict(prepare_ms=max(prepare_ms, 0.0), vision_ms=tm["vision_ms"], prefill_ms=tm["prefill_ms"],
                          route_ms=tm["route_ms"], action_ms=tm["action_ms"], decode_ms=tm["fsq_ms"],
                          graph_ms=tm["vision_ms"] + tm["prefill_ms"] + tm["route_ms"] + tm["action_ms"],
                          vision_reused=float(reuse), total_ms=total)
            emit(BackendActionResult(token_ids=tuple(r.tokens), actions=r.actions, timing=timing))
            used, nxt = m.act_sampling() if self.act_ahead else (used, m.sampling_state())
            self._debug(emit, r, used, nxt, total, reuse, timing)
            return
        if route == L.done:               # task done as the route token: that event alone, as the official backends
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
        piece = show.flush() if r.route != "done" else None      # (nothing follows the text of a turn that ends the task)
        if piece is not None:
            emit(BackendTextDeltaEvent(token_ids=piece[0], text=piece[1]))
        self.physical += len(r.tokens)
        print(f"{'CHAT' if chat is not None else 'TEXT'}_TURN tokens={len(r.tokens)} cycles={tm.get('cycles', 0)} "
              f"text_ms={tm.get('text_ms', 0):.1f} vision_ms={tm['vision_ms']:.1f} prefill_ms={tm['prefill_ms']:.1f} "
              f"turn_ms={(time.perf_counter() - t0) * 1e3:.1f} resident={m.preserved_len}", flush=True)
        if chat is not None:
            self.chat_active = True
        elif r.route == "done":
            emit(BackendTaskDoneEvent(L.done))
            return
        if obs is not None and not getattr(obs, "proprioception_noise", False):
            self.last_text = obs          # the harness sends this frame again next (after a chat reply too)


class MediaCapabilities:
    """What the hello message says of a backend: the turns that need the checkpoint's adapter (media.LazyHost) are
    served when the backend has one."""

    supports_decode_options_override = True   # per-observation text / action temperature and top-k
    supports_proprioception_options = True    # the state text left out, or with the training noise
    supports_chat_reasoning_override = True   # a chat reply without reasoning
    host = None
    # text top-k at a temperature: 1 .. this (the program's sampler; serve.py reads it from the kernel library).
    # The hello message carries it, and a request outside it is refused where it arrives (provider.check_text_top_k)
    text_top_k_max = None

    supports_chat_attachments = property(lambda self: self.host is not None)   # uploads, chat without an observation
    supports_chat_attachments_with_observation = supports_chat_attachments
    supports_chat_video_sampling = supports_chat_attachments
    supports_assistant_prefill = supports_chat_attachments

    @property
    def estimate_chat_video(self):
        """An attachment-only video's cost at this server's context (the official server's estimate request).
        Without the adapter the backend has no estimate, and the official server answers as for any backend
        without one (404; the hello message says chat_attachments is false)."""
        if self.host is None:
            raise AttributeError("estimate_chat_video")
        return self._estimate_chat_video

    def _estimate_chat_video(self, query) -> dict:
        m = self.m
        return self.host.get().estimate_chat_video(query, m.dec.max_seq - m.max_text - 4)


class OraFlashRtBackend(MediaCapabilities):
    """StreamingBackend over one resident OraRtx (one episode at a time on this GPU)."""

    def __init__(self, model, speculate: bool = True, host=None):
        self.m = model
        self.speculate = speculate
        self.host = host
        self.ex = cf.ThreadPoolExecutor(1, thread_name_prefix="ora-turns")
        self.live = None                 # the episode last opened

    @property
    def action_temperature_max(self):
        return 1.0

    async def open_session(self, context: EpisodeContext) -> OraFlashRtSession:
        self.live = await asyncio.get_running_loop().run_in_executor(
            self.ex, lambda: OraFlashRtSession(self.m, context, self.ex, self.speculate, self.host,
                                                             self.text_top_k_max))
        return self.live

    def worker(self) -> int:
        """The native id of the thread the turns run on."""
        return self.ex.submit(threading.get_native_id).result()

    def frames_ahead(self, images):
        """The server has an observation's frames under way on the device (provider.FrameBatch) and is about to admit
        the message: the worker takes them to the vision tower meanwhile. From the event loop; does not block."""
        s = self.live
        if s is not None and not s.closed:
            self.ex.submit(s._encode_ahead, images)
