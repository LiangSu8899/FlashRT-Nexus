"""Ora robot fleet: several robots' episodes on one FlashRT native policy behind the official Ora streaming server.

Three parts (docs/fleet_serving.md):
  * provider.py: the model side. `OraProvider` declares OraRtx's stages (observe, act, tail, round, think_end; act is
    shared by 2..4 sessions, exact), its sessions, and what a request is as a turn of those stages.
  * flashrt_nexus (`Fleet`, `StageScheduler`, `ChunkClock`): which client holds which session, which turn runs next,
    when a robot asks again and when its chunk is due. Action requests by earliest deadline; a reasoning turn one
    round at a time; a chunk without a deadline may be held a little so that the robot's later requests fall
    between the other robots'; action turns that wait together share their weight passes.
  * this file: the official protocol. Requests become turns of their robot's lease; the model's events become the
    protocol's. After a reasoning turn the client sends the same frame again for the action: that turn is computed
    ahead as idle work under a capsule. The request then finds it done (or in flight: it lends the turn its class);
    a different observation cancels it and the capsule is restored (state and random stream: nothing of it remains).
    An operator's chat message is a turn of its robot's episode that answers no chunk request: the robot is at rest
    while it is answered, and the reply's verify rounds are scheduled among the other robots' stages like reasoning.

The wire protocol, admission, cameras and contract fields are the official server's. See docs/robot_fleet.md.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time

from ora.inference.streaming.backend import (BackendActionResult, BackendDebugEvent, BackendRouteEvent,
                                             BackendTaskDoneEvent, BackendTextDeltaEvent, EpisodeContext, Route,
                                             StreamingChat, StreamingObservation)

from flashrt_nexus.fleet import Fleet
from flashrt_nexus.stage_scheduler import Cancelled, DeadlinePolicy

if __package__:
    from .provider import NotAhead, OraClient, OraProvider, check_text_top_k, model_request, request_text_options
    from .session import MediaCapabilities, _is_media, _noised, _same_observation
else:   # run as a file
    from provider import NotAhead, OraClient, OraProvider, check_text_top_k, model_request, request_text_options
    from session import MediaCapabilities, _is_media, _noised, _same_observation

_DONE = object()
_LOG = logging.getLogger(__name__)


class OraFleetSession:
    """One robot's episode: its requests become turns of its lease; the provider's events become the protocol's."""

    def __init__(self, backend: "OraFleetBackend", context: EpisodeContext, lease):
        self.b, self.ctx, self.lease = backend, context, lease
        self.client = OraClient(context.prompt)
        self.closed = False
        self.spec = None             # a finished predicted turn: (observation, capsule, host values, its events)
        self.spec_turn = None        # ... its turn in the scheduler
        self.spec_obs = None         # ... and the observation it predicts
        self.stats = lease.stats
        self.stats.update(spec_hits=0, spec_misses=0, spec_text=0, spec_cancelled=0)

    slot = property(lambda self: self.lease.session)
    failed = property(lambda self: self.lease.failed)
    beat = property(lambda self: self.lease.clock.beat)
    turnaround = property(lambda self: self.lease.clock.turnaround)
    startup = property(lambda self: self.lease.clock.startup)

    # ------------------------------------------------------------------------------------------ official protocol
    async def infer(self, observation: StreamingObservation):
        b, lease, sched = self.b, self.lease, self.b.sched
        check_text_top_k(b.m, b.text_top_k_max, *request_text_options(observation))
        t_in = time.perf_counter()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        emit = lambda ev: loop.call_soon_threadsafe(q.put_nowait, ev)
        a = lease.arrive()
        st, self.spec_turn, turn = self.spec_turn, None, None
        if st is not None and sched.finished(st):
            if self.spec is not None and _same_observation(observation, self.spec[0]):
                self._take(observation, q.put_nowait)           # the predicted turn is done: nothing to schedule
                q.put_nowait(_DONE)
                turn = st
        elif st is not None and not _same_observation(observation, self.spec_obs):
            sched.cancel(st)             # not the predicted frame: undo it before this request's turn
            self.stats["spec_cancelled"] += 1
        if turn is None:                 # (behind a predicted turn still in flight: it gets this turn's class)
            # a steady observation with no predicted turn pending may run with other robots' observations: its
            # first stage is then the host-side arrival step, which needs no session bound
            share = st is None and self.spec is None and b.provider.can_share(self.client, **self._request(observation))
            turn = lease.submit(self._turn(observation, emit, share), a, "arrive" if share else "observe",
                                "arrive" if share else "observe_rest", on_done=lambda t: emit(_DONE),
                                bound=not share)
        while True:
            ev = await q.get()
            if ev is _DONE:
                break
            if isinstance(ev, BackendActionResult):
                hold = lease.hold(a)     # a chunk without a deadline: this robot's phase among the others'
                if hold > 0:
                    await asyncio.sleep(hold)
                    self.stats["held_ms"] += hold * 1e3
                    ev.timing["held_ms"] = hold * 1e3
                # the server's time for this request, as the client's round trip sees it: the wait behind the
                # other robots' stages and the hold are the server's, not the link's (a predicted turn: the hold)
                ev.timing["total_ms"] = (time.perf_counter() - t_in) * 1e3
                lease.delivered(a)
            elif isinstance(ev, BackendRouteEvent) and ev.route == Route.TEXT:
                lease.rest()             # a reasoning turn: the robot stops until the next chunk
            yield ev
        if turn.error is not None and turn is not st:
            raise turn.error
        if lease.clock.waiting and not self.closed:
            lease.rest(again=0.002)      # the same frame comes again at once
            if (b.speculate and turn is not st and turn.result == "text"
                    and not getattr(observation, "proprioception_noise", False)):
                self.spec_obs = observation
                self.spec_turn = lease.idle(self._ahead(observation), "observe_ahead")

    async def infer_chat(self, chat: StreamingChat):
        b, lease, sched = self.b, self.lease, self.b.sched
        media = _is_media(chat)
        if media and b.host is None:
            raise ValueError("native backend: chat attachments and chat without an observation need the "
                             "checkpoint's adapter (serve.py gives the backend one)")
        check_text_top_k(b.m, b.text_top_k_max, *request_text_options(chat.observation, chat))
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        emit = lambda ev: loop.call_soon_threadsafe(q.put_nowait, ev)
        self._cancel_ahead()
        prefix = None
        if media:    # the adapter's lowering (video decoding, tokenization) off the worker: the other robots go on
            c, m = self.client, b.m
            prefix = await asyncio.to_thread(b.host.get().prepare_media, _noised(chat, self.ctx),
                                             c.prompt if c.turns == 0 else None,
                                             m.dec.max_seq - c.resident - m.max_text - 4)
        turn = lease.aside(self._chat(chat, emit, prefix), "observe_rest", on_done=lambda t: emit(_DONE))
        while True:
            ev = await q.get()
            if ev is _DONE:
                break
            yield ev
        if turn.error is not None:
            raise turn.error
        if not self.closed and chat.observation is not None:
            lease.rest(again=0.002)      # the frame of the message comes again as an observation, for the action
            if self.b.speculate and not getattr(chat.observation, "proprioception_noise", False):
                self.spec_obs = chat.observation
                self.spec_turn = lease.idle(self._ahead(chat.observation), "observe_ahead")

    async def prefill_assistant(self, prefill) -> tuple:
        """Append an externally authored plan (its observation and a complete assistant turn) without decoding."""
        b = self.b
        if b.host is None:
            raise ValueError("native backend: assistant prefill needs the checkpoint's adapter")
        suffix = await asyncio.to_thread(lambda: b.host.get().authored_suffix(prefill.reasoning, b.m.max_text))
        loop = asyncio.get_running_loop()
        done = asyncio.Event()
        self._cancel_ahead()
        turn = self.lease.aside(self._prefill(prefill, suffix), "observe_rest",
                                on_done=lambda t: loop.call_soon_threadsafe(done.set))
        await done.wait()
        if turn.error is not None:
            raise turn.error
        return tuple(suffix)

    def _cancel_ahead(self):
        """A predicted action turn in flight is cancelled (undone before the session's next turn)."""
        st, self.spec_turn = self.spec_turn, None
        if st is not None and not self.b.sched.finished(st):
            self.b.sched.cancel(st)
            self.stats["spec_cancelled"] += 1

    async def reset(self) -> None:
        await asyncio.get_running_loop().run_in_executor(None, self.lease.reset, self.b.seed_of(self.ctx), self._clear)

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            if self.spec_turn is not None:
                self.b.sched.cancel(self.spec_turn)
            try:    # after the session's queued turns: the slot is free only once nothing of this episode runs
                await asyncio.get_running_loop().run_in_executor(None, self.lease.close)
            finally:
                self.b.live.remove(self)

    # ------------------------------------------------------------------------------------------ worker thread
    def _clear(self):
        # the session's earlier turns are done (turn order): a finished prediction belongs to the old episode
        self.spec = self.spec_turn = self.spec_obs = None
        self.client.clear()

    def _request(self, obs: StreamingObservation) -> dict:
        return model_request(obs, self.ctx)

    def _event(self, emit, kind: str, f: dict, predicted: bool = False):
        """A provider event as the protocol's. predicted: it was computed ahead of its request."""
        if kind == "route":
            emit(BackendRouteEvent(Route.ACTION if f["action"] else Route.TEXT, f["token"]))
        elif kind == "text":
            emit(BackendTextDeltaEvent(token_ids=f["tokens"], text=f["text"]))
        elif kind == "done":
            emit(BackendTaskDoneEvent(f["token"]))
        elif kind == "action":
            t = f["timing"]
            if predicted:
                t = dict({k: t[k] for k in ("vision_ms", "prefill_ms", "route_ms", "action_ms", "decode_ms") if k in t},
                         speculated_ms=t["total_ms"], speculative=1.0, graph_ms=0.0, vision_reused=1.0, total_ms=0.0)
            self._action_timing = t
            emit(BackendActionResult(token_ids=f["tokens"], actions=f["actions"], timing=dict(t)))
        elif kind == "debug":
            d, st = f, self.b.sched.stats
            total = 0.0 if predicted else d["total_ms"]
            t = getattr(self, "_action_timing", None) or {}      # this turn's action chunk went out just before
            emit(BackendDebugEvent(fields={
                "server.action_inference_ms": total, "server.turn_ms": total,
                # the action decode, when this turn ran it itself (a shared stage decodes for all its turns); the
                # request's preparation is not separated from the other robots' stages here: not reported
                **({"server.decode_ms": t["decode_ms"]} if "decode_ms" in t else {}),
                "server.resident_tokens": d["resident"], "server.physical_tokens": d["physical"],
                "server.action_tokens": d["tokens"], "server.vision_reused": True if predicted else d["reused"],
                "server.session_switches": st["switches"], "server.deferred_units": st["deferred"],
                "server.shared_units": st["shared"], "server.shared_turns": st["shared_turns"],
                "server.speculative_hits": self.stats["spec_hits"],
                "server.speculative_misses": self.stats["spec_misses"],
                "anti_stall.guard_enabled": True, "anti_stall.guard_position": d["guard"],
                "anti_stall.next_guard_position": d["next_guard"], "anti_stall.repeat_attempted": d["repeat"],
                "anti_stall.adaptive_temperature_enabled": True, "anti_stall.base_action_temperature": d["t_base"],
                "anti_stall.action_temperature": d["temperature"],
                "anti_stall.next_action_temperature": d["next_temperature"]}))

    def _rollback(self, cap, host: tuple):
        """Back to the turn boundary. If that fails nothing runs on this episode until it is reset."""
        try:
            self.b.provider.restore(cap)
        except BaseException as e:
            self.lease.failed = e
            raise
        self.client.set_host(host)

    def _ahead(self, obs: StreamingObservation):
        """The turn of the frame the client is about to send again, ahead of it, under a capsule."""
        if self.lease.failed is not None:
            return
        p, events = self.b.provider, []
        cap, host = p.snapshot(), self.client.host()
        try:
            yield from p.turn(self.b.fleet, self.client, emit=lambda kind, **f: events.append((kind, f)), ahead=True,
                              **self._request(obs))
            self.spec = (obs, cap, host, events)
        except GeneratorExit:        # the scheduler is gone: no session is bound, nothing to undo
            raise
        except NotAhead:             # it reasons instead of acting: nothing to keep
            self.stats["spec_text"] += 1
            self._rollback(cap, host)
        except BaseException as e:   # cancelled (another frame came) or failed: back to the turn boundary
            if not isinstance(e, Cancelled):
                _LOG.warning("Ora speculative turn failed, reverting to the last turn boundary", exc_info=True)
            self._rollback(cap, host)
            if isinstance(e, Cancelled):
                raise

    def _take(self, obs: StreamingObservation, emit) -> bool:
        """The predicted turn as this request's answer (its events only: may run off the worker), or its rollback."""
        if self.spec is None:
            return False
        pred, cap, host, events = self.spec
        self.spec = None
        if not _same_observation(obs, pred):
            self._rollback(cap, host)             # the prediction was wrong: back to the turn boundary
            self.stats["spec_misses"] += 1
            return False
        self.stats["spec_hits"] += 1
        for kind, f in events:
            if kind != "answered":
                self._event(emit, kind, f, predicted=True)
        return True

    def _drop_spec(self):
        """On the worker, before a turn that is not the predicted frame's: a finished prediction is rolled back."""
        if self.spec is not None:
            _, cap, host, _ = self.spec
            self.spec = None
            self._rollback(cap, host)
            self.stats["spec_misses"] += 1

    def _chat(self, chat: StreamingChat, emit, prefix=None):
        """An operator's message: the provider's chat turn (prefix: the adapter's lowering of a chat with media)."""
        self.lease.check()
        self._drop_spec()
        if chat.observation is None:     # no robot observation: the chat's own text options
            req = dict(images=(), state=None, text_temperature=getattr(chat, "text_temperature", None),
                       text_top_k=getattr(chat, "text_top_k", None))
        else:
            req = self._request(chat.observation)
        return (yield from self.b.provider.turn(
            self.b.fleet, self.client, emit=lambda kind, **f: self._event(emit, kind, f), prefix=prefix,
            chat=dict(text=chat.text, thinking=bool(chat.enable_thinking)), **req))

    def _prefill(self, prefill, suffix):
        self.lease.check()
        self._drop_spec()
        return (yield from self.b.provider.turn(self.b.fleet, self.client, emit=lambda kind, **f: None,
                                                prefill=suffix, **self._request(prefill.observation)))

    def _turn(self, obs: StreamingObservation, emit, share: bool = False):
        """One request: the predicted turn if it is this one, else the provider's turn with its events translated.
        share: the turn's first stage runs without the session bound (no predicted turn is pending)."""
        self.lease.check()
        if not share and self._take(obs, emit):
            return "action"
        answered = False

        def out(kind, **f):
            nonlocal answered
            if kind == "answered":           # the action is out; the turn's idle work (tail rows) follows
                answered = True
                emit(_DONE)
            else:
                self._event(emit, kind, f)
        try:
            return (yield from self.b.provider.turn(self.b.fleet, self.client, emit=out, session=self.lease.session,
                                                    share_observe=share, **self._request(obs)))
        except Exception as e:
            if not answered:
                raise
            # the request is answered, but its turn is left half written: nothing runs on this episode until reset
            self.lease.failed = e
            _LOG.warning("Ora action turn could not be finished, the episode needs a reset", exc_info=True)
            return "action"


class OraFleetBackend(MediaCapabilities):
    """StreamingBackend over one resident OraRtx for up to `robots` concurrent episodes."""

    def __init__(self, model, robots: int = 2, budget_ms: float = 100.0, period_ms: float = 1000 * 5 / 30,
                 phase_hold_ms: float = 60.0, turnaround_ms: float = 12.0, startup_ms: float = 37.0,
                 speculate: bool = True, batch: bool = True, log_text: bool = True, host=None,
                 batch_observe: bool = True):
        """budget_ms: an action chunk is due this long after its request arrives here (the reference station needs
        it 340/3 ms after the previous chunk started; the observation takes ~12 ms from there to here).
        turnaround_ms, startup_ms: first values of a robot's clock (flashrt_nexus/robot_clock.py), measured per
        robot from then on."""
        self.m, self.robots, self.speculate, self.host = model, robots, speculate, host
        self.provider = OraProvider(model, robots, batch=batch, log_text=log_text, batch_observe=batch_observe)
        self.fleet = Fleet(self.provider, robots, DeadlinePolicy(budget_ms=budget_ms), period_ms=period_ms,
                           budget_ms=budget_ms, phase_hold_ms=phase_hold_ms, turnaround_ms=turnaround_ms,
                           startup_ms=startup_ms, share=batch)
        self.sched = self.fleet.sched
        self.share = "act" if "act" in self.fleet.shared else None
        self.live: list = []                      # the open episodes

    free = property(lambda self: self.fleet.free)
    sessions = property(lambda self: self.fleet.sessions)

    @property
    def action_temperature_max(self):
        return 1.0

    @staticmethod
    def seed_of(context: EpisodeContext) -> int:
        """The episode's random stream: the client's seed when it gives one (the episode is then reproducible)."""
        return int(context.seed) if context.seed is not None else int.from_bytes(os.urandom(7), "little")

    def capture(self):
        """The model's CUDA graphs (blocking; on the worker). Call while no episode is open."""
        self.fleet.on_worker(lambda: self.provider.prepare(self.fleet.sessions))

    def on_worker(self, fn):
        """Run fn() on the worker thread (it owns the model), bound to a session; blocking."""
        return self.fleet.on_worker(fn)

    def worker(self) -> int:
        """The native id of the thread the model's stages run on."""
        return self.fleet.on_worker(threading.get_native_id)

    async def open_session(self, context: EpisodeContext) -> OraFleetSession:
        s = OraFleetSession(self, context, self.fleet.take())
        self.live.append(s)
        try:
            await s.reset()
        except BaseException:      # failed or cancelled: the slot goes back once the worker is done with it
            await asyncio.shield(s.close())
            raise
        return s

    def beats(self, but: OraFleetSession) -> list:
        """A time on the request grid of every other robot that plays chunks (Fleet.beats)."""
        return self.fleet.beats(but.lease)
