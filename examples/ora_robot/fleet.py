"""Ora robot fleet: several robots' episodes on one FlashRT native policy behind the official Ora streaming server.

One model (one set of weights, kernels and CUDA graphs), one session of episode state per robot
(`OraRtx.new_session` / `activate`), and the stage scheduler of flashrt_nexus (`StageScheduler`): every request is a
turn made of units -- observe (cameras, vision tower, prefill, route), act (the action tokens), one verify round of a
reasoning turn at a time -- and the scheduler decides between units which robot's turn runs next:

  * action requests by earliest deadline (the station needs the next chunk 340/3 ms after the previous one started,
    ~100 ms after the request arrives here);
  * a reasoning turn runs one round at a time, so another robot's action request waits for at most one unit;
  * the first chunk of an episode and the chunk after a reasoning turn have no deadline (the robot is at rest): they
    may be held a little so that this robot's requests, which follow the chunk on a fixed period, fall between the
    other robots' (`place_phase`; the robot's turnaround and the startup of a chunk played from rest are measured
    per robot);
  * action turns that wait at the same time share their weight passes (`OraRtx.act_batch`: one row per robot, the
    bits of a turn run alone), and a turn waits for another robot's observation to finish when that robot would
    otherwise be late; each robot's tail rows then run as idle work of its own session;
  * after a reasoning turn the client sends the same frame again for the action: that turn is computed ahead as idle
    work under a capsule, when no other robot's expected request would be late for it. The request then finds it
    done (or in flight: it lends the turn its class); a different observation cancels it and the capsule is restored
    (state and random stream: nothing of it remains).

The wire protocol, admission, cameras and contract fields are the official server's. See docs/robot_fleet.md.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time

import numpy as np

from ora.inference.streaming.backend import (BackendActionResult, BackendDebugEvent, BackendRouteEvent,
                                             BackendTaskDoneEvent, BackendTextDeltaEvent, EpisodeContext, Route,
                                             StreamingChat, StreamingObservation)

from flashrt_nexus.robot_clock import next_arrival, place_phase, rest_grid, rested
from flashrt_nexus.stage_scheduler import ACTION, IDLE, TEXT, Cancelled, DeadlinePolicy, StageScheduler, Unit

if __package__:
    from .session import VisionCandidate, _same_observation
else:   # run as a file
    from session import VisionCandidate, _same_observation

_DONE = object()
_LOG = logging.getLogger(__name__)


class OraFleetSession:
    """One robot's episode: its requests become turns of the backend's scheduler, bound to its model session."""

    def __init__(self, backend: "OraFleetBackend", context: EpisodeContext, slot):
        self.b, self.m, self.ctx, self.slot = backend, backend.m, context, slot
        self.vision = VisionCandidate()
        self.physical = 0
        self.closed = False
        self.waiting = True          # the robot is not playing a chunk (episode start, after a reasoning turn)
        self.turnaround = backend.turnaround   # a chunk reaching the robot -> its next observation here (measured)
        self.startup = backend.startup         # a robot at rest: chunk arrives -> it starts playing (measured)
        self.rest_at = None          # a chunk went out to the robot at rest at this time (its next request is due)
        self.rest_sure = False       # ... and the robot was at rest for certain (the chunk had no deadline)
        self.rest_req = None         # the first request after that chunk came at this time
        self.beat = None             # a time on this robot's request grid (one period apart) while it plays chunks
        self.spec = None             # a finished speculative turn: (observation, capsule, route, result, ...)
        self.spec_turn = None        # ... its turn in the scheduler
        self.spec_obs = None         # ... and the observation it predicts
        self.failed = None           # a rollback failed: the episode state is unknown until reset
        self.stats = dict(requests=0, late=0, held_ms=0.0, spec_hits=0, spec_misses=0, spec_text=0, spec_cancelled=0)

    # ------------------------------------------------------------------------------------------ official protocol
    async def infer(self, observation: StreamingObservation):
        b, sched = self.b, self.b.sched
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        emit = lambda ev: loop.call_soon_threadsafe(q.put_nowait, ev)
        arrival = sched.clock()
        # a waiting robot has no chunk due: its turn is not an action deadline for the others to yield to, but it
        # is served before reasoning rounds (TEXT turns are ordered least recently run first)
        waiting = self.waiting
        first = False                      # the first request after a chunk the robot plays from rest
        if not waiting:
            if self.rest_at is not None and 0 < arrival - self.rest_at < 0.1:
                first, self.rest_req = True, arrival       # captured as that chunk arrived: not on the grid yet
                if self.rest_sure:
                    self.turnaround = 0.8 * self.turnaround + 0.2 * (arrival - self.rest_at)
            else:
                if self.rest_req is not None:              # the second one: a period and the chunk's startup later
                    x = arrival - self.rest_req - b.period
                    if 0 <= x < 0.08:
                        self.startup = 0.8 * self.startup + 0.2 * x
                self.rest_req = None
                self.beat = arrival
        self.rest_at = None
        due = arrival + b.budget + (self.startup if first else 0.0)    # (that chunk started playing later)
        st, self.spec_turn, turn = self.spec_turn, None, None
        if st is not None and sched.finished(st):
            if self.spec is not None and _same_observation(observation, self.spec[0]):
                self._take_spec(observation, q.put_nowait)      # the predicted turn is done: nothing to schedule
                q.put_nowait(_DONE)
                turn = st
        elif st is not None and not _same_observation(observation, self.spec_obs):
            sched.cancel(st)             # not the predicted frame: undo it before this request's turn
            self.stats["spec_cancelled"] += 1
        if turn is None:                 # (behind a predicted turn still in flight: it gets this turn's class)
            turn = sched.submit(self.slot, self._turn(observation, emit), "observe_rest" if waiting else "observe",
                                TEXT if waiting else ACTION, None if waiting else due,
                                on_done=lambda t: emit(_DONE))
        self.stats["requests"] += 1
        while True:
            ev = await q.get()
            if ev is _DONE:
                break
            if isinstance(ev, BackendActionResult):
                now = sched.clock()
                if waiting:      # no deadline: choose this robot's phase among the other robots' request grids
                    hold = place_phase(rest_grid(now, self.turnaround, self.startup)[1], b.beats(self), b.period,
                                       sched.service(), b.phase_hold)
                    if hold > 0:
                        await asyncio.sleep(hold)
                        self.stats["held_ms"] += hold * 1e3
                        ev.timing["held_ms"] = hold * 1e3
                    self.rest_at, self.rest_sure = sched.clock(), True
                    nxt, self.beat = rest_grid(self.rest_at, self.turnaround, self.startup)
                else:
                    self.stats["late"] += now > due
                    startup = self.startup if first else 0.0
                    nxt = next_arrival(arrival, now, b.period, self.turnaround, startup)
                    if rested(arrival, now, b.period, self.turnaround, startup):   # it came after the chunk before
                        self.rest_at, self.rest_sure = now, False                  # had ended: the robot waited
                        self.beat = rest_grid(now, self.turnaround, self.startup)[1]
                sched.expect(self.slot, nxt)
                self.waiting = False
            elif isinstance(ev, BackendRouteEvent) and ev.route == Route.TEXT:
                self.waiting = True          # a reasoning turn: the robot stops until the next chunk
                self.beat = self.rest_req = None
            yield ev
        if turn.error is not None and turn is not st:
            raise turn.error
        if self.waiting and not self.closed:
            sched.expect(self.slot, sched.clock() + 0.002)            # the same frame comes again at once
            if b.speculate and turn is not st and turn.result == "text":
                self.spec_obs = observation
                self.spec_turn = sched.submit(self.slot, self._spec(observation), "observe_ahead", IDLE)

    async def infer_chat(self, chat: StreamingChat):
        raise NotImplementedError("operator chat is not served by the native backend")
        yield  # pragma: no cover

    async def reset(self) -> None:
        self.beat = self.rest_at = self.rest_req = None
        await asyncio.get_running_loop().run_in_executor(None, self.b.sched.call, self.slot, self._reset)

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.beat = None
            if self.spec_turn is not None:
                self.b.sched.cancel(self.spec_turn)
            try:    # after the session's queued turns: the slot is free only once nothing of this episode runs
                await asyncio.get_running_loop().run_in_executor(None, self.b.sched.call, self.slot, lambda: None)
            finally:
                self.b.release(self)

    # ------------------------------------------------------------------------------------------ worker thread
    def _reset(self):
        # the session's earlier turns are done (turn order): a finished prediction belongs to the old episode
        self.spec = self.spec_turn = self.spec_obs = self.failed = None
        self.m.reset_session(seed=self.b.seed_of(self.ctx))
        self.vision.clear()
        self.physical = 0
        self.waiting = True

    def _debug(self, emit, r, used, nxt, total, reused, resident=None, t_base=None):
        m, st = self.m, self.b.sched.stats
        emit(BackendDebugEvent(fields={
            "server.action_inference_ms": total, "server.turn_ms": total,
            "server.resident_tokens": int(m.preserved_len if resident is None else resident),
            "server.physical_tokens": int(self.physical),
            "server.action_tokens": len(r.tokens), "server.vision_reused": reused,
            "server.session_switches": st["switches"], "server.deferred_units": st["deferred"],
            "server.shared_units": st["shared"], "server.shared_turns": st["shared_turns"],
            "server.speculative_hits": self.stats["spec_hits"], "server.speculative_misses": self.stats["spec_misses"],
            "anti_stall.guard_enabled": True, "anti_stall.guard_position": used[1] + 1,
            "anti_stall.next_guard_position": nxt[1] + 1, "anti_stall.repeat_attempted": r.repeat_triggered,
            "anti_stall.adaptive_temperature_enabled": True,
            "anti_stall.base_action_temperature": m.t_base if t_base is None else t_base,
            "anti_stall.action_temperature": used[0], "anti_stall.next_action_temperature": nxt[0]}))

    @staticmethod
    def _next_sampling(used, triggered: bool, t_base: float, horizon: int) -> tuple:
        """The sampling state act_finish() will leave (adaptive temperature, guard slot), for the debug fields."""
        t = np.float32(used[0])
        t = min(t + np.float32(0.1), np.float32(1.0)) if triggered else max(t - np.float32(0.1), np.float32(t_base))
        return float(t), (max(used[1] - 1, 0) if triggered else min(used[1] + 1, horizon - 1))

    def _tail(self):
        """After a shared action turn: this session's tail rows and adaptive sampling state (idle work). The action
        went out before it; if it fails, the turn is left half written and nothing runs on this episode until it
        is reset."""
        try:
            self.m.act_finish()
        except BaseException as e:
            self.failed = e
            _LOG.warning("Ora action turn could not be finished, the episode needs a reset", exc_info=True)
            raise
        return None
        yield  # pragma: no cover

    def _rollback(self, cap):
        """Back to the turn boundary. If that fails nothing runs on this episode until it is reset (as after a
        failed _tail: `failed` is what every later turn raises)."""
        try:
            self.m.restore(cap)
        except BaseException as e:
            self.failed = e
            raise

    def _spec(self, obs: StreamingObservation):
        """The turn of the frame the client is about to send again, ahead of it, under a capsule."""
        m = self.m
        if self.failed is not None:
            return
        t0 = time.perf_counter()
        cap = m.capsule()
        try:
            used = m.sampling_state()
            tm = {}
            route = m.observe(obs.images, obs.state, timing=tm, reuse_vision=True)
            if not m.L.is_action(route):
                self.stats["spec_text"] += 1
                self._rollback(cap)
                return
            res = yield Unit("act", share=self.b.share)
            if res is None:
                r = m.act(timing=tm)
            else:                                  # it ran with other robots' action turns
                r, tm["action_ms"], _ = res
                tm["fsq_ms"] = 0.0
                yield Unit("tail")
                m.act_finish()
            self.spec = (obs, cap, route, r, tm, used, m.sampling_state(), (time.perf_counter() - t0) * 1e3,
                         m.turn_rows, int(m.preserved_len), m.t_base)
        except GeneratorExit:        # the scheduler is gone: no session is bound, nothing to undo
            raise
        except BaseException as e:   # cancelled (another frame came) or failed: back to the turn boundary
            if not isinstance(e, Cancelled):
                _LOG.warning("Ora speculative turn failed, reverting to the last turn boundary", exc_info=True)
            self._rollback(cap)
            if isinstance(e, Cancelled):
                raise

    def _take_spec(self, obs: StreamingObservation, emit) -> bool:
        if self.spec is None:
            return False
        pred, cap, route, r, tm, used, nxt, spec_ms, rows, resident, t_base = self.spec
        self.spec = None
        if not _same_observation(obs, pred):
            self._rollback(cap)                   # the prediction was wrong: back to the turn boundary
            self.stats["spec_misses"] += 1
            return False
        self.stats["spec_hits"] += 1
        self.physical += rows + 7
        emit(BackendRouteEvent(Route.ACTION, route))
        timing = dict(prepare_ms=0.0, vision_ms=tm["vision_ms"], prefill_ms=tm["prefill_ms"], route_ms=tm["route_ms"],
                      action_ms=tm["action_ms"], decode_ms=tm["fsq_ms"], speculated_ms=spec_ms, speculative=1.0,
                      graph_ms=0.0, vision_reused=1.0, total_ms=0.0)
        emit(BackendActionResult(token_ids=tuple(r.tokens), actions=r.actions, timing=timing))
        self._debug(emit, r, used, nxt, 0.0, True, resident, t_base)   # (may run off the worker: no model state)
        return True

    def _turn(self, obs: StreamingObservation, emit):
        """One request as units (the scheduler binds the model to this session before each)."""
        m, L = self.m, self.m.L
        t0 = time.perf_counter()
        if self.failed is not None:
            raise self.failed
        if self._take_spec(obs, emit):
            return "action"
        if obs.text_temperature not in (None, 0, 0.0):
            raise ValueError("native backend: text sampling at T > 0 is not implemented")
        if obs.action_temperature is not None or obs.action_top_k is not None:
            temperature = m.t_base if obs.action_temperature is None else obs.action_temperature
            m.set_action_sampling(temperature, obs.action_top_k)
        reuse = self.vision.matches(obs.images)
        prompt = self.ctx.prompt if m.opening else None
        tm = {}
        route = m.observe(obs.images, obs.state, prompt=prompt, timing=tm, reuse_vision=reuse)
        if not reuse:
            self.vision.keep(obs.images)
        self.physical += m.turn_rows
        if L.is_action(route):
            emit(BackendRouteEvent(Route.ACTION, route))
            used, resident, t_base = m.sampling_state(), int(m.preserved_len), m.t_base
            t_obs = time.perf_counter()
            res = yield Unit("act", share=self.b.share)
            t_act = time.perf_counter()
            if res is None:
                r, shared = m.act(timing=tm), 1
            else:                                  # it ran with other robots' action turns; no session is bound here
                r, tm["action_ms"], shared = res
                tm["fsq_ms"] = 0.0
            self.physical += 7
            now = time.perf_counter()
            timing = dict(prepare_ms=0.0, vision_ms=tm["vision_ms"], prefill_ms=tm["prefill_ms"],
                          route_ms=tm["route_ms"], action_ms=tm["action_ms"], decode_ms=tm["fsq_ms"],
                          graph_ms=tm["vision_ms"] + tm["prefill_ms"] + tm["route_ms"] + tm["action_ms"],
                          queued_ms=(t_act - t_obs) * 1e3, shared=float(shared), vision_reused=float(reuse),
                          total_ms=(now - t0) * 1e3)
            emit(BackendActionResult(token_ids=tuple(r.tokens), actions=r.actions, timing=timing))
            if res is None:
                self._debug(emit, r, used, m.sampling_state(), timing["total_ms"], reuse)
            else:                                  # the tail rows: idle work of this session, before its next turn
                nxt = self._next_sampling(used, r.repeat_triggered, t_base, L.horizon)
                self._debug(emit, r, used, nxt, timing["total_ms"], reuse, resident, t_base)
                self.b.sched.submit(self.slot, self._tail(), "tail", IDLE)
            return "action"
        if route == L.done:
            emit(BackendRouteEvent(Route.TEXT, route))
            emit(BackendTaskDoneEvent(route))
            m.finish_done()
            return "done"
        emit(BackendRouteEvent(Route.TEXT, route))
        m.think_begin()                       # with observe(): the turn's rows are still in the model's buffers
        text_ids, shown, rounds = [], "", 0
        while not m.think_done():
            yield Unit("round", TEXT)
            new = m.think_round()
            rounds += 1
            text_ids.extend(t for t in new if t != L.done)
            txt = L.tok.decode(text_ids, skip_special_tokens=False)
            if txt[len(shown):]:
                emit(BackendTextDeltaEvent(token_ids=tuple(new), text=txt[len(shown):]))
                shown = txt
        yield Unit("think_end", TEXT)
        r = m.think_end(timing=tm)
        self.physical += len(r.tokens)
        if self.b.log_text:
            print(f"TEXT_TURN tokens={len(r.tokens)} cycles={rounds} text_ms={tm.get('text_ms', 0):.1f} "
                  f"turn_ms={(time.perf_counter() - t0) * 1e3:.1f} resident={m.preserved_len}", flush=True)
        if r.route == "done":
            emit(BackendTaskDoneEvent(L.done))
            return "done"
        return "text"


class OraFleetBackend:
    """StreamingBackend over one resident OraRtx for up to `robots` concurrent episodes."""

    supports_chat_attachments = False
    supports_decode_options_override = True   # per-observation action T / top-k; text is greedy (T = 0 only)

    def __init__(self, model, robots: int = 2, budget_ms: float = 100.0, period_ms: float = 1000 * 5 / 30,
                 phase_hold_ms: float = 60.0, turnaround_ms: float = 12.0, startup_ms: float = 37.0,
                 speculate: bool = True, batch: bool = True, log_text: bool = True):
        """budget_ms: an action chunk is due this long after its request arrives here (the reference station needs
        it 340/3 ms after the previous chunk started; the observation takes ~12 ms from there to here).
        turnaround_ms, startup_ms: first values of a robot's clock (flashrt_nexus/robot_clock.py), measured per
        robot from then on."""
        self.m = model
        self.budget, self.period, self.phase_hold = budget_ms / 1e3, period_ms / 1e3, phase_hold_ms / 1e3
        self.turnaround, self.startup = turnaround_ms / 1e3, startup_ms / 1e3
        self.speculate = speculate
        self.log_text = log_text
        # first estimates (RTX PRO 6000); the scheduler replaces them with what it measures. The observation of a
        # robot that plays chunks, of one at rest (an episode's opening turn with the prompt, the frame sent again
        # after reasoning) and of a speculative turn (tower output reused) take different times: three unit kinds
        self.sched = StageScheduler(model, DeadlinePolicy(budget_ms=budget_ms),
                                    estimates={"observe": 0.034, "observe_rest": 0.034, "observe_ahead": 0.024,
                                               "act": 0.017, "actx2": 0.019, "actx3": 0.021, "actx4": 0.023,
                                               "round": 0.008, "think_end": 0.004, "tail": 0.004})
        self.sched.request_kinds = ("observe", "act")
        self.free = [model.new_session(seed=0) for _ in range(robots)]
        self.sessions = list(self.free)
        self.live: list = []                      # the open episodes
        self.robots = robots
        # action turns of 2..4 robots in shared weight passes
        self.share = "act" if batch and robots > 1 and getattr(model, "batch_ok", lambda n: False)(2) else None
        if self.share:
            self.sched.shared["act"] = self._act_batch
            self.sched.join_from["act"] = "observe"
        self.sched.start()

    @property
    def action_temperature_max(self):
        return 1.0

    @staticmethod
    def seed_of(context: EpisodeContext) -> int:
        """The episode's random stream: the client's seed when it gives one (the episode is then reproducible)."""
        return int(context.seed) if context.seed is not None else int.from_bytes(os.urandom(7), "little")

    def _act_batch(self, slots):
        tm = {}
        rs = self.m.act_batch(slots, timing=tm)
        return [(r, tm["action_ms"], len(slots)) for r in rs]

    def capture(self):
        """The model's CUDA graphs (blocking; on the worker): the single-session programs, then the shared action
        turn of every group of sessions. Call while no episode is open."""
        def run():
            self.m.capture_all()
            if self.share:
                self.m.capture_action_batches(self.sessions)
                self.m.activate(self.free[0])      # the worker's binding stays what the scheduler believes
        self.on_worker(run)

    def on_worker(self, fn):
        """Run fn() on the worker thread (it owns the model), bound to a session; blocking."""
        return self.sched.call(self.free[0] if self.free else self.m.active, fn)

    async def open_session(self, context: EpisodeContext) -> OraFleetSession:
        if not self.free:
            raise RuntimeError(f"all {self.robots} sessions are in use")
        s = OraFleetSession(self, context, self.free.pop())
        self.live.append(s)
        try:
            await s.reset()
        except BaseException:      # failed or cancelled: the slot goes back once the worker is done with it
            await asyncio.shield(s.close())
            raise
        return s

    def release(self, session: OraFleetSession):
        self.live.remove(session)
        self.sched.forget(session.slot)
        self.free.append(session.slot)

    def beats(self, but: OraFleetSession) -> list:
        """A time on the request grid of every other robot that plays chunks. Its requests come one period apart,
        also the one that is being served right now (the scheduler's expected arrivals do not have that one)."""
        return [s.beat for s in self.live if s is not but and s.beat is not None]
