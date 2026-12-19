"""Ora robot fleet: several robots' episodes on one FlashRT native policy behind the official Ora streaming server.

One model (one set of weights, kernels and CUDA graphs), one session of episode state per robot
(`OraRtx.new_session` / `activate`), and the stage scheduler of flashrt_nexus (`StageScheduler`): every request is a
turn made of units -- observe (cameras, vision tower, prefill, route), act (the action tokens), one verify round of a
reasoning turn at a time -- and the scheduler decides between units which robot's turn runs next:

  * action requests by earliest deadline (the station needs the next chunk 340/3 ms after the previous one started,
    ~100 ms after the request arrives here);
  * a reasoning turn runs one round at a time, so another robot's action request waits for at most one unit;
  * the first chunk of an episode and the chunk after a reasoning turn have no deadline (the robot is waiting): they may
    be held a little so that this robot's requests, which follow the chunk on a fixed period, fall between the other
    robots' (`place_phase`).

The wire protocol, admission, cameras and contract fields are the official server's. See docs/robot_fleet.md.
"""
from __future__ import annotations

import asyncio
import os
import time

from ora.inference.streaming.backend import (BackendActionResult, BackendDebugEvent, BackendRouteEvent,
                                             BackendTaskDoneEvent, BackendTextDeltaEvent, EpisodeContext, Route,
                                             StreamingChat, StreamingObservation)

from flashrt_nexus.stage_scheduler import ACTION, TEXT, StageScheduler, Unit, next_arrival, place_phase

if __package__:
    from .session import VisionCandidate
else:   # run as a file
    from session import VisionCandidate

_DONE = object()


class OraFleetSession:
    """One robot's episode: its requests become turns of the backend's scheduler, bound to its model session."""

    def __init__(self, backend: "OraFleetBackend", context: EpisodeContext, slot):
        self.b, self.m, self.ctx, self.slot = backend, backend.m, context, slot
        self.vision = VisionCandidate()
        self.physical = 0
        self.closed = False
        self.waiting = True          # the robot is not playing a chunk (episode start, after a reasoning turn)
        self.turnaround = backend.turnaround   # a chunk reaching the robot -> its next observation here (measured)
        self.released = None         # when the last chunk without a deadline went out
        self.stats = dict(requests=0, late=0, held_ms=0.0)

    # ------------------------------------------------------------------------------------------ official protocol
    async def infer(self, observation: StreamingObservation):
        b, sched = self.b, self.b.sched
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        emit = lambda ev: loop.call_soon_threadsafe(q.put_nowait, ev)
        arrival = sched.clock()
        if self.released is not None:      # the robot started that chunk on arrival: this is its turnaround
            if 0 < arrival - self.released < 0.1:
                self.turnaround = 0.8 * self.turnaround + 0.2 * (arrival - self.released)
            self.released = None
        # a waiting robot has no chunk due: its turn is not an action deadline for the others to yield to, but it
        # is served before reasoning rounds (TEXT turns are ordered least recently run first)
        waiting = self.waiting
        turn = sched.submit(self.slot, self._turn(observation, emit), "observe", TEXT if waiting else ACTION,
                            None if waiting else arrival + b.budget, on_done=lambda t: emit(_DONE))
        self.stats["requests"] += 1
        while True:
            ev = await q.get()
            if ev is _DONE:
                break
            if isinstance(ev, BackendActionResult):
                now = sched.clock()
                if waiting:      # no deadline: choose this robot's phase among the others' expected arrivals
                    hold = place_phase(now + self.turnaround, sched.expected(self.slot), b.period, sched.service(),
                                       b.phase_hold)
                    if hold > 0:
                        await asyncio.sleep(hold)
                        self.stats["held_ms"] += hold * 1e3
                    self.released = sched.clock()
                    sched.expect(self.slot, self.released + self.turnaround)   # it starts this chunk on arrival
                else:
                    self.stats["late"] += now - arrival > b.budget
                    sched.expect(self.slot, next_arrival(arrival, now, b.period, self.turnaround))
                self.waiting = False
            elif isinstance(ev, BackendRouteEvent) and ev.route == Route.TEXT:
                self.waiting = True          # a reasoning turn: the robot stops until the next chunk
            yield ev
        if turn.error is not None:
            raise turn.error
        if self.waiting and not self.closed:
            sched.expect(self.slot, sched.clock() + 0.002)            # the same frame comes again at once

    async def infer_chat(self, chat: StreamingChat):
        raise NotImplementedError("operator chat is not served by the native backend")
        yield  # pragma: no cover

    async def reset(self) -> None:
        await asyncio.get_running_loop().run_in_executor(None, self.b.sched.call, self.slot, self._reset)

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            # after the session's queued turns: the slot is free only once nothing of this episode runs
            await asyncio.get_running_loop().run_in_executor(None, self.b.sched.call, self.slot, lambda: None)
            self.b.release(self.slot)

    # ------------------------------------------------------------------------------------------ worker thread
    def _reset(self):
        self.m.reset_session(seed=self.b.seed_of(self.ctx))
        self.vision.clear()
        self.physical = 0
        self.waiting = True

    def _debug(self, emit, r, used, nxt, total, reused):
        m, st = self.m, self.b.sched.stats
        emit(BackendDebugEvent(fields={
            "server.action_inference_ms": total, "server.turn_ms": total,
            "server.resident_tokens": int(m.preserved_len), "server.physical_tokens": int(self.physical),
            "server.action_tokens": len(r.tokens), "server.vision_reused": reused,
            "server.session_switches": st["switches"], "server.deferred_units": st["deferred"],
            "anti_stall.guard_enabled": True, "anti_stall.guard_position": used[1] + 1,
            "anti_stall.next_guard_position": nxt[1] + 1, "anti_stall.repeat_attempted": r.repeat_triggered,
            "anti_stall.adaptive_temperature_enabled": True, "anti_stall.base_action_temperature": m.t_base,
            "anti_stall.action_temperature": used[0], "anti_stall.next_action_temperature": nxt[0]}))

    def _turn(self, obs: StreamingObservation, emit):
        """One request as units (the scheduler binds the model to this session before each)."""
        m, L = self.m, self.m.L
        t0 = time.perf_counter()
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
            t_obs = time.perf_counter()
            yield Unit("act")
            t_act = time.perf_counter()
            used = m.sampling_state()
            r = m.act(timing=tm)
            self.physical += 7
            now = time.perf_counter()
            timing = dict(prepare_ms=0.0, vision_ms=tm["vision_ms"], prefill_ms=tm["prefill_ms"],
                          route_ms=tm["route_ms"], action_ms=tm["action_ms"], decode_ms=tm["fsq_ms"],
                          graph_ms=tm["vision_ms"] + tm["prefill_ms"] + tm["route_ms"] + tm["action_ms"],
                          queued_ms=(t_act - t_obs) * 1e3, vision_reused=float(reuse), total_ms=(now - t0) * 1e3)
            emit(BackendActionResult(token_ids=tuple(r.tokens), actions=r.actions, timing=timing))
            self._debug(emit, r, used, m.sampling_state(), timing["total_ms"], reuse)
            return
        if route == L.done:
            emit(BackendRouteEvent(Route.TEXT, route))
            emit(BackendTaskDoneEvent(route))
            m.finish_done()
            return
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


class OraFleetBackend:
    """StreamingBackend over one resident OraRtx for up to `robots` concurrent episodes."""

    supports_chat_attachments = False
    supports_decode_options_override = True   # per-observation action T / top-k; text is greedy (T = 0 only)

    def __init__(self, model, robots: int = 2, budget_ms: float = 100.0, period_ms: float = 1000 * 5 / 30,
                 phase_hold_ms: float = 60.0, turnaround_ms: float = 12.0, log_text: bool = True):
        """budget_ms: an action chunk is due this long after its request arrives here (the reference station needs
        it 340/3 ms after the previous chunk started; the observation takes ~12 ms from there to here)."""
        self.m = model
        self.budget, self.period, self.phase_hold = budget_ms / 1e3, period_ms / 1e3, phase_hold_ms / 1e3
        self.turnaround = turnaround_ms / 1e3
        self.log_text = log_text
        self.sched = StageScheduler(model, budget_ms=budget_ms,
                                    estimates={"observe": 0.034, "act": 0.017, "round": 0.008, "think_end": 0.004})
        self.sched.request_kinds = ("observe", "act")
        self.free = [model.new_session(seed=0) for _ in range(robots)]
        self.robots = robots
        self.sched.start()

    @property
    def action_temperature_max(self):
        return 1.0

    @staticmethod
    def seed_of(context: EpisodeContext) -> int:
        """The episode's random stream: the client's seed when it gives one (the episode is then reproducible)."""
        return int(context.seed) if context.seed is not None else int.from_bytes(os.urandom(7), "little")

    def on_worker(self, fn):
        """Run fn() on the worker thread (it owns the model), bound to a session; blocking."""
        return self.sched.call(self.free[0] if self.free else self.m.active, fn)

    async def open_session(self, context: EpisodeContext) -> OraFleetSession:
        if not self.free:
            raise RuntimeError(f"all {self.robots} sessions are in use")
        s = OraFleetSession(self, context, self.free.pop())
        await s.reset()
        return s

    def release(self, slot):
        self.sched.forget(slot)
        self.free.append(slot)
