"""Several clients on one resident model: sessions, leases and client clocks (reference implementation of
docs/fleet_serving.md).

| Layer | Knows | Does not know |
|---|---|---|
| provider (`FleetProvider`, the model on its hardware) | its stages, which of them several sessions can share, a session's state | deadlines, clients, protocols |
| `StageScheduler` + policy | turns, stages, deadlines, expected arrivals, measured stage times | models, protocols |
| `ChunkClock` | when a chunk-playing client asks next and when its chunk is due | models, the scheduler |
| `Fleet`, `Lease` (this module) | which client holds which session, its clock, where its phase goes | what a stage computes, wire formats |
| adapter (an example or a transport) | the protocol, the model's request semantics | kernels |

A request is a turn: a generator that runs one stage per step and yields the next `Unit` (`Fleet.unit(name)` marks
the stages the provider declared as shared). The adapter writes it from the provider's calls and submits it through
its client's `Lease`, which gives it the class and deadline the client's clock implies.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Generator, Protocol, Sequence

from .robot_clock import next_arrival, place_phase, rest_grid, rested
from .stage_scheduler import ACTION, IDLE, TEXT, DeadlinePolicy, StageScheduler, Turn, Unit


class FleetProvider(Protocol):
    """One model on one device, as a fleet needs it. It decides nothing about order, waiting or deadlines."""

    def describe(self) -> dict:
        """{"stages": {name: {"shared": (widths...) | absent, "exact": bool, "after": the stage right before it}},
            "request": (the stages of one deadline request, in order),
            "estimates": {stage or f"{stage}x{n}": seconds}}     # optional first values; measurements replace them"""

    def open_session(self, seed: int | None) -> Any: ...        # a client's state, parked (hashable by identity)
    def bind(self, session: Any) -> None: ...                    # the model's unshared stages now run on it
    def reset(self, session: Any, seed: int | None) -> None: ... # a new episode on the bound session
    def snapshot(self) -> Any: ...                               # of the bound session, at a stage boundary
    def restore(self, capsule: Any) -> None: ...
    def run_shared(self, stage: str, sessions: Sequence[Any]) -> Sequence[Any]: ...   # one call, a result each
    def close(self) -> None: ...


class _Port:
    def __init__(self, provider):
        self.activate = provider.bind


@dataclass
class Arrival:
    """A request as its client's clock stamps it."""
    at: float
    waiting: bool               # the client plays no chunk: nothing is due
    first: bool                 # the first request after a chunk played from rest
    due: float | None


class ChunkClock:
    """The clock of one chunk-playing client as the server keeps it (the functions of robot_clock with their state).
    period, budget: of this client. turnaround, startup: first values, measured from then on."""

    def __init__(self, period: float, budget: float, turnaround: float = 0.012, startup: float = 0.037):
        self.period, self.budget, self.turnaround, self.startup = period, budget, turnaround, startup
        self.reset()

    def reset(self):
        self.waiting = True          # the client plays no chunk (episode start, after it stopped to reason)
        self.rest_at = None          # a chunk went out to the client at rest at this time (its next request is due)
        self.rest_sure = False       # ... and it was at rest for certain (the chunk had no deadline)
        self.rest_req = None         # the first request after that chunk came at this time
        self.beat = None             # a time on the client's request grid (one period apart) while it plays chunks

    def arrive(self, now: float) -> Arrival:
        waiting, first = self.waiting, False
        if not waiting:
            if self.rest_at is not None and 0 < now - self.rest_at < 0.1:
                first, self.rest_req = True, now           # captured as that chunk arrived: not on the grid yet
                if self.rest_sure:
                    self.turnaround = 0.8 * self.turnaround + 0.2 * (now - self.rest_at)
            else:
                if self.rest_req is not None:              # the second one: a period and the chunk's startup later
                    x = now - self.rest_req - self.period
                    if 0 <= x < 0.08:
                        self.startup = 0.8 * self.startup + 0.2 * x
                self.rest_req = None
                self.beat = now
        self.rest_at = None
        # (the chunk the first request follows started playing `startup` after it arrived)
        return Arrival(now, waiting, first, None if waiting else now + self.budget + (self.startup if first else 0.0))

    def grid(self, now: float) -> float:
        """A time on the client's request grid if a chunk reaches it at rest now."""
        return rest_grid(now, self.turnaround, self.startup)[1]

    def delivered(self, a: Arrival, now: float) -> tuple:
        """The chunk answering `a` went out at `now`: (when the next request arrives, was it late)."""
        if a.waiting:
            self.rest_at, self.rest_sure = now, True
            nxt, self.beat = rest_grid(now, self.turnaround, self.startup)
            late = False
        else:
            startup = self.startup if a.first else 0.0
            nxt = next_arrival(a.at, now, self.period, self.turnaround, startup)
            if rested(a.at, now, self.period, self.turnaround, startup):    # it came after the chunk before had
                self.rest_at, self.rest_sure = now, False                   # ended: the client waited
                self.beat = self.grid(now)
            late = now > a.due
        self.waiting = False
        return nxt, late

    def rest(self):
        """The client stops (it reasons, it was told to wait): the next chunk sets its phase anew."""
        self.waiting = True
        self.beat = self.rest_req = None


class LeaseClosed(RuntimeError):
    """The lease was closed: its session is back in the pool, or already another client's."""


class Lease:
    """One client's hold on a session of the fleet. After `close()` the session belongs to the pool and then to the
    next client: every entry that would run something on it (`submit`, `idle`, `reset`, `on_worker`) raises
    `LeaseClosed`, and the clock entries no longer reach the scheduler."""

    def __init__(self, fleet: "Fleet", session, clock: ChunkClock):
        self.fleet, self.session, self.clock = fleet, session, clock
        self.failed = None           # the session's state is unknown (a stage or a rollback failed): until reset
        self.closed = False
        self.stats = dict(requests=0, late=0, held_ms=0.0)
        self._lock = threading.Lock()   # a turn is queued or the lease is closed, never both at once

    def _queue(self, gen: Generator, stage: str, klass: int, deadline=None, on_done=None, bound: bool = True) -> Turn:
        """Queue a turn on the session, unless the lease is closed. Under the lock `close()` takes: a turn queued
        here is ahead of close's own step on the worker, so the session is not given back before it has run."""
        with self._lock:
            if self.closed:
                raise LeaseClosed("the lease is closed: its session is no longer this client's")
            return self.fleet.sched.submit(self.session, gen, stage, klass, deadline, on_done, bound=bound)

    def arrive(self) -> Arrival:
        self.stats["requests"] += 1
        return self.clock.arrive(self.fleet.sched.clock())

    def submit(self, gen: Generator, a: Arrival, stage: str, rest_stage: str | None = None, on_done=None,
               bound: bool = True) -> Turn:
        """Queue the turn of a request. A client at rest has no chunk due: its turn is not a deadline for the others
        to yield to, but it is served before reasoning stages (`rest_stage`: the name its first stage is timed
        under, when it costs something else than a playing client's). bound False: the turn's first stage needs no
        session bound (host-side preparation before a shared stage)."""
        if a.waiting:
            return self._queue(gen, rest_stage or stage, TEXT, None, on_done, bound)
        return self._queue(gen, stage, ACTION, a.due, on_done, bound)

    def aside(self, gen: Generator, stage: str, on_done=None) -> Turn:
        """Queue a turn that answers no chunk request (an operator's question to the model): the client is at rest
        from here on (its next chunk sets its phase anew) and the turn is served as a resting client's request is,
        before reasoning stages and without a deadline."""
        self.rest()
        return self._queue(gen, stage, TEXT, None, on_done)

    def idle(self, gen: Generator, stage: str) -> Turn:
        """Work nobody waits for yet (a predicted request): after everything else, and cancellable."""
        return self._queue(gen, stage, IDLE)

    def hold(self, a: Arrival) -> float:
        """How long to keep the chunk answering `a` before it goes out: it has no deadline when the client is at
        rest, and its delivery sets the grid of the client's later requests."""
        if not a.waiting or self.closed:
            return 0.0
        f = self.fleet
        return place_phase(self.clock.grid(f.sched.clock()), f.beats(self), self.clock.period, f.sched.service(),
                           f.phase_hold)

    def delivered(self, a: Arrival):
        nxt, late = self.clock.delivered(a, self.fleet.sched.clock())
        self.stats["late"] += late
        with self._lock:
            if not self.closed:                  # (the session's expected arrivals are the next client's by then)
                self.fleet.sched.expect(self.session, nxt)

    def rest(self, again: float | None = None):
        """The client stops. again: it is expected to ask again this many seconds from now."""
        self.clock.rest()
        with self._lock:
            if again is not None and not self.closed:
                self.fleet.sched.expect(self.session, self.fleet.sched.clock() + again)

    def check(self):
        if self.failed is not None:
            raise self.failed

    def on_worker(self, fn):
        """fn() on the worker, bound to this session, after its queued turns (blocking)."""
        done = threading.Event()

        def gen():
            return fn()
            yield  # pragma: no cover

        t = self._queue(gen(), "call", ACTION, None, lambda _: done.set())
        done.wait()
        if t.error is not None:
            raise t.error
        return t.result

    def reset(self, seed: int | None, also=None):
        """A new episode (blocking). also(): the adapter's own per-episode state, cleared on the worker with it.
        The lease is usable again only when the provider's reset and also() both went through: if either fails the
        session's state is unknown, and the lease stays (or becomes) failed until a reset that succeeds."""
        if self.closed:
            raise LeaseClosed("the lease is closed: its session is no longer this client's")
        self.clock.reset()

        def run():
            try:
                self.fleet.provider.reset(self.session, seed)
                if also is not None:
                    also()
            except BaseException as e:
                if self.failed is None:
                    self.failed = e
                raise
            self.failed = None
        self.on_worker(run)

    def close(self):
        """Give the session back (blocking): only once nothing of this client runs on the worker. Closing again does
        nothing. From here on nothing can be queued through this lease."""
        with self._lock:
            if self.closed:
                return
            self.closed = True
        self.clock.beat = None
        try:
            self.fleet.sched.call(self.session, lambda: None)     # behind everything this client queued
        finally:
            self.fleet._release(self)


class Fleet:
    """`sessions` clients on one provider: the scheduler, the pool of sessions and the clients' clocks."""

    def __init__(self, provider: FleetProvider, sessions: int, policy=None, period_ms: float = 1000 * 5 / 30,
                 budget_ms: float = 100.0, phase_hold_ms: float = 60.0, turnaround_ms: float = 12.0,
                 startup_ms: float = 37.0, share: bool = True, clock=None):
        """period_ms, budget_ms, turnaround_ms, startup_ms: a client's clock unless `open` is given another.
        policy: DeadlinePolicy(budget_ms) by default. share: use the stages the provider declares as shared."""
        self.provider, d = provider, provider.describe()
        self.period, self.budget, self.phase_hold = period_ms / 1e3, budget_ms / 1e3, phase_hold_ms / 1e3
        self.turnaround, self.startup = turnaround_ms / 1e3, startup_ms / 1e3
        kw = {} if clock is None else {"clock": clock}
        self.sched = StageScheduler(_Port(provider), policy or DeadlinePolicy(budget_ms=budget_ms),
                                    estimates=d.get("estimates"), **kw)
        self.sched.request_kinds = tuple(d["request"])
        self.shared = {}                              # stage -> the widths one call can serve
        for name, st in d["stages"].items():
            if share and sessions > 1 and st.get("shared"):
                self.shared[name] = tuple(st["shared"])
                self.sched.shared[name] = lambda group, name=name: provider.run_shared(name, group)
                if st.get("after"):
                    self.sched.join_from[name] = st["after"]
        if self.shared:
            self.sched.max_share = max(max(w) for w in self.shared.values())
        for name, st in d["stages"].items():         # shared stages that open a request (after an unbound step)
            if name in self.shared and st.get("after") and st["after"] not in d["request"]:
                self.sched.first.add(name)
        self.sessions = [provider.open_session(None) for _ in range(sessions)]
        self.free = list(self.sessions)
        self.live: list = []                          # the open leases
        self.sched.start()

    def unit(self, stage: str, klass: int | None = None, bound: bool = True) -> Unit:
        """What a turn yields before `stage`: shared when the provider declared it so (and sharing is on)."""
        return Unit(stage, klass, stage if stage in self.shared else None, bound)

    def answered(self):
        """For a turn: its request's answer just went out, the stage it is in goes on (StageScheduler.answered)."""
        self.sched.answered()

    def take(self, clock: ChunkClock | None = None) -> Lease:
        """A free session for a new client (not blocking; `Lease.reset` starts its episode)."""
        if not self.free:
            raise RuntimeError(f"all {len(self.sessions)} sessions are in use")
        lease = Lease(self, self.free.pop(), clock or ChunkClock(self.period, self.budget, self.turnaround, self.startup))
        self.live.append(lease)
        return lease

    def _release(self, lease: Lease):
        self.live.remove(lease)
        self.sched.forget(lease.session)
        self.free.append(lease.session)

    def beats(self, but: Lease) -> list:
        """A time on the request grid of every other client that plays chunks. Its requests come one period apart,
        also the one that is being served right now (the scheduler's expected arrivals do not have that one)."""
        return [x.clock.beat for x in self.live if x is not but and x.clock.beat is not None]

    def on_worker(self, fn):
        """fn() on the worker thread (it owns the model), bound to a session; blocking."""
        return self.sched.call(self.free[0] if self.free else self.live[0].session, fn)

    def state(self, id: str = "0"):
        """What this worker reports for placement (flashrt_nexus/placement.py): the stages of a request, the stage
        times the scheduler measured, the widths of shared stages and its clients' clocks."""
        from flashrt_nexus.placement import Demand, WorkerState
        d = self.provider.describe()
        return WorkerState(id=id, request=tuple(d["request"]), est=dict(self.sched.est), shared=dict(self.shared),
                           idle=tuple(d.get("idle", ())),
                           clients=[Demand(l.clock.period, l.clock.budget) for l in self.live], free=len(self.free),
                           measured=dict(self.sched.measured))

    def close(self):
        self.sched.stop()
        self.provider.close()
