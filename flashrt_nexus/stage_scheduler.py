"""Deadline scheduling of staged turns over sessions that share one model (reference implementation).

For robot policies served to several robots from one GPU. A robot that plays action chunks sends its next
observation when a chunk starts playing, so its requests arrive on a fixed period and the answer has a hard budget
(the chunk must be there before the previous one ends). A request-queue server ignores both facts; this scheduler is
built on them. See docs/robot_fleet.md.

Model. A *turn* is a generator bound to a session (any hashable object, told apart by identity). Each step of the
generator runs one *unit* of model work (an observation prefill, an action decode, one verify round of a text turn,
...) and yields a `Unit` naming the next one; the scheduler decides, between units, which turn runs next and binds
the model to that turn's session first (`SessionPort.activate`). One worker thread owns the model. The scheduler
knows no model, kernel or protocol.

Classes.
  ACTION  the turn has a deadline (a robot will run out of actions): earliest deadline first.
  TEXT    someone waits but no chunk is due (a reasoning turn; the robot is already stopped): runs when no ACTION
          turn is ready, one unit at a time, so an arriving action waits for at most one unit. It does not starve
          under a stream of action turns: a TEXT turn that has not run for `text_slice` gets its next unit before
          them.
  IDLE    nobody waits yet (speculative work): runs when nothing else is ready.
A TEXT or IDLE unit does not start if it would make an *expected* action request (`expect`: a session's next arrival,
known from its period) miss a deadline it would otherwise meet (`fits`).

Shared units. A turn may yield `Unit(kind, share=name)`: its next unit can run for several sessions at once (a
decode step whose weight passes serve one row per session). Turns that wait at the same shared unit run it together
(`shared[name](sessions) -> results`; each turn is resumed with its result, unbound: it yields another unit for work
on its own session). When the most urgent turn is at a shared unit and another action turn is one unit short of it
(`join_from[name]`), the turn waits for the other to catch up and shares the unit if that does not make it late (or
it is late anyway) and either the other would be late otherwise or the server is loaded (three or more sessions
active): sharing then buys GPU time; with two robots the first one is simply answered first.

Turns of one session run in submission order; the first one runs with the most urgent class and deadline of the turns
queued behind it (a request that arrives behind its own speculative turn does not wait for idle time).
"""
from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Generator, Iterable, Protocol

ACTION, TEXT, IDLE = 0, 1, 2


class SessionPort(Protocol):
    """What the scheduler needs from the model."""

    def activate(self, session: Any) -> None: ...   # bind the model to a session's state (worker thread)


@dataclass
class Unit:
    """Yielded by a turn before each unit after the first: its kind and, when it changes, the turn's class.
    share: the unit can run together with other sessions' units of this name (see the module docstring)."""
    kind: str
    klass: int | None = None
    share: str | None = None


class Cancelled(Exception):
    """Raised into a turn's generator when it is cancelled (it may undo its work and must not yield again)."""


@dataclass(eq=False)
class Turn:
    session: Any
    gen: Generator
    kind: str                       # the next unit
    klass: int
    deadline: float | None          # seconds on the scheduler's clock (ACTION)
    arrival: float
    seq: int
    on_done: Callable[["Turn"], None] | None = None
    result: Any = None
    error: BaseException | None = None
    done: bool = False
    cancelled: bool = False
    started: bool = False
    share: str | None = None        # the next unit can be shared under this name
    last_run: float = 0.0
    units: list = field(default_factory=list)     # (kind, start, ms)
    finished_at: float | None = None

    def promote(self, klass: int, deadline: float | None = None):
        """Someone now waits for this turn (e.g. the request a speculative turn predicted has arrived)."""
        self.klass, self.deadline = klass, deadline


class StageScheduler:
    def __init__(self, port: SessionPort, budget_ms: float = 340 / 3, estimates: dict | None = None,
                 clock: Callable[[], float] = time.perf_counter, margin_ms: float = 4.0, grace_ms: float = 30.0,
                 text_slice_ms: float = 50.0):
        self.port = port
        self.budget = budget_ms / 1e3
        self.margin = margin_ms / 1e3
        self.grace = grace_ms / 1e3
        self.text_slice = text_slice_ms / 1e3
        self.clock = clock
        self.est = dict(estimates or {})          # unit kind -> seconds (moving estimate of measured durations)
        self.request_kinds: tuple = ()            # the units of one action request (their sum = its service time)
        self.shared: dict = {}                    # name -> fn(sessions) -> one result per session
        self.join_from: dict = {}                 # name -> the unit kind right before that shared unit
        self.max_share = 4
        self._queues: dict = {}                   # session -> its turns in submission order
        self._expect: dict = {}                   # session -> expected arrival of its next action request
        self._seq = itertools.count()
        self._current = None
        self._cv = threading.Condition()
        self._thread: threading.Thread | None = None
        self._stop = False
        self.stats = dict(units=0, switches=0, deferred=0, busy_s=0.0, switch_s=0.0, shared=0, shared_turns=0,
                          joins=0)

    # ---------------------------------------------------------------------------------------------- submission
    def submit(self, session, gen: Generator, kind: str, klass: int = ACTION, deadline: float | None = None,
               on_done: Callable[[Turn], None] | None = None) -> Turn:
        """Queue a turn: gen's first step runs unit `kind`. deadline: absolute, on this scheduler's clock."""
        now = self.clock()
        t = Turn(session, gen, kind, klass, deadline, now, next(self._seq), on_done)
        with self._cv:
            self._queues.setdefault(session, []).append(t)
            if klass == ACTION:
                self._expect.pop(session, None)   # the expected request is here
            self._cv.notify_all()
        return t

    def cancel(self, turn: Turn):
        """The turn stops before its next unit (the worker raises Cancelled into it, bound to its session)."""
        with self._cv:
            turn.cancelled = True
            self._cv.notify_all()

    def expect(self, session, at: float | None):
        """The session's next action request is expected at `at` (None: unknown)."""
        with self._cv:
            if at is None:
                self._expect.pop(session, None)
            else:
                self._expect[session] = at
            self._cv.notify_all()

    def expected(self, exclude=None) -> list:
        """The other sessions' expected arrivals (absolute times)."""
        with self._cv:
            return [at for s, at in self._expect.items() if s is not exclude]

    def finished(self, turn: Turn) -> bool:
        """The turn's last unit has run (its result is set)."""
        with self._cv:
            return turn.finished_at is not None

    def forget(self, session):
        """The session is gone: its expectation and (finished) queue are dropped."""
        with self._cv:
            self._expect.pop(session, None)
            if not self._queues.get(session):
                self._queues.pop(session, None)

    # ---------------------------------------------------------------------------------------------- policy
    def service(self) -> float:
        """Estimated model time of one action request."""
        return sum(self.est.get(k, 0.0) for k in self.request_kinds)

    def fits(self, length: float, now: float, exclude=None) -> bool:
        """May a unit of `length` start now? Not if an expected action request that would meet its deadline without
        the unit misses it with the unit (the expected requests are served in arrival order, one after another).
        exclude: a session whose own expected request does not count (the unit is that request's work)."""
        t0, t1, s = now, now + length, self.service()
        for at in sorted(a for k, a in self._expect.items() if k is not exclude):
            if at < now - self.grace:
                continue                       # it did not come: the robot stopped or the prediction was wrong
            a = max(at, now)                   # overdue: any moment now
            t0, t1 = max(t0, a) + s, max(t1, a) + s
            due = a + self.budget - self.margin
            if t0 <= due < t1:
                return False
        return True

    def _heads(self) -> list:
        """(turn, class, deadline) of every session's first turn. Turns of a session run in order, so the first one
        takes the most urgent class and the earliest deadline of the turns queued behind it."""
        out = []
        for q in self._queues.values():
            if q:
                klass = min(t.klass for t in q)
                dl = [t.deadline if t.deadline is not None else t.arrival for t in q if t.klass == ACTION]
                out.append((q[0], klass, min(dl) if dl else None))
        return out

    def _pick(self, now: float):
        """(turn, None) to run, or (None, wake-up time or None) when nothing may run now."""
        heads = self._heads()
        gone = [t for t, _, _ in heads if t.cancelled]
        if gone:
            return gone[0], None               # let it undo its work first: its session's next turn waits for it
        act = [(dl, t.seq, t) for t, k, dl in heads if k == ACTION]
        if act:
            dl, _, t = min(act, key=lambda x: x[:2])
            txt = [(max(h.last_run, h.arrival), h.seq, h) for h, k, _ in heads if k == TEXT]
            if txt and min(txt, key=lambda x: x[:2])[0] + self.text_slice <= now:   # a waiting turn's slice is due
                return self._share(min(txt, key=lambda x: x[:2])[2], None, heads, now), None
            return self._share(t, dl, heads, now), None
        for klass in (TEXT, IDLE):
            c = [t for t, k, _ in heads if k == klass]
            if c:
                t = min(c, key=lambda t: (t.last_run, t.seq))      # least recently run
                if self.fits(self.est.get(t.kind, 0.0), now, exclude=t.session):
                    return self._share(t, None, heads, now), None
                self.stats["deferred"] += 1
                due = [a for a in self._expect.values() if a >= now - self.grace]
                return None, (min(due) + self.grace if due else None)
        return None, None

    def shared_est(self, name: str, n: int) -> float:
        """Estimated duration of the shared unit `name` for n sessions."""
        return self.est.get(f"{name}x{n}", self.est.get(name, 0.0) * (1 + 0.13 * (n - 1)))

    def _share(self, t: Turn, deadline, heads, now: float):
        """t is the turn to run. At a shared unit: the group to run it with (a tuple), or the turn that should catch
        up first, or t alone."""
        if t.share is None or t.share not in self.shared:
            return t
        ready = [h for h, _, _ in heads if h is not t and h.share == t.share and not h.cancelled]
        if ready:
            ready.sort(key=lambda h: (h.klass, h.deadline if h.deadline is not None else h.arrival, h.seq))
            return (t, *ready[:self.max_share - 1])
        src = self.join_from.get(t.share)
        late = [(dl, h.seq, h) for h, k, dl in heads if h is not t and k == ACTION and h.kind == src]
        if late:
            dl_b, _, b = min(late, key=lambda x: x[:2])
            e_k, e_j, e_2 = self.est.get(t.kind, 0.0), self.est.get(b.kind, 0.0), self.shared_est(t.share, 2)
            joined = now + e_j + e_2                           # b catches up, then both together
            safe = deadline is None or joined <= deadline - self.margin or now + e_k > deadline
            b_late = now + e_k + e_j + e_k > dl_b - self.margin        # t first, then b's two units
            active = len({s for s, q in self._queues.items() if q} | set(self._expect))
            if safe and (b_late or active >= 3):
                self.stats["joins"] += 1
                return b
        return t

    # ---------------------------------------------------------------------------------------------- execution
    def run_next(self) -> bool:
        """Run one unit of the turn the policy picks (the calling thread owns the model). False: nothing to run."""
        with self._cv:
            turn, _ = self._pick(self.clock())
        if turn is None:
            return False
        self._dispatch(turn)
        return True

    def _dispatch(self, item):
        if isinstance(item, tuple):
            self._run_shared(item)
        else:
            self._run(item)

    def _run_shared(self, turns: tuple):
        """One shared unit for several turns, then each turn's (unbound) step with its result."""
        name, t0 = turns[0].share, self.clock()
        err = results = None
        try:
            results = self.shared[name]([t.session for t in turns])
        except BaseException as e:
            err = e
        self._current = None                                   # the shared runner leaves no session bound
        t1 = self.clock()
        key = f"{name}x{len(turns)}"
        with self._cv:
            old = self.est.get(key)
            self.est[key] = (t1 - t0) if old is None else 0.8 * old + 0.2 * (t1 - t0)
            self.stats["shared"] += 1
            self.stats["shared_turns"] += len(turns)
            self.stats["busy_s"] += t1 - t0
        for i, turn in enumerate(turns):
            turn.started, turn.share = True, None
            self._step(turn, key, t0, (lambda g, v=results[i]: g.send(v)) if err is None
                       else (lambda g, e=err: g.throw(e)), timed=False)

    def _run(self, turn: Turn):
        t0 = self.clock()
        if turn.session is not self._current and (turn.started or not turn.cancelled):
            self.port.activate(turn.session)
            self._current = turn.session
            self.stats["switches"] += 1
        t1 = self.clock()
        self.stats["switch_s"] += t1 - t0
        kind = turn.kind
        if turn.cancelled:
            if turn.started:
                self._step(turn, kind, t1, lambda g: g.throw(Cancelled()), cancelled=True)
            else:
                turn.gen.close()
                self._step(turn, kind, t1, None, cancelled=True)
        else:
            turn.started, turn.share = True, None
            self._step(turn, kind, t1, next)

    def _step(self, turn: Turn, kind: str, t1: float, advance, cancelled: bool = False, timed: bool = True):
        """Advance the turn's generator once and book the result (timed: the step is the unit `kind` itself)."""
        nxt = None
        try:
            if advance is not None:
                nxt = advance(turn.gen)
            if cancelled:
                turn.done = True
        except StopIteration as e:
            turn.result, turn.done = e.value, True
        except Cancelled:
            turn.done = True
        except BaseException as e:   # the turn failed: its session's later turns still run (the owner decides)
            turn.error, turn.done = e, True
        t2 = self.clock()
        with self._cv:
            turn.last_run = t2
            if not cancelled:
                turn.units.append((kind, t1, (t2 - t1) * 1e3))
                if timed:                                             # (a shared unit is timed by its runner)
                    old = self.est.get(kind)
                    self.est[kind] = (t2 - t1) if old is None else 0.8 * old + 0.2 * (t2 - t1)
                    self.stats["busy_s"] += t2 - t1
                self.stats["units"] += 1
            if not turn.done and not isinstance(nxt, Unit):
                turn.error, turn.done = TypeError("a turn must yield Unit"), True
            if turn.done:
                turn.finished_at = t2
                q = self._queues.get(turn.session)
                if q and turn in q:
                    q.remove(turn)
            else:
                turn.kind, turn.share = nxt.kind, nxt.share
                if nxt.klass is not None:
                    turn.klass = nxt.klass
            self._cv.notify_all()
        if turn.done and turn.on_done is not None:
            turn.on_done(turn)

    def start(self):
        """Run the worker thread (it owns the model from here on)."""
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="stage-scheduler", daemon=True)
        self._thread.start()

    def stop(self):
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join()

    def _loop(self):
        while True:
            with self._cv:
                while True:
                    if self._stop:
                        return
                    now = self.clock()
                    turn, wake = self._pick(now)
                    if turn is not None:
                        break
                    self._cv.wait(None if wake is None else max(0.0, wake - now) + 1e-4)
            self._dispatch(turn)

    def call(self, session, fn: Callable[[], Any], kind: str = "call", klass: int = ACTION) -> Any:
        """Run fn() on the worker, bound to session, in the session's turn order; returns its value (blocking)."""
        box = threading.Event()

        def gen():
            return fn()
            yield  # pragma: no cover

        t = self.submit(session, gen(), kind, klass, on_done=lambda _: box.set())
        box.wait()
        if t.error is not None:
            raise t.error
        return t.result


# -------------------------------------------------------------------------------------------------- robot timing
def next_arrival(prev_arrival: float, delivered: float, period: float, turnaround: float) -> float:
    """When a chunk-playing robot's next observation arrives. It is captured when the chunk just delivered starts
    playing and reaches the server `turnaround` later (render, encode, transport). The chunk joins one period after
    the previous one started, so the requests keep their period; a chunk that comes after that boundary (the robot
    waited) starts on arrival."""
    return max(prev_arrival + period, delivered + turnaround)


def place_phase(now: float, others: Iterable[float], period: float, service: float, max_hold: float,
                step: float = 0.002) -> float:
    """How long to hold a chunk that has no deadline (an episode's first chunk, the chunk after a reasoning turn).

    The robot sends its next observation when this chunk arrives and one every `period` from then on, so the delivery
    time sets its phase for good. `others`: the other robots' expected arrivals. Two robots whose arrivals are closer
    than `service` (on the period's circle) make one of them wait every period; the hold in [0, max_hold] with the
    least such overlap is returned (the smallest one among equals)."""
    others = list(others)
    if not others or max_hold <= 0:
        return 0.0

    def overlap(t):
        cost = 0.0
        for a in others:
            d = (t - a) % period
            d = min(d, period - d)
            cost += max(0.0, service - d)
        return cost

    best, best_cost = 0.0, overlap(now)
    k = 1
    while k * step <= max_hold + 1e-9:
        c = overlap(now + k * step)
        if c < best_cost - 1e-6:
            best, best_cost = k * step, c
        k += 1
    return best
