"""Staged turns over sessions that share one model: the mechanism (`StageScheduler`) and a deadline policy for robots
that play action chunks (`DeadlinePolicy`). Reference implementation.

For workloads where several stateful sessions share one GPU and some requests have hard deadlines: robot policies
served to several robots (flashrt_nexus/robot_clock.py, examples/ora_robot/fleet.py, docs/robot_fleet.md). A
request-queue server sees requests; this scheduler sees units of model work, the deadlines they belong to and the
requests that are about to arrive.

Mechanism. A *turn* is a generator bound to a session (any hashable object, told apart by identity). Each step of the
generator runs one *unit* of model work (an observation prefill, an action decode, one verify round of a text turn,
...) and yields a `Unit` naming the next one. One worker thread owns the model; between units it asks the policy
what runs next and binds the model to that turn's session first (`SessionPort.activate`). The scheduler keeps
  * the order of a session's turns: submission order; the first one carries the most urgent class and deadline of
    the turns queued behind it (a request that arrives behind its own speculative turn does not wait for idle time);
  * a moving estimate of the duration of every unit kind, from the units it ran;
  * the sessions' expected arrivals (`expect`: a session's next request, known from its period);
  * shared units. A turn may yield `Unit(kind, share=name)`: its next unit can run for several sessions at once (a
    decode step whose weight passes serve one row per session). Turns picked together run it through
    `shared[name](sessions) -> results`; each turn is resumed with its result, unbound, and yields another unit for
    work on its own session;
  * units without a session. `Unit(kind, bound=False)`: host-side work that touches no session state runs without
    binding the turn's session;
  * cancellation: a cancelled turn gets `Cancelled` raised into it, bound to its session, before anything else runs.
It knows no model, kernel, protocol or deadline rule.

Policy. `pick(sched, heads, now)` returns a turn, a group of turns at one shared unit, or nothing and when to ask
again. `DeadlinePolicy` orders by a turn's class:
  ACTION  the turn has a deadline (a robot will run out of actions): earliest deadline first.
  TEXT    someone waits but no chunk is due (a reasoning turn; the robot is already stopped): runs when no ACTION
          turn is ready, one unit at a time, so an arriving action waits for at most one unit. It does not starve
          under a stream of action turns: a TEXT turn that has not run for `text_slice` gets its next unit before
          them.
  IDLE    nobody waits yet (speculative work): runs when nothing else is ready.
A TEXT or IDLE unit does not start if it would make an *expected* action request miss a deadline it would otherwise
meet (`fits`). Turns that wait at the same shared unit run it together, as many as their deadlines allow (a wider
call takes longer). When the most urgent turn is at a shared unit
and another action turn is one unit short of it (`join_from[name]`), the turn waits for the other to catch up and
shares the unit if that does not make it late (or it is late anyway) and one of these holds: the other would be late
otherwise; the turns take less time in total that way (by the measured unit times: true where the whole request is
one shared call, false where an observation must run first); the server is loaded (three or more sessions active:
sharing then buys GPU time).

A request's first model stage that is shared (`StageScheduler.first`: it follows an unbound arrival step) has a rule
of its own, `share_first`. Two turns in one call are ready later than the first of them alone: with time to spare a
request does not wait for another's, the stage is shared only where a deadline needs it. Once the worker has been
busy most of a second, every turn that waits runs it in one call, whatever the most urgent one's deadline (narrow
calls keep a busy fleet behind for good), and an idle turn that stands between a waiting request and the stage runs
first so that the request joins the call.

Another workload replaces the policy and nothing else (rollouts in lock step have no deadlines: their policy runs a
shared unit when every session waits at it; tests/test_stage_scheduler.py has one).
"""
from __future__ import annotations

import collections
import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Generator, Protocol

ACTION, TEXT, IDLE = 0, 1, 2          # a turn's class: smaller is more urgent


class SessionPort(Protocol):
    """What the scheduler needs from the model."""

    def activate(self, session: Any) -> None: ...   # bind the model to a session's state (worker thread)


@dataclass
class Unit:
    """Yielded by a turn before each unit after the first: its kind and, when it changes, the turn's class.
    share: the unit can run together with other sessions' units of this name (see the module docstring).
    bound False: the unit does no work on the model's session state (host-side preparation): the worker runs it
    without binding the turn's session, whichever session is bound stays bound."""
    kind: str
    klass: int | None = None
    share: str | None = None
    bound: bool = True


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
    bound: bool = True              # the next unit needs the session bound
    last_run: float = 0.0
    units: list = field(default_factory=list)     # (kind, start, ms)
    finished_at: float | None = None

    def promote(self, klass: int, deadline: float | None = None):
        """Someone now waits for this turn (e.g. the request a speculative turn predicted has arrived)."""
        self.klass, self.deadline = klass, deadline


class Policy(Protocol):
    """What runs next. Called between units, on the worker, under the scheduler's lock."""

    def pick(self, sched: "StageScheduler", heads: list, now: float) -> tuple:
        """heads: (turn, class, deadline) of every session's first turn (`StageScheduler.heads`).
        Returns (item, wake): item is one of those turns (its next unit runs alone, bound to its session), a tuple
        of them that wait at the same shared unit (they run it together), or None; wake: when to ask again if
        nothing else changes (None: only when something changes)."""
        ...


class DeadlinePolicy:
    """Robots that play action chunks: deadlines first, waiting turns without starvation, idle work last and never
    in the way of a request that is about to arrive (the module docstring)."""

    def __init__(self, budget_ms: float = 340 / 3, margin_ms: float = 4.0, grace_ms: float = 30.0,
                 text_slice_ms: float = 50.0, loaded: int = 3, share_first: str = "loaded"):
        """budget_ms: an expected action request is due this long after it arrives. margin_ms: slack kept before a
        deadline. grace_ms: how long an expected request that did not come still counts. text_slice_ms: the longest a
        TEXT turn waits behind action turns. loaded: from this many active sessions on, action turns share a unit
        whenever that is safe. share_first: when turns at a request's first model stage (`StageScheduler.first`) run
        it together: "always" (whenever they wait together), "needed" (only where a deadline needs it), "loaded"
        (always while the worker is busy most of the time, else needed: `_first_needed`)."""
        self.budget, self.margin, self.grace = budget_ms / 1e3, margin_ms / 1e3, grace_ms / 1e3
        self.text_slice = text_slice_ms / 1e3
        self.loaded = loaded
        if share_first not in ("always", "needed", "loaded"):
            raise ValueError(f"share_first: {share_first!r}")
        self.share_first, self._util = share_first, None

    def fits(self, sched: "StageScheduler", length: float, now: float, exclude=None) -> bool:
        """May a unit of `length` start now? Not if an expected action request that would meet its deadline without
        the unit misses it with the unit (the expected requests are served in arrival order, one after another).
        exclude: a session whose own expected request does not count (the unit is that request's work)."""
        t0, t1, s = now, now + length, sched.service()
        for at in sorted(sched.expected(exclude)):
            if at < now - self.grace:
                continue                       # it did not come: the robot stopped or the prediction was wrong
            a = max(at, now)                   # overdue: any moment now
            t0, t1 = max(t0, a) + s, max(t1, a) + s
            due = a + self.budget - self.margin
            if t0 <= due < t1:
                return False
        return True

    def pick(self, sched: "StageScheduler", heads: list, now: float) -> tuple:
        act = [(dl, t.seq, t) for t, k, dl in heads if k == ACTION]
        if act:
            dl, _, t = min(act, key=lambda x: x[:2])
            txt = [(max(h.last_run, h.arrival), h.seq, h) for h, k, _ in heads if k == TEXT]
            if txt and min(txt, key=lambda x: x[:2])[0] + self.text_slice <= now:   # a waiting turn's slice is due
                return self._group(sched, min(txt, key=lambda x: x[:2])[2], None, heads, now), None
            return self._group(sched, t, dl, heads, now), None
        for klass in (TEXT, IDLE):
            c = [t for t, k, _ in heads if k == klass]
            if c:
                t = min(c, key=lambda t: (t.last_run, t.seq))      # least recently run
                if self.fits(sched, sched.est.get(t.kind, 0.0), now, exclude=t.session):
                    return self._group(sched, t, None, heads, now), None
                sched.stats["deferred"] += 1
                due = [a for a in sched.expected() if a >= now - self.grace]
                return None, (min(due) + self.grace if due else None)
        return None, None

    def _group(self, sched: "StageScheduler", t: Turn, deadline, heads: list, now: float):
        """t is the turn to run. At a shared unit: the turn that should catch up first, or the group to run it with
        (a tuple), or t alone."""
        if t.share is None or t.share not in sched.shared:
            return t
        ready = [h for h, _, _ in heads if h is not t and h.share == t.share]
        ready.sort(key=lambda h: (h.klass, h.deadline if h.deadline is not None else h.arrival, h.seq))
        src = sched.join_from.get(t.share)
        if len(ready) + 1 < sched.max_share and self._wide(sched, t.share, now):
            # an action request that waits behind its session's unfinished idle turn (the tail of its last request,
            # put off while the worker was busy) cannot join this unit: that turn first, the request then catches up
            behind = [(dl, h.seq, h) for h, k, dl in heads if h is not t and k == ACTION and h.klass == IDLE]
            if behind:
                sched.stats["cleared"] += 1
                h = min(behind, key=lambda x: x[:2])[2]
                if h.share is not None and h.share in sched.shared:     # ... with the turns that wait at its unit
                    more = [x for x, _, _ in heads if x is not h and x.share == h.share][: sched.max_share - 1]
                    return (h, *more) if more else h
                return h
        short = [(dl, h.seq, h) for h, k, dl in heads if h is not t and k == ACTION and h.kind == src]
        if short and len(ready) + 1 < sched.max_share:
            dl_b, _, b = min(short, key=lambda x: x[:2])       # one unit short of the shared one: wait for it?
            n = len(ready) + 2
            e_k, e_j = sched.est.get(t.kind, 0.0), sched.est.get(b.kind, 0.0)
            now_w = sched.shared_est(t.share, n - 1) if n > 2 else e_k     # the call without b
            with_b = e_j + sched.shared_est(t.share, n)                    # b catches up, then all together
            safe = deadline is None or now + with_b <= deadline - self.margin or now + e_k > deadline
            b_late = now + now_w + e_j + e_k > dl_b - self.margin          # the others first, then b's two units
            pays = n * with_b <= n * now_w + e_j + e_k                     # the total time the turns take
            # (a request's first stage is shared for the deadlines' sake, not for the GPU time alone: a robot
            # that would be served on time on its own does not wait for another's arrival step)
            loaded = sched.active() >= self.loaded and not (t.share in sched.first and self._first_needed(sched, now))
            if (safe or self._wide(sched, t.share, now)) and (b_late or pays or loaded):
                sched.stats["joins"] += 1
                if b.share is not None and b.share in sched.shared and b.share != t.share:
                    return self._group(sched, b, dl_b, heads, now)     # b's own unit is shared too
                return b
        if ready:
            group = (t, *ready[:sched.max_share - 1])
            k = self._width(sched, group, {h: dl for h, kl, dl in heads if kl == ACTION}, now)
            return group[:k] if k > 1 else t
        return t

    def _first_needed(self, sched: "StageScheduler", now: float) -> bool:
        """Is a request's first stage shared only where a deadline needs it (else: whenever turns wait together)?
        A shared first stage is ready later for the turn that could have run alone at once and sooner for the ones
        behind it: it buys worker time at the price of the first turn's latency. share_first "loaded": the worker's
        busy share is taken over spans of a second; above 0.9 turns that wait together share (worker time is what
        the fleet lacks), below 0.75 again only for a deadline."""
        if self.share_first != "loaded":
            return self.share_first == "needed"
        u = self._util
        busy = sched.stats["busy_s"] + sched.stats["switch_s"]
        if u is None:
            self._util = u = [now, busy, False]
        elif now - u[0] >= 1.0:
            share = (busy - u[1]) / (now - u[0])
            u[2] = share > (0.75 if u[2] else 0.9)
            u[0], u[1] = now, busy
        return not u[2]

    def _wide(self, sched: "StageScheduler", name: str, now: float) -> bool:
        """Does a request's first stage take every turn that waits for it? share_first "loaded" with the worker busy
        most of the time: no call is narrowed for one turn's deadline, the worker time a wide call saves is what the
        turns behind it lack (a narrow call keeps the fleet behind for good)."""
        return name in sched.first and self.share_first == "loaded" and not self._first_needed(sched, now)

    def _width(self, sched: "StageScheduler", group: tuple, due: dict, now: float) -> int:
        """How many turns of `group` (the most urgent first) one shared call takes. A wider call takes longer: as
        many as keep every deadline among them; all of them when the first one is late even alone (the time a wide
        call saves is then what the others need)."""
        t, name = group[0], group[0].share
        first = due.get(t)
        if first is not None and now + sched.est.get(t.kind, 0.0) > first - self.margin:
            return len(group)
        if self._wide(sched, name, now):
            return len(group)
        if name in sched.first and self._first_needed(sched, now):
            # a request's first stage: the turns one after another, each a whole request alone, most urgent first.
            # If that keeps every deadline nobody waits for a wider call; else as wide as the deadlines allow
            done, s1 = now, sched.service()
            for h in sorted(group, key=lambda h: due.get(h, float("inf"))):
                done += s1
                if h in due and done > due[h] - self.margin:
                    break
            else:
                return 1
        for k in range(len(group), 1, -1):
            done = now + sched.shared_est(name, k)
            if all(done <= due[h] - self.margin for h in group[:k] if h in due):
                return k
        return 1


class StageScheduler:
    def __init__(self, port: SessionPort, policy: Policy | None = None, estimates: dict | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        self.port = port
        self.policy = policy if policy is not None else DeadlinePolicy()
        self.clock = clock
        self.est = dict(estimates or {})          # unit kind -> seconds (moving estimate of measured durations);
        #                                           a shared unit `name` run for n sessions: f"{name}x{n}"
        self.measured: dict = {}                  # unit kind -> times measured here (0: the estimate is a seed)
        self.request_kinds: tuple = ()            # the units of one action request (their sum = its service time)
        self.shared: dict = {}                    # name -> fn(sessions) -> one result per session
        self.join_from: dict = {}                 # name -> the unit kind right before that shared unit
        self.first: set = set()                   # shared units that are a request's first model stage
        self.max_share = 4                        # the most sessions one shared unit takes
        self._queues: dict = {}                   # session -> its turns in submission order
        self._expect: dict = {}                   # session -> expected arrival of its next action request
        self._seq = itertools.count()
        self._current = None
        self._cv = threading.Condition()
        self._thread: threading.Thread | None = None
        self._stop = False
        self.stats = collections.Counter()        # units, switches, shared, shared_turns, busy_s, switch_s (and the
        #                                           policy's: deferred, joins)

    # ---------------------------------------------------------------------------------------------- submission
    def submit(self, session, gen: Generator, kind: str, klass: int = ACTION, deadline: float | None = None,
               on_done: Callable[[Turn], None] | None = None, bound: bool = True) -> Turn:
        """Queue a turn: gen's first step runs unit `kind`. deadline: absolute, on this scheduler's clock.
        bound False: that first step needs no session bound (Unit.bound)."""
        now = self.clock()
        t = Turn(session, gen, kind, klass, deadline, now, next(self._seq), on_done, bound=bound)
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

    # ---------------------------------------------------------------------------------------------- what a policy reads
    def heads(self) -> list:
        """(turn, class, deadline) of every session's first turn. Turns of a session run in order, so the first one
        takes the most urgent class and the earliest deadline of the turns queued behind it."""
        out = []
        for q in self._queues.values():
            if q:
                klass = min(t.klass for t in q)
                dl = [t.deadline if t.deadline is not None else t.arrival for t in q if t.klass == ACTION]
                out.append((q[0], klass, min(dl) if dl else None))
        return out

    def expected(self, exclude=None) -> list:
        """The sessions' expected arrivals (absolute times), without `exclude`'s."""
        with self._cv:
            return [at for s, at in self._expect.items() if s is not exclude]

    def active(self) -> int:
        """Sessions that have a turn queued or a request expected."""
        with self._cv:
            return len({s for s, q in self._queues.items() if q} | set(self._expect))

    def service(self) -> float:
        """Estimated model time of one action request."""
        return sum(self.est.get(k, 0.0) for k in self.request_kinds)

    def shared_est(self, name: str, n: int) -> float:
        """Estimated duration of the shared unit `name` for n sessions (until one has run: that of one session)."""
        return self.est.get(f"{name}x{n}", self.est.get(name, 0.0))

    def _pick(self, now: float):
        """(turn or group, None) to run, or (None, wake-up time or None) when nothing may run now."""
        heads = self.heads()
        for t, _, _ in heads:
            if t.cancelled:
                return t, None                 # it undoes its work first: its session's next turn waits for it
        return self.policy.pick(self, heads, now)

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
            self._measured(key, t1 - t0)
            self.stats["shared"] += 1
            self.stats["shared_turns"] += len(turns)
            self.stats["busy_s"] += t1 - t0
        for i, turn in enumerate(turns):
            turn.started, turn.share = True, None
            self._step(turn, key, t0, (lambda g, v=results[i]: g.send(v)) if err is None
                       else (lambda g, e=err: g.throw(e)), timed=False)
        with self._cv:
            self.stats["busy_s"] += self.clock() - t1          # the turns' own steps with their results

    def _run(self, turn: Turn):
        t0 = self.clock()
        # (a cancelled turn that started undoes its work on its session, whatever its next unit would have needed)
        needs = turn.bound or (turn.cancelled and turn.started)
        if needs and turn.session is not self._current and (turn.started or not turn.cancelled):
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

    def _measured(self, key: str, dt: float):
        """A measured duration into the moving estimate (a fifth of the way per measurement, from the seeded value
        when there is one), and counted: `measured[key]` says how much of an estimate is this worker's own."""
        self.measured[key] = self.measured.get(key, 0) + 1
        old = self.est.get(key)
        self.est[key] = dt if old is None else 0.8 * old + 0.2 * dt

    def answered(self):
        """A turn calls this (on the worker, inside a stage) when its request's answer goes out although the stage
        goes on: the stage's time up to here is kept as "<stage>:answer" -- what the client waits for."""
        r = getattr(self, "_running", None)
        if r is not None:
            self._measured(r[0] + ":answer", self.clock() - r[1])

    def _step(self, turn: Turn, kind: str, t1: float, advance, cancelled: bool = False, timed: bool = True):
        """Advance the turn's generator once and book the result (timed: the step is the unit `kind` itself)."""
        nxt = None
        self._running = (kind, t1) if timed else None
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
        self._running = None
        with self._cv:
            turn.last_run = t2
            if not cancelled:
                turn.units.append((kind, t1, (t2 - t1) * 1e3))
                if timed:                                             # (a shared unit is timed by its runner)
                    self._measured(kind, t2 - t1)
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
                turn.kind, turn.share, turn.bound = nxt.kind, nxt.share, nxt.bound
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
