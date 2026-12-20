"""Which worker a client goes to, and whether it is admitted at all.

A worker is one fleet: one model on one card, served by one thread, a stage at a time (flashrt_nexus/fleet.py).
Several cards mean several workers -- a process each: a model's thread holds its interpreter between kernel launches
-- and a client is placed on one of them when its episode opens; its requests then go to that worker. Placement has
no data path of its own: it reads what each worker says about itself (`Fleet.state()`, plain data) and what the
client says about its clock (`Demand`).

The admission test runs on the figures the worker's scheduler runs on -- the stage times it measured, the stages of
a request, the widths a stage is shared at -- and has none of its own:

  cost    of one request up to its answer: its stages, each alone (the last one up to where the answer goes out)
  busy    the worker's time for one request of each of n clients, plus the stages that follow an answer off its
          deadline (those the worker has run: one it never ran is no time of its own, and its estimate a seed).
          A request whose stages are all shared runs in calls as wide as the provider allows; otherwise every
          stage counts n times (a shared stage behind an unshared one is shared only when turns meet)
  load    busy per period (clients of one period); the clients' own busy / period summed when periods differ
  wait    what a request may find in its way: nothing when the client is alone; one stage that cannot be interrupted
          when the clients' requests can be kept apart (one period: the fleet places their phases); every other
          client's request otherwise

A client fits when the worker has a session left, the load stays within `load_max` and every client's cost + wait is
within what its answer is due in. It is a predicate on measured figures, not a guarantee: `load_max` is the share of
the worker's time that requests may take (the rest absorbs reasoning turns, jitter and stages that ran long). The
figures have to be the worker's own first: `settled`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Demand:
    """A client's clock as it asks: a request every `period` seconds, each answer due `due` seconds after it."""
    period: float
    due: float


@dataclass
class WorkerState:
    """What a worker reports (JSON-able through to_json / from_json)."""
    id: str
    request: tuple                                 # the stages of a request, in order
    est: dict                                      # stage (and "<stage>x<n>" for a shared call of n) -> seconds
    shared: dict = field(default_factory=dict)     # stage -> the widths one call serves
    idle: tuple = ()                               # stages that follow an answer (the worker's time, not the client's)
    clients: list = field(default_factory=list)    # the Demand of every client it serves
    free: int = 0                                  # sessions left
    measured: dict = field(default_factory=dict)   # stage -> times the worker measured it (0: `est` is a seed)

    def to_json(self) -> dict:
        d = asdict(self)
        d["shared"] = {k: list(v) for k, v in self.shared.items()}
        return d

    @staticmethod
    def from_json(d: dict) -> "WorkerState":
        return WorkerState(id=d["id"], request=tuple(d["request"]), est=dict(d["est"]),
                           shared={k: tuple(v) for k, v in d.get("shared", {}).items()}, idle=tuple(d.get("idle", ())),
                           clients=[Demand(**c) for c in d.get("clients", [])], free=int(d.get("free", 0)),
                           measured=dict(d.get("measured", {})))


def settled(w: WorkerState, least: int = 20) -> bool:
    """The worker's figures for a request are its own: every stage of a request was measured at least `least` times.
    A stage's estimate starts at what the provider seeded (a figure from some card) and moves a fifth of the way per
    measurement, so after 20 the seed is 1% of it; after 10 it is still a tenth, and a test on it is a test on
    another card's figures. A front lets a new worker serve alone (or warm up) until this holds."""
    return all(w.measured.get(s, 0) >= least for s in w.request)


def stage_time(w: WorkerState, stage: str, n: int = 1) -> float:
    """The worker's time for `stage` of n clients' requests: alone n times, or in shared calls as wide as allowed."""
    one = w.est[stage]
    widths = w.shared.get(stage)
    if n <= 1 or not widths:
        return n * one
    total, left, widest = 0.0, n, max(widths)
    while left > 0:
        take = min(left, widest)
        if take > 1 and take not in widths:        # a call is as wide as the next width the provider has
            take_as = min(x for x in widths if x >= take)
            total += w.est.get(f"{stage}x{take_as}", take * one)
        else:
            total += w.est.get(f"{stage}x{take}", take * one) if take > 1 else one
        left -= take
    return total


def cost(w: WorkerState) -> float:
    """One request up to its answer, alone on the worker (its last stage up to where the answer went out, when the
    worker measured that: "<stage>:answer")."""
    last = w.request[-1]
    return sum(w.est[s] for s in w.request[:-1]) + w.est.get(last + ":answer", w.est[last])


def busy(w: WorkerState, n: int = 1) -> float:
    """The worker's time for one request of each of n clients. Sharing counts only when every stage of a request is
    shared (the clients' requests are then meant to run together); a shared stage behind an unshared one is shared
    when turns happen to meet, which admission must not count on -- it keeps them apart."""
    together = all(s in w.shared for s in w.request)
    after = sum(w.est.get(s, 0.0) for s in w.idle if w.measured.get(s, 0) > 0)   # only what ran on this worker
    return sum(stage_time(w, s, n if together else 1) * (1 if together else n) for s in w.request) + n * after


def load(w: WorkerState, clients=None) -> float:
    """The share of the worker's time its clients' requests take."""
    cs = w.clients if clients is None else clients
    if not cs:
        return 0.0
    if len({c.period for c in cs}) == 1:
        return busy(w, len(cs)) / cs[0].period
    return sum(busy(w, 1) / c.period for c in cs)


def wait(w: WorkerState, clients) -> float:
    """What a request of one of `clients` may find in its way."""
    if len(clients) <= 1:
        return 0.0
    if len({c.period for c in clients}) == 1:      # their phases can be placed apart: one uninterruptible stage
        return max(max(w.est.get(s, 0.0) for s in (*w.request, *w.idle)),
                   max((w.est.get(f"{s}x{x}", 0.0) for s, ws in w.shared.items() for x in ws), default=0.0))
    return (len(clients) - 1) * cost(w)


def why_not(w: WorkerState, d: Demand, load_max: float = 0.8) -> str | None:
    """Why `d` cannot be added to the worker's clients, in words with the figures; None when it can."""
    if w.free < 1:
        return "no session left"
    cs = [*w.clients, d]
    ld = load(w, cs)
    if ld > load_max:
        return f"load {ld:.2f} > {load_max:.2f} with {len(cs)} client{'s' if len(cs) > 1 else ''}"
    need = cost(w) + wait(w, cs)
    tight = min(cs, key=lambda x: x.due)
    if need > tight.due:
        return (f"an answer may take {need * 1e3:.0f} ms (request {cost(w) * 1e3:.0f} + waiting {wait(w, cs) * 1e3:.0f}), "
                f"due in {tight.due * 1e3:.0f} ms")
    return None


def fits(w: WorkerState, d: Demand, load_max: float = 0.8) -> bool:
    """`d` can be added to the worker's clients."""
    return why_not(w, d, load_max) is None


def place(workers, d: Demand, policy: str = "spread", load_max: float = 0.8):
    """The worker for a new client, or None when none can take it (the caller refuses or queues the client).
    spread: the worker left with the lowest load (the most room for what the figures do not show); pack: the highest
    (cards stay empty for clients that need one to themselves). Ties go to the first worker."""
    ok = [w for w in workers if fits(w, d, load_max)]
    if not ok:
        return None
    key = lambda w: load(w, [*w.clients, d])
    if policy == "pack":
        return max(ok, key=key)
    if policy != "spread":
        raise ValueError(f"placement policy {policy!r}")
    return min(ok, key=key)
