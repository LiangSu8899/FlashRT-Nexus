"""N virtual robots on one pi0.5 provider through flashrt_nexus' fleet (in process, no network): the same scheduler,
policy and client clock that serve the Ora example, on another model and card.

Each robot plays chunks on the clock of examples/ora_robot/robots.py (requests one period apart, the next chunk due
`budget` after the previous one started, a chunk that reaches a robot at rest starts `startup` later).

usage: run.py --checkpoint DIR [--robots 4,8,16] [--period-ms 500] [--budget-ms 340] [--chunks 40] [--widths 2,4,8]
              [--no-share] [--check]
"""
import argparse, json, math, statistics as S, threading, time

import numpy as np

from flashrt_nexus.fleet import ChunkClock, Fleet
from flashrt_nexus.stage_scheduler import DeadlinePolicy

from provider import Pi05Provider, observation

PROMPT = "pick up the black bowl and place it on the plate"


def robot(i, fleet, provider, a, t_zero, out, obs):
    period, budget, turn, startup = a.period_ms / 1e3, a.budget_ms / 1e3, a.turnaround_ms / 1e3, a.startup_ms / 1e3
    time.sleep(i * a.stagger)
    lease = fleet.take(ChunkClock(period, (a.budget_ms - a.turnaround_ms) / 1e3, turn, startup))
    lease.reset(1000 + i)
    rows, start_prev = [], None
    for k in range(a.chunks):
        t_req = time.perf_counter()
        arr, done, box = lease.arrive(), threading.Event(), {}
        lease.submit(provider.turn(fleet, lease.session, obs[(i + k) % len(obs)], lambda kind, **f: box.update(f)), arr,
                     "stage", on_done=lambda t: (box.setdefault("error", t.error), done.set()))
        done.wait()
        if box.get("error") is not None:
            raise box["error"]
        hold = lease.hold(arr)
        if hold > 0:
            time.sleep(hold)
        lease.delivered(arr)
        arrive = time.perf_counter()
        rest = start_prev is None or arrive > start_prev + period        # no chunk is playing
        late = 0.0 if start_prev is None else max(0.0, arrive - (start_prev + budget))
        stall = 0.0 if start_prev is None else max(0.0, arrive - (start_prev + period))
        start = arrive + startup if rest else start_prev + period
        rows.append(dict(chunk=k, t=t_req - t_zero, ms=(arrive - t_req) * 1e3, late_ms=late * 1e3, stall_ms=stall * 1e3,
                         held_ms=hold * 1e3))
        start_prev = start
        time.sleep(max(0.0, (arrive if rest else start) + turn - time.perf_counter()))
    lease.close()
    out[i] = rows


def pct(x, p):
    x = sorted(x)
    return x[max(0, math.ceil(len(x) * p / 100) - 1)] if x else float("nan")


def check(provider, fleet, n=4, turns=6):
    """Sessions whose requests are served in shared calls against the same sessions served alone: the noise stream
    is the session's, so the difference is the batched pipeline's numerics only."""
    obs = [observation(100 + i) for i in range(n)]
    def run(shared):
        leases = [fleet.take() for _ in range(n)]
        for i, l in enumerate(leases):
            l.reset(7 + i)
        got = [[] for _ in range(n)]
        for k in range(turns):
            done = []
            for i, l in enumerate(leases):
                ev = threading.Event(); done.append(ev)
                arr = l.arrive(); arr.waiting, arr.due = False, fleet.sched.clock() + 5.0
                gen = provider.turn(fleet, l.session, obs[(i + k) % n], lambda kind, i=i, **f: got[i].append(f["actions"]))
                if shared:
                    l.submit(gen, arr, "stage", on_done=lambda t, ev=ev: ev.set())
                else:
                    l.submit(gen, arr, "stage", on_done=lambda t, ev=ev: ev.set()); ev.wait()
            for ev in done:
                ev.wait()
        for l in leases:
            l.close()
        return got
    before = dict(fleet.sched.stats)
    alone, shared = run(False), run(True)
    calls = fleet.sched.stats["shared"] - before.get("shared", 0)
    diff = max(float(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64)).max()) for a_, b_ in zip(alone, shared) for x, y in zip(a_, b_))
    same = all(np.array_equal(x, y) for a_, b_ in zip(alone, shared) for x, y in zip(a_, b_))
    cos = min(float(np.dot(np.ravel(x), np.ravel(y)) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)) for a_, b_ in zip(alone, shared) for x, y in zip(a_, b_))
    print(f"check: {n} sessions x {turns} requests, {calls} shared calls: shared equals alone bit for bit: {same}; "
          f"max |difference| {diff:.3e}, lowest cosine {cos:.6f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--robots", default="4,8,16")
    ap.add_argument("--widths", default="2,4,8")
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--period-ms", type=float, default=500.0)
    ap.add_argument("--budget-ms", type=float, default=340.0, help="the next chunk is due this long after the previous one started")
    ap.add_argument("--turnaround-ms", type=float, default=12.0)
    ap.add_argument("--startup-ms", type=float, default=37.0)
    ap.add_argument("--phase-hold-ms", type=float, default=60.0)
    ap.add_argument("--stagger", type=float, default=0.137)
    ap.add_argument("--no-share", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    counts = [int(x) for x in a.robots.split(",")]
    provider = Pi05Provider(a.checkpoint, PROMPT, widths=[int(x) for x in a.widths.split(",")])
    obs = [observation(i) for i in range(16)]
    rows_out = []
    for share in ([False] if a.no_share else [False, True]):
        fleet = Fleet(provider, max(counts), DeadlinePolicy(budget_ms=a.budget_ms - a.turnaround_ms), period_ms=a.period_ms,
                      budget_ms=a.budget_ms - a.turnaround_ms, phase_hold_ms=a.phase_hold_ms, turnaround_ms=a.turnaround_ms,
                      startup_ms=a.startup_ms, share=share)
        if a.check and share:
            check(provider, fleet)
        for n in counts:
            st0, out, t_zero = dict(fleet.sched.stats), {}, time.perf_counter()
            ts = [threading.Thread(target=robot, args=(i, fleet, provider, a, t_zero, out, obs)) for i in range(n)]
            [t.start() for t in ts]; [t.join() for t in ts]
            wall = time.perf_counter() - t_zero
            st = fleet.sched.stats
            rows = [r for i in out for r in out[i] if r["chunk"] > 0]
            ms = [r["ms"] for r in rows]
            late = sum(1 for r in rows if r["late_ms"] > 0)
            stalls = sum(1 for r in rows if r["stall_ms"] > 0)
            calls, turns = st["shared"] - st0.get("shared", 0), st["shared_turns"] - st0.get("shared_turns", 0)
            busy = (st["busy_s"] - st0.get("busy_s", 0.0)) / wall
            row = dict(robots=n, share=share, requests=len(rows), p50=S.median(ms), p95=pct(ms, 95), max=max(ms),
                       on_time=100 * (1 - late / len(rows)), stalls=stalls, shared_calls=calls,
                       mean_width=turns / calls if calls else 1.0, shared_share=100 * turns / max(1, len(rows) + n), gpu_busy=100 * busy,
                       req_per_s=len(rows) / wall)
            rows_out.append(row)
            print(f"robots {n:3d} share {'on ' if share else 'off'}: request p50 {row['p50']:6.1f} p95 {row['p95']:6.1f} max {row['max']:6.1f} ms | "
                  f"on time {row['on_time']:5.1f}% stalls {stalls} | shared calls {calls} (mean width {row['mean_width']:.1f}, "
                  f"{row['shared_share']:.0f}% of requests) | GPU busy {row['gpu_busy']:.0f}% | {row['req_per_s']:.1f} requests/s", flush=True)
        est = {k: round(v * 1e3, 1) for k, v in sorted(fleet.sched.est.items())}
        print(f"measured stage times (ms): {est}", flush=True)
        fleet.sched.stop()
    if a.json:
        json.dump(rows_out, open(a.json, "w"))
    print("PI05_FLEET_DONE", flush=True)


if __name__ == "__main__":
    main()
