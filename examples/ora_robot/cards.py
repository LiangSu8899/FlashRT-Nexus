"""Robots on several cards: a worker process per card (one Ora model and its fleet each), and a front that admits
and places every robot from what the workers report (flashrt_nexus/placement.py). No network: the robots are the
drawn-frame ones of fleet_run.py, started inside the worker they were placed on.

The front never touches a request. A worker loads its model, runs one robot alone until its scheduler's stage times
are its own measurements (`settled`), and reports `Fleet.state()`; the front asks `place()` for each robot in turn
(or, with --no-admission, deals them out one card after the other) and tells the worker to start it.

usage: cards.py --policy DIR [--drafter DIR] --gpus 0,1,2,3 --robots 6 [--period-ms 166.7] [--budget-ms 113.3]
                [--mix 333.3:226.7x4] [--chunks 60] [--placement spread|pack] [--load-max 0.8] [--no-admission]
"""
import argparse, json, math, os, statistics as S, subprocess, sys, threading, time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # flashrt_nexus

from flashrt_nexus.placement import Demand, WorkerState, cost, load, place, settled, why_not  # noqa: E402

TURNAROUND_MS, STARTUP_MS = 12.0, 37.0


def pct(x, p):
    x = sorted(x)
    return x[max(0, math.ceil(len(x) * p / 100) - 1)] if x else float("nan")


# ------------------------------------------------------------------------------------------------ worker
def worker(a):
    out = os.fdopen(os.dup(1), "w")      # the front's line protocol; everything else printed here goes to stderr
    os.dup2(2, 1)
    say = lambda kind, d: (out.write(kind + " " + json.dumps(d) + "\n"), out.flush())
    from flashrt_nexus.fleet import Fleet
    from flashrt_nexus.stage_scheduler import DeadlinePolicy
    from fleet_run import robot
    from provider import OraProvider, ora_model
    shapes = [tuple(int(v) for v in c.split("x")) for c in a.camera.split(",")]
    model = ora_model(a.policy, a.drafter, camera_shapes=shapes)
    provider = OraProvider(model, a.sessions, log_text=False)
    budget = a.budget_ms - TURNAROUND_MS
    fleet = Fleet(provider, a.sessions, DeadlinePolicy(budget_ms=budget), period_ms=a.period_ms, budget_ms=budget,
                  turnaround_ms=TURNAROUND_MS, startup_ms=STARTUP_MS)
    fleet.on_worker(lambda: provider.prepare(fleet.sessions))

    def run(i, period_ms, budget_ms, chunks, stagger_s, t_zero):
        res = {}
        ra = SimpleNamespace(period_ms=period_ms, budget_ms=budget_ms, turnaround_ms=TURNAROUND_MS, startup_ms=STARTUP_MS,
                             chunks=chunks, stagger=stagger_s)
        try:
            robot(1, fleet, provider, ra, shapes, t_zero, res)       # (index 1: its start is one stagger late)
        except BaseException as e:
            return dict(error=repr(e))
        rows = [r for r in res[1] if r["chunk"] > 1 and not r["texts"]]
        ms = [r["ms"] for r in rows]
        return dict(requests=len(rows), p50=S.median(ms), p95=pct(ms, 95), max=max(ms),
                    late=sum(1 for r in rows if r["late_ms"] > 0), stalls=sum(1 for r in rows if r["stall_ms"] > 0),
                    texts=sum(r["texts"] for r in res[1]), model=S.median(r["model_ms"] for r in rows),
                    queued=S.median(r["queued_ms"] for r in rows), resident=S.median(r["resident"] for r in rows))

    run(-1, a.period_ms, a.budget_ms, a.warm, 0.0, time.perf_counter())      # the stages, measured on this card
    say("READY", fleet.state(a.worker).to_json())
    threads = []
    for line in sys.stdin:
        c = json.loads(line)
        if c["cmd"] == "robot":
            def go(c=c):
                r = run(c["id"], c["period_ms"], c["budget_ms"], c["chunks"], c["stagger_s"], time.perf_counter())
                say("ROBOT", dict(id=c["id"], **r))
            t = threading.Thread(target=go)
            t.start()
            threads.append(t)
        elif c["cmd"] == "state":
            say("STATE", fleet.state(a.worker).to_json())
        elif c["cmd"] == "quit":
            break
    for t in threads:
        t.join()
    say("BYE", {})
    fleet.sched.stop()


# ------------------------------------------------------------------------------------------------ front
class Card:
    def __init__(self, gpu, a):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        cmd = [sys.executable, "-u", __file__, "--worker", f"gpu{gpu}", "--policy", a.policy, "--camera", a.camera,
               "--period-ms", str(a.period_ms), "--budget-ms", str(a.budget_ms), "--sessions", str(a.sessions),
               "--warm", str(a.warm)] + (["--drafter", a.drafter] if a.drafter else [])
        self.gpu, self.log = gpu, open(f"{a.log_dir}/card{gpu}.log", "w") if a.log_dir else subprocess.DEVNULL
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env, text=True)
        self.state = None

    def read(self, kind):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"worker of GPU {self.gpu} ended (see its log)")
            k, _, body = line.partition(" ")
            if k == kind:
                return json.loads(body)

    def send(self, **c):
        self.p.stdin.write(json.dumps(c) + "\n")
        self.p.stdin.flush()


def front(a):
    gpus = [int(g) for g in a.gpus.split(",")]
    demands = [Demand(a.period_ms / 1e3, (a.budget_ms - TURNAROUND_MS) / 1e3)] * a.robots
    for part in filter(None, (a.mix or "").split(",")):       # e.g. 333.3:226.7x4
        pb, _, n = part.partition("x")
        per, _, bud = pb.partition(":")
        demands += [Demand(float(per) / 1e3, (float(bud) - TURNAROUND_MS) / 1e3)] * int(n or 1)
    t0 = time.perf_counter()
    cards = [Card(g, a) for g in gpus]
    for c in cards:
        c.state = WorkerState.from_json(c.read("READY"))
    loose = [c.gpu for c in cards if not settled(c.state)]
    if loose:
        print(f"warning: the figures of GPU {loose} still hold seeded values (too few requests measured: --warm)", flush=True)
    w0 = cards[0].state
    shown = (*w0.request, w0.request[-1] + ":answer", *(k for k in w0.idle if w0.measured.get(k, 0)))
    stages = {k: round(v * 1e3, 1) for k, v in sorted(w0.est.items()) if k in shown}
    print(f"{len(cards)} workers ready in {time.perf_counter() - t0:.0f} s; {w0.id}: stages (ms) {stages}, a request alone "
          f"{cost(w0) * 1e3:.1f} ms to its answer", flush=True)
    placed, refused, reasons = {}, [], {}    # robot -> card index; robots no card takes, and why
    for i, d in enumerate(demands):
        if a.no_admission:
            k = i % len(cards)
        else:
            w = place([c.state for c in cards], d, a.placement, a.load_max)
            k = None if w is None else next(j for j, c in enumerate(cards) if c.state is w)
        if k is None:
            refused.append(i)
            best = min(cards, key=lambda c: load(c.state, [*c.state.clients, d]))     # the card nearest to taking it
            reasons[i] = f"GPU {best.gpu}: {why_not(best.state, d, a.load_max)}"
            continue
        placed[i] = k
        cards[k].state.clients.append(d)
        cards[k].state.free -= 1
    for i, k in placed.items():
        d = demands[i]
        cards[k].send(cmd="robot", id=i, period_ms=d.period * 1e3, budget_ms=d.due * 1e3 + TURNAROUND_MS, chunks=a.chunks,
                      stagger_s=0.137 * sum(1 for j in placed if placed[j] == k and j < i))
    results = {}
    for k, c in enumerate(cards):
        for _ in [i for i in placed if placed[i] == k]:
            r = c.read("ROBOT")
            results[r["id"]] = r
    for c in cards:
        c.send(cmd="quit")
    for c in cards:
        c.p.wait(timeout=60)
    print(f"robots asked {len(demands)}, admitted {len(placed)}, refused {len(refused)}"
          + (" (no admission: dealt out in turn)" if a.no_admission else f" (placement {a.placement}, load <= {a.load_max})"))
    for i in refused:
        d = demands[i]
        print(f"  refused robot {i} (a request every {d.period * 1e3:.0f} ms, due in {d.due * 1e3:.0f} ms): no card takes it; "
              f"the nearest, {reasons[i]}")
    tot_req = tot_late = 0
    for k, c in enumerate(cards):
        mine = sorted(i for i in placed if placed[i] == k)
        if not mine:
            print(f"  GPU {c.gpu}: no robot")
            continue
        parts = []
        for i in mine:
            r = results[i]
            if "error" in r:
                parts.append(f"robot {i}: {r['error']}")
                continue
            tot_req += r["requests"]; tot_late += r["late"]
            parts.append(f"robot {i} ({demands[i].period * 1e3:.0f} ms): p50 {r['p50']:.1f} p95 {r['p95']:.1f} ms (model "
                         f"{r['model']:.1f}, {r['resident']:.0f} rows resident), on time {100 * (1 - r['late'] / max(1, r['requests'])):.0f}%")
        print(f"  GPU {c.gpu} (load {load(c.state):.2f}): " + "; ".join(parts))
    if tot_req:
        print(f"all admitted robots: {tot_req} action requests, {100 * (1 - tot_late / tot_req):.1f}% on time", flush=True)
    if a.json:
        json.dump(dict(placed={str(i): cards[k].gpu for i, k in placed.items()}, refused=refused, results=results,
                       reasons={str(i): r for i, r in reasons.items()}, demands=[(d.period, d.due) for d in demands],
                       load={str(c.gpu): load(c.state) for c in cards}, request_s=cost(w0)), open(a.json, "w"))
    print("ORA_CARDS_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="the Ora policy checkpoint directory")
    ap.add_argument("--drafter", default=None, help="the DFlash 2 drafter directory (reasoning text)")
    ap.add_argument("--gpus", default="0", help="the cards, one worker process each: 0,1,2,3")
    ap.add_argument("--robots", type=int, default=1, help="robots on the clock of --period-ms / --budget-ms")
    ap.add_argument("--mix", default=None, help="more robots on other clocks: PERIOD:BUDGETxN[,...] (ms)")
    ap.add_argument("--camera", default="450x600,450x600,450x600", help="the cameras' HEIGHTxWIDTH, in model order")
    ap.add_argument("--period-ms", type=float, default=1000 * 5 / 30, help="a robot asks this often (default: 5 steps at 30 Hz)")
    ap.add_argument("--budget-ms", type=float, default=340 / 3,
                    help="a chunk is due this long after the previous one started; less 12 ms of capture and "
                         "transport that is when its answer is due")
    ap.add_argument("--chunks", type=int, default=60, help="chunks every robot plays")
    ap.add_argument("--sessions", type=int, default=3, help="sessions a worker keeps: the most robots a card takes, whatever its load")
    ap.add_argument("--warm", type=int, default=40, help="chunks a worker runs alone first, until its stage times are its own measurements")
    ap.add_argument("--placement", default="spread", choices=("spread", "pack"),
                    help="among the cards that can take a robot: the least loaded (spread) or the most loaded (pack: "
                         "keeps cards empty for robots that need one alone)")
    ap.add_argument("--load-max", type=float, default=0.8,
                    help="the share of a card's time its robots' requests may take; the rest absorbs reasoning turns "
                         "and stages that ran long")
    ap.add_argument("--no-admission", action="store_true", help="refuse nobody: deal the robots out to the cards in turn (the comparison)")
    ap.add_argument("--log-dir", default=None, help="the workers' logs (card<N>.log)")
    ap.add_argument("--json", default=None, help="write placements, refusals with their reasons and per-robot results here")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    worker(a) if a.worker else front(a)


if __name__ == "__main__":
    main()
