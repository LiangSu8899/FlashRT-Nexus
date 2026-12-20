"""N virtual robots on one Ora model through flashrt_nexus' fleet, in process (no network, no official package):
what one card carries, and the stage times the scheduler measures on it.

Each robot plays chunks on the reference station's clock (requests one period apart, the next chunk due `budget`
after the previous one started, a chunk that reaches a robot at rest starts `startup` later) and sends drawn frames.
A reasoning turn is followed at once by the same frame again, as the official harness does.

usage: fleet_run.py --policy DIR [--drafter DIR] [--robots 1,2,3] [--period-ms 166.7] [--budget-ms 113.3]
                    [--chunks 60] [--no-batch] [--json FILE]
"""
import argparse, json, math, statistics as S, sys, threading, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # flashrt_nexus

from flashrt_nexus.fleet import ChunkClock, Fleet  # noqa: E402
from flashrt_nexus.stage_scheduler import DeadlinePolicy  # noqa: E402

from provider import OraClient, OraProvider, ora_model  # noqa: E402

PROMPT = "turn the mug right side up"


def frames(rng, shapes):
    """Drawn cameras: a coarse random field scaled up (image-like statistics, new on every request)."""
    out = []
    for h, w in shapes:
        small = rng.integers(0, 256, (h // 30, w // 30, 3), dtype=np.uint8)
        out.append(np.kron(small, np.ones((30, 30, 1), dtype=np.uint8))[:h, :w])
    return out


def robot(i, fleet, provider, a, shapes, t_zero, out):
    period, budget, turn, startup = a.period_ms / 1e3, a.budget_ms / 1e3, a.turnaround_ms / 1e3, a.startup_ms / 1e3
    rng = np.random.default_rng(100 + i)
    state = np.zeros(20, np.float32)
    state[[3, 7, 13, 17]] = 1.0
    time.sleep(i * a.stagger)
    lease = fleet.take(ChunkClock(period, budget - turn, turn, startup))
    client = OraClient(PROMPT)
    lease.reset(1000 + i, client.clear)
    rows, start_prev = [], None
    obs = frames(rng, shapes)
    for k in range(a.chunks):
        t_req = time.perf_counter()
        texts = 0
        while True:   # a reasoning turn answers with text: the same frame goes again at once
            arr, done, heard, box = lease.arrive(), threading.Event(), threading.Event(), {}

            def emit(kind, box=box, heard=heard, **f):
                box[kind] = f
                if kind == "action":        # the robot has its chunk here; the turn still has work on the model
                    heard.set()
            t = lease.submit(provider.turn(fleet, client, obs, state + 0.01 * k, emit), arr, "observe", "observe_rest",
                             on_done=lambda t, done=done, heard=heard: (done.set(), heard.set()))
            heard.wait()
            if "action" in box:
                break
            done.wait()
            if t.error is not None:
                raise t.error
            if t.result == "done":      # (drawn frames do not finish tasks; start the episode again)
                lease.reset(1000 + i + 17 * k, client.clear)
            lease.rest(again=0.002)
            texts += 1
        hold = lease.hold(arr)
        if hold > 0:
            time.sleep(hold)
        lease.delivered(arr)
        arrive = time.perf_counter()
        rest = start_prev is None or arrive > start_prev + period or texts > 0      # no chunk is playing
        late = 0.0 if rest and (start_prev is None or texts) else max(0.0, arrive - (start_prev + budget))
        stall = 0.0 if start_prev is None else max(0.0, arrive - (start_prev + period))
        start = arrive + startup if rest else start_prev + period
        tm = box["action"]["timing"]
        row = dict(chunk=k, t=t_req - t_zero, ms=(arrive - t_req) * 1e3, late_ms=late * 1e3, stall_ms=stall * 1e3,
                   held_ms=hold * 1e3, texts=texts, shared=tm.get("shared", 1.0), queued_ms=tm.get("queued_ms", 0.0),
                   model_ms=tm["total_ms"])
        rows.append(row)
        start_prev = start
        obs = frames(rng, shapes)        # the next observation, drawn while the chunk plays
        done.wait()                      # (the rest of the turn; its figures come after the action)
        if t.error is not None:
            raise t.error
        row["resident"] = box.get("debug", {}).get("resident", 0)
        time.sleep(max(0.0, (arrive if rest else start) + turn - time.perf_counter()))
    lease.close()
    out[i] = rows


def pct(x, p):
    x = sorted(x)
    return x[max(0, math.ceil(len(x) * p / 100) - 1)] if x else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--drafter", default=None)
    ap.add_argument("--robots", default="1,2,3")
    ap.add_argument("--chunks", type=int, default=60)
    ap.add_argument("--camera", default="450x600,450x600,450x600")
    ap.add_argument("--period-ms", type=float, default=1000 * 5 / 30)
    ap.add_argument("--budget-ms", type=float, default=340 / 3, help="the next chunk is due this long after the previous one started")
    ap.add_argument("--turnaround-ms", type=float, default=12.0)
    ap.add_argument("--startup-ms", type=float, default=37.0)
    ap.add_argument("--phase-hold-ms", type=float, default=60.0)
    ap.add_argument("--stagger", type=float, default=0.137)
    ap.add_argument("--no-batch", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    counts = [int(x) for x in a.robots.split(",")]
    shapes = [tuple(int(v) for v in c.split("x")) for c in a.camera.split(",")]
    t0 = time.perf_counter()
    model = ora_model(a.policy, a.drafter, camera_shapes=shapes)
    provider = OraProvider(model, max(counts), batch=not a.no_batch, log_text=False)
    fleet = Fleet(provider, max(counts), DeadlinePolicy(budget_ms=a.budget_ms - a.turnaround_ms), period_ms=a.period_ms,
                  budget_ms=a.budget_ms - a.turnaround_ms, phase_hold_ms=a.phase_hold_ms, turnaround_ms=a.turnaround_ms,
                  startup_ms=a.startup_ms, share=not a.no_batch)
    fleet.on_worker(lambda: provider.prepare(fleet.sessions))
    print(f"{type(model).__name__} ready in {time.perf_counter() - t0:.1f} s; sessions {max(counts)}, shared action turns "
          f"{'on' if 'act' in fleet.shared else 'off'}; period {a.period_ms:.1f} ms, chunk due {a.budget_ms:.1f} ms after the "
          f"previous one started", flush=True)
    rows_out = []
    for n in counts:
        st0, out, t_zero = dict(fleet.sched.stats), {}, time.perf_counter()
        ts = [threading.Thread(target=robot, args=(i, fleet, provider, a, shapes, t_zero, out)) for i in range(n)]
        [t.start() for t in ts]; [t.join() for t in ts]
        wall = time.perf_counter() - t_zero
        st = fleet.sched.stats
        rows = [r for i in out for r in out[i] if r["chunk"] > 1 and not r["texts"]]
        ms = [r["ms"] for r in rows]
        late = sum(1 for r in rows if r["late_ms"] > 0)
        stalls = sum(1 for r in rows if r["stall_ms"] > 0)
        texts = sum(r["texts"] for i in out for r in out[i])
        calls, turns = st["shared"] - st0.get("shared", 0), st["shared_turns"] - st0.get("shared_turns", 0)
        busy = (st["busy_s"] - st0.get("busy_s", 0.0)) / wall
        row = dict(robots=n, requests=len(rows), p50=S.median(ms), p95=pct(ms, 95), max=max(ms),
                   on_time=100 * (1 - late / len(rows)), stalls=stalls, reasoning_turns=texts, shared_calls=calls,
                   mean_width=turns / calls if calls else 1.0, gpu_busy=100 * busy, chunks_per_s=len(rows) / wall,
                   model_p50=S.median(r["model_ms"] for r in rows), queued_p50=S.median(r["queued_ms"] for r in rows),
                   resident=S.median(r["resident"] for r in rows))
        rows_out.append(row)
        print(f"robots {n}: action request p50 {row['p50']:6.1f} p95 {row['p95']:6.1f} max {row['max']:6.1f} ms (model "
              f"{row['model_p50']:.1f}, between stages {row['queued_p50']:.1f}, {row['resident']:.0f} rows resident) | on time {row['on_time']:5.1f}% stalls {stalls} | reasoning turns {texts} | shared calls "
              f"{calls} (mean width {row['mean_width']:.1f}) | GPU busy {row['gpu_busy']:.0f}% | {row['chunks_per_s']:.1f} chunks/s",
              flush=True)
    est = {k: round(v * 1e3, 1) for k, v in sorted(fleet.sched.est.items())}
    print(f"measured stage times (ms): {est}", flush=True)
    fleet.sched.stop()
    if a.json:
        json.dump(dict(rows=rows_out, stages=est), open(a.json, "w"))
    print("ORA_FLEET_DONE", flush=True)


if __name__ == "__main__":
    main()
