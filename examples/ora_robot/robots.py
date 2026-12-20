"""N virtual robots against an Ora streaming server (the official MsgPack WebSocket protocol, as the official suite
client speaks it), on the clock of a robot that plays 5-step chunks at 30 Hz with one chunk of lookahead, as the
reference station does (measured on its real-time closed loop):
  the observation for chunk k+1 is captured when chunk k starts playing and reaches the model `turnaround` later
  (render, JPEG, transport: ~12 ms); chunk k+1 joins at the boundary, one period after chunk k started;
  underflow: it arrives later than `budget` (340/3 ms) after chunk k started (the executor's lookahead is not ready:
  the station counts it, the robot keeps moving); stall: it arrives after the boundary (the robot waits);
  a chunk that reaches the robot at rest (the first one, one after a stall or a reasoning turn) starts playing
  `startup` later (~37 ms) while the next observation is captured at once;
  after a reasoning turn (text_done) the same frame is sent again, as the official client does.

Observations: recorded streams (--obs FILE ...: MsgPack objects, first {prompt, shapes, decode}, then one
{images: [JPEG bytes per camera], state} per chunk) or, without --obs, drawn frames that change every chunk.

usage: robots.py --url ws://127.0.0.1:23171 [--url ...] --clients N [--obs FILE ...] --chunks 120 --out DIR
       [--stagger 1.0] [--period-ms 166.667] [--budget-ms 113.333] [--turnaround-ms 12] [--startup-ms 37]
       (client i uses url i % len(urls), stream i % len(obs))"""
import argparse, asyncio, json, math, statistics as S, time, uuid
from pathlib import Path
import msgpack
import websockets


PROMPTS = ("turn the mug right side up", "put exactly 1 object in the box", "hand the item to the other side")


def load(path):
    u = msgpack.Unpacker(open(path, "rb"), raw=False, max_buffer_size=1 << 31)
    head = next(u)
    return head, list(u)


def drawn(i, hello, chunks):
    """A stream of drawn frames (blocks of random colours, new every chunk) for robot i."""
    import io

    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(i)
    shapes = [tuple(s) for s in hello["camera_shapes"]]
    state = np.zeros(hello["state_dim"], np.float32)
    if len(state) == 20:
        state[[3, 7, 13, 17]] = 1.0            # two end effectors: identity rotations
    frames = []
    for k in range(chunks):
        images = []
        for h, w, _ in shapes:
            a = np.kron(rng.integers(0, 256, (h // 30 + 1, w // 30 + 1, 3), dtype=np.uint8),
                        np.ones((30, 30, 1), np.uint8))[:h, :w]
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, "JPEG", quality=85)
            images.append(buf.getvalue())
        x = (state + np.float32(0.002 * k)).astype("<f4")          # the protocol's ndarray encoding
        frames.append({"images": images,
                       "state": {"__ndarray__": True, "data": x.tobytes(), "dtype": "<f4", "shape": [len(x)]}})
    return {"prompt": PROMPTS[i % len(PROMPTS)], "shapes": [list(s) for s in shapes], "decode": {}}, frames


async def robot(i, url, head, frames, a, t_zero, out):
    await asyncio.sleep(i * a.stagger)
    period, budget, turn = a.period_ms / 1e3, a.budget_ms / 1e3, a.turnaround_ms / 1e3
    startup = a.startup_ms / 1e3
    rows = []
    end = "chunk_budget"
    try:
        await _episode(i, url, head, frames, a, t_zero, rows, period, budget, turn, startup)
    except websockets.ConnectionClosedOK:      # the server ends a finished task's session ("task complete")
        end = "task_done"
    except RuntimeError as e:
        end = str(e)
    reasoning = sum(1 for r in rows for p in r["parts"] if p[0] == "text")
    out[i] = dict(client=i, url=url, end=end, reasoning=reasoning, rows=rows)


async def _episode(i, url, head, frames, a, t_zero, rows, period, budget, turn, startup):
    start_prev, seq = None, 0
    async with websockets.connect(url, max_size=None, open_timeout=120, ping_timeout=120) as ws:
        hello = msgpack.unpackb(await ws.recv(), raw=False)
        sid = uuid.uuid4().hex
        mpk = lambda kind, **p: ws.send(msgpack.packb({"protocol_version": 6, "type": kind, "session_id": sid, **p},
                                                      use_bin_type=True))
        await mpk("start_episode", prompt=head["prompt"], robot_id=f"vr{i}", action_space_id=hello["action_space_id"],
                  camera_shapes=head["shapes"], debug_fields=True, seed=10000 + i)
        for k in range(min(a.chunks, len(frames))):
            c = frames[k]
            t_req = time.perf_counter()
            parts, done = [], False       # per request of this chunk: (kind, ms)
            while not done:
                t_send = time.perf_counter()
                await mpk("observation", images=c["images"], observation_seq=seq, capture_time_ns=time.time_ns(),
                          deadline_budget_ms=2000.0, image_encoding="jpeg", state=c["state"], manual=True,
                          **head["decode"])
                seq += 1
                while True:
                    m = msgpack.unpackb(await asyncio.wait_for(ws.recv(), 120), raw=False)
                    t = m.get("type")
                    if t == "action_chunk":
                        parts.append(("action", (time.perf_counter() - t_send) * 1e3)); done = True
                        break
                    if t == "text_done":
                        parts.append(("text", (time.perf_counter() - t_send) * 1e3))
                        break
                    if t == "observation_status" and m.get("status") in ("rejected", "stale"):
                        if m.get("status") == "rejected":
                            raise websockets.ConnectionClosedOK(None, None)
                        break
                    if t == "error":
                        raise RuntimeError("error: " + str(m)[:200])
            arrive = time.perf_counter()
            rest = start_prev is None or arrive > start_prev + period      # no chunk is playing
            if start_prev is None:
                late, stall = 0.0, 0.0
            else:
                late = max(0.0, arrive - (start_prev + budget))            # the lookahead was not ready
                stall = max(0.0, arrive - (start_prev + period))           # the robot waited
            start = arrive + startup if rest else start_prev + period
            rows.append(dict(chunk=k, t=t_req - t_zero, ms=(arrive - t_req) * 1e3, parts=parts, late_ms=late * 1e3,
                             stall_ms=stall * 1e3))
            start_prev = start
            # the next observation is captured as this chunk starts (at once by a robot at rest) and reaches the
            # model `turn` later
            await asyncio.sleep(max(0.0, (arrive if rest else start) + turn - time.perf_counter()))
        try:
            await mpk("close_episode")
        except Exception:
            pass


def pct(x, p):
    a = sorted(x); return a[max(0, math.ceil(len(a) * p / 100) - 1)] if a else float("nan")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", action="append", required=True)
    ap.add_argument("--clients", type=int, default=1)
    ap.add_argument("--obs", nargs="*", default=[], help="recorded streams (default: drawn frames)")
    ap.add_argument("--chunks", type=int, default=120)
    ap.add_argument("--stagger", type=float, default=2.0)
    ap.add_argument("--period-ms", type=float, default=1000 * 5 / 30)
    ap.add_argument("--budget-ms", type=float, default=340 / 3)
    ap.add_argument("--turnaround-ms", type=float, default=12.0)
    ap.add_argument("--startup-ms", type=float, default=37.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    streams = [load(p) for p in a.obs]
    if not streams:                            # drawn before the clock starts: drawing would hold the event loop
        async with websockets.connect(a.url[0], max_size=None, open_timeout=120) as ws:
            hello = msgpack.unpackb(await ws.recv(), raw=False)
        streams = [drawn(i, hello, a.chunks) for i in range(a.clients)]
    out, t_zero = {}, time.perf_counter()
    await asyncio.gather(*(robot(i, a.url[i % len(a.url)], *streams[i % len(streams)], a, t_zero, out)
                           for i in range(a.clients)))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump([out[i] for i in sorted(out)], open(Path(a.out) / f"robots_{a.clients}.json", "w"))
    rows = [r for o in out.values() for r in o["rows"]]
    foll = [r for r in rows if r["chunk"] > 0]
    act = [p[1] for r in foll for p in r["parts"] if p[0] == "action" and len(r["parts"]) == 1]
    think = [r["ms"] for r in foll if len(r["parts"]) > 1]
    late = [r for r in foll if r["late_ms"] > 0]
    plain = [r for r in foll if len(r["parts"]) == 1]          # a chunk with reasoning is late with any server
    plain_ok = 100 * (1 - sum(1 for r in plain if r["late_ms"] > 0) / max(1, len(plain)))
    stall = [r for r in foll if r["stall_ms"] > 0]
    stalled = sum(r["stall_ms"] for r in stall) / 1e3
    print(f"clients {a.clients}: chunks {len(rows)} | action request p50 {S.median(act):.1f} p95 {pct(act, 95):.1f} "
          f"p99 {pct(act, 99):.1f} max {max(act):.1f} | chunk with reasoning n={len(think)} "
          f"p50 {S.median(think) if think else float('nan'):.1f} p90 {pct(think, 90):.1f} | "
          f"on time {100 * (1 - len(late) / max(1, len(foll))):.1f}% (underflows {len(late)}; without the "
          f"reasoning chunks {plain_ok:.1f}%) | "
          f"stalls {len(stall)} ({stalled:.2f} s, worst {max([r['stall_ms'] for r in stall], default=0):.0f} ms) | "
          f"ends {sorted(set(o['end'] for o in out.values()))}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
