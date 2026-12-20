# pi0.5 fleet: several robots on one pi0.5 provider

The second provider behind [`docs/fleet_serving.md`](../../docs/fleet_serving.md): FlashRT's pi0.5 frontend on an
A800, served through the same `flashrt_nexus.fleet`, stage scheduler, deadline policy and client clock as the Ora
example, on another model class (stateless, the whole request is one stage) and another card.

- `provider.py`: `Pi05Provider`. Sessions are noise streams; `infer` is declared shared (one batched pipeline per
  width, a group padded to the next one), not exact; the provider measures its pipelines and seeds the estimates.
- `run.py`: N virtual robots in process (no network) on the clock of a chunk-playing robot.

```bash
PYTHONPATH=<FlashRT>:<FlashRT-Nexus> python examples/pi05_fleet/run.py --checkpoint <pi05-checkpoint> \
  --robots 8,16,24 --period-ms 500 --budget-ms 340 --widths 2,4,8 --check
```

One A800-SXM4-80GB, 2 cameras, chunk of 10, a request every 500 ms and the next chunk due 340 ms after the previous
one started; request latency (median) and chunks on time:

| Robots | Without sharing | With sharing |
|---|---|---|
| 8 | 33 ms, 100 % | 33 ms, 100 % |
| 12 | 33 ms, 100 % | 33 ms, 100 % |
| 16 | 502 ms, 26 % | 50 ms, 100 % |
| 20 | 647 ms, 9 % | 85 ms, 100 % |
| 24 | 780 ms, 7 % | 197 ms, 100 % |
| 28 | 907 ms, 6 % | 204 ms, 100 % |

Without sharing the card holds fifteen robots (16 x 32.4 ms is more than the period). With it the policy shares only
when requests wait together and widens the calls with the load (mean width 2.0 at 16 robots, 2.5 at 20, 6.9 at 28).
`--check` compares sessions served in shared calls with the same sessions served alone: the noise stream is the
session's, the batched pipeline's numerics are not the single one's (lowest cosine 0.9993).
