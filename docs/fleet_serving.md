# Fleet serving — several clients on one model (draft contract)

**Status: draft for review.** It states what a model provider declares and what Nexus owns when several clients
(robots, simulators, batch jobs) share one resident model. The scheduling half exists as a reference implementation
(`flashrt_nexus/stage_scheduler.py`, `flashrt_nexus/robot_clock.py`, `docs/robot_fleet.md`) and runs one model on one
card class; the provider half below is still spread over an example backend. Nothing here changes `core/`, `host/` or
the model-runtime face.

## Where it sits

The [execution service](execution_service.md) is single-consumer: "Multi-robot fairness, placement, dynamic batching
and preemptive cancellation are not implemented by this adapter." This contract is that step. In the terms of the
[adaptation map](adaptation_map.md):

| Piece | Extension point | Single consumer today | With several clients |
|---|---|---|---|
| model work | producer / provider | `execute(inputs)`: one opaque call per request | declared **stages** with boundaries between them, some of them **shared** across sessions |
| per-client state | producer regions, capsules | one resident session | one **session** per client; bind, snapshot, restore |
| when work runs | scheduler | one request at a time | a policy over stages: deadlines, fairness, sharing |
| what the client does next | mode | `action_chunk` on the robot host | the same mode runs remotely: the server keeps a **clock** of it |
| who gets in, and where | (none) | one lease | **admission** from measured stage times; placement over GPUs |
| wire format | transport / application | `execution_http` | unchanged per transport; one lease per session |

The provider owns preprocessing, numerics, kernels and graphs for its model on its hardware. Nexus owns sessions'
lifecycle, order, deadlines, admission and placement. Nexus never learns a kernel or a tensor layout; the provider
never learns a deadline or another client's timing.

## What the provider declares

The worker provider (`describe / execute / reset / close`) grows three declarations. Costs are **not** declared:
Nexus measures every stage as it runs, so the same provider on another card is the same contract with other numbers.

```python
class FleetProvider(Protocol):
    def describe(self) -> dict: ...
    #   "stages":   {name: {"shared": (2, 3, 4) | None,   # widths one call can serve, or not shareable
    #                       "exact": bool}}               # a shared call gives each session the bits of its own call
    #   "requests": {kind: [stage, ...]}                  # the stages of a request, in order (for forecasts)
    #   "sessions": int                                   # how many it can hold
    def open_session(self, seed: int | None) -> Session: ...      # a client's state, parked
    def bind(self, session: Session) -> None: ...                 # the model now runs on this session
    def reset(self, session: Session, seed: int | None) -> None: ...
    def snapshot(self) -> Capsule: ...                            # of the bound session, at a stage boundary
    def restore(self, capsule: Capsule) -> None: ...
    def run(self, stage: str, inputs=None): ...                   # one stage on the bound session
    def run_shared(self, stage: str, sessions: Sequence[Session]) -> Sequence: ...   # one call, a result per session
    def close(self) -> None: ...
```

- **Stage.** Model work between two points where every session's state is consistent: there Nexus may bind another
  session, snapshot, cancel, or run someone else's stage. A request is a few stages; a step that returns to the host
  (routing, accept / reject) ends a stage. This is the face's stage (GRAPH or OPAQUE) seen from Python.
- **Session.** Everything that makes the next stage's result depend on the client's past: recurrent / KV state,
  sampling state and random stream, a prompt bound into the graphs. A stateless model still has sessions (its
  prompt). `bind` is a stage boundary operation; its cost is measured like a stage.
- **Shared stage.** One call that serves several sessions (rows of one decode step, a batched denoise). The provider
  says which widths exist and whether the result is exact. Nexus decides whether sharing pays.
- **Obligations.** (1) Isolation: sessions advanced stage by stage in any order equal their solo runs — bit for bit
  when the model's sampling is seeded per session; the provider ships that test. (2) A failed stage leaves the
  session marked unusable until `reset`, never half-advanced and silently reusable. (3) No policy: no waiting, no
  batching window, no deadline inside the provider.

## What Nexus owns

- **Scheduler** (`StageScheduler`: mechanism; a policy object decides). A request is a turn that yields its stages;
  between stages the policy picks. `DeadlinePolicy` serves robots (earliest deadline first, reasoning one stage at a
  time, idle work last); a lock-step policy serves rollouts; a third can mix them by priority.
- **Client clock.** A remote client runs a mode Nexus cannot see; the server keeps its clock instead: when the next
  request arrives and when its result is due. `robot_clock` is the clock of a chunk-playing robot (period, lookahead,
  turnaround, startup from rest), with its parameters per client and measured where they can be. A simulator in lock
  step and a batch job are other clocks (no deadline; no prediction).
- **Admission and placement.** Capacity follows from the measured table: a client costs its requests' stage times
  per period, less what sharing saves. A client is admitted when the forecast keeps every admitted deadline; else it
  is refused or placed on another GPU. Sessions move between GPUs as capsules, at a stage boundary.
- **Transport.** Per protocol (the model's own streaming protocol, `execution_http`, in-process): it maps wire
  messages to requests and sessions to leases, and owns no model lifetime.

## Two providers, measured

The same scheduler code; only the tables differ.

**Ora 9B on RTX PRO 6000 Blackwell Server Edition** (stateful, reasons in text; requests every 167 ms, due in 100 ms):

| Stage | Alone | Shared | Notes |
|---|---|---|---|
| `observe` (3 cameras, ~920 rows of prefill) | 33 ms | not shareable | compute-bound |
| `act` (4 action tokens) | 16.5 ms | 18.8 / 20.7 / 22.9 ms for 2 / 3 / 4 | exact up to 4 |
| `round` (one verify round of a reasoning turn) | 8 ms | not shared | |
| bind | 0.4 ms | | state copied in and out |

A third of a request can be shared, and the first session of a shared call waits for the other's `observe` (85 ms or
more). Two robots never need it; three sit at the capacity edge with it (163 of 167 ms without).

**pi0.5 on A800-SXM4-80GB** (stateless, 2 cameras, chunk of 10; one stage is the whole request):

| Sessions in one call | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| per call | 32.7 ms | 47.7 ms | 78.8 ms | 137.3 ms | 253.0 ms |
| per request | 32.7 ms | 23.8 ms | 19.7 ms | 17.2 ms | 15.8 ms |

The whole request can be shared and sharing doubles the card's throughput, at a latency that grows with the width.
Two requests that arrive together are both served in 48 ms shared, 33 and 65 ms one after another. With requests
every 0.5 s a card holds about fifteen robots one at a time and about thirty in wide calls. A pipeline exists per
width here, so the provider declares the widths it has built.

## Lowering to the model-runtime face

The Python protocol is the reference form. Its terms are the face's: stages are `stages[]` (GRAPH where captured,
OPAQUE for host steps); a session is a live set of the declared `regions[]`, `bind` is `cap_restore_into` / a SWAP of
those windows, a capsule is a capsule. What the face does not carry yet, and a lowered version needs: shared stages
that address several live sets, model state for runtimes that mix GRAPH and OPAQUE stages, and a scheduler helper
under `nexus/schedulers/` that takes deadlines.

## Open points

- **Fixed widths.** When a shared pipeline exists per width, groups must be padded or the provider must hold several
  pipelines; whether pipelines of different widths share one set of weights is the provider's concern and its memory
  cost should be visible in `describe()`.
- **Binding a stateless model.** A prompt bound into graphs makes `bind` a prompt switch; its cost belongs in the
  table.
- **Clock parameters.** Declared by the client at session open, or measured by the server, or both.
- **More than one GPU.** One scheduler per GPU and a placer above it; migration by capsule.
- **Rollouts.** The lock-step clock and policy for training-time sampling with the same providers.
