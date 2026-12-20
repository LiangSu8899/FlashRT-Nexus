# Fleet serving — several clients on one model

What a model provider declares and what Nexus owns when several clients (robots, simulators, batch jobs) share one
resident model. Reference implementation in Python: `flashrt_nexus/fleet.py` over `flashrt_nexus/stage_scheduler.py`
and `flashrt_nexus/robot_clock.py`. Two providers run through it unchanged: Ora 9B on SM120 cards
(`examples/ora_robot`, behind the official Ora streaming server) and pi0.5 on an A800 (`examples/pi05_fleet`).
Nothing here changes `core/`, `host/` or the model-runtime face.

## Where it sits

The [execution service](execution_service.md) is single-consumer: "Multi-robot fairness, placement, dynamic batching
and preemptive cancellation are not implemented by this adapter." This contract is that step. In the terms of the
[adaptation map](adaptation_map.md):

| Piece | Extension point | Single consumer | With several clients |
|---|---|---|---|
| model work | producer / provider | `execute(inputs)`: one opaque call per request | declared **stages** with boundaries between them, some of them **shared** across sessions |
| per-client state | producer regions, capsules | one resident session | one **session** per client: bind, snapshot, restore |
| when work runs | scheduler | one request at a time | a policy over stages: deadlines, fairness, sharing |
| what the client does next | mode | `action_chunk` on the robot host | the same mode runs remotely: the server keeps a **clock** of it |
| who gets in, and where | (none) | one lease | a **lease** per client; admission and placement (open, below) |
| wire format | transport / application | `execution_http` | unchanged per transport |

The provider owns preprocessing, numerics, kernels and graphs for its model on its hardware. Nexus owns sessions'
lifecycle, order, deadlines and the clients' clocks. Nexus never learns a kernel or a tensor layout; the provider
never learns a deadline or another client's timing.

## Layers

| Layer | Knows | Does not know |
|---|---|---|
| provider (`FleetProvider`) | its stages, which of them sessions can share, a session's state, what a request is in the model's terms | deadlines, clients, protocols |
| `StageScheduler` + policy | turns, stages, deadlines, expected arrivals, measured stage times | models, protocols |
| `ChunkClock` | when a chunk-playing client asks next and when its chunk is due | models, the scheduler |
| `Fleet`, `Lease` | which client holds which session, its clock, where its phase goes | what a stage computes, wire formats |
| placement (`flashrt_nexus/placement.py`) | what every worker reports about itself, a new client's clock | requests, sessions, models |
| adapter (an example, a transport) | the protocol | kernels |

## What the provider declares

```python
class FleetProvider(Protocol):
    def describe(self) -> dict: ...
    #   "stages":    {name: {"shared": (2, 3, 4),     # group sizes one call can serve; absent: not shareable
    #                        "exact": True,           # a shared call gives each session the bits of its own call
    #                        "after": "observe"}}     # the stage right before it
    #   "request":   ("observe", "act")               # the stages of a deadline request, in order
    #   "estimates": {"observe": 0.034, "actx2": 0.019, ...}   # optional first values in seconds
    def open_session(self, seed) -> Session: ...      # a client's state, parked
    def bind(self, session) -> None: ...              # the unshared stages now run on this session
    def reset(self, session, seed) -> None: ...       # a new episode on the bound session
    def snapshot(self) -> Capsule: ...                # of the bound session, at a stage boundary
    def restore(self, capsule) -> None: ...
    def run_shared(self, stage, sessions) -> Sequence: ...   # one call, a result per session
    def close(self) -> None: ...
```

- **Stage.** Model work between two points where every session's state is consistent: there Nexus may bind another
  session, snapshot, cancel, or run someone else's stage. A step that returns to the host (routing, accept / reject)
  ends a stage. This is the face's stage seen from Python.
- **Request.** A turn: a generator that runs one stage per step and yields the next (`Fleet.unit(name)`). The
  provider writes it, because which stage follows is the model's business (a route decides between acting and
  reasoning); it reports what the client should hear through `emit(kind, **fields)` in the model's terms, and the
  adapter turns that into its protocol. A shared stage resumes the turn with its result.
- **Session.** Everything that makes the next stage's result depend on the client's past: recurrent / KV state,
  sampling state and random stream, a prompt bound into the graphs. A stateless model still has sessions (its noise
  stream, its prompt).
- **Costs are not declared.** The scheduler measures every stage as it runs, per group size for shared stages.
  The same provider on another card is the same contract with other numbers; `estimates` only seed the first calls.
- **Obligations.** (1) Isolation: sessions advanced stage by stage in any order equal their solo runs, bit for bit
  when `exact` and sampling is seeded per session; the provider ships that test. (2) No policy: no waiting, no
  batching window, no deadline inside the provider. (3) What it cannot share at a width, it does not declare.

## What Nexus owns

- **Scheduler** (`StageScheduler` mechanism, a policy object decides; `docs/robot_fleet.md`). `DeadlinePolicy`:
  earliest deadline first, reasoning one stage at a time, idle work last. Sharing follows the measured times only:
  turns that wait at the same shared stage run together, as many as their deadlines allow; a turn waits for another
  that is one stage short when that keeps it on time and either saves the other's deadline, or takes less time in
  total, or the server is loaded.
- **Client clock** (`ChunkClock`, one per lease). A remote client runs a mode Nexus cannot see; the server keeps its
  clock: when the next request arrives, when its chunk is due, what a chunk delivered to a client at rest does to
  its phase. Period and budget are the client's own; turnaround and startup are measured per client.
- **Lease.** A client's hold on a session: class and deadline of its requests from its clock, the hold of a chunk
  that has no deadline, failure state (a session whose stage or rollback failed refuses requests until reset), and
  the slot's return once the worker is done with it.
- **Admission and placement** (`placement.py`; next section). Whether a new client is taken at all and by which
  worker, from the figures the worker's scheduler already runs on.
- **Transport.** Per protocol; it maps wire messages to requests and owns no model lifetime.

## Two providers, measured

The scheduler, the policy and the clock are the same code for both.

### Ora 9B, RTX PRO 6000 Blackwell Server Edition (`examples/ora_robot`)

Stateful, reasons in text; a request every 167 ms, due 100 ms after it arrives.

| Stage | Alone | Shared | |
|---|---|---|---|
| `observe` (3 cameras, ~920 rows of prefill) | 33 ms | not shareable | compute-bound |
| `act` (4 action tokens) | 16.5 ms | 18.8 / 20.7 / 22.9 ms for 2 / 3 / 4 | exact |
| `round` (one verify round of reasoning) | 8 ms | | |
| bind | 0.4 ms | | state copied in and out |

A third of a request can be shared, and the first session of a shared call waits for the other's `observe`: with
these numbers waiting never takes less time in total, so two robots are simply served one after the other (56 ms
each) and sharing appears only under load (three robots: the capacity edge of this card). Results: `robot_fleet.md`.

### pi0.5, A800-SXM4-80GB (`examples/pi05_fleet`)

Stateless, 2 cameras, chunk of 10; one stage, `infer`, is the whole request, after a free `stage` step that binds the
request's observation to its session. One batched pipeline per width (2, 4, 8); a group runs in the next width.

| Sessions in one call | 1 | 2 | 3-4 | 5-8 |
|---|---|---|---|---|
| per call | 32.4 ms | 47.3 ms | 78.0 ms | 136.0 ms |

Virtual robots in process (a request every 500 ms, the next chunk due 340 ms after the previous one started),
40 chunks each:

| Robots | Without sharing | With sharing |
|---|---|---|
| 8 | 32.6 ms, all on time, GPU busy 51 % | 33.1 ms, all on time (no call was shared) |
| 12 | 32.6 ms (p95 43), all on time, 74 % | 32.9 ms (p95 47), all on time |
| 16 | 502 ms, 26 % on time, 93 % | 49.5 ms (p95 70), all on time; a quarter of the requests in calls of 2 |
| 24 | 780 ms, 7 % on time, 96 % | 197 ms (p95 266), all on time; 92 % of the requests shared, mean width 6 |

One card holds fifteen robots one at a time (16 x 32.4 ms is more than the period); with sharing 24 are on time and
the policy widens the calls only as the load asks for it. A shared call is not exact here (the batched pipeline's
numerics differ from the single one's: lowest cosine 0.9993 against the same request alone), so the provider
declares `exact: False`.

## What the second provider needed

Bringing pi0.5 in changed nothing in the scheduler's mechanism or the clock. It needed, all model-agnostic:

- **A first step before a shared stage.** A turn's first stage runs when the turn starts; a request whose whole
  work is one shared call therefore begins with a free step (`stage`) and yields the shared stage.
- **Width by deadline.** Ora's shared calls grow by 2 ms per session; pi0.5's by tens. The policy now takes as many
  waiting turns as keep every deadline among them.
- **Sharing when it takes less time in total.** For Ora waiting for another session's observation never does; for
  pi0.5 two requests together (2 x 47 ms) beat one after the other (32 + 65 ms). One rule, decided by the measured
  table.
- **Estimates per group size**, seeded by the provider (it measures its pipelines when it builds them).

Found on the provider side: FlashRT builds one batched pi0.5 pipeline per width, each with its own copy of the
weights (8 GiB per width here), and the batched pipeline is not exact against the single one.

## Several cards: admission and placement

(The guide to using this, with the settings and every measurement: [fleet_admission.md](fleet_admission.md). This
section is the design.)

One fleet is one model on one card, served by one thread. Several cards are several workers, a process each (a
model's thread holds its interpreter between kernel launches, so two models in one process slow each other). A
client is placed on a worker when its episode opens and its requests go to that worker from then on: placement is a
step of the control plane and has no data path.

**What a worker reports** (`Fleet.state()`, plain data): the stages of a request, the stage times its scheduler
measured, the widths its shared stages run at, the stages that follow an answer (`describe()["idle"]`), its
clients' clocks and the sessions it has left. **What a client says**: its period and how long after a request its
answer is due (`Demand`).

**The test** (`fits`) has no figures of its own:

| | |
|---|---|
| cost | one request up to its answer: its stages alone, the last one up to where the answer went out |
| busy | the worker's time for one request of each client, with the stages that follow an answer. Sharing counts only when every stage of a request is shared; a shared stage behind an unshared one is shared when turns happen to meet, and admission keeps them apart instead |
| load | busy per period |
| wait | what a request may find in its way: nothing for a client alone; one stage that cannot be interrupted when the clients have one period (the fleet places their phases apart); every other client's request otherwise |

A client fits when the worker has a session left, the load stays within `load_max` (0.8: the rest absorbs
reasoning turns and stages that ran long) and cost + wait is within what is due, for every client of the worker.
`place` picks among the workers that fit: `spread` the one left with the lowest load, `pack` the highest, which
keeps cards empty for clients that need one to themselves. No worker fits: the caller refuses the client or queues
it.

Two figures had to be right before the test was:

- **A seeded estimate.** The provider seeds the stage times (first values from some card) and the scheduler moves
  them toward what it measures, a fifth of the way per request. After a worker's first ten requests the seed was
  still a tenth of the estimate: 71.4 ms for a stage that takes 75.1 ms on this card, and a robot was admitted on
  it. A worker therefore reports how often it measured each stage, and a front waits until its figures are its own
  (`settled`: every stage of a request measured 20 times). The estimator itself stays as it is: replacing a seed by
  the first measurement changed what the scheduler decides around rarely run stages, and on an RTX 5090 two robots
  then met in one phase for a few chunks in two runs of five (none in seven with the moving estimate).
- **The answer, not the stage.** Ora's action stage goes on for 5 ms after the action is out (25.9 ms against
  20.9 ms: the rows that close the turn). The client waits for the first figure, the worker is busy for the second;
  a turn marks the moment (`Fleet.answered()`) and the scheduler keeps it as `"<stage>:answer"`.

**Measured** (`examples/ora_robot/cards.py`: a worker process per card, a front that admits and places, drawn-frame
robots on the station's clock; Ora on 8 x A800, three 450x600 cameras, a request alone 98 ms to its answer by the
workers' own figures):

| Robots asked | Admission | Placed | Action request p50 | On time |
|---|---|---|---|---|
| 10 at the station's clock (166.7 ms period, answer due in 101.3 ms) | on, spread | 8, one per card; 2 refused | 96.8 - 97.5 ms (p95 98 - 100) | 99.8 % of 432 |
| 18 at half rate (333.3 ms, due in 214.7 ms) | on, spread | 16, two per card; 2 refused | 97 - 116 ms (p95 117 - 155) | 100 % of 560 |
| 20 at half rate | off: dealt out in turn | three on four cards, two on four | three per card: 97 - 192 ms (p95 184 - 211); two per card as above | three per card 98.6 % (6 of 420 late); two per card 100 % |
| 4 at the station's clock + 9 at half rate | on, pack | 12: the station robots alone on four cards, the others in pairs; 1 refused | 97.1 - 97.4 ms; pairs 97 - 109 ms | 100 % of 420 |

A card carries one robot at the station's clock (a second one does not fit in the period: 8 % on time measured on
one card) or two at half rate. A third at half rate loads the card to 0.93 and most of its chunks are still on time,
but not all: the load bound is what refuses it. Cards do not disturb each other: eight workers at once measure the
stage times of one. The test against 16 forced configurations, the other placement policy, a slower mode of the
model and long episodes: [fleet_admission.md](fleet_admission.md).

What the figures do not show is the request's length. Ora's observation stage grows with the rows the session keeps
(94.1 ms at 1028 resident rows, 96.8 ms at 2884), so a worker's estimate follows its clients' episodes.

## Lowering to the model-runtime face

The Python protocol is the reference form. Its terms are the face's: stages are `stages[]` (GRAPH where captured,
OPAQUE for host steps); a session is a live set of the declared `regions[]`, `bind` is `cap_restore_into` / a SWAP of
those windows, a capsule is a capsule. What the face does not carry yet, and a lowered version needs: shared stages
that address several live sets, model state for runtimes that mix GRAPH and OPAQUE stages, and a scheduler helper
under `nexus/schedulers/` that takes deadlines.

## Open points

- **Moving a session.** Placement happens once, when the episode opens. A worker whose estimates drift past what
  its clients were admitted on (longer contexts, more reasoning) should hand a session to another worker as a
  capsule at a stage boundary; so should a card that is drained.
- **An upper figure for stages that vary.** A moving estimate is a typical time. What may start right before an
  expected request (a call on the worker, the observation of a client at rest) should be judged by how long such a
  stage can take; today the seeded values lean that way only by accident.
- **The front.** The example's front starts its workers as local processes and talks to them over pipes; the same
  three messages (state, place, start) over a network make it a front for several machines.
- **Clients with different periods.** A lease has its own clock, but the phase of a chunk without a deadline is
  placed as if the others had the same period, and admission counts a whole request of every other client as wait.
- **Rollouts.** A lock-step clock and policy for training-time sampling with the same providers.
- **Provider memory.** What a declared width costs in memory should be visible in `describe()`.
