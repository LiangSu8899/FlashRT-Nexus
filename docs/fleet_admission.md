# Many robots, on time: admission and placement

A robot that plays action chunks asks for its next chunk on a clock. An answer that comes late leaves the robot
without actions, and it waits. A server built for chat takes every client that connects and gets slower for all of
them; with robots that means every robot is late at once.

Nexus takes the other position: **a robot is served on time, or it is told at the door that it cannot be.** Three
decisions, all made from figures the server measures on itself:

| Decision | The question | In the code |
|---|---|---|
| **Admission** | Can this robot be served on time without making the robots already here late? | `fits()` |
| **Placement** | Which card takes it? | `place()` |
| **Refusal** | No card can. Say so now, not after the robot is late. | `place()` returns `None`, `why_not()` says why |

Nobody fills in a capacity table ("3 robots per GPU"). What a card carries follows from what one request costs on
that card and how often each robot asks, so it changes by itself with the card, the model and the robot's rate.

This page is the guide: what the decisions are, how to run them, what every setting does, what was measured. The
contract between a model and the fleet (stages, sessions, shared stages) is in
[fleet_serving.md](fleet_serving.md); the scheduler inside one card is in [robot_fleet.md](robot_fleet.md).

## What it does, measured

**One RTX PRO 6000, the same robots against three servers.** Virtual robots on the reference station's clock that
speak the official wire protocol (`examples/ora_robot/robots.py`: a request every 166.7 ms, drawn frames, 100 chunks
per robot, two runs, Hugging Face Jobs). Time from request to action (median), the share of chunks that were on
time, and the chunks before which the robot stood still (stalls). A chunk the robot thinks before counts as late
for every server: that is the 1 % the fleet misses.

| Robots | Nexus fleet + FlashRT native: one server | Official TensorRT-LLM: a server process per robot | Official SGLang, fast profile: one engine |
|---|---|---|---|
| 1 | **55 ms, 99 % on time**, 1 stall | 89 ms, 98 - 99 %, 1 - 2 stalls | 127 - 129 ms, 1 %, 0 stalls |
| 2 | **55 ms, 99.5 %**, 1 stall | 180 - 194 ms, 4 %, 123 - 158 stalls | 183 - 186 ms, 1 %, 97 - 99 stalls |
| 3 | **57 - 68 ms, 99 %**, 3 stalls | 194 - 283 ms, 3 - 6 %, 169 - 282 stalls | 235 - 236 ms, 0.5 %, 278 - 281 stalls |
| 4 | 117 - 119 ms, 44 - 50 %, 84 - 111 stalls | | 292 - 293 ms, 0.4 %, 383 - 384 stalls |

The official servers take every robot they have a slot for. TensorRT-LLM serves one robot on time and from the
second on every robot is late; SGLang's answer takes longer than the station's 101 ms with a single robot. The
fleet serves three on time from one model; the fourth is one too many for the card, for any server. With admission
in front (`cards.py`, the same card): four robots ask, two are admitted and run **100 % on time at 52 ms**, two are
refused at the door. Admission stops at two because it does not count on robots sharing an action turn: unshared,
three requests are 1.02 of the period. They do share, and three run 99 % on time in these tests (91 to 94 % with real
stations, measured earlier); `--load-max 1.05` lets the third in for whoever accepts that.

What is different, side by side:

| | Official TensorRT-LLM | Official SGLang | Nexus fleet |
|---|---|---|---|
| How many robots a card takes | set by hand: server processes per GPU (`--trt-per-gpu`) | set by hand: clients per engine (`--max-clients`) | computed from the stage times the card measured and each robot's clock |
| One robot more than the card can serve | taken; every robot is late | taken; every robot is late | refused, with the reason; the robots already there stay on time |
| Robots with different clocks on one card | the server does not know their clocks | the server does not know their clocks | each is admitted on its own clock |
| Several cards | robots dealt to the processes | robots dealt to the engines | placed on the card where they fit (`spread` / `pack`) |
| A100 / A800 | not supported | not supported | supported (FlashRT's SM 8.0 path) |

**Eight A800s** (Ora on FlashRT's SM 8.0 path, 97 ms per request; drawn-frame robots, 40 - 60 chunks each). The
official stack does not run on these cards (it lists Hopper and Blackwell), so the comparison is the same serving
code with admission switched off.

| Robots that ask | Admission | What happens | Request to action, median | On time |
|---|---|---|---|---|
| 10 on the station's clock | on | 8 placed, one per card; 2 refused | 97 ms | 99.8 % of 432 |
| 18 at half rate | on | 16 placed, two per card; 2 refused | 97 - 116 ms | 100 % of 560 |
| 20 at half rate | **off** | all taken: three on four of the cards | on those cards 97 - 192 ms | on those cards 98.6 %; the others 100 % |
| 4 on the station's clock + 9 at half rate | on, `pack` | 12 placed (station robots alone, the others in pairs); 1 refused | 97 ms; pairs 97 - 109 ms | 100 % of 420 |
| 6 at half rate, then 6 on the station's clock | on, `spread` | 8 placed; 4 refused (the half-rate robots took six cards) | 97 ms | 100 % of 280 |
| the same 12 | on, `pack` | 11 placed (the half-rate robots share three cards); 1 refused | 97 - 109 ms | 100 % of 385 |
| 10 on the station's clock, the model's exact (slower) mode | on | none placed: "an answer may take 114 ms, due in 101 ms" | | |
| 18 at half rate, the exact mode | on | 16 placed; 2 refused | 115 - 186 ms | 100 % of 592 |

The last two rows are the same front and the same robots with a slower model: nothing was reconfigured, the workers
measured longer stages and the answers changed.

**Long episodes.** Ora keeps the frame of every reasoning turn in its context, and a request gets longer with it: on
an A800, 97 ms at 2.9 K rows of context and 108 ms at 12 K. Over 300 chunks the robots on the station's clock
(due in 101 ms) were admitted on the first figure and late on the second: 41 % of their chunks on time, none
stalled; the half-rate robots stayed at 100 % (3408 requests in all). Admission decides when the episode opens and
a robot does not move later: see Limits.

## The words

- **A robot's clock.** Two numbers the robot states when it connects: its `period` (it asks once per period) and
  `due` (its answer must be there this long after the request). The reference station plays 5 steps per chunk at
  30 Hz: a request every 166.7 ms, the next chunk due 113.3 ms after the previous one started, of which 12 ms are
  capture and transport, so the answer is due 101.3 ms after the request reaches the server.
- **Late, stall.** An answer after `due` is *late*: the robot's lookahead was not ready (the station counts it, the
  robot keeps moving on what it has). An answer after the previous chunk has ended is a *stall*: the robot stands.
- **Request.** The stages the model runs for one answer, in order (Ora: `observe`, then `act`), each with the time
  the scheduler measured for it on this card.
- **Worker.** One model on one card with its scheduler, in a process of its own. The requests of the robots on a
  worker run one stage at a time; cards do not share anything.
- **Load.** The share of a worker's time its robots' requests take: the time of one request of every robot, divided
  by the period. Load 0.62 means the card computes requests 62 % of the time.
- **Admitted, refused.** An admitted robot gets a session on a card and keeps it for the episode. A refused robot
  gets nothing: no card could take it within the rules below. It was not served badly; it was not served.

## How the decision is made

One request on an A800 (Ora, three cameras), as the worker measures it:

```
observe 77 ms  ->  act 26 ms (the action is out after 21 ms; the stage goes on for 5 ms)
          answer after 98 ms          the card is busy for 103 ms
```

A robot **fits** on a worker when all of these hold:

1. the worker has a session left;
2. **load**: with the new robot, the requests take at most `load_max` (0.8) of the worker's time;
3. **deadline**: for every robot on the worker, a request and what may be in its way end within what is due. Alone on
   the card nothing is in the way. Next to robots of the same period one stage can be: the fleet places the robots'
   phases apart, but a stage that has started cannot be interrupted (77 ms here).

Worked through for one A800:

| Robots on the card | Station's clock: every 166.7 ms, due in 101.3 ms | Half rate: every 333.3 ms, due in 214.7 ms |
|---|---|---|
| 1 | load 103 / 166.7 = 0.62; answer in 98 ms: **fits** | load 0.31: **fits** |
| 2 | load 1.24: **refused** (two requests do not fit in one period) | load 0.62; 98 + 77 = 175 ms: **fits** |
| 3 | | load 0.93 > 0.8: **refused** |

`place()` then picks among the workers the robot fits on. No worker: the robot is refused, and `why_not()` gives the
reason with the figures ("load 0.93 > 0.80 with 3 clients").

### Does the test tell the truth?

The test was checked against what happens when it is ignored: 1 to 4 robots forced onto one A800 at four clocks,
no admission, 54 action requests per robot.

| Clock: a request every / due in | Robots | Load | Request + waiting | The test says | Measured on time | Stalls |
|---|---|---|---|---|---|---|
| 166.7 ms / 101.3 ms (the station) | 1 | 0.62 | 98 ms | **fits** | 100.0 % | 0 of 54 |
|  | 2 | 1.24 | 175 ms | refused: load, deadline | 8.3 % | 49 of 108 |
|  | 3 | 1.85 | 175 ms | refused: load, deadline | 15.4 % | 107 of 162 |
|  | 4 | 2.47 | 175 ms | refused: load, deadline | 10.2 % | 173 of 216 |
| 250 ms / 158 ms | 1 | 0.41 | 98 ms | **fits** | 100.0 % | 0 of 54 |
|  | 2 | 0.82 | 175 ms | refused: load, deadline | 88.0 % | 0 of 108 |
|  | 3 | 1.24 | 175 ms | refused: load, deadline | 54.9 % | 48 of 162 |
|  | 4 | 1.65 | 175 ms | refused: load, deadline | 32.4 % | 128 of 216 |
| 333.3 ms / 214.7 ms | 1 | 0.31 | 98 ms | **fits** | 100.0 % | 0 of 54 |
|  | 2 | 0.62 | 175 ms | **fits** | 100.0 % | 0 of 108 |
|  | 3 | 0.93 | 175 ms | refused: load | 97.5 % | 0 of 162 |
|  | 4 | 1.24 | 175 ms | refused: load | 11.1 % | 171 of 216 |
| 500 ms / 328 ms | 1 | 0.21 | 98 ms | **fits** | 100.0 % | 0 of 54 |
|  | 2 | 0.41 | 175 ms | **fits** | 100.0 % | 0 of 108 |
|  | 3 | 0.62 | 175 ms | **fits** | 100.0 % | 0 of 162 |
|  | 4 | 0.82 | 175 ms | refused: load | 94.9 % | 5 of 216 |

Every configuration the test admits ran 100 % on time with no stall. Every configuration it refuses lost requests:
the best of them 97.5 %.

Both rules are needed. Load alone: at 333.3 ms three robots meet every deadline on paper (175 ms against 214.7 ms)
and are still late 2.5 % of the time at load 0.93. Deadline alone: two half-rate robots are at load 0.62, but if
their answers are due in 150 ms instead of 214.7 ms, a request that waits for the other robot's stage takes 175 ms.
Forced onto one card they were on time 52.8 % (one of the two: 7 %); with admission one is taken, runs 100 % on time,
and the other is told `an answer may take 175 ms (request 98 + waiting 77), due in 150 ms`.

## Try it

`examples/ora_robot/cards.py` is a complete front on one machine: a worker process per card, robots that play chunks
on a clock and send drawn frames (no simulator, no network), admission and placement in between.

```bash
# 10 robots on the station's clock ask for 8 cards
python examples/ora_robot/cards.py --policy <Ora-NVFP4> --drafter <Ora-DFlash2-NVFP4> --gpus 0,1,2,3,4,5,6,7 --robots 10

# 4 robots on the station's clock and 9 at half rate; fill cards before opening new ones
python examples/ora_robot/cards.py --policy ... --drafter ... --gpus 0,1,2,3,4,5,6,7 --robots 4 \
    --mix 333.3:226.7x9 --placement pack

# the comparison: nobody is refused, robots are dealt out to the cards in turn
python examples/ora_robot/cards.py --policy ... --drafter ... --gpus 0,1,2,3,4,5,6,7 --robots 20 \
    --period-ms 333.3 --budget-ms 226.7 --no-admission
```

What the second command prints, and how to read it:

```
8 workers ready in 20 s; gpu0: stages (ms) {'act': 26.0, 'act:answer': 21.0, 'observe': 77.1}, a request alone 98.1 ms to its answer
robots asked 13, admitted 12, refused 1 (placement pack, load <= 0.8)
  refused robot 12 (a request every 333 ms, due in 215 ms): no card takes it; the nearest, GPU 6: load 0.93 > 0.80 with 3 clients
  GPU 0 (load 0.62): robot 4 (333 ms): p50 97.4 p95 116.8 ms, on time 100%; robot 5 (333 ms): p50 108.8 p95 154.4 ms, on time 100%
  GPU 1 (load 0.62): robot 3 (167 ms): p50 97.0 p95 97.1 ms, on time 100%
  GPU 2 (load 0.62): robot 0 (167 ms): p50 97.1 p95 97.7 ms, on time 100%
  GPU 3 (load 0.62): robot 1 (167 ms): p50 97.0 p95 97.9 ms, on time 100%
  GPU 4 (load 0.62): robot 6 (333 ms): p50 97.1 p95 117.0 ms, on time 100%; robot 7 (333 ms): p50 108.0 p95 152.1 ms, on time 100%
  GPU 5 (load 0.62): robot 2 (167 ms): p50 97.1 p95 97.4 ms, on time 100%
  GPU 6 (load 0.62): robot 10 (333 ms): p50 97.2 p95 116.7 ms, on time 100%; robot 11 (333 ms): p50 108.5 p95 152.8 ms, on time 100%
  GPU 7 (load 0.62): robot 8 (333 ms): p50 97.2 p95 116.7 ms, on time 100%; robot 9 (333 ms): p50 108.9 p95 152.3 ms, on time 100%
all admitted robots: 420 action requests, 100.0% on time
```

- `8 workers ready ... stages (ms) ...`: each worker ran a robot alone until its stage times were its own
  measurements, and reports them. Everything below is decided on these figures.
- `robots asked 13, admitted 12, refused 1`: the decision. The next line names the refused robot and why the card
  nearest to taking it does not: with a third half-rate robot it would be at load 0.93.
- `GPU 0 (load 0.62): robot 4 ...; robot 5 ...`: who went where, the load the card ended up with, and what each robot
  got: the time from request to answer (p50, p95) and the share of its requests that were on time. The four robots
  on the station's clock have a card each; the half-rate robots share cards in pairs. The second robot of a pair
  sometimes waits for a stage of the first (p95 154 ms): that is the "request + waiting" of the test (up to
  175 ms), and it is within the 215 ms due.
- `all admitted robots ... on time`: the on-time rate counts the admitted robots only. A refused robot does not
  appear in it; it is in the `refused` count.

## Settings

Every setting is an argument of `place()` / `fits()` or of the example; there is no configuration file.

| Setting | Example flag | In the API | What it does |
|---|---|---|---|
| Load bound | `--load-max 0.8` | `load_max=` | The share of a card's time requests may take. Higher admits more and leaves less room for reasoning turns and stages that run long. See below. |
| Placement | `--placement spread` / `pack` | `policy=` | Among the cards a robot fits on: the least loaded (`spread`, the most room for what the figures do not show) or the most loaded (`pack`, keeps cards empty for robots that need one alone). |
| The robot's clock | `--period-ms`, `--budget-ms`, `--mix` | `Demand(period, due)` | What the robot asks for. Admission is computed for this robot's own clock; robots with different clocks can share a card. |
| Sessions per card | `--sessions 3` | the fleet's session count | A hard limit on robots per card whatever the load (each session holds a robot's context in device memory). |
| Warm-up | `--warm 40` | `settled(worker, least=20)` | A new worker serves alone until every stage of a request was measured 20 times. Before that its figures are the provider's seeds, measured on some other card. |
| No admission | `--no-admission` | do not call `place()` | Nobody is refused. For comparisons. |

**Choosing the load bound.** In the table above, configurations at load 0.62 or less are on time and those at 0.82
or more are not; 0.8 sits between. What the remaining 0.2 pays for is the work that is not a request: a reasoning
turn (Ora thinks in words for 100 to 400 ms a few times per episode) and the growth of a request with the episode's
context (on an A800, 94 ms with 1028 rows in context, 97 ms with 2884). A model that never reasons and whose
requests do not grow can run closer to 1; raise the bound and watch the on-time rate of the admitted robots. The
load is computed without shared stages (two robots' action turns that meet run as one call), so on a card where
they often meet the real load is lower than the figure, and a bound above 1 can still be on time (the RTX PRO 6000
row above).

## A robot was refused. Now what?

Refusal is information for the caller, delivered while the robot can still do something else. `place()` returns
`None`; what happens next is the caller's policy:

```python
worker = place(workers, demand, policy="spread", load_max=0.8)
if worker is None:
    reasons = {why_not(w, demand) for w in workers}     # e.g. {"load 1.28 > 0.80 with 2 clients"}
    # one of:
    #   queue it and ask again when an episode ends (a worker's state changes when a lease closes);
    #   send it to another machine's front;
    #   let it ask at a slower clock: place(workers, Demand(2 * demand.period, ...)) may fit where this did not.
```

The example only reports it. The alternative to refusing is in the comparison rows of the tables: the robot is
taken, and it and its neighbours are late.

## In your own front

The control path is three calls. The data path (a robot's requests) never goes through it: once placed, a robot
talks to its worker.

```python
from flashrt_nexus.placement import Demand, WorkerState, place, settled, why_not

# 1. every worker reports itself (plain data: send it over whatever connects your machines)
state = fleet.state("gpu0").to_json()             # in the worker process: its Fleet
workers = [WorkerState.from_json(s) for s in states]

# 2. a robot connects and states its clock
demand = Demand(period=1 / 6, due=0.1013)         # seconds

# 3. admit and place; only on workers whose figures are their own
ready = [w for w in workers if settled(w)]
worker = place(ready, demand, policy="spread", load_max=0.8)
if worker is None:
    ...                                           # refused: see above
else:
    worker.clients.append(demand); worker.free -= 1     # keep your copy current until the worker reports again
    # open the robot's episode on that worker: lease = fleet.take(ChunkClock(...)) there
```

`WorkerState` is what `Fleet.state()` returns: the stages of a request, the measured stage times (and how often each
was measured), the widths shared stages run at, the clocks of the robots it serves and the sessions it has left.

## With your own model

Nothing here knows Ora. A model takes part by being a fleet provider ([fleet_serving.md](fleet_serving.md)): its
`describe()` names its stages, the stages of one request (`"request"`), the stages that follow an answer
(`"idle"`), which stages several sessions can share, and first estimates. The scheduler measures the rest. A turn
whose answer goes out before its last stage ends calls `fleet.answered()` at that moment, so that the time a client
waits and the time the worker is busy are kept apart.

A model whose whole request is one shared stage (pi0.5: one batched call) is admitted on the batched times: `busy`
counts one call per group, not one per robot.

## Limits

- **The front is an example.** `cards.py` starts workers as local processes and talks to them over pipes. The same
  three messages (state, place, start) over a network make it a front for several machines; that is not written.
- **A robot is placed once**, when its episode opens. It does not move if its worker's requests grow later.
- **Robots with different periods on one card** are admitted conservatively: each may find a whole request of every
  other robot in its way.
- **The figures are typical times, not worst cases.** `load_max` is the margin for the rest. Stages that vary a lot
  (a reasoning turn) are not part of a request's cost.
- **Estimates must be the worker's own.** A worker that has served fewer than 20 requests still carries seeded
  values; `settled()` says so and a front should wait.
