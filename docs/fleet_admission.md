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

**One H100** (FlashRT's SM 9.0 path, 47 ms per request, with the FP8 checkpoints the official stacks serve on
Hopper; the same robots, 100 chunks each, two rounds):

| Robots | Nexus fleet + FlashRT native: one server | Official TensorRT-LLM: a server process per robot | Official SGLang: one engine |
|---|---|---|---|
| 1 | **59 ms, 99 % on time**, 0 stalls | 107 ms, 1 - 2 %, 0 stalls | 121 - 124 ms, 1 - 2 %, 0 - 1 stalls |
| 2 | **60 - 64 ms, 99 %**, 1 stall | 215 - 218 ms, 1 %, 174 - 184 stalls | 175 - 177 ms, 1 %, 93 - 94 stalls |
| 3 | 63 - 95 ms, 71 - 99 %, 1 stall | no third process (31.5 GB each) | 222 - 226 ms, 0.5 %, 269 - 278 stalls |
| 4 | 120 - 122 ms, 46 %, 101 - 105 stalls | | 275 - 278 ms, 0.3 %, 377 stalls |

On this card the official answers are later than the station's 101 ms with one robot. With admission: four robots on
the station's clock ask, two are placed and run 100 % on time at 47 ms (a third would be 0.90 of the period,
unshared); four at half rate are placed together and run 100 % on time.

**One H200** (the same program and checkpoints, 44 ms per request; a cloud container):

| Robots | Nexus fleet + FlashRT native: one server | Official TensorRT-LLM: a server process per robot | Official SGLang: one engine |
|---|---|---|---|
| 1 | **47 ms, 99 % on time**, 0 stalls | 94 ms, 99 - 100 %, 0 - 1 stalls | 89 - 90 ms, 99 %, 1 stall |
| 2 | **47 ms, 99 %**, 0 stalls | 173 - 196 ms, 6 %, 77 - 170 stalls | 118 - 123 ms, 7 - 22 %, 1 - 2 stalls |
| 3 | **62 - 74 ms, 99 %**, 1 stall | 279 - 293 ms, 3 %, 251 - 283 stalls | 157 - 161 ms, 4 %, 81 - 103 stalls |
| 4 | 84 - 86 ms, 69 - 73 %, 28 - 34 stalls | 381 - 383 ms, 3 %, 379 - 381 stalls | 204 ms, 3 %, 329 - 337 stalls |

Here the official servers answer one robot in time and no more. Admission places two of four robots on the station's
clock (100 % on time at 44 ms); with admission off, three run 100 % on time in these tests.

**One B200** (FlashRT's SM 10.0 path with the mixed NVFP4 pair; a cloud container on shared cores, on a busy host:
30 ms per request there, 22 ms on a quiet host or with the server's host options; the cameras of the `real` preset,
a 540 x 960 one and two 360 x 640, or the `abc-sim` preset's three 450 x 600). One `serve.py --robots 24`, where
steady observations of robots that wait together share their passes on this card; then N of the same robots, 150
chunks each (240 from 14 robots on), one N after the other. Every row is taken over the time all N robots are there:
request to action p50 / p99, and the share of the action requests answered within one period (166.7 ms) and within
100 ms:

| Robots | `real` cameras | `abc-sim` cameras | SGLang, as it publishes for this card (`real`) |
|---|---|---|---|
| 1 | 29.8 / 38.2 ms, 100 % / 100 % | 26.9 / 33.0 ms, 100 % / 100 % | 47.2 / 48.0 ms |
| 2 | 28.1 / 33.7 ms, 100 % / 100 % | 28.0 / 32.1 ms, 100 % / 100 % | |
| 4 | 30.8 / 41.1 ms, 100 % / 100 % | 31.4 / 46.7 ms, 100 % / 100 % | 109.5 / 139.7 ms |
| 6 | | | 141.4 / 201.4 ms, 78 % within a period; 127.1 / 155.2 ms, 100 %, with synchronized micro-batching |
| 8 | 44.2 / 66.0 ms, 100 % / 100 % | 38.6 / 61.2 ms, 100 % / 100 % | 157.3 ms, 69 % within a period (`abc-sim`) |
| 9 | **55.0 / 81.1 ms, 100 % / 100 %** | 45.0 / 68.4 ms, 100 % / 100 % | |
| 10 | 75.6 / 117 ms, 100 % / 88.7 % | 50.7 / 79.2 ms, 100 % / 100 % | |
| 11 | **95.1 / 137 ms, 100 %** / 59.4 % | **55.9 / 86.3 ms, 100 % / 100 %** | |
| 12 | 151 / 182 ms, 86.1 % / 2.5 % | **73.2 / 120 ms, 100 %** / 91.8 % | |
| 13 | | 128 / 180 ms, 96.2 % / 9.6 % | |
| 14 | | 148 / 218 ms, 72.0 % / 0.2 % | |
| 16 | 224 / 280 ms, 1.8 % / 0 % | 196 / 250 ms, 13.4 % / 0 % | |
| 24 | 344 / 379 ms, 0 % / 0 % | 301 / 356 ms, 0 % / 0 % | |

The SGLang column is quoted from its cookbook page for Ora (without the drafter; where the time is taken is not
stated there), not measured here; its criterion is an answer within the period, the station's is 101 ms after the
request. With the `real` cameras eleven robots are answered within the period in every chunk and nine within 100 ms;
twelve have a median of 151 ms and 86 % inside the period. With the `abc-sim` cameras twelve are inside the period
in every chunk and eleven inside 100 ms, thirteen in 96 %, and fourteen have a median of 148 ms with 72 % inside:
the service the SGLang page shows for six `real` robots and for eight `abc-sim` ones is what twelve and fourteen
get here. With `--awake` a robot more fits at each line (`real`: ten inside 100 ms, twelve 92 % inside the period;
`abc-sim`: twelve inside 100 ms in 99.3 %, thirteen inside the period in every chunk). Six robots on a quiet host:
22.9 / 36.8 ms. A robot's step takes 22 ms of the worker alone and 16.5 / 14.6 / 14.1 ms in a group of two / three
/ four (observations, action turns and their tails in shared passes, the sessions' state kernels side by side:
FlashRT `docs/ora_b200_sm100.md`); the scheduler shares observations once the worker is busy more than 90 % of the
time (up to four robots none; with eight 29 % in pairs; with ten two thirds in pairs, threes and fours; with twelve
60 % in fours) and, with time to spare, lets no request wait for another's. Past its capacity the server answers 66
to 67 requests a second with the `real` cameras and 74 with the `abc-sim` ones, whatever the number of robots (16
and 24 on the station's clock, their reasoning turns included; the published SGLang figure is 50 with 16). The FP8
pair's request is 34 ms: eight robots are inside the period in every chunk (88.9 / 135 ms) and six inside 100 ms
(48.8 / 77.6 ms), nine in 87 %; 50 requests a second past that. The unquantized release (`Ora-BF16` with
`Ora-DFlash2-BF16`) takes 40 ms a request, 34 ms with the server's host options (SGLang publishes 43.3 / 47.9 ms
for one robot with this pair): six robots are inside the period in every chunk (88.9 / 136 ms) and four inside
100 ms (46.3 / 67.4 ms; five in 99.3 %), seven in 97 % with a median of 144 ms; 39 to 40 requests a second past
that.

With admission in front (`cards.py`): nine robots on the station's clock ask, four are admitted and run 99.5 % on
time (28 to 55 ms), five are refused at the door with the reason (a fifth would be 0.90 of the period against the
default limit of 0.80). Admission does not count on robots sharing their passes (its workers run every observation
alone); behind `serve.py` they do, and nine to eleven keep the station's 100 ms in the table above: `--load-max` moves
the limit for whoever accepts that.

What is different, side by side:

| | Official TensorRT-LLM | Official SGLang | Nexus fleet |
|---|---|---|---|
| How many robots a card takes | set by hand: server processes per GPU (`--trt-per-gpu`) | set by hand: clients per engine (`--max-clients`) | computed from the stage times the card measured and each robot's clock |
| One robot more than the card can serve | taken; every robot is late | taken; every robot is late | refused, with the reason; the robots already there stay on time |
| Robots with different clocks on one card | the server does not know their clocks | the server does not know their clocks | each is admitted on its own clock |
| Several cards | robots dealt to the processes | robots dealt to the engines | placed on the card where they fit (`spread` / `pack`) |
| A100 / A800 | not supported | not supported | supported (FlashRT's SM 8.0 path) |
| H100 / H200 | supported (FP8 checkpoints) | supported (FP8 checkpoints) | supported (FlashRT's SM 9.0 path; FP8 or mixed checkpoints) |
| B200 | supported | supported | supported (FlashRT's SM 10.0 path; mixed, FP8 or unquantized BF16 checkpoints) |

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
an A800, 97 ms at 2.9 K rows of context and 101 ms at 7.6 K. Over 300 chunks the robots on the station's clock
(due in 101 ms) were admitted on the first figure and ended on the second: 56 % of their chunks on time, none
stalled; the half-rate robots stayed at 100 % (1740 requests in all). Admission decides when the episode opens and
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
- **Load.** The share of a worker's time its robots' requests take: the busy time of one request of every robot,
  divided by the period. Load 0.62 means the card computes requests 62 % of the time.
- **Admitted, refused.** An admitted robot gets a session on a card and keeps it for the episode. A refused robot
  gets nothing: no card could take it within the rules below. It was not served badly; it was not served.

## How the decision is made

Everything starts from one measurement: what a single request costs on this card. On an A800, for Ora with three
cameras, the worker measures two stages:

```
observe 77 ms  ->  act 26 ms (the action is out after 21 ms; the stage goes on for 5 ms)

the robot has its answer after   77 + 21 =  98 ms
the card was busy for            77 + 26 = 103 ms
```

A new robot is admitted onto a card when two rules hold, for it and for every robot already on that card.

### Rule 1: the card must not be too busy

Add up the card's busy time for one request of every robot, and compare with how often they ask. Requests may take
at most 80 % of the card's time (`load_max`); the rest is for what is not a request, such as a reasoning turn.

| Robots at half rate (each asks every 333 ms) | Busy time per 333 ms | Share of the card | |
|---|---|---|---|
| 1 | 103 ms | 31 % | fits |
| 2 | 206 ms | 62 % | fits |
| 3 | 309 ms | 93 % | **refused**: over 80 % |

For a robot on the station's clock (every 166.7 ms) one request is already 62 % of the card, and two would be
124 %: two requests do not fit in one period.

### Rule 2: the slowest answer must still be in time

A robot alone on a card gets its answer after 98 ms, every time. With a second robot on the card that is no longer
true: its request can arrive just after the other robot's 77 ms stage has started, and a stage that has started
cannot be interrupted.

```
robot A   |------ observe 77 ms ------|--- act ---|
robot B   ^ its request arrives       |------ observe 77 ms ------|-- act --| answer
          |<--- waits up to 77 ms --->|<------------- 98 ms --------------->|

          B's answer comes up to 77 + 98 = 175 ms after its request
```

So a robot that shares a card must be able to wait 175 ms in the worst case, and that is compared with when its
answer is due:

| The robot's answer is due in | Alone on a card (98 ms) | Sharing a card (up to 175 ms) |
|---|---|---|
| 101 ms (the station's clock) | fits | **refused**: 175 ms is too late |
| 215 ms (half rate) | fits | fits |
| 150 ms (half rate, an impatient robot) | fits | **refused**: 175 ms is too late |

The fleet does place the robots' requests apart in time, so the wait is usually much shorter than 77 ms; the rule
uses the worst case because a late chunk is what it must exclude.

`place()` picks among the cards where both rules hold. No such card: the robot is refused, and `why_not()` gives the
reason with the figures: `load 0.93 > 0.80 with 3 clients`, or
`an answer may take 175 ms (request 98 + waiting 77), due in 150 ms`.

### Do the two rules tell the truth?

They were checked against what happens when they are ignored. One A800, admission off, 1 to 4 robots forced onto
the card, four different clocks, 54 requests per robot. Each cell is the share of chunks that arrived on time;
**✔ marks what the rules admit, ✘ what they refuse**.

| The robots ask every (answer due in) | 1 robot | 2 robots | 3 robots | 4 robots |
|---|---|---|---|---|
| 166.7 ms (101 ms): the station | ✔ 100 % | ✘ 8 % | ✘ 15 % | ✘ 10 % |
| 250 ms (158 ms) | ✔ 100 % | ✘ 88 % | ✘ 55 % | ✘ 32 % |
| 333.3 ms (215 ms): half rate | ✔ 100 % | ✔ 100 % | ✘ 97.5 % | ✘ 11 % |
| 500 ms (328 ms) | ✔ 100 % | ✔ 100 % | ✔ 100 % | ✘ 94.9 % |

Every ✔ ran 100 % on time, and none of them had a stall. No ✘ did: the best refused case still lost 2.5 % of its
chunks. The refused cases closest to the line, and which rule draws it:

| Forced configuration | Rule 1: share of the card | Rule 2: slowest answer against due | Measured |
|---|---|---|---|
| 2 robots every 250 ms | 82 %: over | 175 ms against 158 ms: too late | 88 % on time |
| 3 robots every 333.3 ms | 93 %: over | 175 ms against 215 ms: fine | 97.5 % |
| 4 robots every 500 ms | 82 %: over | 175 ms against 328 ms: fine | 94.9 %, 5 stalls |
| 2 robots every 333.3 ms whose answers are due in 150 ms | 62 %: fine | 175 ms against 150 ms: too late | 52.8 % (one of the two: 7 %) |

The last row is rule 2 on its own: the card is far from busy, and still one robot keeps finding the other's stage
in its way. With admission on, one of the two is taken and runs 100 % on time; the other is refused with the
second message above.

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
  sometimes waits for a stage of the first (p95 154 ms): that is the waiting of rule 2 (175 ms in the worst
  case), and it is within the 215 ms due.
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

**Choosing the load bound.** In the check above, every configuration at 62 % of the card or less is on time and
those at 82 % or more are not; 0.8 sits between. What the remaining 0.2 pays for is the work that is not a request: a reasoning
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
