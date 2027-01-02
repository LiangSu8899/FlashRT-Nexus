# Robot fleets (stage scheduler)

Several robots served by one policy on one GPU. Reference implementation: `flashrt_nexus/stage_scheduler.py`
(model-agnostic: the scheduling mechanism and a deadline policy), `flashrt_nexus/robot_clock.py`,
`flashrt_nexus/fleet.py` (sessions, leases, client clocks); the contract between a model provider and these is
[`fleet_serving.md`](fleet_serving.md). This page is the scheduler, the robot's clock and the Ora example behind the
official streaming server (`examples/ora_robot`: `provider.py` is the model side, `fleet.py` the protocol).

## The workload

A robot that plays action chunks is not a request queue.

- **Requests are periodic.** The next observation is captured when a chunk starts playing, so each robot sends one
  request per chunk period (Ora: 5 steps at 30 Hz = 166.7 ms), whatever the server's latency, as long as each chunk
  is there before the previous one ends.
- **The deadline is hard and known.** On the Ora reference station the next chunk is wanted about 113 ms after the
  previous one started (the executor's lookahead); the observation takes about 12 ms from the station to the server,
  which leaves about 100 ms at the server. A later chunk is counted as an underflow; a chunk that comes after the
  previous one ended makes the robot wait.
- **Some chunks have no deadline**, and they set the phase. The first chunk of an episode and the chunk after the
  robot stopped to reason reach a robot at rest: it captures its next observation at once, starts playing the chunk
  about 37 ms later, and every later request follows that start on the period (the second request comes 204 ms
  after the first, the others 167 ms apart).
- **A request is a few units of known length.** For Ora on an RTX PRO 6000: observe (cameras, vision tower, prefill,
  route) 33 ms, action tokens 17 ms, one verify round of a reasoning turn 8 ms. Between units the episode state is
  consistent.
- **Decoding is bound by memory bandwidth, prefill by compute.** The action tokens of several robots can share their
  weight passes at almost no cost (2 / 3 / 4 robots: 18.8 / 20.7 / 22.9 ms instead of 16.5 each); observations
  cannot.

## Layers

| Layer | Knows | Does not know |
|---|---|---|
| provider (`examples/ora_robot/provider.py` over FlashRT `OraRtx`) | its episode state, how to bind the model to a session, the units of a turn, how to run a unit for several sessions | deadlines, protocols |
| `StageScheduler` (mechanism) | turns, units, the order of a session's turns, binding, cancellation, measured unit durations, expected arrivals, how a shared unit runs | models, kernels, protocols, which turn should run |
| `DeadlinePolicy` (policy) | classes, deadlines, when idle work may start, when turns share a unit | models, kernels, protocols, how units run |
| `robot_clock` | the timing of a chunk-playing robot | models, the scheduler |
| `Fleet`, `Lease`, `ChunkClock` (`flashrt_nexus/fleet.py`) | which robot holds which session, its clock, which requests have deadlines | models, protocols |
| backend (`examples/ora_robot/fleet.py`) | the serving protocol; speculation | kernels |

## Scheduler

A **turn** is a generator bound to a session. Each step runs one **unit** of model work and yields the next one:

```python
# sched.submit(session, turn(), "observe", ACTION, deadline): the turn and its first unit
def turn():
    route = model.observe(...)     # unit "observe"
    result = yield Unit("act", share="act")
    if result is None:             # resumed alone, bound to its session
        result = model.act()
    ...
```

One worker thread owns the model. Between units it asks the policy what runs next and binds the model to that
turn's session (`SessionPort.activate`, once per switch). `DeadlinePolicy` orders turns by class:

| Class | Meaning | Order |
|---|---|---|
| `ACTION` | a robot runs out of actions at the deadline | earliest deadline first |
| `TEXT` | someone waits, nothing is due (a reasoning turn; a robot that is stopped) | when no `ACTION` turn is ready, one unit at a time; after `text_slice` (50 ms) without a unit, ahead of them |
| `IDLE` | nobody waits yet (speculation, tail work) | last |

- **Expected arrivals.** `expect(session, time)` tells the scheduler when a session's next deadline request will
  arrive. The policy does not start a `TEXT` or `IDLE` unit that would make such a request miss a deadline it would
  otherwise meet.
- **Shared units.** `Unit(kind, share=name)`: the turns the policy picks together at a shared unit run it through
  `shared[name](sessions)`; each is resumed with its result. The policy groups the turns that wait at the same shared
  unit, as many as their deadlines allow, and lets a turn wait for another action turn that is one unit short of it
  when that does not make it late and the other would be late otherwise, or the turns take less time in total that
  way (by the measured unit times), or three or more sessions are active.
- **Units without a session.** `Unit(kind, bound=False)` (`submit(..., bound=False)` for a turn's first unit): work
  that touches no session state -- a request's host-side arrival step, a tail on a session's parked state -- runs
  without binding the turn's session; whichever session is bound stays bound.
- **A shared first stage.** When the first model stage of a request is shared (it follows an unbound arrival step),
  two turns in one call are ready later than the first of them alone and sooner than the second alone: the call buys
  worker time with the first turn's latency. `DeadlinePolicy(share_first=)` says when that is done. `"loaded"` (the
  default): while the worker has time to spare, only where a deadline needs it; once the worker has been busy for
  more than 90 % of a second (until it is under 75 % again), for every turn that waits -- no call is narrowed for
  one turn's deadline (that keeps a busy fleet behind for good), and an idle turn that stands between a waiting
  request and the stage (the tail of that session's last request, put off while the worker was busy) runs first so
  that the request joins the call. `"always"` and `"needed"` fix one of the two behaviours.
- **Session order** (scheduler). Turns of a session run in submission order; the first one takes the most urgent
  class of those behind it (a request that arrives behind its own speculative turn does not wait for idle time).
- **Cancellation** (scheduler). `cancel(turn)` raises `Cancelled` into the generator, bound to its session, before
  anything else runs.

A policy is one method, `pick(sched, heads, now)`: it returns a turn, a group of turns at the same shared unit, or
nothing and when to ask again; it reads the scheduler's `heads()`, `expected()`, `active()`, `est`, `service()` and
`shared_est()`. Another workload replaces the policy and nothing else: rollouts in lock step have no deadlines, and
their policy runs a shared unit when every session waits at it (`LockStep` in `tests/test_stage_scheduler.py`, a
dozen lines).

## Robot clock

`flashrt_nexus/robot_clock.py` is the model of the station's timing that the backend plans with:

- `next_arrival(prev_arrival, delivered, period, turnaround, startup=0)` predicts a robot's next request for
  `expect`; `rested(...)` tells whether a chunk came after the previous one had ended (the robot waited).
- `rest_grid(delivered, turnaround, startup)`: a chunk delivered to a robot at rest. Its next request arrives
  `turnaround` later; the requests after that lie on the grid `delivered + startup + turnaround` + k periods.
- `place_phase(now, others, period, service, max_hold)` returns how long to hold a chunk that has no deadline so
  that the robot's later requests fall between the other robots' (two robots whose arrivals are closer than one
  request's service time make one of them wait every period). `others` is a time on each other robot's request
  grid: the backend keeps one for every robot that plays chunks, also while that robot's request is being served
  (it is then no longer "expected", and a phase placed without it lands on it and stays there).

The backend measures `turnaround` and `startup` per robot (the first and the second request after every chunk
played from rest) and starts from 12 and 37 ms.

## Ora fleet backend

```bash
python examples/ora_robot/serve.py --policy <Ora-NVFP4> --drafter <Ora-DFlash2-NVFP4> --port 23171 --robots 3
```

| Option | Default | |
|---|---|---|
| `--robots N` | 1 | concurrent episodes (N > 1, or `--fleet`, selects this backend) |
| `--budget-ms` | 100 | an action chunk is due this long after its request arrives |
| `--phase-hold-ms` | 60 | longest hold of a chunk without a deadline (0: never) |
| `--no-batch` | | action turns never share their weight passes |
| `--batch-observe` | `auto` | steady observations of robots that wait together run in shared weight passes: `auto` where the card's program gives every robot the bits of its own turn (B200), `on` wherever the program has them, `off` never |
| `--no-speculate` | | no speculative turn for the re-sent frame |
| `--act-ahead` | | an action turn's bookkeeping is launched behind it instead of after its answer is waited for (FlashRT `OraRtx.host_ahead`; same values) |
| `--awake` | | while a robot is connected, a process of idle priority per serving thread keeps its core from resting between requests (`flashrt_nexus/awake.py`; a core each) |

A request is a turn of units `observe`, then `act` (shared) or reasoning rounds. With shared observations a steady
request opens with `arrive` (host side: its frames are checked and compared with the last ones; no session is bound)
and its `observe` is a shared unit: alone it runs on the robot's session as before; with other robots' it runs on
their parked state in one decoder pass and, on a B200, one tower pass (FlashRT `observe_batch`), and a turn that
comes out on the reasoning route goes on on its own session. An episode's first turn, a turn with operator text or
its own sampling options, and frames of other sizes than the server's cameras go alone. After a reasoning turn the client
sends the same frame again: that turn is computed ahead as an `IDLE` turn under a capsule and cancelled (state and
random stream restored) if another frame arrives. After a shared action turn each robot's tail rows run as an `IDLE`
unit: on the bound session, or, on a server that shares observations, without binding a session -- a shared unit
too: the tails that wait together run in one pass (FlashRT `act_finish_batch`), one alone on its session's own
buffers (`act_finish_parked`). A turn computed ahead runs its tail on its bound session as before; if that tail
was run with other robots' tails meanwhile, it is not run again. On a card where observations are not shared the
model, its buffers and the stages of a request are the ones they were. Every episode has its own random stream, seeded from the client's episode seed. A
speculative turn that fails is rolled back. If the rollback itself fails, or the tail rows after a shared action
turn fail, the episode state is unknown: that episode refuses requests until it is reset, and the other robots are
served as before. A session whose opening reset fails or is cancelled gives its slot back once the worker is done
with it.

## Measurements

One RTX PRO 6000 Blackwell Server Edition, the Ora mixed NVFP4 / FP8 checkpoints with DFlash 2, the reference
station (real-time clock, GPU rendering on the same card) and suite client, 3 tasks. Official: the Ora SGLang server
(fast profile) and the Ora TensorRT-LLM server (one process per robot), same machine.

Action request latency at the client (median) and chunks counted late by the station per episode (of 119):

| Robots | This backend | Ora SGLang | Ora TensorRT-LLM |
|---|---|---|---|
| 1 | 56 ms, 6 late | 134 ms, 114 late | 90 ms, 6 late |
| 2 | 56 ms, 5 late | 190 ms, 119 late | 173 ms, 110 late |
| 3 | 81 ms, 10 late | 245 ms, 119 late | 273 ms, 118 late |

| Robots | Wall time of a 20 s episode: this backend | Ora SGLang | Ora TensorRT-LLM |
|---|---|---|---|
| 1 | 20.4 s | 21.7 s | 21.1 s |
| 2 | 20.8 s | 26.5 s | 24.8 s |
| 3 | 21.6 s | 32.9 s | 37.4 s |

About five of the late chunks per episode are the reasoning turns themselves (the robot stops to think with any
server). Action requests of this backend, p95 / p99: 58 / 59 ms (1 robot), 67 / 91 ms (2), 116 / 147 ms (3); over
the 101 ms a chunk has at the client: none, 0.1 %, 6-9 %. Task success over these runs (12 episodes per row from
two robots on): 5/6, 11/12, 11/12 here; 6/6, 11/12, 10/12 (SGLang); 6/6, 11/12, 9/12 (TensorRT-LLM); the samples
are small and one of the three tasks succeeds about half of the time with every server.

With virtual robots on the same clock (`examples/ora_robot/robots.py`, no simulator; recorded observation streams):
2 robots 57 ms median and every chunk without a reasoning turn on time; 3 robots 62-65 ms, 98-99 % on time; 4 robots
125 ms, 50 % (four observations alone take 132 of the 167 ms). An action request that arrives while another robot
reasons takes 56 ms, as any other.

Four episodes on one model take 16.9 GiB of GPU memory (one: 14.7 GiB).

One B200 (FlashRT's SM 10.0 path, the mixed NVFP4 pair first; a busy host), steady observations shared
(`--batch-observe auto`). One server with room for 24 robots, then N virtual robots on the station's clock, 150
chunks each (240 from 14 robots on), one N after the other; every row over the time all N are there. Request to
action p50 / p99 and the share of the action requests answered within a period / within 100 ms, `real` cameras and
`abc-sim` cameras:

| Robots | `real` | | `abc-sim` | |
|---|---|---|---|---|
| 1 | 29.8 / 38.2 ms | 100 % / 100 % | 26.9 / 33.0 ms | 100 % / 100 % |
| 2 | 28.1 / 33.7 ms | 100 % / 100 % | 28.0 / 32.1 ms | 100 % / 100 % |
| 4 | 30.8 / 41.1 ms | 100 % / 100 % | 31.4 / 46.7 ms | 100 % / 100 % |
| 8 | 44.2 / 66.0 ms | 100 % / 100 % | 38.6 / 61.2 ms | 100 % / 100 % |
| 9 | **55.0 / 81.1 ms** | **100 % / 100 %** | 45.0 / 68.4 ms | 100 % / 100 % |
| 10 | 75.6 / 117 ms | 100 % / 88.7 % | 50.7 / 79.2 ms | 100 % / 100 % |
| 11 | **95.1 / 137 ms** | **100 %** / 59.4 % | **55.9 / 86.3 ms** | **100 % / 100 %** |
| 12 | 151 / 182 ms | 86.1 % / 2.5 % | **73.2 / 120 ms** | **100 %** / 91.8 % |
| 13 | | | 128 / 180 ms | 96.2 % / 9.6 % |
| 14 | | | 148 / 218 ms | 72.0 % / 0.2 % |
| 16 | 224 / 280 ms | 1.8 % / 0 % | 196 / 250 ms | 13.4 % / 0 % |
| 24 | 344 / 379 ms | 0 % / 0 % | 301 / 356 ms | 0 % / 0 % |

Eleven `real` robots are answered within the period in every chunk, nine within the station's 100 ms; twelve have a
median of 151 ms with 86 % inside the period. Twelve `abc-sim` robots are inside the period in every chunk, eleven
inside 100 ms; thirteen in 96 %, fourteen in 72 % with a median of 148 ms. Past that the server answers 66 to 67
requests a second (`real`) and 74 (`abc-sim`) whatever the number of robots, three quarters and more of the
observations in fours. With `--awake` on the same host: ten `real` robots inside 100 ms in every chunk (55.9 / 82.0 ms), eleven
inside the period (80.5 / 130 ms), twelve in 92 %; twelve `abc-sim` robots inside 100 ms in 99.3 % (64.1 / 98.4 ms),
thirteen inside the period in every chunk (95.8 / 137 ms). On a quiet host one robot takes 22 ms instead of 30 and
eight 34 / 57 ms instead of 44 / 66. The chunk that carries a reasoning turn waits behind the action turns that are
due (the `TEXT` class above): 0.11 s with one robot, 0.12 to 0.3 s with two to four, a median of 0.5 to 1.1 s with
eight to twelve.

The unquantized release on the same card (`--policy <Ora-BF16> --drafter <Ora-DFlash2-BF16>`, nothing else in the
command changes; the same host, `real` cameras, one server with room for 24 robots):

| Robots | p50 / p99 | within a period / within 100 ms | requests a second |
|---|---|---|---|
| 1 | 39.8 / 46.3 ms | 100 % / 100 % | 6 |
| 2 | 40.4 / 57.7 ms | 100 % / 100 % | 12 |
| 4 | **46.3 / 67.4 ms** | **100 % / 100 %** | 24 |
| 5 | 69.3 / 98.3 ms | 100 % / 99.3 % | 29 |
| 6 | **88.9 / 136 ms** | **100 %** / 71.1 % | 35 |
| 7 | 144 / 169 ms | 96.6 % / 0.8 % | 39 |
| 8 | 180 / 195 ms | 15.0 % / 0 % | 39 |
| 12 | 287 / 323 ms | 0 % / 0 % | 40 |

Six robots are answered within the period in every chunk and four within the station's 100 ms; seven are inside
the period in 97 %. One robot takes 33.5 / 35.6 ms with `--frames-ahead --act-ahead --awake` and 32.6 / 33.4 ms on
a quiet host. This pair's observations, action turns and tails share their passes like the quantized pairs' (with
six robots 58 % of the observations in pairs and 13 % in threes, with eight 63 % in fours), every robot with the
bits of its own turn; FlashRT's `FRT_SM100_BF16_OBS_BATCH=0` gives every observation of this pair a pass of its
own, and the server then shares the action turns alone. The server holds 22.0 GiB with one robot and 60.0 GiB
with room for twenty-four.

How the fleet got there (earlier builds of the program, each number its own run's): before observations were
shared, 6 robots 58.7 / 99.4 / 148 ms (95 % inside 100 ms) and 38.7 / 65.7 / 91.4 ms (99.8 %); 7 robots 84.8 / 206 /
241 ms (60 %) and 69.6 / 185 / 213 ms (65 %). With shared observations and each tail on its own, seven `real` robots
were inside 100 ms in 88 % of the chunks and eight `abc-sim` ones in 67 %; with the tails in one pass and the
sessions' state kernels side by side seven and nine were in 98 %. What made seven fit then is the rule for a busy
worker: with every call narrowed to keep its most urgent turn on time, half of the observations still ran alone and
the fleet stayed 40 ms behind; and a request queued behind its own session's tail was invisible to the stage it was
about to reach. The two busy shares that switch the rule on and off are not sensitive: six `abc-sim` robots had a
median of 46 ms with 0.9 / 0.75, 44 ms with 0.97 / 0.85 and 43 ms with 0.9 / 0.6 (the p99 differed more between two
runs of one setting than between settings); with the first stage shared only for a deadline the same six were at
107 ms. The program's own steps since then (its decode rounds and rows kernels, and a server that asks the driver
for nothing while it serves: FlashRT `docs/ora_b200_sm100.md`) are what nine to thirteen run on. The shared passes
replay one CUDA graph per group size, pointed at the group's sessions before each replay (FlashRT `GraphRebind`; a
graph per group of sessions before that: five minutes of start with sixteen robots), so the server is ready half a
minute after its start whatever the number of robots; its memory is 15.5 GiB with one robot, 28 with four, 34 with
eight, 59 with room for twenty-four.

## Correctness

- The official session-isolation test (`serving/sglang/scripts/isolation_test.py`, 4 clients, 12 and 40 turns): every
  client's transcript is identical alone and concurrent.
- FlashRT `tests/test_ora_rtx_sessions.py`: sessions advanced unit by unit in random orders, and action turns shared
  by 2 and 3 sessions, equal their solo runs bit for bit (tokens, actions, the whole state after every unit).
- FlashRT `tests/test_ora_obs_batch.py`: observations shared by 2, 3 and 4 sessions in any order give every session
  the route, the scores and the whole parked state of its own turn bit for bit, and the turns after it (action,
  reasoning) are the solo ones. On a B200 that holds for the default build; the isolation test above passes there
  with shared observations on.
- `tests/test_stage_scheduler.py`, `tests/test_robot_clock.py`, `tests/test_ora_robot_fleet.py`: the scheduler and the
  backend with a fake model (no GPU).

## Limits

- One GPU; sessions do not move between GPUs.
- The observations set the capacity: with 33 ms each, the action turns and the tail rows, three robots use about
  80 % of a period on this card when their action turns are shared, and a fourth does not fit. With three robots on
  the real station 6-9 % of the action requests come later than the lookahead wants (the robot keeps moving).
- A shared action turn takes at most 4 robots (beyond 4 rows the decode kernels take another numeric path). Its
  CUDA graph is captured per group of sessions, which suits a handful of robots per GPU, except on a B200, where
  one graph per group size serves every group.
- Shared observations need a program whose long-row passes give a row the same bits at any row count. The B200
  program does. On the SM 12.0 cards cuBLASLt's split-K follows the row count and the tower's values depend on how
  many images a pass holds: `--batch-observe on` shares the decoder pass there with values that differ in the last
  bits (and gains little: those cards' observations are bound by compute). `cards.py` workers do not share
  observations: admission plans with every observation alone.
- A robot's phase only changes when it has no chunk due, and phases are placed one robot at a time, without
  planning them together with the shared units (with three robots there is not always a free slot of a whole
  request; two that arrive together share their action turn, a third in between makes one of them late).
- The period and the budget are server options, the same for every robot.
