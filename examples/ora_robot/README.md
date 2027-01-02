# Example — Ora robot episodes on a FlashRT native policy

[Ora](https://github.com/amazon-far/Ora) is a 9B vision-language-action policy that decides on its own when to
think in words and when to act. Every robot step is one observation turn. The policy routes it to an action chunk
or to a reasoning turn; after a reasoning turn the client sends the same frame again for the action.

This example serves Ora behind the **official Ora streaming server**: same wire protocol, admission, cameras and
contract fields. The policy runs on FlashRT's native path (`OraRtx`: native kernels, CUDA graphs, DFlash 2
speculative text; FlashRT `docs/ora_rtx_sm120.md`). Stations and clients connect unchanged.

## Layout

- `serve.py`: the official `StreamingInferenceServer` with this backend. The cameras' JPEGs are decoded ahead of
  the official parser, which then finds each image already decoded: on the GPU by FlashRT's decoder where the
  card's library has it (the frames stay on the device; its pixels are libjpeg's, the official decoder's bit for
  bit), else by the official function, the cameras concurrently (`--jpeg`).
- `session.py`: `OraFlashRtBackend`, the episode backend the official server drives. One episode is one resident
  model sequence. Every turn runs on one worker thread that owns the model and its graphs.
- `fleet.py`: `OraFleetBackend`, the same for several robots at once (`--robots N`): the official protocol over
  `flashrt_nexus.fleet` (a lease and a clock per robot, the stage scheduler).
- `provider.py`: `OraProvider`, the model side of that (`docs/fleet_serving.md`): OraRtx's stages and sessions and a
  request as a turn of those stages, with no protocol in it.
- `targets.py`: the cards FlashRT serves Ora on, one row per GPU architecture: its program, its kernel library and
  the checkpoint pairs measured on it. `provider.ora_model` loads the row's program; a launcher asks from the shell
  (`python targets.py 9.0` prints `sm90 fp8 mixed`, `python targets.py 10.0` `sm100 mixed fp8 bf16`: the default
  first).
- `robots.py`: virtual robots on a chunk-playing robot's clock, with recorded observation streams or drawn frames
  (a load generator for any Ora streaming server).
- `protocol_probe.py`: the protocol's turns against any Ora streaming server (decode options, proprioception
  options, operator chat with and without media, an authored plan, an episode with other cameras), printing what
  the server answered.
- `media.py`: the host side of media turns with Ora's own code (the checkpoint's adapter): a chat with an uploaded
  image or video, an authored plan's tokens, a video's cost.
- `fleet_run.py`: the same robots in process (no network, no official package): what one card carries and the stage
  times its scheduler measures.
- `cards.py`: several cards. A worker process per card and a front that admits, places or refuses every robot from
  what the workers report ([`docs/fleet_admission.md`](../../docs/fleet_admission.md)).

## What the session adds to the model

- **Vision reuse.** The frames of the last encoded observation are kept on the host. A byte-equal observation reuses
  the tower output (same input, same buffers: exact).
- **Speculative re-sent turn.** Right after a reasoning turn ends, the worker takes a capsule of the episode state
  (`OraRtx.capsule()`) and computes the turn of the frame the client is about to re-send: observe with the reused
  tower output, route, action. When the observation arrives:
  - if its frames, state and decode options are byte-equal to the predicted ones, the computed turn is the
    turn (same inputs, same state, same sampling distribution);
  - otherwise the capsule is restored and the turn runs normally.
- **Sampling controls.** The adaptive action temperature, the repeat guard and the preserved context live in the
  model as device scalars, so a capsule carries them.

## What of the protocol is served

Everything the official TensorRT-LLM and SGLang backends serve:

| Part of the official protocol | This backend |
|---|---|
| Observations, routes, reasoning text, action chunks, task done, debug fields | served |
| Decode options per observation (`temperature` / `top_k`, `text_*`, `action_*`) | resolved as the official backends do (the field of its kind, else the common one, else the server's). An action top-k other than the server's is that turn's own: its action slots run eagerly and are not shared with other robots |
| Reasoning text at a temperature | the program samples (top-k 1 to 64); with the drafter each verify round is speculative sampling against its drafts, so the text is distributed as the target's own samples. The hello message says `text_top_k_max: 64`; a request with another top-k at a temperature (0, which is no top-k for the official backends, or more than 64, in `text_top_k` or the common `top_k`) is refused where it arrives, before its turn starts |
| Proprioception options | the turn without its state text; the training noise by the official function |
| Operator chat on an observation (`user_chat`) | the reply is forced through the text route and never holds task-done; the first message of a chat stands on its frame, the following ones are text alone until an action turn; the message's frame is expected again afterwards and its turn computed ahead |
| Chat replies without reasoning | served |
| Chat with an uploaded image or video, chat without an observation, video sampling controls, the video cost estimate | lowered by the checkpoint's own adapter (`media.py` calls Ora's `prepare_media_chat`, off the worker thread), then appended as the model's `observe_prefix` takes it: media tokens of any size, the training K / V lifetimes of a video's patches |
| Externally authored plans (`assistant_prefill`) | the observation, then the authored assistant turn appended without decoding |
| Episodes that declare their own cameras (within `--max-image-tokens`; `0`: only the `--camera` shapes, as the official servers) | served on the model's general vision path (slower than the server's own cameras, which run from the captured graph) |
| Action-turn overrides (`minimum_action_turns`) | not served, as by the official backends |

With several robots a chat message or an authored plan is a turn of its robot's episode that answers no chunk
request (`Lease.aside`): the robot is at rest while it is answered and the reply's verify rounds are scheduled among
the other robots' stages like reasoning. A policy served without its drafter decodes text serially, as one stage.

## Prerequisites

- FlashRT with `libflashrt_hybrid_sm120.so` built for SM 12.0 (FlashRT `docs/ora_rtx_sm120.md`), with
  `libflashrt_hybrid_sm110.so` and the `thor-fa4` extra on Jetson AGX Thor (`docs/ora_thor_sm110.md`), with
  `libflashrt_hybrid_sm100.so` and the `thor-fa4` extra on a B200 (`docs/ora_b200_sm100.md`), with
  `libflashrt_hybrid_sm90.so` on an H100 / H200 (`docs/ora_rtx_sm90.md`), or with `libflashrt_hybrid_sm80.so` on an
  A100 / A800 (`docs/ora_rtx_sm80.md`); `provider.ora_model` picks the program by the card.
- The `Amazon-FAR/Ora-NVFP4` policy and `Amazon-FAR/Ora-DFlash2-NVFP4` drafter; on a B200 and on an H100 / H200 also
  the `Amazon-FAR/Ora-FP8` and `Amazon-FAR/Ora-DFlash2-FP8` pair; on a B200 also the unquantized release,
  `Amazon-FAR/Ora-BF16` with `Amazon-FAR/Ora-DFlash2-BF16`. The program reads which pair a directory holds from
  the checkpoint's `config.json`: the server takes the two directories and no precision.
- An Ora checkout (the `ora` package: the official server, protocol and harness).

## Run

From the Ora checkout, with FlashRT on `PYTHONPATH`:

```bash
python <FlashRT-Nexus>/examples/ora_robot/serve.py --policy <Ora-NVFP4> --drafter <Ora-DFlash2-NVFP4> --port 23171 \
  --camera base_0_rgb=450x600 --camera left_wrist_0_rgb=450x600 --camera right_wrist_0_rgb=450x600
```

(`python -m examples.ora_robot.serve` works too where no other `examples` package is installed; the TensorRT-LLM
wheel of the official environment installs one.)

The other pairs of a card are served by the same command with their directories, for one robot or several; on a
B200 the unquantized release:

```bash
python <FlashRT-Nexus>/examples/ora_robot/serve.py --policy <Ora-BF16> --drafter <Ora-DFlash2-BF16> --port 23171 \
  --camera base_0_rgb=450x600 --camera left_wrist_0_rgb=450x600 --camera right_wrist_0_rgb=450x600
```

The server prints `ORA_NATIVE_READY` once the graphs are captured and the warm-up turns have run. Options:
- `--no-graphs`: eager turns;
- `--no-speculate`: no speculative re-sent turn;
- `--jpeg device|nvjpeg|host`: where the cameras' JPEGs are decoded. `device` (the default where the card's
  FlashRT library has the decoder: SM 10.0): on the GPU, entropy decode included, with the pixels of the official
  decoder bit for bit; an image that is not a plain baseline JPEG goes to the official decoder. `nvjpeg`: nvJPEG
  through torchvision, whose chroma upsampling and IDCT are not libjpeg's (the pixels differ: on hard chroma edges
  by up to half the range). `host`: the official decoder, the cameras concurrently (the default elsewhere);
- `--serial-jpeg`: the official one-after-another decode;
- `--frames-ahead`, `--act-ahead`, `--awake` (off by default): the host's part of a robot's request beside the
  device's work instead of between its stages; the tokens and actions are the same bits.
  `--frames-ahead` (one robot, `--jpeg device`): the decode of an observation's frames is launched the moment the
  message is read, and the worker takes them on to the vision tower; the message's admission, its accepted answer,
  the turn's hand-over to the worker and its token ids are done meanwhile;
  `--act-ahead`: the action program is launched as soon as its route is read, and the turn's bookkeeping behind it
  (FlashRT `OraRtx.host_ahead`);
  `--awake`: while a robot is connected, a process of idle priority per serving thread keeps the thread's core from
  resting between two requests (`flashrt_nexus/awake.py`: a core each); what the host does for a request otherwise
  starts on a core that has just woken up;
- `--action-temperature`, `--action-top-k`, `--text-temperature` (0: greedy text), `--text-top-k`,
  `--max-context-tokens`, `--max-text-tokens` (the most tokens of one reasoning turn or chat reply, 2048).

At the limits: an episode that outgrows `--max-context-tokens` ends with the error `token_limit: context full`
(nothing is written by the turn that does not fit); a text turn that reaches `--max-text-tokens` ends with
`text turn exceeded max_text_tokens` (decoded with the drafter, also a turn whose closing round is the one that
reaches it). Both close the session, as every backend error does on the official server. Task done as the route
token is the task-done event alone, with no route message before it, as the official backends send it. The debug
fields are the official TensorRT-LLM backend's names (`server.*` with `prepare_ms`, `decode_ms`, `turn_ms`, the
token counts; `anti_stall.*`). With several robots `prepare_ms` is not reported and `decode_ms` only by a turn that
decoded its own action (a shared stage decodes for all its turns), and `timing.total_ms` runs from the request's
arrival to its chunk: the wait behind the other robots' stages and the phase hold are in it. A chat reply leaves the
action sampling as the action turns left it.

`python protocol_probe.py --url ws://127.0.0.1:23171` walks a running server through the table above.

## Several robots

```bash
python <FlashRT-Nexus>/examples/ora_robot/serve.py --policy <Ora-NVFP4> --drafter <Ora-DFlash2-NVFP4> --port 23171 \
  --robots 3
```

`--robots N` serves N concurrent episodes from the one model (`fleet.py`): a session of episode state per robot, and
the stage scheduler of `flashrt_nexus` decides between units of work (observe, action tokens, one reasoning round)
which robot's turn runs next: action requests by deadline, reasoning one round at a time, action turns of several
robots in shared weight passes -- and, on a B200, their steady observations too (`--batch-observe`). One RTX PRO 6000 Blackwell Server Edition, reference station in real time, median
action request latency and chunks the station counts late per episode (of 119):

| Robots | This example | Ora SGLang | Ora TensorRT-LLM (a process per robot) |
|---|---|---|---|
| 1 | 56 ms, 6 late | 134 ms, 114 late | 90 ms, 6 late |
| 2 | 56 ms, 5 late | 190 ms, 119 late | 173 ms, 110 late |
| 3 | 81 ms, 10 late | 245 ms, 119 late | 273 ms, 118 late |

The official session-isolation test passes (every robot's transcript is identical alone and concurrent). Design,
options, measurements and limits: [`docs/robot_fleet.md`](../../docs/robot_fleet.md). `robots.py` runs virtual
robots on that clock against any Ora streaming server (`--clients 3`, drawn frames unless `--obs` gives recorded
streams).

## Several cards: who is served, and where

```bash
python <FlashRT-Nexus>/examples/ora_robot/cards.py --policy <Ora-NVFP4> --drafter <Ora-DFlash2-NVFP4> \
  --gpus 0,1,2,3,4,5,6,7 --robots 10
```

One worker process per card, each with its own model and scheduler. Every robot states its clock (a request every
`--period-ms`, the chunk due `--budget-ms` after the previous one started); the front admits it onto a card where it
and the robots already there stay on time, or refuses it and says why. Nothing is configured per card: what a card
carries is computed from the stage times its worker measured. The guide, with every setting and the measurements
(8 x A800, one RTX PRO 6000 against the official stacks): [`docs/fleet_admission.md`](../../docs/fleet_admission.md).

Eight A800s (FlashRT's SM 8.0 path, 97 ms per request), drawn-frame robots:

| Robots that ask | Result | On time |
|---|---|---|
| 10 on the station's clock (a chunk every 166.7 ms) | 8 placed, one per card; 2 refused | 99.8 % |
| 18 at half rate | 16 placed, two per card; 2 refused | 100 % |
| 20 at half rate, `--no-admission` | all taken, three on four of the cards | on those cards 98.6 % |
| 4 on the station's clock + 9 at half rate, `--placement pack` | 12 placed; 1 refused | 100 % |

One RTX PRO 6000, four robots on the station's clock ask: two are placed (52 ms, 100 % on time), two refused.

## Results

Official: the Ora TensorRT-LLM serving stack with the same checkpoints. Both stacks run behind the official harness,
station, tasks and client; latencies are the client's, per request.

### RTX 5090

Same host, seeds 0-4 x 3 tasks (15 episodes), real-time simulator clock.

| | Official | FlashRT native + this session | Speedup |
|---|---|---|---|
| Action request, p50 / p95 | 95.1 / 100.6 ms | **51.2 / 54.6 ms** | **1.86x / 1.84x** |
| Request with reasoning text, p50 / p90 | 250.2 / 281.6 ms | **132.0 / 162.0 ms** | **1.90x / 1.74x** |
| All requests, p99 / max | 270.1 / 311.7 ms | 144.1 / 182.3 ms | 1.87x / 1.71x |
| First request of an episode (median) | 304 ms | 171 ms | 1.78x |
| Model time per episode (median) | 12.2 s | 6.7 s | 1.83x |
| Action chunks that arrived late (underflows) | 86 | 71 | |
| **Task success** | **9 / 15** | **11 / 15** | |

Per task (5 seeds each): count one into opaque box 5/5 and 5/5; in-hand transfer 4/5 and 4/5 (the same seed fails);
turn mug right side up 0/5 and 2/5. Actions are sampled, so single episodes flip between runs.

The speculative re-sent turn hides 42 ms (median) of each reasoning request: the re-sent frame's observe and action
turn run while the response travels. All 89 re-sent observations in these runs matched their prediction.

### RTX PRO 6000 Blackwell Server Edition

One card on Hugging Face Jobs (600 W, ECC on), both stacks on the same machine, seeds 0-9 x 3 tasks (30 episodes
each; the official seeds 0-4 ran before and 5-9 after the native run). The container has no GPU graphics, so the
simulator renders on the CPU and the station runs in lockstep: the latencies are the model's, and the success rates
are not comparable with the real-time runs above.

| | Official | FlashRT native + this session | Speedup |
|---|---|---|---|
| Action request, p50 / p95 | 88.0 / 92.4 ms | **54.7 / 57.4 ms** | **1.61x / 1.61x** |
| Request with reasoning text, p50 / p90 | 241.5 / 282.9 ms | **145.2 / 169.2 ms** | **1.66x / 1.67x** |
| All requests, p99 | 258.4 ms | 155.0 ms | 1.67x |
| First request of an episode (median) | 312 ms | 192 ms | 1.62x |
| Model time per episode (median) | 11.4 s | 7.0 s | 1.63x |
| **Task success** | **22 / 30** | **22 / 30** | |

Per task (10 seeds each): count one into opaque box 10/10 and 10/10; in-hand transfer 8/10 and 7/10 (seeds 1 and 9
fail in both); turn mug right side up 4/10 and 5/10. The speculative re-sent turn hid 47 ms (median) of each reasoning
request; all 161 re-sent observations matched.

### H100

One H100 80 GB, FlashRT's SM 9.0 path (FlashRT `docs/ora_rtx_sm90.md`) and the official TensorRT-LLM server on the
same machine with the same FP8 checkpoints (`Ora-FP8`, `Ora-DFlash2-FP8`); the station in real time with GPU
rendering, seeds 0-4 x 3 tasks (15 episodes).

| | Official | FlashRT native + this session | Speedup |
|---|---|---|---|
| Action request, p50 / p95 | 104.9 / 109.5 ms | **58.5 / 65.3 ms** | **1.79x / 1.68x** |
| Request with reasoning text, p50 / p90 | 253.1 / 281.7 ms | **148.3 / 172.6 ms** | **1.71x / 1.63x** |
| First request of an episode (median) | 288 ms | 176 ms | 1.64x |
| Model time per episode (median) | 13.6 s | 7.6 s | 1.79x |
| Action chunks that arrived late (underflows) | 1647 | 82 | |
| **Task success** | **11 / 15** | **11 / 15** | |

Per task (5 seeds each): count one into opaque box 5/5 and 5/5; in-hand transfer 3/5 and 5/5; turn mug right side up
3/5 and 1/5. The official answer (105 ms) is later than the station's 101 ms, so nearly every chunk of it arrives
late. With the mixed NVFP4 pair the native path solves 12 / 15 at 61.1 / 66.5 ms. Several robots on this card:
[`docs/fleet_admission.md`](../../docs/fleet_admission.md).

### H200

One H200 on Hugging Face Jobs, the same program and FP8 checkpoints, both stacks on the same machine, seeds 0-4 x 3
tasks (15 episodes each). The container has no GPU graphics: the station runs in lockstep, as on the RTX PRO 6000
above.

| | Official | FlashRT native + this session | Speedup |
|---|---|---|---|
| Action request, p50 / p95 | 92.4 / 94.6 ms | **47.2 / 49.7 ms** | **1.96x / 1.90x** |
| Request with reasoning text, p50 / p90 | 219.5 / 240.5 ms | **124.2 / 148.8 ms** | **1.77x / 1.62x** |
| First request of an episode (median) | 253 ms | 162 ms | 1.56x |
| Model time per episode (median) | 11.9 s | 6.1 s | 1.94x |
| **Task success** | **12 / 15** | **12 / 15** | |

### B200

One B200 in a cloud container, FlashRT's SM 10.0 path (FlashRT `docs/ora_b200_sm100.md`) with the mixed NVFP4 pair;
the station in real time with GPU rendering, seeds 0-9 x 3 tasks (30 episodes). The cameras' JPEGs are decoded on
the GPU with the official decoder's pixels (`--jpeg device`, the default on this card).

| | FlashRT native + this session (the defaults) | with the FP8 x BF16 rows kernel on the verification rounds alone (`FRT_SM100_UMMA_E4M3_MIN_ROWS=13`) |
|---|---|---|
| Action request, p50 / p95 | **21.1 / 22.5 ms** | 22.1 / 23.6 ms |
| Request with reasoning text, p50 / p90 | **58.5 / 74.0 ms** | 60.9 / 75.3 ms |
| All requests, p99 / max | 64.4 / 125 ms | 65.1 / 97 ms |
| First request of an episode (median) | 82 ms | 83 ms |
| Model time per episode (median) | 2.8 s | 2.9 s |
| Action chunks that arrived late (underflows), of 3600 | 30 (one per episode) | 30 |
| **Task success** | **24 / 30** | **22 / 30** |

Per task (10 seeds each): count one into opaque box 10/10 and 10/10; in-hand transfer 8/10 and 8/10; turn mug right
side up 6/10 and 4/10. A reasoning turn's text takes 1.7 ms and 3.3 ms per verify round (8.7 tokens a round in these
episodes). This run's host was a quiet one; on a busy host a request takes 27 to 30 ms, and 21 to 23 ms again with
`--frames-ahead --act-ahead --awake`.

Several robots on this card (`--robots N`, virtual robots on the station's clock; request to action p50 / p99 over
the time all of them are there, on a busy host): 4 robots 30.8 / 41.1 ms; 8 robots 44.2 / 66.0 ms; 9 robots 55.0 /
81.1 ms, the most that keep the station's 100 ms in every chunk; 11 robots 95.1 / 137 ms, the most that are answered
within the control period in every chunk; 12 robots 151 / 182 ms, 86 % within the period. With the `abc-sim` cameras
11 robots keep the 100 ms (55.9 / 86.3 ms), 12 the period (73.2 / 120 ms), and 14 have a median of 148 ms with 72 %
inside the period. Steady observations of robots that wait together, their action turns and the tails after them
share their weight passes here, with the bits of each robot's own turn. The table, next to the numbers SGLang
publishes for this card: [`docs/fleet_admission.md`](../../docs/fleet_admission.md).

The unquantized release (`Ora-BF16` with `Ora-DFlash2-BF16`, every weight product on BF16 weights) on the same card
and station, the same 30 episodes, on a busy host:

| | FlashRT native + this session |
|---|---|
| Action request, p50 / p95 | 40.0 / 41.8 ms |
| Request with reasoning text, p50 / p90 | 98.6 / 115.7 ms |
| First request of an episode (median) | 139 ms |
| Model time per episode (median) | 5.2 s |
| Action chunks that arrived late (underflows), of 3600 | 140 |
| **Task success** | **23 / 30** |

Per task: count one into opaque box 10/10; in-hand transfer 8/10; turn mug right side up 5/10. A virtual robot's
request takes 39.8 / 46.3 ms (p50 / p99) on that host, 33.5 / 35.6 ms with `--frames-ahead --act-ahead --awake` and
32.6 / 33.4 ms on a quiet host (SGLang publishes 43.3 / 47.9 ms for this pair on this card). Several robots, on the
busy host: 4 robots 46.3 / 67.4 ms, the most that keep the station's 100 ms in every chunk (5 do in 99.3 %); 6
robots 88.9 / 136 ms, the most that are answered within the control period in every chunk; 7 robots 144 / 169 ms,
97 % within the period. Their observations, action turns and tails share their passes as the quantized pairs' do.
The server holds 22.0 GiB with one robot and 60.0 GiB with room for twenty-four.

### Jetson AGX Thor

One Thor (MAXN, clocks locked), both stacks on the same board behind the official ABC Crank station and client. The
official stack is the TensorRT-LLM server with its SM110 patches (cuBLASLt NVFP4, SDPA vision attention); the native
one is FlashRT's SM 11.0 path (FlashRT `docs/ora_thor_sm110.md`) behind this session. Sustained closed loop with the
simulator on the same board reaches the runs' 72 C stop in about two minutes, so success is measured on the lockstep
clock (the `abc-sim` preset's own; the client waits before a request while the board is above 64 C, and the station
waits with it), and latency on real-time 60-chunk runs of `count_one_into_opaque_box`, seed 0.

| Real time | Official | FlashRT native + this session | Speedup |
|---|---|---|---|
| Action request, p50 / p95 / p99 | 420 / 423 / 978 ms | **164 / 174 / 429 ms** | **2.56x / 2.43x / 2.28x** |
| First request of an episode | 1497 ms | 827 ms | 1.81x |
| Wall time for the 60 chunks (10 s of actions at 30 Hz) | 28 s | 13 s | 2.15x |

A 5-step chunk plays 166.7 ms and the station asks for the next one ahead of time: neither server keeps the queue
filled on Thor (59 and 60 of the 60 chunks arrive late), so one board serves one robot.

Lockstep, the six tasks whose simulator assets are on the board, same seeds on both servers, the official context
capacity of 16384 tokens:

| Task, seeds | Official | FlashRT native + this session |
|---|---|---|
| Count one into opaque box, 0-2 | 3 / 3 | 3 / 3 |
| Count two into opaque box, 0-2 | 3 / 3 | 3 / 3 |
| Put plastic bottles in bin, 0-2 | 1 / 3 | 2 / 3 |
| Throw plastic bottles in bin, 0-2 | 3 / 3 | 3 / 3 |
| Ball tray balancing, 0-2 | 0 / 3 | 0 / 3 |
| Sort lego blocks, 0 | 0 / 1 | 0 / 1 |
| **Task success** | **10 / 16** | **11 / 16** |

The failed bottle and lego episodes on both servers end with the context full: the policy keeps every reasoning
turn's text for the episode, and both runtimes refuse a turn once that and the turn exceed the 16384-token capacity.
