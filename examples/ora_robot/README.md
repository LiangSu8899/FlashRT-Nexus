# Example — Ora robot episodes on a FlashRT native policy

[Ora](https://github.com/amazon-far/Ora) is a 9B vision-language-action policy that decides on its own when to
think in words and when to act. Every robot step is one observation turn. The policy routes it to an action chunk
or to a reasoning turn; after a reasoning turn the client sends the same frame again for the action.

This example serves Ora behind the **official Ora streaming server**: same wire protocol, admission, cameras and
contract fields. The policy runs on FlashRT's native path (`OraRtx`: native kernels, CUDA graphs, DFlash 2
speculative text; FlashRT `docs/ora_rtx_sm120.md`). Stations and clients connect unchanged.

## Layout

- `serve.py`: the official `StreamingInferenceServer` with this backend. The cameras' JPEGs are decoded
  concurrently ahead of the official parser, which then finds each image already decoded by the same function,
  byte for byte.
- `session.py`: `OraFlashRtBackend`, the episode backend the official server drives. One episode is one resident
  model sequence. Every turn runs on one worker thread that owns the model and its graphs.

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

## Prerequisites

- FlashRT with `libflashrt_hybrid_sm120.so` built for SM 12.0 (FlashRT `docs/ora_rtx_sm120.md`).
- The `Amazon-FAR/Ora-NVFP4` policy and `Amazon-FAR/Ora-DFlash2-NVFP4` drafter.
- An Ora checkout (the `ora` package: the official server, protocol and harness).

## Run

From the Ora checkout, with FlashRT on `PYTHONPATH`:

```bash
python <FlashRT-Nexus>/examples/ora_robot/serve.py --policy <Ora-NVFP4> --drafter <Ora-DFlash2-NVFP4> --port 23171 \
  --camera base_0_rgb=450x600 --camera left_wrist_0_rgb=450x600 --camera right_wrist_0_rgb=450x600
```

(`python -m examples.ora_robot.serve` works too where no other `examples` package is installed; the TensorRT-LLM
wheel of the official environment installs one.)

The server prints `ORA_NATIVE_READY` once the graphs are captured and the warm-up turns have run. Options:
- `--no-graphs`: eager turns;
- `--no-speculate`: no speculative re-sent turn;
- `--serial-jpeg`: the official one-after-another decode;
- `--action-temperature`, `--action-top-k`, `--max-context-tokens`.

## Results

Same RTX 5090 host, the official harness, station, tasks and client, seeds 0-4 x 3 tasks (15 episodes). Official:
the Ora TensorRT-LLM serving stack with the same checkpoints. Latencies are the client's, per request.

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
