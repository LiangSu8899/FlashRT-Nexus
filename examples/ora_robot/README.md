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

From the Ora checkout, with FlashRT and this repository on `PYTHONPATH`:

```bash
python -m examples.ora_robot.serve --policy <Ora-NVFP4> --drafter <Ora-DFlash2-NVFP4> --port 23171 \
  --camera base_0_rgb=450x600 --camera left_wrist_0_rgb=450x600 --camera right_wrist_0_rgb=450x600
```

The server prints `ORA_NATIVE_READY` once the graphs are captured and the warm-up turns have run. Options:
- `--no-graphs`: eager turns;
- `--no-speculate`: no speculative re-sent turn;
- `--serial-jpeg`: the official one-after-another decode;
- `--action-temperature`, `--action-top-k`, `--max-context-tokens`.

## Results

Official harness, tasks and client on one RTX 5090, with the simulation station on the same card. Seeds 0-1,
6 episodes:

| | Official runtime (TensorRT-LLM) | FlashRT native + this session |
|---|---|---|
| Model latency per request p50 / p95 | 95.6 / 102.8 ms | **52.1 / 55.9 ms** |
| p99 / max | 262.3 / 322.2 ms | 146.5 / 249.3 ms |
| First request | 296 ms | 170 ms |
| Chunk underflows (reasoning turns) | 37 (37) | 26 (34) |
| Success | 5/6 | 5/6 |

The speculative re-sent turn hides about 45 ms of each reasoning request: the re-sent frame's observe and action
turn run while the response travels. Over 15 episodes, all 82 re-sent observations matched their prediction.
