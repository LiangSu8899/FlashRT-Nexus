# Fast-RUA 27B on an RTX 5090 with a vLLM reference producer

The model and DFlash2 draft run in vLLM. FlashRT RTC handles action chunks and Nexus schedules host work. The native FlashRT text target under development cannot serve this camera loop. All timings here describe the reference setup.

This scenario runs a local Fast-RUA policy in a **closed-loop LIBERO-PRO simulation**. A 20 Hz MuJoCo loop continues to advance while the model thinks. During decoding, fresh images can cancel the current answer. During motion, Nexus may schedule a short speculative tool call. A completed answer still has to match the actual contact, motion, destination and camera evidence before it can be used.

Follow the [archived setup and conversion instructions](https://github.com/flashrt-project/FlashRT/blob/d0ea14546d0ac67b85b05a0cddd540e0dc3316cb/examples/blackwell/fast_rua/README.md) in a fresh directory. Immediately after the FlashRT clone and before installing dependencies, pin that new checkout with the commands below. Use a separate directory for native FlashRT development.

```bash
git -C "$ROOT/FlashRT" fetch origin d0ea14546d0ac67b85b05a0cddd540e0dc3316cb
git -C "$ROOT/FlashRT" checkout --detach d0ea14546d0ac67b85b05a0cddd540e0dc3316cb
```

Use physical device 0, a dedicated RTX 5090 with 32 GB, Linux x86-64 with working NVIDIA EGL, CUDA 13, Python 3.12, CMake and a C++17 compiler. No Pi0.5 checkpoint or native Pi0.5 backend is needed.

## Run one episode

With the same `ROOT` as the producer instructions, fetch the public dependencies once. The scenario copies the harness into the run directory before adding its simulator adapter. Keep the dependency checkouts clean.

```bash
set -euo pipefail
cd "$ROOT"
export SCENE="$ROOT/FlashRT-Nexus/scenarios/fast_rua"
mkdir -p deps
fetch_source() {
  git init -q "deps/$1"
  git -C "deps/$1" fetch -q --depth 1 "https://github.com/$2.git" "$3"
  git -C "deps/$1" checkout -q --detach FETCH_HEAD
}
fetch_source Fast-RUA roboterax/Fast-RUA 51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd
fetch_source LIBERO RLinf/LIBERO a8323074d93a09e32bd898630a70531b1f51bc77
fetch_source LIBERO-PRO RLinf/LIBERO-PRO d1e11fb181b8544487d27742c0caa3a4d46452ad
fetch_source sam3 facebookresearch/sam3 a922b94a49a24e442a452361d1cc661bd969d2f4
python3.12 -m venv "$ROOT/simulator"
"$ROOT/simulator/bin/python" -m pip install -r "$SCENE/requirements.txt"
"$ROOT/simulator/bin/python" -m pip install --no-deps robosuite==1.5.2 mink==1.4.0
```

The engine and simulator use different NumPy environments. The two final wheels are installed separately because their declared Mink and MuJoCo pins conflict. This scenario uses the harness's own MuJoCo control, with the tested versions above. Keep this setup private to the simulation. Use the CUDA-enabled PyTorch wheels compatible with your driver. Check that the assets and initial states are real files if your checkout uses Git LFS. Review the checkpoint and simulator terms. Run generated code only inside an isolated simulation account without credentials or access to a physical robot.

```bash
run_rua() {
  "$ROOT/simulator/bin/python" "$SCENE/run.py" \
    --flashrt "$ROOT/FlashRT" --engine-python "$ROOT/engine/bin/python" \
    --harness "$ROOT/deps/Fast-RUA/harness" --libero "$ROOT/deps/LIBERO" \
    --libero-pro "$ROOT/deps/LIBERO-PRO" --sam3 "$ROOT/deps/sam3" \
    --model "$ROOT/weights/mixed" --draft "$ROOT/weights/draft" \
    --sam-checkpoint "$ROOT/weights/sam/sam3.pt" "$@"
}
run_rua --check --run "$ROOT/check-01"
run_rua --run "$ROOT/one-01" --task libero_object_t0 --seed 17
```

The first command builds the CPU scheduler and checks the Python imports and worker without starting the 27B model. The second runs **one** dynamic episode, including a 55 mm target shift at tick 13. No demonstration trajectory is replayed. Keep ports 23483 and 23484 free or pass `--port` to change the pair. Use a short, new run path for each invocation.

Cold CUDA compilation may take several minutes. To reuse FlashInfer kernels, append `--flashinfer-workspace "$ROOT/jit-5090"` to the second command from the first run onward. Keep the same absolute workspace path and software stack across runs. Only the engine receives this setting. Choose a new private workspace when the stack changes. By default each run builds privately under its own `home`. The alternative `--flashinfer-cache` copies a trusted cache into the run directory and may trigger a full rebuild because build files contain absolute paths. Use only trusted, user-owned build artifacts.

The controller prints the result and closes both services. Success comes from LIBERO. A failed task is a valid outcome. Infrastructure errors stop the command. The simulator uses the original harness worker for generated code, with additional checks before overlapping a partial tool call. Never expose these loopback endpoints to other hosts.

## Read the result

| Path under the run directory | What to inspect |
| --- | --- |
| `episodes.jsonl` | Success, timed episode seconds, turns, termination and errors |
| `results/1/<task>_<seed>/` | Controller log, physical ticks, original verdict and optional disturbance coordinates |
| `results/1/<task>_<seed>/predict.jsonl` | Candidate budget, closure checks, selected and rejected predictions |
| `logs/stream.jsonl` | Session append, cancel, native cache lookup, lease and handoff events |
| `logs/engine.log`, `logs/vision.log` | vLLM capacity, SAM3 memory and diagnostics |

The default is one attempt. `--suite` explicitly requests 36 starts. Combining it with `--repeat 5` requests 180 episodes for this policy and can occupy the card for over an hour. Neither flag starts any baseline. See [performance and CPU-only reproduction](PERFORMANCE.md) before scheduling new trials.

## Code map

- `run.py` owns private paths, offline services and episode accounting. Only the simulator in `sim/` knows the fixture's object name and displacement.
- `rua_control/episode.py` installs process-local hooks and primes the static prompt during reset. `controller.py` overlaps eligible tools with decoding using FlashRT RTC. `wire.py` verifies an episode-specific message stream with the producer.
- `camera.py` and `observer.py` read a live JPEG mailbox. The simulator exports an image every fourth tick and on fixture events. A changed view can revoke an in-flight decode. The next request appends verified feedback or restarts from a native cache match.
- `tickets.py` manages Nexus worker tickets. `admission.cpp` binds the host scheduler to the request generation, freshness and capacity checks in `admission.py`. Holds, releases and partial-page copies remain with the producer.
- `branch.py` holds branch state. `prediction.py` constrains grasp and transfer candidates. `identity.py` and `recovery.py` recheck the RGB-D track before contact and request replanning on conflicts. Late or invalid candidates are discarded.

The user-facing scope is one GPU, one model pair and one simulator at a time. This example uses the upstream [Fast-RUA](https://github.com/roboterax/Fast-RUA) harness, [RLinf LIBERO](https://github.com/RLinf/LIBERO), [LIBERO-PRO](https://github.com/RLinf/LIBERO-PRO) and [SAM3](https://github.com/facebookresearch/sam3) as external dependencies. It does not export a hardware controller.
