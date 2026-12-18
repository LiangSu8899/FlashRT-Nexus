# Pi0.5 native overlay checks

The action-chunk and embedded gates use the same native runtime factory. The producer supplies the robot action dimension and passes a callback to `export_model_runtime`. That callback installs real image and action verbs while the STAGED declaration is valid. FlashRT releases the temporary declaration. Nexus holds one published runtime and releases it once.

Build the native verbs from the same FlashRT revision as the producer. Use a matching build of the exec and runtime libraries and the opt-in native FA2 library. Keep the Python ABI and CUDA architecture consistent. A stale binary can fail at dynamic load before any model test.

On Linux with an RTX 5090 we built the Pi0.5 frontend using the following options after building FlashRT's Python kernels and native FA2 library.

```bash
cmake -S "$FLASHRT_DIR/cpp" -B "$FLASHRT_DIR/cpp/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DFLASHRT_ENABLE_NATIVE_CPP=ON -DFLASHRT_CPP_WITH_PI05=ON \
  -DFLASHRT_CPP_WITH_PI05_SM120_TARGET=ON \
  -DFLASHRT_CPP_FA2_LIBRARY="$FLASHRT_DIR/flash_rt/libflashrt_fa2_raw.so"
cmake --build "$FLASHRT_DIR/cpp/build" --target flashrt_cpp_pi05_c -j4
```

Run from the Nexus checkout with `NEXUS_LIB` pointing at the CUDA backend and `PI05_CHECKPOINT` pointing at the PyTorch LIBERO checkpoint including normalization assets. The local FP8 run used cuBLAS 13.1.1.3. The older 13.0.2.14 FP8 path returned code 15 in this environment. Set `CUBLAS_DIR` to the tested package's library directory before the Python process starts. No system library change is required.

```bash
(
  set -eu
  export PI05_LIB="$FLASHRT_DIR/cpp/build/libflashrt_cpp_pi05_c.so"
  export LD_LIBRARY_PATH="$CUBLAS_DIR:$FLASHRT_DIR/flash_rt:$FLASHRT_DIR/exec/build:$FLASHRT_DIR/runtime/build:${LD_LIBRARY_PATH:-}"
  python -m unittest discover -s tests -p test_pi05_overlay.py
  python tests/gate_pi05_action_chunk.py --checkpoint "$PI05_CHECKPOINT"
  PI05_PRECISION=fp16 python tests/gate_pi05_embedded.py
  python tests/gate_pi05_action_chunk.py --checkpoint "$PI05_CHECKPOINT" --fp8
  PI05_PRECISION=fp8 python tests/gate_pi05_embedded.py
)
```

| Precision | Action chunk vs. synchronous tick | Embedded calls | Embedded p50 | Maximum |
| --- | --- | --- | --- | --- |
| FP16 | 10 × 7, max absolute difference 0 | 8 | 30.716 ms | 30.738 ms |
| FP8 | 10 × 7, max absolute difference 0 | 8 | 19.991 ms | 20.008 ms |

The gates also exercised repeated inputs, a changed seed and snapshot restore. These are Pi0.5 integration checks. The separate Fast-RUA example uses a different model, producer and timing boundary.
