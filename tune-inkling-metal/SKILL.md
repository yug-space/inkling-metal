---
name: tune-inkling-metal
description: Tune and validate Inkling 2 Mini Metal kernels for the user's Apple Silicon Mac and local llama.cpp workload. Use for NVFP4 threadgroup sizing, expert-weight reuse, depth mixing, DFlash 2 verification, and like-for-like local inference benchmarks.
---

# Tune Inkling Metal

Use the existing GGUF and adapter selected by the user. Record their formats, chip, unified memory, power state, context length, and workload. Preserve the model format between comparisons. The supplied kernels target Apple Silicon Metal and llama.cpp b12649. The NVFP4 path supports 1,152 input channels, 2,304 output rows, 128 experts and eight routes. Check the tensor and launch geometry before porting it to another model or backend.

## Build and check

Call the bundled builder from the user's workspace. The default output is `artifacts/runtime` in that workspace. Set `HUMANIFY_RUNTIME_DIR` to use another directory. The experimental build contains the threadgroup selector and the optional DFlash 2 backport. It can also run ordinary decoding.

```sh
HUMANIFY_EXPERIMENTAL_DFLASH2=1 /path/to/tune-inkling-metal/scripts/build.sh
```

For isolated tests, use a Python environment with NumPy, MLX, and the pinned llama.cpp tree's `gguf-py`. Use the actual checkpoint as `$model` and the skill directory as `$skill`.

```sh
for threads in 128 32 64 256; do
    python "$skill/scripts/check_nvfp4.py" "$model" --threads "$threads"
    python "$skill/scripts/bench_nvfp4_verify.py" "$model" --threads "$threads" \
        > "nvfp4-$threads.json"
done
```

The check compares against GGUF dequantization and a float64 dot product. The sweep checks equality against the separate-route shader, including disabled routes and broadcast inputs. Look at widths and expert overlap representative of the workload. The reported paired times include route-map overhead. Repeat close comparisons in reverse order.

## Test the whole model

Point an isolated `llama-server` at the same checkpoint and adapter for each run. Use the existing server flags and prompts as a starting point. Keep one model server loaded at a time when measuring on a memory-constrained Mac. The experimental executable is `artifacts/runtime/llama-humanify-dflash2/llama-server`.

- Set `HUMANIFY_NVFP4_THREADS` to 32, 64, 128, or 256 when starting the test server. Use 128 as the control. This changes the NVFP4 dispatch, whose SIMD groups still have 32 lanes.
- Set `HUMANIFY_NVFP4_VERIFY=1` to test paired routes at widths 2–8. Compare it against 0 with the same executable and drafter settings. Pairing only saves reads when routes share experts. DFlash 2 also requires an Inkling-compatible drafter and `--spec-type draft-dflash2 --spec-draft-model PATH`.
- Set `HUMANIFY_DEPTH_MIX=0` or 1 to compare the depth-mixing graph. The default is enabled.
- Run `scripts/bench_chat.py OUTPUT --url URL` for fixed-length greedy decoding with a loaded adapter, or `scripts/bench_rewrites.py OUTPUT --url URL --max-tokens 128` for whole-reply latency and preserved facts.

Compare median throughput, whole-reply latency and generated output. Check that the tuned path actually runs for the workload. Report changes in greedy text and inspect them before recommending a configuration. Keep the existing setting if the speed difference is within run-to-run variation. Return the selected environment variables and reproduction command. Edit dispatch geometry or shader source only when the measurements point to a specific bottleneck. Re-run the numerical checks after changing either.
