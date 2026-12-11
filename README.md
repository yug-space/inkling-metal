# Inkling Metal

Three Metal kernels and a llama.cpp integration for local Inkling 2 Mini inference on Apple Silicon. On a 24 GB M4 Pro, the final build decoded at **12.17 tokens/s**, compared with **5.04 tokens/s** on stock llama.cpp b12649. Both runs used the same IQ1_S base and merged Humanify adapter. These were sequential, single-request measurements on a shared laptop.

**[Read the technical post: How I got Inkling 2 Mini decoding 2.4× faster on my Mac](docs/inkling-on-my-mac.md)**

| Source | What it does |
| --- | --- |
| [NVFP4 expert projection](kernels/nvfp4.metal) | Reads the packed block-9 expert weights on the GPU and accumulates each output in FP32. |
| [Routed LoRA projection](kernels/routed_lora.metal) | Processes short FP16 expert projections and skips verified zero blocks. |
| [Depth mixing](kernels/depth_mix.metal) | Fuses softmax and the weighted sum for one query and token across up to 16 depth rows. |
| [Host integration](kernels/llama-b12649.patch) | Selects kernels for supported layouts, reuses normalized states and preserves upstream fallback paths. |

## Run the measured configuration

Use an Apple Silicon Mac with the Xcode Command Line Tools, CMake, curl and Python 3.12. The shell commands below use uv. Allow roughly 20 GB of working disk space for model files, exports and the build. The build verifies the pinned source and release archives, then installs the stock server and a separate patched copy locally.

```sh
git clone https://github.com/yug-space/inkling-metal.git
cd inkling-metal
./kernels/build.sh
uv venv --python 3.12
uv pip install ./artifacts/runtime/llama.cpp-b12649/gguf-py 'numpy==2.5.5' 'safetensors==0.8.0'
./fetch_base.sh
.venv/bin/python fetch_parents.py
.venv/bin/python merge.py
./chat.sh
```

The browser opens at `http://127.0.0.1:8787`. The first launch exports a compact FP16 adapter. Later launches reuse the export. Run the merge once per fresh checkout. Model weights come from the upstream publishers and retain their own terms. [Base GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) · [Humanizer adapter](https://huggingface.co/droyster/inkling-2-mini-humanizer-lora/tree/ca7a971448978acfbb9b08adc211b56c2a9e1884) · [Tweet Writer adapter](https://huggingface.co/unnamedvariable/inkling-2-mini-tweet-writer/tree/edc9d1efb0f0b10e23a37ab6e6c57933755fad7f)

## Reproduce the comparison

Keep one server running at a time. Stop the launcher with Ctrl-C between configurations. Use `HUMANIFY_RUNTIME=stock ./chat.sh` for the upstream baseline, then `./chat.sh` for the final build. Stock uses an expanded FP16 export of the same adapter and needs roughly 4 GB of temporary disk. To isolate the depth changes in the patched build, launch it with `HUMANIFY_DEPTH_MIX=0` and repeat with `HUMANIFY_DEPTH_MIX=1`.

In a second terminal, choose a different output filename for each configuration:

```sh
.venv/bin/python benchmarks/bench_chat.py artifacts/decode-metal.json
.venv/bin/python benchmarks/bench_rewrites.py artifacts/rewrites-metal.json
```

The decode benchmark discards one warmup and times six 48-token greedy completions. The rewrite benchmark measures wall time through the chat API and saves the finished text. For kernel-level checks on the same Mac:

```sh
uv pip install 'mlx==0.32.5'
.venv/bin/python benchmarks/check_nvfp4.py artifacts/runtime/Inkling-2-Mini-UD-IQ1_S.gguf
.venv/bin/python benchmarks/bench_nvfp4.py artifacts/runtime/Inkling-2-Mini-UD-IQ1_S.gguf
.venv/bin/python benchmarks/bench_mlx.py artifacts/humanify-50-50/humanify-50-50-compact.gguf
.venv/bin/python benchmarks/bench_depth.py
```

Per-run timings, output tokens, rewrite replies and selected graph traces are in [benchmark results](benchmarks/results/). The MLX scripts compile the computation from the same Metal files used by the server. Full-model MLX throughput was unmeasured in this experiment.

## Fivefold decode target

The target is 25.21 generated tokens/s on the M4 Pro, five times the recorded stock median of 5.04. To claim a speedup, repeat the stock and candidate runs back-to-back on the same power source using the same IQ1_S weights, adapter strength, prompts and output lengths. Compare the median decode rates, completion latency, generated tokens and factual accuracy of the rewrites.

The experimental head-clipping kernel combines per-channel scaling, an L2 reduction and clipping into one dispatch per tensor. On layer-zero GGUF scales with synthetic activations, it took 19.8 µs for query heads, 15.2 µs for keys and 16.5 µs for relative-position heads. Compiled MLX took 41.0, 21.1 and 38.7 µs respectively. This isolated benchmark includes dispatch overhead. The chat runtime still uses its existing clipping graph. [Kernel measurements](benchmarks/results/head-clip.json)

```sh
.venv/bin/python benchmarks/bench_head_clip.py artifacts/runtime/Inkling-2-Mini-UD-IQ1_S.gguf
```

The experimental DFlash 2 build can pair verification tokens that select the same expert and reuse its packed NVFP4 weights. The [experiment notes](docs/nvfp4-verification.md) cover the Apple Silicon build, isolated projection measurements, and side-by-side rewrite comparison.

The code is released under the [MIT license](LICENSE). The runtime patch targets [llama.cpp b12649](https://github.com/ggml-org/llama.cpp/releases/tag/b12649).
