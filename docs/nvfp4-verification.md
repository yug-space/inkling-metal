# Reusing NVFP4 expert weights across verification tokens

On a short speculative batch, two tokens routed to the same expert can reuse the same packed weight block. The route pass finds consecutive uses of the same expert across the batch and pairs them. The projection then reads and decodes each weight block once for the pair and accumulates both outputs in FP32 in their original route order. The GPU still uses the existing per-route path for ordinary one-token decoding and for batches wider than eight tokens.

The prototype follows the [routed-weight reuse in mlx-dspark](https://github.com/ARahim3/mlx-dspark/blob/70dd0763b7e69fe18f7232578f5e1a0a0f940a62/src/mlx_dspark/inkling_kernels.py). The benchmark loads block 9 from Inkling's IQ1_S GGUF, keeps its NVFP4 bytes as stored, and feeds the same synthetic FP32 activations to the existing and paired Metal kernels. It times both routing and projection for the paired path. The benchmark asserts equality for all outputs, including cases with disabled routes and a broadcast input.

```sh
.venv/bin/python benchmarks/bench_nvfp4_verify.py artifacts/runtime/Inkling-2-Mini-UD-IQ1_S.gguf
```

With all eight selected experts shared across rows, the paired path was 1.25× to 1.59× as fast as the existing path on this M4 Pro. Partial overlap varied from 0.57× to 1.11×. Those timings were measured on battery on a shared machine. The paired path remains experimental. [Raw microbenchmark results](../benchmarks/results/nvfp4-verify.json)

## Build the benchmark runtime

The experimental build applies the [Inkling DFlash 2 backport](../kernels/llama-b12649-dflash2.patch) and [the Metal host patch](../kernels/llama-b12649-nvfp4-verify.patch). It builds its own executable beside the regular Inkling Metal runtime.

```sh
HUMANIFY_EXPERIMENTAL_DFLASH2=1 ./kernels/build.sh
curl -fL --retry 3 \
  https://huggingface.co/na0x2c6/Inkling-2-Mini-DFlash2-GGUF/resolve/e12c9c89cf07a2e063a7a95cc753165c662976d1/Inkling-2-Mini-DFlash2-BF16.gguf \
  -o artifacts/runtime/dflash2-bf16.gguf
echo 'e067a310d63501cd4f04aa7b07bdc3683bbfdc8f31f48f6d5183011bbe0236ae  artifacts/runtime/dflash2-bf16.gguf' | shasum -a 256 -c -
```

Use the [standard setup](../README.md#run-the-measured-configuration) to download the IQ1_S base and export the compact FP16 adapter. Run one server at a time. The first DFlash 2 experiment hit Metal out-of-memory errors with two local chat servers already loaded.

```sh
GGML_METAL_RESIDENCY_KEEP_ALIVE_S=1 HUMANIFY_NVFP4_VERIFY=1 \
  artifacts/runtime/llama-humanify-dflash2/llama-server \
  --model artifacts/runtime/Inkling-2-Mini-UD-IQ1_S.gguf \
  --lora artifacts/humanify-50-50/humanify-50-50-compact.gguf \
  --host 127.0.0.1 --port 8789 --alias Humanify-50-50 --parallel 1 \
  --ctx-size 1024 --batch-size 48 --ubatch-size 24 --no-warmup --fit off \
  --jinja --chat-template-kwargs '{"reasoning_effort":"low"}' \
  --spec-type draft-dflash2 --spec-draft-model artifacts/runtime/dflash2-bf16.gguf \
  --spec-draft-n-max 4 --metrics
```

Use `HUMANIFY_NVFP4_VERIFY=0` for the separate-route DFlash 2 control. Omit the speculative decoding flags for ordinary decode. The same executable and target weights are used in each case.

```sh
.venv/bin/python benchmarks/bench_rewrites.py artifacts/rewrites.json \
  --url http://127.0.0.1:8789 --max-tokens 128
```

## End-to-end rewrite results

Measured on the 24 GB M4 Pro on AC power. Each configuration used the same patched binary, IQ1_S target, compact FP16 Humanify adapter, and prompts. Runs were sequential with one loaded server, one warm-up, and six timed greedy rewrites per configuration.

| Configuration | Median decode rate | Median full reply | Replies matching ordinary decode |
| --- | ---: | ---: | ---: |
| Ordinary decode | 9.97 tokens/s | 4.82 s | Reference |
| DFlash 2 with separate expert projections | 9.14 tokens/s | 5.06 s | 6/6 |
| DFlash 2 with paired NVFP4 projections | 9.91 tokens/s | 4.87 s | 6/6 |

Both DFlash 2 configurations accepted 96 of 216 proposed tokens (44.4%). Pairing brought the speculative path closer to the ordinary decoder's latency. Ordinary decoding had the lowest median for these short rewrites. Every completed reply retained the facts checked by the harness. [Per-request timings, acceptance and replies](../benchmarks/results/dflash2-rewrites.json)
