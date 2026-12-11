# How I got Inkling 2 Mini decoding 2.4× faster on my Mac

*Yug Gupta*

I wanted a local model that could take a stiff text message and give me something I’d actually send. I had Inkling 2 Mini running on a 24 GB M4 Pro with a 50/50 merge of two writing adapters. Stock llama.cpp generated **5.04 tokens per second**. With three Metal kernels and a change to the inference graph, I measured **12.17**. The base GGUF was the same file in both runs. [Stock timings](../benchmarks/results/stock.json) · [Final timings](../benchmarks/results/paired-chat-on.json)

![Six measurements for each build. Stock ranged from 4.77 to 5.35 tokens/s and the final build from 11.80 to 12.80. Vertical lines mark medians.](figures/decode.png)

The first thing I optimized barely moved that number. The second was a single tensor in block 9.

## My first guess was the adapter

Inkling routes a token to a subset of its experts. My adapter export stored an identical input projection for each of 128 experts. I changed the export to store the shared factor once per layer. The fused gate/up adapter also has two blocks filled entirely with zeros. I added a load-time check for those blocks so the GPU could skip them during decoding.

That gave me a smaller adapter and a faster isolated operation. My adapter kernel measured 24.6 µs against 30.0 µs for an MLX FP16 gather. But the first compact build still decoded at **4.99 tokens/s**. I’d found real redundant work, and the user would barely feel it. [Adapter shader](../kernels/routed_lora.metal) · [Projection timings](../benchmarks/results/mlx-final.json) · [First compact build](../benchmarks/results/optimized.json)

## The 182 MiB tensor on the CPU

The model filename says IQ1_S, but the GGUF uses several weight formats. One of them is NVFP4. On b12649, the Metal backend fell back to the CPU for `blk.9.ffn_down_exps.weight`, the expert projection that maps 1,152 inputs back to 2,304 hidden channels. The runtime trace showed a 182.25 MiB CPU-mapped buffer and an execution graph split into eight segments. That buffer size describes resident weights. The cost I was chasing was the CPU computation and the dependency it put in the GPU’s path on every generated token. [Before trace](../benchmarks/results/server-v2-trace.txt)

I wrote a Metal kernel for that exact layout. One SIMD group computes one output row for one selected expert and token. A GGUF block holds 64 four-bit weights in 32 bytes, plus four scale bytes. Each of the 32 lanes reads one packed byte, decodes its low and high nibbles, multiplies by the corresponding two activations, and accumulates in FP32. Eighteen blocks cover the 1,152 inputs. At the end, `simd_sum` combines the lane totals and one lane writes the result. The kernel reads the packed weights directly. [NVFP4 kernel](../kernels/nvfp4.metal)

With that path active, the 182.25 MiB CPU buffer disappeared from the trace and the graph dropped from **eight segments to two**. The first run reached 12.86 tokens/s. A repeat on battery reached 9.32. MLX’s native FP16 NVFP4 gather took **63.0 µs** in isolation, while my kernel took **127.4 µs**. My server got faster because it could keep this projection on the GPU. A full-model MLX comparison would be a different experiment. [After trace](../benchmarks/results/server-nv-trace.txt) · [First run](../benchmarks/results/nv.json) · [Battery repeat](../benchmarks/results/launcher.json) · [MLX comparison](../benchmarks/results/nv-mlx.json)

## Reusing work across depth

Inkling also looks back across earlier blocks. Several queries can read the same hidden states, and each needs those states normalized. I changed the graph so those queries share the normalization work. Each new token still computes fresh values. For a single query and token, I used one GPU dispatch to compute the softmax probabilities across depth and apply them to the hidden states. That let each group apply the probabilities directly to its output channels. The Inkling MLX implementation’s profiling notes pointed me toward this part of the model. [Depth kernel](../kernels/depth_mix.metal) · [Graph changes](../kernels/llama-b12649.patch) · [Inkling MLX profiling notes](https://github.com/Quorafind/inkling2-mlx)

| Measurement | Earlier path | Final path |
| --- | ---: | ---: |
| Decode throughput, stock llama.cpp vs. final build | 5.04 tokens/s | 12.17 tokens/s |
| Decode throughput, depth changes disabled vs. enabled in the same executable | 7.77 tokens/s | 12.17 tokens/s |
| Time to a finished rewrite, depth changes disabled vs. enabled | 4.12 s | 3.71 s |

I used one request at a time, a 4,096-token context, three prompts, one warmup, and six measured greedy completions of 48 tokens each. The throughput figure is the median during generation, after the prompt was processed. For the last row I timed complete chat requests, including prompt processing, reasoning and the final reply. The stock run was earlier in the session, and power and background load varied. **2.41× is the ratio of the two measured medians.** The extra 0.41 seconds I got back on a short rewrite is closer to what I’d notice in chat. [Decode A/B](../benchmarks/results/paired-chat-off.json) · [Rewrite A](../benchmarks/results/paired-rewrites-off.json) · [Rewrite B](../benchmarks/results/paired-rewrites-on.json)

## Did the words change?

The saved adapter stayed FP32. Both servers used an FP16 export. I kept the base quantization, adapter mix and decoding settings fixed. Floating-point reductions can still change which token wins a close decision. Four of the six fixed-length completions matched stock token for token. In the narrower test that toggled depth mixing, all six finished rewrites matched exactly, including the dates, times and room number I checked.

For the NVFP4 shader I also tested actual weights against a float64 dot product after GGUF dequantization. The cases included multiple tokens, a shared input across routes, and a disabled expert slot. The largest absolute error on the sampled outputs was 0.00451, or at most 1.42 × 10⁻⁸ when scaled by the sum of the absolute products for each dot. [Numerical check](../benchmarks/check_nvfp4.py) · [Recorded errors](../benchmarks/results/nv-check.json)

If I were profiling another quantized model on this Mac, I’d start by asking which backend actually ran each projection. The adapter benchmark sent me looking at microseconds. The block-9 trace showed me where the chat was waiting. [Build and run the experiment](../README.md#run-the-measured-configuration)

## Follow-up on the same Mac

A later six-run test on battery gave me a median of **7.06 tokens/s** with the patched runtime. My fivefold target is **25.2 tokens/s** against the original stock median. Every full-model measurement here used the quantized IQ1_S base and FP16 adapter. I have no full-precision throughput measurement. [Six-run timings](../benchmarks/results/decode-on-battery.json)

I also tried fusing attention-head scaling, norm reduction and clipping in one Metal dispatch. With layer-zero scales from the same GGUF and synthetic activations, the kernel was **1.39× to 2.35×** faster than compiled MLX across the three head shapes. The chat runtime still uses its original clipping code. [Experimental kernel](../kernels/head_clip.metal) · [Benchmark](../benchmarks/bench_head_clip.py) · [Measurements](../benchmarks/results/head-clip.json)

In two consecutive requests for the same 48-token completion, the first stream event arrived after **33.4 seconds** and then **1.7 seconds**. A host-side sample during the repeat caught the server submitting Metal commands and waiting for a command buffer to finish. These samples tell me where the CPU waited. Individual GPU kernel times are still unmeasured. [Streaming timings](../benchmarks/results/stream-timings.json)

## Trying speculative decoding

After reading mlx-dspark's implementation, I ran the Inco AI DFlash 2 drafter against the same Humanify adapter and added a Metal path that shares packed expert weights across verification tokens. Pairing cut the median rewrite from 5.06 to 4.87 seconds with DFlash 2 enabled. The ordinary decoder finished at 4.82 seconds, so this short workload still favors the default path. All six replies matched across all three configurations. [Code, setup, and raw timings](nvfp4-verification.md)
