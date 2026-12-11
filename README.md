# Inkling Metal

Apple Silicon Metal kernels for Inkling 2 Mini with a skill that measures and tunes them for your Mac.

Use [the tuning skill](SKILL.md) from this checkout or clone the repository into `~/.codex/skills/tune-inkling-metal` and invoke `$tune-inkling-metal`. The [Metal kernels and llama.cpp patches](kernels/) and [build and benchmark scripts](scripts/) are at the repository root.

The 24 GB M4 Pro experiment measured 5.04 tokens/s with stock llama.cpp and 12.17 tokens/s with the Metal build. Both used the same IQ1_S base and FP16 adapter. The original write-up and raw measurements are linked at their recorded revision. [Write-up](https://github.com/yug-space/inkling-metal/blob/0a72781de6ea01242c5810c0e15a23789a19604d/docs/inkling-on-my-mac.md) · [Raw results](https://github.com/yug-space/inkling-metal/tree/0a72781de6ea01242c5810c0e15a23789a19604d/benchmarks/results)

[MIT license](LICENSE)
