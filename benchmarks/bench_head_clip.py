"""Test single-token attention clipping with the GGUF's actual layer-zero scales."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import gguf
import mlx.core as mx
import numpy as np
from shader_source import shader_body


def measure(kernel, scales, limit, scaled, rng):
    heads, width = scales.shape
    assert width in (16, 128) and scales.dtype == np.float32
    scale = mx.array(scales)
    threshold = mx.array(limit, dtype=mx.float32)

    def fused(x):
        return kernel(
            inputs=[x, scale, threshold],
            template=[("width", width), ("scaled", scaled)],
            grid=(heads * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]

    @mx.compile
    def compiled(x, scale, threshold):
        y = x * scale if scaled else x
        norm = mx.sqrt(mx.sum(y * y, axis=-1, keepdims=True))
        return y * mx.minimum(1.0, threshold / (norm + 1e-6))

    methods = {"metal": fused, "compiled_mlx": lambda x: compiled(x, scale, threshold)}
    samples = []
    max_error = 0.0
    for amplitude in [0, 0.1, 1, 10] * 6:
        x = rng.standard_normal((heads, width), dtype=np.float32) * amplitude
        y = x.astype(np.float64) * scales if scaled else x.astype(np.float64)
        reference = y * np.minimum(1, limit / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-6))
        value = mx.array(x)
        samples.append(value)
        for fn in methods.values():
            actual = np.array(fn(value))
            np.testing.assert_allclose(actual, reference, atol=2e-6, rtol=2e-6)
            max_error = max(max_error, float(np.abs(actual - reference).max()))
    times = {name: [] for name in methods}
    for repeat in range(14):
        order = list(methods) if repeat % 2 == 0 else list(reversed(methods))
        for name in order:
            start = perf_counter_ns()
            mx.eval([methods[name](value) for value in samples])
            if repeat >= 2:
                times[name].append((perf_counter_ns() - start) / 1000 / len(samples))
    return {
        "shape": [heads, width],
        "max_abs_error": max_error,
        "median_us": {name: median(values) for name, values in times.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    reader = gguf.GGUFReader(args.model)
    tensors = {t.name: t for t in reader.tensors}
    kernel = mx.fast.metal_kernel(
        name="inkling_head_clip",
        input_names=["x", "scales", "limit"],
        output_names=["out"],
        source="const float threshold = limit;\n" + shader_body("head_clip"),
    )
    arch = reader.fields["general.architecture"].contents()
    prefix = arch + ".attention."
    q = tensors["blk.0.attn_q_clip.weight"].data
    rel = tensors["blk.0.attn_rel_clip.weight"].data
    heads_kv = reader.fields[prefix + "head_count_kv"].contents()[0]
    qk_limit = reader.fields[prefix + "qk_clip"].contents()
    rel_limit = reader.fields[prefix + "relative_clip"].contents()
    cases = {
        "query": (q, qk_limit, True),
        "key": (np.ones((heads_kv, q.shape[1]), np.float32), qk_limit, False),
        "relative": (rel, rel_limit, True),
    }
    rng = np.random.default_rng(341)
    results = {name: measure(kernel, *case, rng) for name, case in cases.items()}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
