"""Check the depth-mixing shader and time it against compiled MLX at batch one."""

import json
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np
from shader_source import shader_body


def main():
    gpu = mx.fast.metal_kernel(
        name="humanify_depth_mix",
        input_names=["logits", "states"],
        output_names=["out"],
        source="const float scale = 1.0f / 48.0f;\n" + shader_body("depth_mix"),
    )
    scale = 1 / np.sqrt(2304)
    rng = np.random.default_rng(16)

    def fused(logits, states):
        return gpu(
            inputs=[logits, states],
            template=[("depth", logits.size)],
            grid=(576, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(2304,)],
            output_dtypes=[mx.float32],
        )[0]

    @mx.compile
    def dot(logits, states):
        return mx.softmax(logits * float(scale), precise=True) @ states

    @mx.compile
    def weighted_sum(logits, states):
        return mx.sum(
            mx.softmax(logits * float(scale), precise=True)[:, None] * states, axis=0
        )

    methods = [("metal", fused), ("mlx_matmul", dot), ("mlx_sum", weighted_sum)]
    report = {}
    for depth in (1, 2, 3, 4, 5, 8, 16):
        inputs = []
        for i in range(24):
            scores = rng.standard_normal(depth).astype(np.float32) * (
                1000 if i == 0 else 20
            )
            states = rng.standard_normal((depth, 2304), dtype=np.float32)
            weights = np.exp((scores.astype(np.float64) - scores.max()) * scale)
            ref = weights @ states.astype(np.float64) / weights.sum()
            inputs.append((mx.array(scores), mx.array(states)))
            np.testing.assert_allclose(
                np.array(fused(*inputs[-1])), ref, atol=1e-6, rtol=3e-6
            )
        times = {name: [] for name, _ in methods}
        for i in range(13):
            for name, fn in methods[i % 3 :] + methods[: i % 3]:
                start = perf_counter_ns()
                mx.eval([fn(*sample) for sample in inputs])
                if i:
                    times[name].append((perf_counter_ns() - start) / 1000 / len(inputs))
        report[depth] = {k: median(v) for k, v in times.items()}
    print(json.dumps({"mlx": mx.__version__, "microseconds": report}, indent=2))


if __name__ == "__main__":
    main()
