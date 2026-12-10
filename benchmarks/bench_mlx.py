"""Compare one real Humanify expert projection against MLX gather_mm on the local GPU."""

import argparse
import json
import statistics
import time
from pathlib import Path

import gguf
import mlx.core as mx
import numpy as np
from shader_source import shader_body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    args = parser.parse_args()
    reader = gguf.GGUFReader(args.adapter)
    tensor = next(
        t for t in reader.tensors if t.name == "blk.6.ffn_gate_up_exps.weight.lora_b"
    )
    assert not np.any(tensor.data[:, :1152, 48:]) and not np.any(
        tensor.data[:, 1152:, :48]
    )
    weights = mx.array(tensor.data)
    # Single-token decode after the shared input projection. Eight distinct
    # experts take the same projected input at this stage.
    experts, rows, rank = weights.shape
    rng = np.random.default_rng(2026)
    inputs = [
        (
            mx.array(rng.standard_normal(rank).astype(np.float32)),
            mx.array(rng.choice(experts, size=8, replace=False).astype(np.int32)),
        )
        for _ in range(24)
    ]
    source = shader_body("routed_lora")
    kernel = mx.fast.metal_kernel(
        name="humanify_routed_lora",
        input_names=["weights", "x", "ids"],
        output_names=["out"],
        source=source,
    )

    def candidate(x, ids):
        return kernel(
            inputs=[weights, x, ids],
            template=[
                ("rank", rank),
                ("rows", rows),
                ("input_routes", 1),
                ("split", True),
            ],
            grid=(rows * 8, 8, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(8, rows)],
            output_dtypes=[mx.float32],
        )[0]

    # Precompute layouts/casts outside the timing loop for both native baselines.
    wt = weights.transpose(0, 2, 1)
    wt32 = weights.astype(mx.float32).transpose(0, 2, 1)

    def native32(x, ids):
        return mx.gather_mm(x.reshape(1, 1, rank), wt32, rhs_indices=ids).reshape(
            8, rows
        )

    def native16(x, ids):
        return mx.gather_mm(
            x.astype(mx.float16).reshape(1, 1, rank), wt, rhs_indices=ids
        ).reshape(8, rows)

    mx.eval(weights, wt, wt32, inputs)
    for x, ids in inputs:
        np.testing.assert_allclose(
            np.array(candidate(x, ids)),
            np.array(native32(x, ids)),
            rtol=2e-4,
            atol=3e-7,
        )

    def run(fn):
        start = time.perf_counter_ns()
        mx.eval([fn(x, ids) for x, ids in inputs])
        return (time.perf_counter_ns() - start) / 1000 / len(inputs)

    methods = [("mlx_f32", native32), ("mlx_f16", native16), ("metal", candidate)]
    times = {name: [] for name, _ in methods}
    for i in range(13):
        for name, fn in methods[i % 3 :] + methods[: i % 3]:
            score = run(fn)
            if i:
                times[name].append(score)
    print(
        json.dumps(
            {
                "mlx": mx.__version__,
                "gpu": mx.device_info()["device_name"],
                "microseconds": {k: statistics.median(v) for k, v in times.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
