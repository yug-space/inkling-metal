"""Benchmark the same NVFP4 expert weights in GGUF and native MLX layouts."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import gguf
import mlx.core as mx
import numpy as np
from shader_source import shader_body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    reader = gguf.GGUFReader(args.model)
    (tensor,) = [t for t in reader.tensors if t.tensor_type.name == "NVFP4"]
    rng = np.random.default_rng(624)
    weights = np.ascontiguousarray(tensor.data[rng.choice(128, 24, replace=False)])
    experts, rows, _ = weights.shape
    gguf_weights = mx.array(weights)
    blocks = weights.reshape(experts, rows, 18, 36)
    scales = mx.array(np.ascontiguousarray(blocks[..., :4]).reshape(experts, rows, -1))
    # GGUF places the low nibble of eight successive bytes before their high nibbles.
    # MLX packs consecutive E2M1 elements into successive four-bit positions.
    packed = blocks[..., 4:].reshape(experts, rows, 18, 4, 8)
    nibble = np.concatenate([packed & 15, packed >> 4], axis=-1)
    pairs = (nibble[..., ::2] | (nibble[..., 1::2] << 4)).reshape(experts, rows, -1)
    mlx_weights = mx.array(np.ascontiguousarray(pairs).view(np.uint32))
    del weights, blocks, packed, nibble, pairs
    kernel = mx.fast.metal_kernel(
        name="inkling_nvfp4",
        input_names=["weights", "x", "ids"],
        output_names=["out"],
        source=shader_body("nvfp4"),
    )
    batches = []
    for _ in range(24):
        # Select the same exactly representable signed inputs for both methods.
        x = mx.array(rng.standard_normal((8, 1, 1152)).astype(np.float16))
        ids = mx.array(rng.choice(experts, 8, replace=False).astype(np.int32))
        batches.append((x, x.astype(mx.float32), ids))
    mx.eval(mlx_weights, scales, gguf_weights, batches)

    def metal(x16, x32, ids):
        return kernel(
            inputs=[gguf_weights, x32, ids],
            template=[
                ("id_stride", 8),
                ("token_stride", 9216),
                ("route_stride", 1152),
                ("input_routes", 8),
            ],
            grid=(2304 * 32, 8, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(8, 1, 2304)],
            output_dtypes=[mx.float32],
        )[0]

    def native(x16, x32, ids):
        return mx.gather_qmm(
            x16,
            mlx_weights,
            scales,
            rhs_indices=ids,
            group_size=16,
            bits=4,
            mode="nvfp4",
        )

    def native32(x16, x32, ids):
        return mx.gather_qmm(
            x32,
            mlx_weights,
            scales,
            rhs_indices=ids,
            group_size=16,
            bits=4,
            mode="nvfp4",
        )

    methods = {"metal": metal, "mlx_f32": native32, "mlx_f16": native}
    errors = {}
    for name, fn in methods.items():
        value = np.array(fn(*batches[0])).astype(np.float64)
        ref = np.array(metal(*batches[0])).astype(np.float64)
        errors[name] = float(np.linalg.norm(value - ref) / np.linalg.norm(ref))
        if errors[name] > 0.005 or not np.isfinite(errors[name]):
            raise ValueError(f"{name} relative L2 error {errors[name]}")
    times = {name: [] for name in methods}
    for i in range(13):
        order = list(methods)
        for name in order[i % 3 :] + order[: i % 3]:
            start = perf_counter_ns()
            mx.eval([methods[name](*b) for b in batches])
            elapsed = (perf_counter_ns() - start) / 1000 / len(batches)
            if i:
                times[name].append(elapsed)
    print(
        json.dumps(
            {
                "tensor": tensor.name,
                "sampled_experts": experts,
                "routes": 8,
                "relative_l2": errors,
                "microseconds": {k: median(v) for k, v in times.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
