"""Check the packed Metal projection against GGUF's NVFP4 decoder."""

import argparse
import json
from pathlib import Path

import gguf
import mlx.core as mx
import numpy as np
from shader_source import shader_body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, choices=(32, 64, 128, 256), default=128)
    args = parser.parse_args()
    reader = gguf.GGUFReader(args.model)
    (tensor,) = [t for t in reader.tensors if t.tensor_type.name == "NVFP4"]
    assert tuple(tensor.shape) == (1152, 2304, 128)
    banks = np.ascontiguousarray(tensor.data[[0, 63, 127]])
    weights = mx.array(banks)
    kernel = mx.fast.metal_kernel(
        name="check_inkling_nvfp4",
        input_names=["weights", "x", "ids"],
        output_names=["out"],
        source=shader_body("nvfp4"),
    )
    rng = np.random.default_rng(73)
    max_error = 0.0
    max_scaled_error = 0.0
    row_ids = [0, 11, 513, 1151, 1152, 2303]
    decoded = gguf.dequantize(banks[:, row_ids], tensor.tensor_type).astype(np.float64)
    for tokens, routes in [(1, 8), (5, 1), (5, 8)]:
        x = rng.standard_normal((tokens, routes, 1152), dtype=np.float32)
        ids = rng.integers(0, len(banks), (tokens, 8), dtype=np.int32)
        ids[:, 1] = -1
        (result,) = kernel(
            inputs=[weights, mx.array(x), mx.array(ids)],
            template=[
                ("id_stride", 8),
                ("token_stride", routes * 1152),
                ("route_stride", 1152),
                ("input_routes", routes),
            ],
            grid=(2304 * 32, 8, tokens),
            threadgroup=(args.threads, 1, 1),
            output_shapes=[(tokens, 8, 2304)],
            output_dtypes=[mx.float32],
        )
        actual = np.array(result)[:, :, row_ids]
        expected = np.zeros_like(actual, dtype=np.float64)
        magnitude = np.zeros_like(expected)
        for t in range(tokens):
            for route, expert in enumerate(ids[t]):
                if expert >= 0:
                    v = x[t, route % routes].astype(np.float64)
                    expected[t, route] = decoded[expert] @ v
                    magnitude[t, route] = abs(decoded[expert]) @ abs(v)
        scaled_error = abs(actual - expected) / np.maximum(magnitude, 1e-20)
        assert np.max(scaled_error) < 2 * np.finfo(np.float32).eps
        max_scaled_error = max(max_scaled_error, float(scaled_error.max()))
        max_error = max(max_error, float(abs(actual - expected).max()))
    print(
        json.dumps(
            {
                "tensor": tensor.name,
                "threads": args.threads,
                "max_abs_error": max_error,
                "max_scaled_error": max_scaled_error,
            }
        )
    )


if __name__ == "__main__":
    main()
