"""Compare two GGUF shaders on identical routes and FP32 activations."""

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
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    reader = gguf.GGUFReader(args.model)
    tensor = next(t for t in reader.tensors if t.name == "blk.9.ffn_down_exps.weight")
    assert tensor.tensor_type.name == "NVFP4" and tuple(tensor.shape) == (
        1152,
        2304,
        128,
    )
    rng = np.random.default_rng(624)
    weights = mx.array(
        np.ascontiguousarray(tensor.data[rng.choice(128, 24, replace=False)])
    )
    batches = [
        (
            mx.array(rng.standard_normal((8, 1152), dtype=np.float32)),
            mx.array(rng.choice(24, 8, replace=False).astype(np.int32)),
        )
        for _ in range(24)
    ]
    mx.eval(weights, batches)
    shaders = {
        "baseline": shader_body("nvfp4", args.baseline),
        "current": shader_body("nvfp4"),
    }
    kernels = {
        name: mx.fast.metal_kernel(
            name=f"inkling_{name}",
            input_names=["weights", "x", "ids"],
            output_names=["out"],
            source=source,
        )
        for name, source in shaders.items()
    }

    def project(name, x, ids):
        return kernels[name](
            inputs=[weights, x, ids],
            template=[
                ("id_stride", 8),
                ("token_stride", 9216),
                ("route_stride", 1152),
                ("input_routes", 8),
            ],
            grid=(2304 * 32, 8, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(8, 2304)],
            output_dtypes=[mx.float32],
        )[0]

    for batch in batches:
        old, new = [np.array(project(name, *batch)) for name in kernels]
        np.testing.assert_array_equal(old.view(np.uint32), new.view(np.uint32))
    times = {name: [] for name in kernels}
    for i in range(60):
        for name in list(kernels) if i % 2 else list(reversed(kernels)):
            start = perf_counter_ns()
            mx.eval([project(name, *batch) for batch in batches])
            times[name].append((perf_counter_ns() - start) / 1000 / len(batches))
    print(json.dumps({name: median(values) for name, values in times.items()}))


if __name__ == "__main__":
    main()
