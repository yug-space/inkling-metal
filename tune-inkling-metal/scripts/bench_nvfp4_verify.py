"""Compare packed NVFP4 kernels at draft verification widths using real weights."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import gguf
import mlx.core as mx
import numpy as np
from shader_source import shader_body


def evaluate(weights, rng, tokens, shared, routes=8, disable=False):
    ids = np.stack([rng.choice(weights.shape[0], 8, replace=False) for _ in range(tokens)])
    if shared:
        ids[:, :shared] = ids[0, :shared]
    if disable:
        ids[::2, 1] = -1
    x = mx.array(rng.standard_normal((tokens, routes, 1152), dtype=np.float32))
    return weights, x, mx.array(ids.astype(np.int32))


def measure(kernels, mapping, weights, rng, tokens, shared, threads):
    probes = [evaluate(weights, rng, tokens, shared) for _ in range(12)]

    def run(name, sample):
        weights, x, ids = sample
        routes = x.shape[1]
        constants = [
            ("id_stride", 8), ("token_stride", routes * 1152),
            ("route_stride", 1152), ("input_routes", routes),
        ]
        inputs = [weights, x, ids]
        if name == "paired":
            constants.append(("route_count", tokens * 8))
            (partners,) = mapping(
                inputs=[ids],
                template=[("id_stride", 8), ("route_count", tokens * 8)],
                grid=(tokens * 8, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(tokens * 8,)],
                output_dtypes=[mx.uint32],
            )
            inputs.append(partners)
        return kernels[name](
            inputs=inputs,
            template=constants,
            grid=(2304 * 32, 8, tokens),
            threadgroup=(threads, 1, 1),
            output_shapes=[(tokens, 8, 2304)],
            output_dtypes=[mx.float32],
        )[0]

    for sample in [*probes, evaluate(weights, rng, tokens, shared, routes=1, disable=True)]:
        separate = np.array(run("separate", sample))
        paired = np.array(run("paired", sample))
        np.testing.assert_array_equal(paired, separate)

    timings = {name: [] for name in kernels}
    for i in range(11):
        for name in (list(kernels) if i % 2 else list(reversed(kernels))):
            start = perf_counter_ns()
            mx.eval([run(name, sample) for sample in probes])
            if i:
                timings[name].append((perf_counter_ns() - start) / len(probes) / 1000)
    times = {name: median(values) for name, values in timings.items()}
    return {"tokens": tokens, "shared_routes": shared, "median_us": times,
            "speedup": times["separate"] / times["paired"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, choices=(32, 64, 128, 256), default=128)
    args = parser.parse_args()
    reader = gguf.GGUFReader(args.model)
    (tensor,) = [t for t in reader.tensors if t.tensor_type.name == "NVFP4"]
    assert tuple(tensor.shape) == (1152, 2304, 128)
    weights = mx.array(tensor.data)
    kernels = {
        label: mx.fast.metal_kernel(
            name=f"humanify_nvfp4_{label}", input_names=["weights", "x", "ids"] + (["partners"] if label == "paired" else []),
            output_names=["out"], source=shader_body(shader),
        )
        for label, shader in [("separate", "nvfp4"), ("paired", "nvfp4_verify")]
    }
    mapping = mx.fast.metal_kernel(
        name="humanify_nvfp4_routes", input_names=["ids"], output_names=["partners"],
        source=shader_body("nvfp4_routes"),
    )
    rng = np.random.default_rng(2437)
    scenarios = [(tokens, shared) for tokens in [2, 4, 6, 8] for shared in [0, 4, 8]]
    rows = [measure(kernels, mapping, weights, rng, *scenario, args.threads) for scenario in scenarios]
    print(json.dumps({
        "tensor": tensor.name, "mlx": mx.__version__, "threads": args.threads, "cases": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
