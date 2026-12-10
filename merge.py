"""Build and test the 50/50 Inkling merge from the two pinned PEFT releases."""

import hashlib
import json
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent / "artifacts"
MODEL = "thinkingmachines/Inkling-2-Mini"
WEIGHTS = "adapter_model.safetensors"
PARENTS = (
    ("humanizer", "droyster/inkling-2-mini-humanizer-lora",
     "ca7a971448978acfbb9b08adc211b56c2a9e1884",
     "77aea2b7c95131b40564fc0fa54df674f76533aab79e120ae9afbad1eb13469c", 16),
    ("tweet", "unnamedvariable/inkling-2-mini-tweet-writer",
     "edc9d1efb0f0b10e23a37ab6e6c57933755fad7f",
     "90931947fcd806e221dbf70ee3c9a2481798df0ac8ce72cc6772080df93e2a56", 32),
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_config(parent):
    name, _, _, sha, rank = parent
    directory = ROOT / "parents" / name
    config = json.loads((directory / "adapter_config.json").read_text())
    if (config["base_model_name_or_path"], config["r"], config["lora_alpha"]) != (MODEL, rank, 32):
        raise ValueError(f"Unexpected config for {name}")
    if digest(directory / WEIGHTS) != sha:
        raise ValueError(f"Checksum mismatch for {name}")
    return config


def rank_axis(key):
    if key.endswith(".lora_A.weight"):
        return -2
    if key.endswith(".lora_B.weight"):
        return -1
    raise ValueError(f"Unrecognized tensor {key}")


def write_merge(path, first, second, scales):
    keys = sorted(first.keys())
    if keys != sorted(second.keys()) or len(keys) != 434:
        raise ValueError("Parent tensor sets differ from the pinned releases")
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for key in keys:
        axis = rank_axis(key)
        slices = [file.get_slice(key) for file in (first, second)]
        dims = [sl.get_shape() for sl in slices]
        if any(sl.get_dtype() != "F32" for sl in slices):
            raise ValueError(f"Unexpected dtype for {key}")
        if [shape[axis] for shape in dims] != [16, 32]:
            raise ValueError(f"Unexpected rank for {key}")
        for shape in dims:
            shape[axis] = 48
        if dims[0] != dims[1]:
            raise ValueError(f"Incompatible dimensions for {key}")
        end = offset + math.prod(dims[0]) * 4
        header[key] = dict(dtype="F32", shape=dims[0], data_offsets=[offset, end])
        offset = end
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for key in keys:
            blocks = [file.get_tensor(key) for file in (first, second)]
            if rank_axis(key) == -1:
                blocks = [block * s for block, s in zip(blocks, scales)]
            np.concatenate(blocks, axis=rank_axis(key)).astype("<f4", copy=False).tofile(out)


def check_merge(path, first, second, scales):
    output_config = json.loads((path.parent / "adapter_config.json").read_text())
    output_scale = output_config["lora_alpha"] / output_config["r"]
    rng = np.random.default_rng(712)
    modules = experts = 0
    worst = 0.0
    with safe_open(path, framework="numpy") as merged:
        for key in first.keys():
            if rank_axis(key) != -2:
                continue
            b_key = key.removesuffix("lora_A.weight") + "lora_B.weight"
            probes = rng.standard_normal((first.get_slice(key).get_shape()[-1], 3))
            outputs = []
            for file in (first, second, merged):
                a, b = file.get_tensor(key), file.get_tensor(b_key)
                outputs.append(b @ (a @ probes))
            expected = outputs[0] * scales[0] + outputs[1] * scales[1]
            actual = output_scale * outputs[2]
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise ValueError(f"Non-finite update for {key}")
            magnitude = np.max(np.abs(outputs[0] * scales[0]) + np.abs(outputs[1] * scales[1]), axis=-2, keepdims=True)
            if np.any(np.abs(actual - expected) > 2e-6 * magnitude + 1e-12):
                raise ValueError(f"Weighted update mismatch for {key}")
            worst = max(worst, float(np.max(np.abs(actual - expected))))
            modules += 1
            if actual.ndim == 3:
                experts += actual.shape[0]
    return dict(modules_verified=modules, expert_projections_verified=experts,
                probes_per_input=3, max_absolute_error=worst)


def main():
    configs = [read_config(parent) for parent in PARENTS]
    # Use alpha = rank so the combined adapter has unit output scaling.
    scales = [0.5 * c["lora_alpha"] / c["r"] for c in configs]
    target = ROOT / "humanify-50-50"
    if target.exists():
        raise FileExistsError(f"Checkpoint already exists at {target}")
    paths = [ROOT / "parents" / parent[0] / WEIGHTS for parent in PARENTS]
    with TemporaryDirectory(dir=ROOT) as workspace:
        staging = Path(workspace) / target.name
        staging.mkdir()
        with safe_open(paths[0], framework="numpy") as first, safe_open(paths[1], framework="numpy") as second:
            config = dict(configs[0], r=48, lora_alpha=48, inference_mode=False)
            (staging / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
            write_merge(staging / WEIGHTS, first, second, scales)
            report = check_merge(staging / WEIGHTS, first, second, scales)
        report.update(base_model=MODEL, rank=48, alpha=48, sha256=digest(staging / WEIGHTS),
                      parents=[dict(model=p[1], revision=p[2], sha256=p[3], weight=0.5) for p in PARENTS])
        (staging / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
        os.rename(staging, target)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
