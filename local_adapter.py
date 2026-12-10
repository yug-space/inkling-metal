"""Export all text projections in the Humanify checkpoint for Inkling2-loop llama.cpp."""

from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open

from merge import ROOT, WEIGHTS

ATTENTION = {
    "wq_du": "attn_q", "wk_dv": "attn_k", "wv_dv": "attn_v",
    "wo_ud": "attn_output", "wr_du": "attn_rel", "gate_attn": "attn_gate",
}


def tensors(file, compact=False):
    consumed = set()

    def factor(prefix, side):
        key = f"{prefix}.lora_{side.upper()}.weight"
        consumed.add(key)
        return file.get_tensor(key).astype(np.float16)

    for layer in range(24):
        src = f"language_model.layers.{layer}"
        dst = f"blk.{layer}"
        for source, target in ATTENTION.items():
            for side in ("a", "b"):
                yield f"{dst}.{target}.weight.lora_{side}", factor(f"{src}.attn.{source}", side)

        src += ".mlp.experts"
        gate_a, up_a = (factor(f"{src}.{name}", "a") for name in ("w1", "w3"))
        gate_b, up_b = (factor(f"{src}.{name}", "b") for name in ("w1", "w3"))
        experts, hidden, rank = gate_b.shape
        # The fused gate/up matrix is vertically stacked, with independent input factors.
        joined_a = np.concatenate([gate_a, up_a], axis=1)
        yield f"{dst}.ffn_gate_up_exps.weight.lora_a", (joined_a if compact else
            np.broadcast_to(joined_a, (experts, *joined_a.shape[1:])))
        joined_b = np.zeros((experts, 2 * hidden, 2 * rank), dtype=np.float16)
        # llama.cpp scales by alpha / (2*rank) on this fused projection.
        joined_b[:, :hidden, :rank] = 2 * gate_b
        joined_b[:, hidden:, rank:] = 2 * up_b
        yield f"{dst}.ffn_gate_up_exps.weight.lora_b", joined_b
        for side in ("a", "b"):
            block = factor(f"{src}.w2", side)
            yield f"{dst}.ffn_down_exps.weight.lora_{side}", (block if compact else
                np.broadcast_to(block, (experts, *block.shape[1:])))
    for side in ("a", "b"):
        yield f"output.weight.lora_{side}", factor("language_model.lm_head", side)
    if consumed != set(file.keys()):
        raise ValueError("Export missed a source tensor")


def main():
    import argparse
    import json

    directory = ROOT / "humanify-50-50"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=directory)
    parser.add_argument("--compact", action="store_true", help="Requires the Humanify llama.cpp kernel build")
    args = parser.parse_args()
    name = "humanify-50-50-compact.gguf" if args.compact else "humanify-50-50-f16.gguf"
    path = args.output_dir / name
    pending = path.with_suffix(".gguf.partial")
    writer = gguf.GGUFWriter(pending, "inkling2_loop")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, json.loads(
        (directory / "adapter_config.json").read_text())["lora_alpha"])
    with safe_open(directory / WEIGHTS, framework="numpy") as file:
        for name, tensor in tensors(file, args.compact):
            writer.add_tensor_info(name, tensor.shape, tensor.dtype, tensor.nbytes)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for name, tensor in tensors(file, args.compact):
            if not np.isfinite(tensor).all():
                raise ValueError(f"Nonfinite F16 weights for {name}")
            writer.write_tensor_data(np.ascontiguousarray(tensor))
        writer.close()
    reader = gguf.GGUFReader(pending)
    if len(reader.tensors) != 386:
        raise ValueError("Unexpected GGUF tensor count")
    pending.replace(path)
    print(f"{path}: {len(reader.tensors)} tensors")


if __name__ == "__main__":
    main()
