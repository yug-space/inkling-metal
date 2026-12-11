"""Load the computation shared by the ggml entry point and MLX's kernel wrapper."""

from pathlib import Path
from textwrap import dedent


def shader_body(name, path=None):
    source = (
        path or Path(__file__).resolve().parents[1] / "kernels" / f"{name}.metal"
    ).read_text()
    start = source.index("// BEGIN MLX BODY\n") + len("// BEGIN MLX BODY\n")
    end = source.index("// END MLX BODY", start)
    return dedent(source[start:end].rstrip() + "\n")
