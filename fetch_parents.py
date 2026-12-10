"""Fetch the pinned parent adapters used by merge.py."""

from concurrent.futures import ThreadPoolExecutor
import subprocess

from merge import PARENTS, ROOT, WEIGHTS, digest


def fetch(parent):
    name, repo, revision, expected, _ = parent
    directory = ROOT / "parents" / name
    directory.mkdir(parents=True, exist_ok=True)
    for filename in ("adapter_config.json", WEIGHTS):
        path = directory / filename
        if path.exists() and (filename != WEIGHTS or digest(path) == expected):
            continue
        partial = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--http1.1", "--retry-all-errors", "--retry", "6", "-C", "-", "-o", str(partial),
                        f"https://huggingface.co/{repo}/resolve/{revision}/{filename}?download=true"],
                       check=True)
        if filename == WEIGHTS and digest(partial) != expected:
            raise ValueError(f"Checksum mismatch for {name}")
        partial.replace(path)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, PARENTS))
