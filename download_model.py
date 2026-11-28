"""Downloads PP-DocLayoutV4 from Hugging Face (huggingface.co/omnidoc/PP-DocLayoutV4) and checks each file's SHA-256.

    python download_model.py               # the ONNX model, PP-DocLayoutV4.onnx (153 MB)
    python download_model.py paddle        # the official Paddle inference model, PP-DocLayoutV4_infer/ (134 MB)
    python download_model.py all --dir .   # both, into the current folder

Installed with pip, the same is `pp-doclayoutv4-download [onnx|paddle|all]`. The default folder is the one v4_layout.py
looks in: beside this script in a checkout, ~/.cache/pp-doclayoutv4 (or PP_DOCLAYOUTV4_HOME) when installed.
HF_ENDPOINT selects a mirror, e.g. HF_ENDPOINT=https://hf-mirror.com.
"""
import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

REPO = "omnidoc/PP-DocLayoutV4"
FILES = {  # path in the repository, bytes, SHA-256
    "onnx": [("PP-DocLayoutV4.onnx", 153111775, "800db25f046af9395f7acde36c51a93fe2fce8019cfbb1bacb5a663d83a4c233")],
    "paddle": [
        ("PP-DocLayoutV4_infer/inference.json", 1272437,
         "ab841469f943b754d4e93d43bf90899274d266b1f28e439197bc7199dd146d07"),
        ("PP-DocLayoutV4_infer/inference.pdiparams", 132771206,
         "7d6057d36b99d2f8f8df39e173f10efd5eff512196620c7912b8d29172bc4f88"),
        ("PP-DocLayoutV4_infer/inference.yml", 1482,
         "12073ce49d0f7c96fc5ad5ebda2098267913b6b4a21fe453a9085765034ee408"),
    ],
}


def default_dir():
    here = Path(__file__).resolve().parent
    if {"site-packages", "dist-packages"} & set(here.parts):
        return Path(os.getenv("PP_DOCLAYOUTV4_HOME") or Path.home() / ".cache" / "pp-doclayoutv4")
    return here


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest, size):
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        done = 0
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
            done += len(block)
            print(f"\r  {dest.name}: {done / 1e6:.0f} / {size / 1e6:.0f} MB", end="", flush=True)
    print()
    part.replace(dest)


def main():
    ap = argparse.ArgumentParser(description="Download PP-DocLayoutV4 (ONNX and/or Paddle) from Hugging Face")
    ap.add_argument("what", nargs="?", default="onnx", choices=("onnx", "paddle", "all"))
    ap.add_argument("--dir", help="target folder (default: where v4_layout.py looks)")
    args = ap.parse_args()
    root = Path(args.dir) if args.dir else default_dir()
    endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    for kind in ("onnx", "paddle") if args.what == "all" else (args.what,):
        for rel, size, digest in FILES[kind]:
            dest = root / rel
            if dest.exists() and dest.stat().st_size == size and sha256(dest) == digest:
                print(f"  {rel}: already there")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            fetch(f"{endpoint}/{REPO}/resolve/main/{rel}", dest, size)
            if sha256(dest) != digest:
                dest.unlink()
                sys.exit(f"{rel}: SHA-256 mismatch, file removed; try again")
    print(f"model files in {root}")


if __name__ == "__main__":
    main()
