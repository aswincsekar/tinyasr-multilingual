#!/usr/bin/env python3
"""Download fine-tuned multilingual TinyASR packs + stock companion models into ./models/."""
from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download

FT_REPO = "aswincsekar/tinyasr-talkshow-multilingual"
STOCK_REPO = "TelegramMessenger/TinyASR"

FT_PACKS = ["ta-te-kn-ml", "en-es-it-pt", "hi-mr-ur"]
STOCK_FILES = [
    ("models/fr-de.tzf.gz", "fr-de.tzf"),
    ("models/silero_vad.onnx.gz", "silero_vad.onnx"),
    ("models/tinylid.bin.gz", "tinylid.bin"),
    ("models/tinypar.tpar.gz", "tinypar.tpar"),
]


def download_and_gunzip(repo_id: str, remote_path: str, out_path: Path, force: bool = False) -> None:
    if out_path.exists() and not force:
        print(f"  [skip] {out_path.name} already exists ({out_path.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"  [fetch] {repo_id}/{remote_path} -> {out_path.name}")
    gz_local = Path(hf_hub_download(repo_id=repo_id, filename=remote_path))
    with gzip.open(gz_local, "rb") as fin, open(out_path, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    print(f"    -> saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description="Download TinyASR Talk-Show Multilingual packs")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "models")
    p.add_argument("--force", action="store_true", help="Re-download and overwrite existing files")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading fine-tuned INT4 packs from https://huggingface.co/{FT_REPO} ...")
    for pack in FT_PACKS:
        download_and_gunzip(FT_REPO, f"models/{pack}.tzf.gz", args.out_dir / f"{pack}.tzf", force=args.force)

    print(f"\nDownloading stock companion assets (VAD, TinyLID, TinyPar, fr-de) from {STOCK_REPO} ...")
    for remote, local_name in STOCK_FILES:
        download_and_gunzip(STOCK_REPO, remote, args.out_dir / local_name, force=args.force)

    print(f"\nAll models ready in {args.out_dir}")


if __name__ == "__main__":
    main()
