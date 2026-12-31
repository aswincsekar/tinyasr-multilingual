"""Download & prepare Google FLEURS `train` (for replay cuts) and `test` (for blind benchmark)
on the A100 VM for all 13 languages across our 4 TinyASR packs:
  ta-te-kn-ml : ta, te, kn, ml
  hi-mr-ur    : hi (and hi_deva), mr, ur
  en-es-it-pt : en, es, it, pt
  fr-de       : fr, de

Downloads directly from HuggingFace `google/fleurs` (`data/{cfg}/{split}.tsv` + `audio/{split}.tar.gz`)
via `hf_hub_download` so it never breaks on `datasets` script-loading changes and runs fast in parallel.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import tarfile
from typing import Dict, Tuple

from huggingface_hub import hf_hub_download
import numpy as np
import soundfile as sf

FLEURS_CONFIGS: Dict[str, str] = {
    "ta": "ta_in",
    "te": "te_in",
    "kn": "kn_in",
    "ml": "ml_in",
    "hi": "hi_in",
    "mr": "mr_in",
    "ur": "ur_pk",
    "en": "en_us",
    "es": "es_419",
    "it": "it_it",
    "pt": "pt_br",
    "fr": "fr_fr",
    "de": "de_de",
}


def _extract_split(lang: str, cfg: str, split: str, out_dir: Path, limit: int) -> int:
    mpath = out_dir / f"{lang}_{split}.jsonl"
    if mpath.exists():
        n = sum(1 for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip())
        if n >= min(50, limit):
            print(f"[FLEURS {lang}/{split}] cached: {n} clips", flush=True)
            return n

    tsv_path = Path(
        hf_hub_download(repo_id="google/fleurs", repo_type="dataset", filename=f"data/{cfg}/{split}.tsv")
    )
    tar_path = Path(
        hf_hub_download(repo_id="google/fleurs", repo_type="dataset", filename=f"data/{cfg}/audio/{split}.tar.gz")
    )

    # FLEURS TSV columns: id \t filename \t raw_transcription \t transcription \t chars \t num_samples \t gender
    fname_to_text: Dict[str, str] = {}
    for line in tsv_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        fn = Path(parts[1].strip()).name
        raw_txt = parts[2].strip() or parts[3].strip()
        if fn and raw_txt:
            fname_to_text[fn] = raw_txt

    audio_dir = out_dir / "audio" / lang
    audio_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if len(rows) >= limit:
                break
            if not member.isfile() or not member.name.endswith(".wav"):
                continue
            bn = Path(member.name).name
            txt = fname_to_text.get(bn)
            if not txt:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            wav_bytes = fobj.read()
            arr, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != 16000:
                continue
            dur = len(arr) / 16000.0
            if not (1.2 <= dur <= 28.0):
                continue
            cid = f"fleurs_{lang}_{split}_{len(rows):05d}"
            rel = f"audio/{lang}/{cid}.flac"
            sf.write(str(out_dir / rel), arr, 16000, format="FLAC")
            rows.append({
                "audio": rel,
                "text": txt,
                "id": cid,
                "lang": lang,
                "duration": round(dur, 3),
            })

    mpath.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"[FLEURS {lang}/{split}] extracted {len(rows)} clips", flush=True)
    return len(rows)


def prepare_lang(lang: str, cfg: str, out_dir: Path, max_train: int, max_test: int) -> Tuple[str, int, int]:
    n_tr = _extract_split(lang, cfg, "train", out_dir, max_train)
    n_te = _extract_split(lang, cfg, "test", out_dir, max_test)

    if lang == "hi":
        hi_rows = [json.loads(l) for l in (out_dir / "hi_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        dot_rows, deva_rows = [], []
        for r in hi_rows:
            rd = dict(r)
            rd["text"] = r["text"].replace("।", ".")
            dot_rows.append(rd)
            rv = dict(r)
            rv["lang"] = "hi_deva"
            deva_rows.append(rv)
        (out_dir / "hi_dot_train.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in dot_rows) + "\n", encoding="utf-8"
        )
        (out_dir / "hi_deva_train.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in deva_rows) + "\n", encoding="utf-8"
        )
    return lang, n_tr, n_te


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--langs", type=str, default=",".join(FLEURS_CONFIGS.keys()))
    p.add_argument("--max-train", type=int, default=600)
    p.add_argument("--max-test", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(prepare_lang, lg, FLEURS_CONFIGS[lg], args.out_dir, args.max_train, args.max_test) for lg in langs]
        for fut in futs:
            lg, ntr, nte = fut.result()
            print(f"DONE {lg}: train={ntr}, test={nte}", flush=True)


if __name__ == "__main__":
    main()
