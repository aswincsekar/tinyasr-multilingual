"""Generalized multi-pack, multi-language VM benchmark runner for Telegram TinyASR (.tzf).

Evaluates Stock vs Fine-Tuned `.tzf` models using native `libtinyasr.so` across:
  1. Blind YouTube Talk-Show Eval clips (filtered by pack languages, per-language + per-video CER/WER)
  2. Blind FLEURS Test clips (for EVERY language in the pack — proving zero catastrophic forgetting)
  3. Silence & low-noise hallucination test (`0/16` per pack)

Usage:
  python3 vm_eval_multilang.py \
    --lib /path/to/libtinyasr.so --vad /path/to/silero_vad.onnx --para /path/to/tinypar.tpar \
    --yt-manifest /path/to/blind_eval/yt_eval.jsonl \
    --fleurs-dir /path/to/fleurs_test \
    --yt-langs ta,te,kn,ml --fleurs-langs ta,te,kn,ml \
    --models stock=/path/to/stock.tzf ft=/path/to/ft.tzf \
    --out-json /path/to/bench_ta_te_kn_ml.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
from pathlib import Path
import re
import time
import unicodedata
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "").lower()
    # Keep letters, digits, whitespace, Indic (Devanagari/Tamil/Telugu/Kannada/Malayalam) + Arabic/Urdu + Latin accents
    s = re.sub(r"[^\w\s\u0600-\u06FF\u0900-\u0DFF]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def _levenshtein(a: List[str], b: List[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def _join_words(words: List[Dict[str, Any]], prev_text: str = "") -> str:
    out: List[str] = []
    cur_prev = prev_text
    for wd in words:
        txt = str(wd.get("text") or "")
        if not txt:
            continue
        if wd.get("join") or not cur_prev or cur_prev.endswith(("\n", " ")):
            out.append(txt)
        else:
            out.append(" " + txt)
        cur_prev = txt
    return "".join(out)


def _score(pairs: List[Tuple[str, str]]) -> Dict[str, Any]:
    c_err = c_tot = w_err = w_tot = empty = 0
    for ref, hyp in pairs:
        rn, hn = _norm_text(ref), _norm_text(hyp)
        if not hn:
            empty += 1
        c_err += _levenshtein(list(rn), list(hn))
        c_tot += max(1, len(rn))
        rw, hw = rn.split(), hn.split()
        w_err += _levenshtein(rw, hw)
        w_tot += max(1, len(rw))
    return {
        "clips": len(pairs),
        "empty": empty,
        "cer": round(100.0 * c_err / max(1, c_tot), 2),
        "wer": round(100.0 * w_err / max(1, w_tot), 2),
    }


_W: Dict[str, Any] = {}


def _init_worker(lib_path: str, tzf_path: str, vad_path: str, para_path: str, threads: int) -> None:
    lib = ctypes.CDLL(lib_path)
    c_vp, c_cp, c_fp, c_sz, c_u32, c_i32 = (
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_int32,
    )
    lib.tinyasr_load_file.argtypes = [c_cp, c_cp, c_cp, c_sz]
    lib.tinyasr_load_file.restype = c_vp
    lib.tinyasr_set_para_file.argtypes = [c_vp, c_cp, c_cp, c_sz]
    lib.tinyasr_set_para_file.restype = c_i32
    lib.tinyasr_set_threads.argtypes = [c_vp, c_u32]
    lib.tinyasr_file_new.argtypes = [c_vp, c_cp, c_u32, c_cp, c_sz]
    lib.tinyasr_file_new.restype = c_vp
    lib.tinyasr_file_push.argtypes = [c_vp, c_fp, c_sz]
    lib.tinyasr_file_finish.argtypes = [c_vp]
    lib.tinyasr_file_next.argtypes = [c_vp]
    lib.tinyasr_file_next.restype = c_cp
    lib.tinyasr_file_free.argtypes = [c_vp]

    err = ctypes.create_string_buffer(512)
    m = lib.tinyasr_load_file(tzf_path.encode(), vad_path.encode(), err, 512)
    if not m:
        raise RuntimeError(f"tinyasr_load_file failed ({tzf_path}): {err.value.decode()}")
    lib.tinyasr_set_para_file(m, para_path.encode(), err, 512)
    lib.tinyasr_set_threads(m, int(threads))
    _W["lib"] = lib
    _W["model"] = m


def _run_one(item: Tuple[str, str, int]) -> Tuple[str, float]:
    audio_path, lang, beam = item
    wav, sr = sf.read(audio_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    w = np.ascontiguousarray(wav, dtype=np.float32).reshape(-1)
    lib, m = _W["lib"], _W["model"]
    err = ctypes.create_string_buffer(512)
    f = lib.tinyasr_file_new(m, lang.encode(), int(beam), err, 512)
    if not f:
        raise RuntimeError(f"tinyasr_file_new({lang}) failed: {err.value.decode()}")
    try:
        words: List[Dict[str, Any]] = []

        def drain() -> None:
            while True:
                raw = lib.tinyasr_file_next(f)
                if not raw:
                    break
                words.extend(json.loads(raw.decode("utf-8")))

        for i in range(0, len(w), 16000):
            ch = np.ascontiguousarray(w[i : i + 16000], dtype=np.float32)
            lib.tinyasr_file_push(f, ch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(ch))
            drain()
        lib.tinyasr_file_finish(f)
        drain()
        return _join_words(words).strip(), len(w) / float(sr)
    finally:
        lib.tinyasr_file_free(f)


def _run_silence_check(lib_path: str, tzf_path: str, vad_path: str, para_path: str, lang: str) -> int:
    _init_worker(lib_path, tzf_path, vad_path, para_path, threads=2)
    lib, m = _W["lib"], _W["model"]
    rng = np.random.default_rng(42)
    halluc = 0
    for i in range(16):
        w = np.zeros(48000, dtype=np.float32) if i < 8 else (rng.standard_normal(48000) * 1e-4).astype(np.float32)
        err = ctypes.create_string_buffer(512)
        f = lib.tinyasr_file_new(m, lang.encode(), 1, err, 512)
        words = []
        lib.tinyasr_file_push(f, w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(w))
        lib.tinyasr_file_finish(f)
        while True:
            raw = lib.tinyasr_file_next(f)
            if not raw:
                break
            words.extend(json.loads(raw.decode("utf-8")))
        lib.tinyasr_file_free(f)
        if _join_words(words).strip():
            halluc += 1
    return halluc


def eval_model(
    label: str,
    tzf_path: Path,
    lib_path: Path,
    vad_path: Path,
    para_path: Path,
    yt_manifest: Path,
    fleurs_dir: Path,
    yt_langs: List[str],
    fleurs_langs: List[str],
    workers: int,
    threads_per_worker: int,
) -> Dict[str, Any]:
    print(f"\n=== [{label}] {tzf_path.name} ===", flush=True)
    t0 = time.monotonic()

    all_yt = [json.loads(l) for l in yt_manifest.read_text(encoding="utf-8").splitlines() if l.strip()] if yt_manifest.exists() else []
    yt_by_lang: Dict[str, List[Dict[str, Any]]] = {}
    for lg in yt_langs:
        rows = [r for r in all_yt if r.get("lang") == lg]
        if rows:
            yt_by_lang[lg] = rows

    fleurs_sets: Dict[str, List[Dict[str, Any]]] = {}
    for lg in fleurs_langs:
        mf = fleurs_dir / f"{lg}_test.jsonl"
        if mf.exists():
            fleurs_sets[lg] = [json.loads(l) for l in mf.read_text(encoding="utf-8").splitlines() if l.strip()]

    yt_outs: Dict[str, List[Tuple[str, float]]] = {}
    fl_outs: Dict[str, List[Tuple[str, float]]] = {}

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(lib_path), str(tzf_path), str(vad_path), str(para_path), threads_per_worker),
    ) as ex:
        for lg, rows in yt_by_lang.items():
            # Runtime lang tag matches BCP47 (e.g. hi, ta, te, kn, ml, es, fr, en)
            tasks = [(str((yt_manifest.parent / r["audio"]).resolve()), lg, 1) for r in rows]
            yt_outs[lg] = list(ex.map(_run_one, tasks))

        for lg, rows in fleurs_sets.items():
            tasks = [(str((fleurs_dir / r["audio"]).resolve()), lg, 1) for r in rows]
            fl_outs[lg] = list(ex.map(_run_one, tasks))

    yt_scores: Dict[str, Any] = {}
    yt_by_video: Dict[str, Any] = {}
    yt_preds_sample: Dict[str, List[Dict[str, Any]]] = {}
    for lg, rows in yt_by_lang.items():
        preds = []
        for r, (hyp, _) in zip(rows, yt_outs[lg]):
            preds.append({
                "id": r.get("id", ""),
                "video_id": r.get("video_id", ""),
                "text": r["text"],
                "hyp": hyp,
            })
        yt_scores[lg] = _score([(p["text"], p["hyp"]) for p in preds])
        yt_preds_sample[lg] = preds
        grp = defaultdict(list)
        for p in preds:
            grp[p["video_id"]].append(p)
        yt_by_video[lg] = {vid: _score([(p["text"], p["hyp"]) for p in items]) for vid, items in sorted(grp.items())}

    fl_scores: Dict[str, Any] = {}
    for lg, rows in fleurs_sets.items():
        hyps = [h for h, _ in fl_outs[lg]]
        fl_scores[lg] = _score([(r["text"], h) for r, h in zip(rows, hyps)])

    sil_lang = yt_langs[0] if yt_langs else fleurs_langs[0]
    sil = _run_silence_check(str(lib_path), str(tzf_path), str(vad_path), str(para_path), sil_lang)
    elapsed = round(time.monotonic() - t0, 1)

    print(f"  Completed in {elapsed}s | silence hallucinations ({sil_lang}): {sil}/16", flush=True)
    for lg, st in yt_scores.items():
        print(f"  YT Blind {lg:4s} ({st['clips']:3d} clips): CER={st['cer']:5.2f}% | WER={st['wer']:5.2f}% | empty={st['empty']}", flush=True)
        for vid, vst in yt_by_video[lg].items():
            print(f"    {vid}: CER={vst['cer']:5.2f}% WER={vst['wer']:5.2f}% ({vst['clips']} clips)", flush=True)
    for lg, st in fl_scores.items():
        print(f"  FLEURS   {lg:4s} ({st['clips']:3d} clips): CER={st['cer']:5.2f}% | WER={st['wer']:5.2f}% | empty={st['empty']}", flush=True)

    return {
        "tzf": tzf_path.name,
        "elapsed_sec": elapsed,
        "yt_blind": yt_scores,
        "yt_by_video": yt_by_video,
        "fleurs_test": fl_scores,
        "silence_hallucinations": sil,
        "yt_preds": yt_preds_sample,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--vad", type=Path, required=True)
    p.add_argument("--para", type=Path, required=True)
    p.add_argument("--yt-manifest", type=Path, required=True)
    p.add_argument("--fleurs-dir", type=Path, required=True)
    p.add_argument("--yt-langs", type=str, required=True, help="Comma-separated YouTube eval langs")
    p.add_argument("--fleurs-langs", type=str, required=True, help="Comma-separated FLEURS test langs")
    p.add_argument("--models", nargs="+", required=True, help="label=path pairs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads-per-worker", type=int, default=2)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    yt_langs = [x.strip() for x in args.yt_langs.split(",") if x.strip()]
    fleurs_langs = [x.strip() for x in args.fleurs_langs.split(",") if x.strip()]

    results: Dict[str, Any] = {}
    for spec in args.models:
        label, path = spec.split("=", 1)
        results[label] = eval_model(
            label, Path(path), args.lib, args.vad, args.para,
            args.yt_manifest, args.fleurs_dir, yt_langs, fleurs_langs,
            args.workers, args.threads_per_worker,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
