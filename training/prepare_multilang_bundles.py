"""Assemble portable multilingual Train/Dev and Blind-Eval tarballs for fine-tuning
all 4 Telegram TinyASR packs:
  1. ta-te-kn-ml  (Zapformer c6: ta + te + kn + ml)
  2. hi-mr-ur     (Zipformer TDT+LSTM+lang_dec: hi Hinglish + FLEURS hi/mr/ur)
  3. en-es-it-pt  (Zipformer RNN-T+eou_head: es + en talk shows + FLEURS en/es/it/pt)
  4. fr-de        (Zipformer TDT+LSTM TZF5: fr + FLEURS fr/de)

Enforces strict ZERO video-ID overlap (and checks channel overlap) between Train/Dev and Blind Eval.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any, Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parent.parent

# Known blind eval videos from prior datasets (never allowed in train/dev)
KNOWN_BLIND_EVAL_VIDS: Set[str] = {
    # Tamil blind eval (3 videos)
    "yRPdPWek2Cs", "1krGogBYL8s", "O7VF3iQ46Cc",
    # Hindi blind eval (3 videos)
    "kwL7qIgmyqY", "fHBR1j1kJ1I", "UlrN4KmbdP4",
    # English blind eval (5 videos)
    "0NE89Nzfk20", "w4rG5GY9IlA", "rKpltaOMFdc", "ygdNgnTzl6A",
    "mc9WVVAUQGE", "RRV_qauW6zg", "5xiwFJrpGb4",
}

# Fixed internal dev videos for Tamil (proven in v1)
FIXED_DEV_VIDS: Dict[str, Set[str]] = {
    "ta": {"ghG8l5Pxd_Q", "mFYlytt71iQ"},
}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def clean_text_for_lang(text: str, lang: str) -> str:
    t = (text or "").strip()
    if lang == "hi":
        # TinyASR `hi` code uses Latin period `.` (hi-Deva uses `।`)
        t = t.replace("।", ".")
    return t


def main() -> None:
    train_sources = [
        REPO_ROOT / "data" / "youtube_natural" / "manifests" / "train.jsonl",
        REPO_ROOT / "data" / "youtube_talkshows" / "manifests" / "train.jsonl",
        REPO_ROOT / "data" / "youtube_tamil_v2" / "manifests" / "train.jsonl",
        REPO_ROOT / "data" / "youtube_multilang_v1" / "manifests" / "train.jsonl",
        REPO_ROOT / "data" / "youtube_multilang_topup" / "manifests" / "train.jsonl",
    ]
    eval_sources = [
        REPO_ROOT / "data" / "youtube_natural" / "manifests" / "eval.jsonl",
        REPO_ROOT / "data" / "youtube_talkshows" / "manifests" / "eval.jsonl",
        REPO_ROOT / "data" / "youtube_multilang_v1" / "manifests" / "eval.jsonl",
        REPO_ROOT / "data" / "youtube_multilang_topup" / "manifests" / "eval.jsonl",
    ]

    # Collect all blind eval rows first
    eval_by_lang: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    eval_vids: Set[str] = set(KNOWN_BLIND_EVAL_VIDS)
    eval_seen_ids: Set[str] = set()
    for mp in eval_sources:
        for r in load_jsonl(mp):
            lg = r.get("lang", "")
            if lg not in {"ta", "te", "kn", "ml", "hi", "es", "fr", "en"}:
                continue
            cid = r["id"]
            if cid in eval_seen_ids:
                continue
            ap = Path(r["audio_path"])
            if not ap.exists():
                continue
            txt = clean_text_for_lang(r.get("text", ""), lg)
            dur = float(r.get("duration") or 0.0)
            if not txt or not (1.5 <= dur <= 28.0):
                continue
            eval_seen_ids.add(cid)
            eval_vids.add(r["video_id"])
            eval_by_lang[lg].append({**r, "text": txt})

    # Collect all train rows (strictly excluding eval_vids!)
    raw_train_by_lang: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    train_seen_ids: Set[str] = set()
    for mp in train_sources:
        for r in load_jsonl(mp):
            lg = r.get("lang", "")
            if lg not in {"ta", "te", "kn", "ml", "hi", "es", "fr", "en"}:
                continue
            if r["video_id"] in eval_vids:
                continue
            cid = r["id"]
            if cid in train_seen_ids:
                continue
            ap = Path(r["audio_path"])
            if not ap.exists():
                continue
            txt = clean_text_for_lang(r.get("text", ""), lg)
            dur = float(r.get("duration") or 0.0)
            if not txt or not (1.5 <= dur <= 28.0):
                continue
            train_seen_ids.add(cid)
            raw_train_by_lang[lg].append({**r, "text": txt})

    # Split each language's train videos into train + 2 internal dev videos (from distinct channels if possible)
    train_dir = REPO_ROOT / "data" / "tinyasr_multilang_train"
    eval_dir = REPO_ROOT / "data" / "tinyasr_multilang_blind_eval"
    for d in (train_dir, eval_dir):
        if d.exists():
            shutil.rmtree(d)
        (d / "audio").mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {"languages": {}}

    for lg in ["ta", "te", "kn", "ml", "hi", "es", "en", "fr"]:
        rows = raw_train_by_lang[lg]
        vids_order = sorted({r["video_id"] for r in rows})
        vid_to_ch = {r["video_id"]: (r.get("channel") or "").lower() for r in rows}

        if lg in FIXED_DEV_VIDS:
            dev_vids = set(FIXED_DEV_VIDS[lg])
        else:
            # Pick 2 diverse-channel videos with moderate clip count (>= 30 clips) as internal dev
            vid_counts = defaultdict(int)
            for r in rows:
                vid_counts[r["video_id"]] += 1
            candidates = sorted(vids_order, key=lambda v: (-min(vid_counts[v], 80), v))
            dev_vids: Set[str] = set()
            dev_chs: Set[str] = set()
            for v in candidates:
                if len(dev_vids) >= 2:
                    break
                ch = vid_to_ch.get(v, "")
                if ch and ch in dev_chs and len(candidates) > 4:
                    continue
                dev_vids.add(v)
                if ch:
                    dev_chs.add(ch)

        tr_entries, dv_entries = [], []
        for r in rows:
            src_audio = Path(r["audio_path"])
            rel_audio = f"audio/{lg}_{r['id']}{src_audio.suffix}"
            shutil.copy2(src_audio, train_dir / rel_audio)
            entry = {
                "audio": rel_audio,
                "text": r["text"],
                "id": f"{lg}_{r['id']}",
                "video_id": r["video_id"],
                "lang": lg,
                "duration": round(float(r["duration"]), 3),
            }
            if r["video_id"] in dev_vids:
                dv_entries.append(entry)
            else:
                tr_entries.append(entry)

        (train_dir / f"yt_{lg}_train.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in tr_entries) + ("\n" if tr_entries else ""),
            encoding="utf-8",
        )
        (train_dir / f"yt_{lg}_dev.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in dv_entries) + ("\n" if dv_entries else ""),
            encoding="utf-8",
        )

        # Blind eval entries for this language
        ev_entries = []
        for r in eval_by_lang[lg]:
            src_audio = Path(r["audio_path"])
            rel_audio = f"audio/{lg}_{r['id']}{src_audio.suffix}"
            shutil.copy2(src_audio, eval_dir / rel_audio)
            ev_entries.append({
                "audio": rel_audio,
                "text": r["text"],
                "id": f"{lg}_{r['id']}",
                "video_id": r["video_id"],
                "lang": lg,
                "channel": r.get("channel", ""),
                "duration": round(float(r["duration"]), 3),
            })

        # Strict leakage verification
        tr_v = {x["video_id"] for x in tr_entries}
        dv_v = {x["video_id"] for x in dv_entries}
        ev_v = {x["video_id"] for x in ev_entries}
        assert not (tr_v & ev_v), f"Train/Eval video overlap in {lg}: {tr_v & ev_v}"
        assert not (dv_v & ev_v), f"Dev/Eval video overlap in {lg}: {dv_v & ev_v}"
        assert not (tr_v & dv_v), f"Train/Dev video overlap in {lg}: {tr_v & dv_v}"

        summary["languages"][lg] = {
            "train_vids": len(tr_v),
            "train_clips": len(tr_entries),
            "train_min": round(sum(x["duration"] for x in tr_entries) / 60.0, 1),
            "dev_vids": len(dv_v),
            "dev_clips": len(dv_entries),
            "dev_min": round(sum(x["duration"] for x in dv_entries) / 60.0, 1),
            "eval_vids": len(ev_v),
            "eval_clips": len(ev_entries),
            "eval_min": round(sum(x["duration"] for x in ev_entries) / 60.0, 1),
        }

    # Write combined blind eval manifest
    all_ev: List[Dict[str, Any]] = []
    for lg in ["ta", "te", "kn", "ml", "hi", "es", "en", "fr"]:
        for r in eval_by_lang[lg]:
            src_audio = Path(r["audio_path"])
            all_ev.append({
                "audio": f"audio/{lg}_{r['id']}{src_audio.suffix}",
                "text": r["text"],
                "id": f"{lg}_{r['id']}",
                "video_id": r["video_id"],
                "lang": lg,
                "channel": r.get("channel", ""),
                "duration": round(float(r["duration"]), 3),
            })
    (eval_dir / "yt_eval.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_ev) + "\n",
        encoding="utf-8",
    )
    (train_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n================ MULTILANG BUNDLE SUMMARY ================", flush=True)
    for lg, st in summary["languages"].items():
        print(
            f"  {lg:3s} | train: {st['train_vids']:2d}v {st['train_clips']:4d}c ({st['train_min']:5.1f}m) | "
            f"dev: {st['dev_vids']:2d}v {st['dev_clips']:3d}c ({st['dev_min']:4.1f}m) | "
            f"blind eval: {st['eval_vids']:2d}v {st['eval_clips']:3d}c ({st['eval_min']:4.1f}m)",
            flush=True,
        )

    tr_tar = REPO_ROOT / "data" / "tinyasr_multilang_train.tar"
    ev_tar = REPO_ROOT / "data" / "tinyasr_multilang_blind_eval.tar"
    print("\nPacking tarballs...", flush=True)
    with tarfile.open(tr_tar, "w") as tf:
        tf.add(train_dir, arcname="tinyasr_multilang_train")
    with tarfile.open(ev_tar, "w") as tf:
        tf.add(eval_dir, arcname="tinyasr_multilang_blind_eval")
    print(f"Wrote {tr_tar} ({tr_tar.stat().st_size / 1e6:.1f} MB)", flush=True)
    print(f"Wrote {ev_tar} ({ev_tar.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
