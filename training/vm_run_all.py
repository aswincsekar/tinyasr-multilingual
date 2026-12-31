"""End-to-end A100 VM trainer + QAT + exporter + Stock-vs-FT benchmark orchestrator
for all 4 Telegram TinyASR packs:
  1. ta-te-kn-ml  (Zapformer v10 c6, TZF7)
  2. hi-mr-ur     (Zipformer v9a TDT+LSTM+lang_dec, TZF6)
  3. en-es-it-pt  (Zipformer v9a RNN-T + eou_head, TZF3)
  4. fr-de        (Zipformer v9a TDT+LSTM, TZF5 first_block_all=0)

Run on a CUDA GPU machine inside your chosen `--work-dir`:
  python3 vm_run_all.py --packs ta-te-kn-ml,hi-mr-ur,en-es-it-pt,fr-de
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional


def sh(cmd: List[str], *, env: Optional[Dict[str, str]] = None, cwd: Optional[Path] = None) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    subprocess.run(cmd, env=full_env, cwd=str(cwd) if cwd else None, check=True)


def download_pack_assets(pack: str, ckpt_root: Path, stock_root: Path) -> Dict[str, Path]:
    """Download float32 checkpoint + tokenizer + stock .tzf.gz from TelegramMessenger/TinyASR."""
    from huggingface_hub import hf_hub_download, snapshot_download

    pack_dir = ckpt_root / pack
    if not (pack_dir / "config.json").exists():
        snapshot_download(
            repo_id="TelegramMessenger/TinyASR",
            allow_patterns=[f"checkpoints/float32/{pack}/**"],
            local_dir=str(ckpt_root.parent.parent),
        )

    stock_root.mkdir(parents=True, exist_ok=True)
    stock_tzf = stock_root / f"{pack}.tzf"
    if not stock_tzf.exists():
        gz_path = Path(
            hf_hub_download(
                repo_id="TelegramMessenger/TinyASR",
                filename=f"models/{pack}.tzf.gz",
            )
        )
        with gzip.open(gz_path, "rb") as fin, open(stock_tzf, "wb") as fout:
            shutil.copyfileobj(fin, fout)

    # Ensure `own.json` exists in tokenizer dir if runtime_config.json or config.json specifies `lang.K.own`
    tok_dir = pack_dir / "tokenizer"
    if pack == "fr-de" and not (tok_dir / "fr").exists() and (tok_dir / "tok_fr_from_frde").exists():
        (tok_dir / "fr").symlink_to("tok_fr_from_frde")

    own_path = tok_dir / "own.json"
    if not own_path.exists():
        own_map: Dict[str, str] = {}
        for cfg_name in ("runtime_config.json", "config.json"):
            cp = pack_dir / cfg_name
            if not cp.exists():
                continue
            cfg = json.loads(cp.read_text(encoding="utf-8"))
            txt = cfg.get("text_config", cfg)
            # Map BCP-47 tag back to training lang code (hi-Deva -> hi_deva, mr-Deva -> mr_deva)
            rev = {"hi-Deva": "hi_deva", "mr-Deva": "mr_deva"}
            for k, v in txt.items():
                if k.startswith("lang.") and k.endswith(".own"):
                    idx = k.split(".")[1]
                    tag = txt.get(f"lang.{idx}", "")
                    code = rev.get(tag, tag)
                    if code:
                        own_map[code] = v
            if own_map:
                break
        if own_map:
            own_path.write_text(json.dumps(own_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[{pack}] Generated {own_path} for langs {list(own_map.keys())}", flush=True)

    # Find float32 checkpoint file
    if (pack_dir / "model.safetensors").exists():
        ckpt = pack_dir / "model.safetensors"
        is_deq = False
    elif (pack_dir / "model.dequantized.safetensors").exists():
        ckpt = pack_dir / "model.dequantized.safetensors"
        is_deq = True
    else:
        raise FileNotFoundError(f"No float32 safetensors found in {pack_dir}")

    eou_head = pack_dir / "eou_head.dequantized.safetensors"
    return {
        "pack_dir": pack_dir,
        "tok_dir": tok_dir,
        "ckpt": ckpt,
        "is_deq": is_deq,
        "stock_tzf": stock_tzf,
        "eou_head": eou_head if eou_head.exists() else None,
    }


def ckpt_needs_partial_init(ckpt_path: Path) -> bool:
    from safetensors import safe_open
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
    return not ("simple_am_proj.weight" in keys and "simple_lm_proj.weight" in keys)


def sanitize_hi_jsonl(src_path: Path, dst_path: Path) -> Path:
    """Normalize Hindi YT transcripts to hi-mr-ur lang.0 ('hi') writing rules ('.' not '।', no Marathi-only ळ/ऱ)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    base_dir = src_path.parent.resolve()
    with open(src_path, "r", encoding="utf-8") as fin, open(dst_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            ap = Path(row["audio"])
            if not ap.is_absolute():
                row["audio"] = str((base_dir / ap).resolve())
            txt = str(row.get("text") or "")
            txt = txt.replace("॥", ".").replace("।", ".").replace("ळ", "ल").replace("ऱ", "र")
            row["text"] = txt
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dst_path


def prepare_cuts(train_root: Path, jsonl_path: Path, lang: str, out_cuts: Path, python: str) -> Path:
    if out_cuts.exists() and out_cuts.stat().st_size > 100:
        return out_cuts
    out_cuts.parent.mkdir(parents=True, exist_ok=True)
    sh([
        python, str(train_root / "prepare_cuts.py"),
        "--input", str(jsonl_path),
        "--lang", lang,
        "--out-cuts", str(out_cuts),
    ])
    return out_cuts


def concat_jsonl_gz(paths: List[Path], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as fout:
        for p in paths:
            with gzip.open(p, "rt", encoding="utf-8") as fin:
                for line in fin:
                    if line.strip():
                        fout.write(line)
    return out_path


def run_pack(
    pack: str,
    *,
    work_dir: Path,
    train_root: Path,
    yt_train_dir: Path,
    yt_eval_dir: Path,
    fleurs_dir: Path,
    icefall_root: Path,
    lib_path: Path,
    vad_path: Path,
    para_path: Path,
    python: str,
) -> None:
    t_pack = time.monotonic()
    print(f"\n======================================================================", flush=True)
    print(f"  PACK: {pack}", flush=True)
    print(f"======================================================================", flush=True)

    ckpt_root = work_dir / "checkpoints" / "float32"
    stock_root = work_dir / "stock_models"
    cuts_dir = work_dir / "cuts" / pack
    exp_float = work_dir / "exp" / f"{pack}_float"
    exp_qat = work_dir / "exp" / f"{pack}_qat"
    export_dir = work_dir / "exports"
    bench_dir = work_dir / "benchmarks"
    for d in (cuts_dir, export_dir, bench_dir):
        d.mkdir(parents=True, exist_ok=True)

    assets = download_pack_assets(pack, ckpt_root, stock_root)
    tok_dir = assets["tok_dir"]
    init_ckpt = assets["ckpt"]
    needs_partial = assets["is_deq"] or ckpt_needs_partial_init(init_ckpt)
    print(f"[{pack}] init_ckpt={init_ckpt.name}, partial_init={needs_partial}", flush=True)

    # Pack-specific configuration
    if pack == "ta-te-kn-ml":
        recipe_cfg = train_root / "recipes" / "zapformer_c6.json"
        model_langs = "ta,te,kn,ml"
        yt_langs = ["ta", "te", "kn", "ml"]
        fleurs_langs = ["ta", "te", "kn", "ml"]
        mix_spec = [
            (yt_train_dir / "yt_ta_train.jsonl", "ta", 0.1625),
            (yt_train_dir / "yt_te_train.jsonl", "te", 0.1625),
            (yt_train_dir / "yt_kn_train.jsonl", "kn", 0.1625),
            (yt_train_dir / "yt_ml_train.jsonl", "ml", 0.1625),
            (fleurs_dir / "ta_train.jsonl", "ta", 0.0875),
            (fleurs_dir / "te_train.jsonl", "te", 0.0875),
            (fleurs_dir / "kn_train.jsonl", "kn", 0.0875),
            (fleurs_dir / "ml_train.jsonl", "ml", 0.0875),
        ]
        dev_spec = [
            (yt_train_dir / "yt_ta_dev.jsonl", "ta"),
            (yt_train_dir / "yt_te_dev.jsonl", "te"),
            (yt_train_dir / "yt_kn_dev.jsonl", "kn"),
            (yt_train_dir / "yt_ml_dev.jsonl", "ml"),
        ]
        float_steps = 1600
        float_cooldown = 500
        float_save_every = 200
        float_lr = 0.10
        soup_k = 4
        qat_steps = 400
        qat_save_every = 200
        qat_lr = 0.08
        arch = "zapformer"
        export_chunk = 16
        extra_env = {"V5_OWN_PIECES": "ta,te,kn,ml"}

    elif pack == "hi-mr-ur":
        recipe_cfg = train_root / "recipes" / "zipformer_himrur.json"
        model_langs = "hi,hi_deva,mr,mr_deva,ur"
        yt_langs = ["hi"]
        fleurs_langs = ["hi", "mr", "ur"]
        hi_tr_clean = sanitize_hi_jsonl(yt_train_dir / "yt_hi_train.jsonl", cuts_dir / "yt_hi_train_clean.jsonl")
        hi_dv_clean = sanitize_hi_jsonl(yt_train_dir / "yt_hi_dev.jsonl", cuts_dir / "yt_hi_dev_clean.jsonl")
        mix_spec = [
            (hi_tr_clean, "hi", 0.50),
            (fleurs_dir / "hi_dot_train.jsonl", "hi", 0.15),
            (fleurs_dir / "hi_deva_train.jsonl", "hi_deva", 0.11),
            (fleurs_dir / "mr_train.jsonl", "mr", 0.12),
            (fleurs_dir / "ur_train.jsonl", "ur", 0.12),
        ]
        dev_spec = [(hi_dv_clean, "hi")]
        float_steps = 600
        float_cooldown = 350
        float_save_every = 100
        float_lr = 0.05
        soup_k = 3
        qat_steps = 200
        qat_save_every = 100
        qat_lr = 0.02
        arch = "zipformer"
        export_chunk = 32
        extra_env = {
            "V5_TOK_SIZE": "1536",
            "V5_TOK_ALIAS": "hi_deva:hi,mr:hi,mr_deva:hi,ur:hi",
            "V5_OWN_PIECES": "hi",
        }

    elif pack == "en-es-it-pt":
        recipe_cfg = train_root / "recipes" / "zipformer_enesitpt.json"
        model_langs = "en,es,it,pt"
        yt_langs = ["es", "en"]
        fleurs_langs = ["en", "es", "it", "pt"]
        mix_spec = [
            (yt_train_dir / "yt_es_train.jsonl", "es", 0.45),
            (yt_train_dir / "yt_en_train.jsonl", "en", 0.20),
            (fleurs_dir / "es_train.jsonl", "es", 0.11),
            (fleurs_dir / "en_train.jsonl", "en", 0.08),
            (fleurs_dir / "it_train.jsonl", "it", 0.08),
            (fleurs_dir / "pt_train.jsonl", "pt", 0.08),
        ]
        dev_spec = [
            (yt_train_dir / "yt_es_dev.jsonl", "es"),
            (yt_train_dir / "yt_en_dev.jsonl", "en"),
        ]
        float_steps = 500
        float_cooldown = 500
        float_save_every = 100
        float_lr = 0.025
        soup_k = 3
        qat_steps = 200
        qat_save_every = 100
        qat_lr = 0.015
        arch = "zipformer"
        export_chunk = 16
        extra_env = {"V5_OWN_PIECES": "en,es,it,pt"}

    elif pack == "fr-de":
        recipe_cfg = train_root / "recipes" / "zipformer_frde.json"
        model_langs = "fr,de"
        yt_langs = ["fr"]
        fleurs_langs = ["fr", "de"]
        mix_spec = [
            (yt_train_dir / "yt_fr_train.jsonl", "fr", 0.55),
            (fleurs_dir / "fr_train.jsonl", "fr", 0.225),
            (fleurs_dir / "de_train.jsonl", "de", 0.225),
        ]
        dev_spec = [(yt_train_dir / "yt_fr_dev.jsonl", "fr")]
        float_steps = 500
        float_cooldown = 300
        float_save_every = 100
        float_lr = 0.04
        soup_k = 3
        qat_steps = 200
        qat_save_every = 100
        qat_lr = 0.02
        arch = "zipformer"
        export_chunk = 32
        extra_env = {"V5_OWN_PIECES": "fr,de", "FIRST_BLOCK_ALL": "0"}
    else:
        raise ValueError(f"Unknown pack: {pack}")

    # 1. Prepare Lhotse cuts + mixture JSON
    mix_dict: Dict[str, float] = {}
    for idx, (jp, lg, w) in enumerate(mix_spec):
        out_c = cuts_dir / f"train_{idx:02d}_{lg}_{jp.stem}.jsonl.gz"
        prepare_cuts(train_root, jp, lg, out_c, python)
        mix_dict[str(out_c.resolve())] = w
    mix_json = cuts_dir / "mix.json"
    mix_json.write_text(json.dumps(mix_dict, indent=2) + "\n", encoding="utf-8")

    dev_cut_paths = []
    for idx, (jp, lg) in enumerate(dev_spec):
        out_c = cuts_dir / f"dev_{idx:02d}_{lg}.jsonl.gz"
        prepare_cuts(train_root, jp, lg, out_c, python)
        dev_cut_paths.append(out_c)
    dev_cuts = concat_jsonl_gz(dev_cut_paths, cuts_dir / "dev_all.jsonl.gz")

    # 2. Float32 fine-tuning
    start_step = 1000
    end_step = start_step + float_steps
    # When --partial-init is used, run.py resets start-batch=0 and runs `float_steps` steps (saving at 200, 400, ..., float_steps)
    actual_end = float_steps if needs_partial else end_step
    soup_steps = [actual_end - i * float_save_every for i in range(soup_k - 1, -1, -1)]
    soup_ckpt = exp_float / "avg_float_soup.pt"

    if not soup_ckpt.exists():
        if exp_float.exists():
            shutil.rmtree(exp_float)
        cmd = [
            python, str(train_root / "run.py"),
            "--icefall-root", str(icefall_root),
            "--training-root", str(train_root / "support"),
            "--config", str(recipe_cfg),
            "--exp-dir", str(exp_float),
            "--init", str(init_ckpt),
            "--tok-dir", str(tok_dir),
            "--mix", str(mix_json),
            "--dev", str(dev_cuts),
            "--langs", model_langs,
            "--gpus", "0",
            "--start-step", str(start_step),
            "--end-step", str(end_step),
            "--cooldown", str(float_cooldown),
            "--lr-scale", str(float_lr),
            "--max-duration", "450",
            "--save-every", str(float_save_every),
        ]
        if needs_partial:
            cmd.append("--partial-init")
        sh(cmd, env=extra_env)

        # Average last soup_k checkpoints
        soup_inputs = [str(exp_float / f"checkpoint-{s}.pt") for s in soup_steps]
        sh([python, str(train_root / "checkpoint.py"), *soup_inputs, "--output", str(soup_ckpt), "--step", str(actual_end)])

    # 3. INT4 QAT
    qat_start = actual_end
    qat_end = qat_start + qat_steps
    qat_final = exp_qat / f"checkpoint-{qat_end}.pt"
    if not qat_final.exists() and (exp_qat / "epoch-1.pt").exists():
        qat_final = exp_qat / "epoch-1.pt"
    if not qat_final.exists():
        if exp_qat.exists():
            shutil.rmtree(exp_qat)
        qat_env = dict(extra_env)
        if arch == "zapformer":
            qat_env["V5_FREEZE_DEC_JOIN"] = "1"
        cmd = [
            python, str(train_root / "run.py"),
            "--icefall-root", str(icefall_root),
            "--training-root", str(train_root / "support"),
            "--config", str(recipe_cfg),
            "--exp-dir", str(exp_qat),
            "--init", str(soup_ckpt),
            "--tok-dir", str(tok_dir),
            "--mix", str(mix_json),
            "--dev", str(dev_cuts),
            "--langs", model_langs,
            "--gpus", "0",
            "--start-step", str(qat_start),
            "--end-step", str(qat_end),
            "--cooldown", str(qat_steps),
            "--lr-scale", str(qat_lr),
            "--max-duration", "450",
            "--save-every", str(qat_save_every),
            "--qat",
        ]
        sh(cmd, env=qat_env)
        if not qat_final.exists() and (exp_qat / "epoch-1.pt").exists():
            qat_final = exp_qat / "epoch-1.pt"

    # 4. Export INT4 .tzf + .tzf.gz
    out_tzf = export_dir / f"{pack}.tzf"
    out_tzf_gz = export_dir / f"{pack}.tzf.gz"
    if not out_tzf.exists():
        exp_env = dict(extra_env)
        exp_env["V5_LANGS"] = model_langs
        if arch == "zapformer":
            sh([
                python, str(train_root / "export_tzf_zapformer.py"),
                str(qat_final), str(tok_dir), str(out_tzf),
                "--int4", "1", "--int8", "0",
            ], env=exp_env)
        else:
            if assets["eou_head"] is not None:
                exp_env["HEAD"] = str(assets["eou_head"])
            sh([
                python, str(train_root / "support" / "export_tzf2.py"),
                str(qat_final), str(tok_dir), str(out_tzf),
                "all=4g64,join=8,dec=8,embed=8", str(export_chunk),
            ], env=exp_env)

    if not out_tzf_gz.exists():
        with open(out_tzf, "rb") as fin, gzip.open(out_tzf_gz, "wb", compresslevel=9) as fout:
            shutil.copyfileobj(fin, fout)
        print(f"[{pack}] Exported {out_tzf.name} ({out_tzf.stat().st_size/1e6:.2f} MB) + .gz ({out_tzf_gz.stat().st_size/1e6:.2f} MB)", flush=True)

    # 4b. Also export float-soup PTQ for Zipformer packs so we can compare PTQ vs QAT directly
    eval_models = [f"stock={assets['stock_tzf']}"]
    if arch == "zipformer":
        ptq_tzf = export_dir / f"{pack}_ptq.tzf"
        if not ptq_tzf.exists():
            import torch
            sc = torch.load(soup_ckpt, map_location="cpu", weights_only=False)
            qc = torch.load(qat_final, map_location="cpu", weights_only=False)
            for mk, mv in qc.items():
                if mk != "model" and mk not in sc:
                    sc[mk] = mv
            soup_meta_ckpt = exp_float / "avg_float_soup_meta.pt"
            torch.save(sc, soup_meta_ckpt)
            exp_env = dict(extra_env)
            exp_env["V5_LANGS"] = model_langs
            if assets["eou_head"] is not None:
                exp_env["HEAD"] = str(assets["eou_head"])
            sh([
                python, str(train_root / "support" / "export_tzf2.py"),
                str(soup_meta_ckpt), str(tok_dir), str(ptq_tzf),
                "all=4g64,join=8,dec=8,embed=8", str(export_chunk),
            ], env=exp_env)
        eval_models.append(f"ft_ptq={ptq_tzf}")
    eval_models.append(f"ft_qat={out_tzf}")

    # 5. Benchmark Stock vs Fine-Tuned using native libtinyasr.so
    out_bench = bench_dir / f"bench_{pack}.json"
    sh([
        python, str(work_dir / "vm_eval_multilang.py"),
        "--lib", str(lib_path),
        "--vad", str(vad_path),
        "--para", str(para_path),
        "--yt-manifest", str(yt_eval_dir / "yt_eval.jsonl"),
        "--fleurs-dir", str(fleurs_dir),
        "--yt-langs", ",".join(yt_langs),
        "--fleurs-langs", ",".join(fleurs_langs),
        "--models", *eval_models,
        "--workers", "4",
        "--threads-per-worker", "2",
        "--out-json", str(out_bench),
    ])

    print(f"\n[{pack}] COMPLETED in {(time.monotonic() - t_pack)/60:.1f} min -> {out_bench}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", type=Path, default=Path("./work"))
    p.add_argument("--train-root", type=Path, default=Path("./work/train"))
    p.add_argument("--yt-train-dir", type=Path, default=Path("./work/tinyasr_multilang_train"))
    p.add_argument("--yt-eval-dir", type=Path, default=Path("./work/tinyasr_multilang_blind_eval"))
    p.add_argument("--fleurs-dir", type=Path, default=Path("./work/fleurs"))
    p.add_argument("--icefall-root", type=Path, default=Path("./work/icefall"))
    p.add_argument("--lib", type=Path, default=Path("./third_party/tinyasr/target/release/libtinyasr.so"))
    p.add_argument("--vad", type=Path, default=Path("./models/silero_vad.onnx"))
    p.add_argument("--para", type=Path, default=Path("./models/tinypar.tpar"))
    p.add_argument("--packs", type=str, default="ta-te-kn-ml,hi-mr-ur,en-es-it-pt,fr-de")
    args = p.parse_args()

    packs = [x.strip() for x in args.packs.split(",") if x.strip()]
    for pack in packs:
        run_pack(
            pack,
            work_dir=args.work_dir,
            train_root=args.train_root,
            yt_train_dir=args.yt_train_dir,
            yt_eval_dir=args.yt_eval_dir,
            fleurs_dir=args.fleurs_dir,
            icefall_root=args.icefall_root,
            lib_path=args.lib,
            vad_path=args.vad,
            para_path=args.para,
            python=sys.executable,
        )


if __name__ == "__main__":
    main()
