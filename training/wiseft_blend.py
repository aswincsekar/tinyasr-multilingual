#!/usr/bin/env python3
"""WiSE-FT weight-space interpolation between a fine-tuned TinyASR checkpoint and stock float32 weights.

Used to produce the winning `ta-te-kn-ml` INT4 pack (`alpha=0.55` blending QAT `checkpoint-3000.pt`
with stock `model.safetensors`), which simultaneously improved all 4 blind YouTube languages (-23% to -52%
relative CER) and beat stock on 3/4 FLEURS test splits with 0.0% drift on Tamil.

Example:
  python3 training/wiseft_blend.py \
    --ft-ckpt exp/ta-te-kn-ml_qat/checkpoint-3000.pt \
    --stock-safetensors checkpoints/float32/ta-te-kn-ml/model.safetensors \
    --alpha 0.55 \
    --out-pt exp/ta-te-kn-ml_qat/wiseft_a55.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import load_file


def unwrap_state_dict(raw: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip DDP `module.` prefixes and PyTorch QAT `.parametrizations.weight.original` wrappers."""
    model_sd = raw.get("model", raw) if isinstance(raw, dict) else raw
    clean: Dict[str, torch.Tensor] = {}
    for k, v in model_sd.items():
        k = k.removeprefix("module.")
        if ".parametrizations." in k:
            if not k.endswith(".parametrizations.weight.original"):
                continue
            k = k.replace(".parametrizations.weight.original", ".weight")
        clean[k] = v
    return clean


def main() -> None:
    p = argparse.ArgumentParser(description="WiSE-FT blend of fine-tuned and stock float32 TinyASR checkpoints")
    p.add_argument("--ft-ckpt", type=Path, required=True, help="Fine-tuned .pt or .safetensors checkpoint")
    p.add_argument("--stock-safetensors", type=Path, required=True, help="Stock float32 model(.dequantized).safetensors")
    p.add_argument("--alpha", type=float, default=0.55, help="Weight on fine-tuned model (1-alpha on stock)")
    p.add_argument("--out-pt", type=Path, required=True, help="Output blended .pt checkpoint path")
    args = p.parse_args()

    stock_sd = load_file(str(args.stock_safetensors))
    if args.ft_ckpt.suffix == ".safetensors":
        ft_raw = {"model": load_file(str(args.ft_ckpt))}
    else:
        ft_raw = torch.load(args.ft_ckpt, map_location="cpu", weights_only=False)

    ft_sd = unwrap_state_dict(ft_raw)
    blend: Dict[str, torch.Tensor] = {}
    n_blended = 0
    for k, v in ft_sd.items():
        if k in stock_sd and v.is_floating_point() and stock_sd[k].shape == v.shape:
            blend[k] = args.alpha * v.float() + (1.0 - args.alpha) * stock_sd[k].float()
            n_blended += 1
        else:
            blend[k] = v

    out_obj = {k: v for k, v in ft_raw.items() if k != "model"} if isinstance(ft_raw, dict) else {}
    out_obj["model"] = blend
    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_obj, args.out_pt)
    print(f"Saved WiSE-FT blend (alpha={args.alpha:.2f}, {n_blended}/{len(blend)} tensors blended) -> {args.out_pt}")


if __name__ == "__main__":
    main()
