# Zipformer v9a & Zapformer Fine-Tuning Notes for Telegram TinyASR

During multi-pack fine-tuning of `TelegramMessenger/TinyASR`, we uncovered three critical training/export issues and fixes that made the difference between collapse and large blind-eval gains:

## 1. Critical Bug: Zipformer `ScheduledFloat` Warmup Reactivation on Pretrained Fine-Tuning

In `zipformer_v9a/train.py`, `get_adjusted_batch_count(params)` computes the schedule step passed to `Zipformer2`'s `ScheduledFloat` modules (`BypassModule.scale_min`, `pos_emb` dropout, attention/conv/FFN skip probabilities, layerdrop).

When fine-tuning from a pretrained checkpoint (`--v5-init ...`) with `--start-batch 0`, `batch_count` starts at `0..500`, which **reactivates from-scratch training regularization** (e.g. `scale_min=0.9`, 50% `pos_emb` drop, 40% layer skip, 30% dropout). On pretrained Zipformer models (`hi-mr-ur`, `en-es-it-pt`, `fr-de`), this destroys pretrained representations within the first 50 steps (`100–130%` CER on `hi-mr-ur`).

**Fix:** Add a `+100000.0` offset in `get_adjusted_batch_count(params)` whenever `params.v5_init` or `params.start_batch > 0`:

```python
offset = 100000.0 if (getattr(params, "v5_init", "") or params.start_batch > 0) else 0.0
return offset + float(params.batch_idx_train) * (params.max_duration * params.world_size / 20000.0)
```

## 2. WiSE-FT Weight Interpolation (`0.55 * FT + 0.45 * Stock`) on `ta-te-kn-ml`

On `ta-te-kn-ml` (`TZF7` Zapformer v10), pure QAT (`α=1.0`) improved blind YT CER (`ta 15.94% → 10.14%`, `kn 25.95% → 14.71%`) but slightly drifted on FLEURS (`ta 7.23% → 9.43%`, `ml 3.94% → 5.60%`).

Linearly interpolating the float32 QAT weights (`checkpoint-3000.pt` after unwrapping `.parametrizations.weight.original`) with the stock float32 `model.safetensors` at **`α = 0.55`** before INT4 export simultaneously improved **every single blind YouTube language** AND **beat stock on 3/4 FLEURS languages**:

| Variant | YT `ta` | YT `te` | YT `kn` | YT `ml` | FLEURS `ta` | FLEURS `te` | FLEURS `kn` | FLEURS `ml` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock (`α=0.0`) | 15.94% | 25.66% | 25.95% | 22.11% | 7.23% | 5.66% | 4.51% | 3.94% |
| Pure QAT (`α=1.0`) | 10.14% | 20.15% | 14.71% | 22.51% | 9.43% | 7.24% | 5.31% | 5.60% |
| WiSE-FT (`α=0.70`) | 8.42% | 16.60% | 12.61% | 18.56% | 7.73% | 5.65% | 3.71% | 3.84% |
| **WiSE-FT (`α=0.55`)** | **8.85%** | **16.15%** | **12.54%** | **16.97%** | **7.26%** | **5.00%** | **3.65%** | **3.64%** |

## 3. Float-Soup INT4 PTQ vs QAT on Dequantized-Init TDT+LSTM Models

- `en-es-it-pt` (`TZF3`, plain pruned RNN-T, initialized from float32 `model.safetensors`) benefits from INT4 QAT (`es 6.31% → 6.27%`, `en 5.09% → 4.98%`).
- `hi-mr-ur` (`TZF6`, TDT + 512-dim LSTM, initialized from `model.dequantized.safetensors`) already starts on the INT4 weight lattice; exporting the 3-checkpoint float soup directly to INT4 PTQ (`all=4g64,join=8,dec=8,embed=8`) gives strong gains (`YT hi 35.10% → 30.33%`, `FLEURS hi 7.50% → 5.61%`, `FLEURS mr 9.61% → 8.95%`) with zero QAT instability.

## 4. `export_tzf_zapformer.py` Loader Compatibility

Upstream `train/export_tzf_zapformer.py` imported `load_model_state` from `model_io.py`, which only exports `read_tzf`. We replaced it with a standalone loader that supports `.safetensors`, `.pt`, `module.` DDP prefixes, and PyTorch QAT `.parametrizations.weight.original` keys.
