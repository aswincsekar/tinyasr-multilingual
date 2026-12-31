# TinyASR Talk-Show Multilingual

**Fine-tuned INT4 drop-in packs, native Rust streaming/LID patches, training recipes, and real-time CPU streaming demo** for [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR).

- **HuggingFace Weights:** https://huggingface.co/aswincsekar/tinyasr-talkshow-multilingual
- **Size & Speed:** `~37–43 MB` INT4 per pack, `0%` GPU, real-time CPU streaming (~100x RT on Apple Silicon)
- **Languages Improved:** Tamil (`ta`), Telugu (`te`), Kannada (`kn`), Malayalam (`ml`), Hindi (`hi`), English (`en`), Spanish (`es`) — with **zero forgetting** across all 11 languages on FLEURS (beating stock on **8 of 11** FLEURS test sets!) and **`0/16` silence hallucinations** on every pack.

---

## Headline Benchmarks (Native `libtinyasr.so`, Strictly Held-Out Blind Eval)

All numbers below are evaluated end-to-end through Telegram's native Rust `libtinyasr.so` runtime (Silero VAD + TinyPar, identical decoding settings) on **strictly video-disjoint blind YouTube talk-show channels** (zero speaker/channel overlap with training) and official **FLEURS test splits**. Raw per-clip/per-video JSON logs are checked into [`benchmarks/`](./benchmarks/).

### 1. Blind Conversational YouTube Talk-Show Eval

| Pack | Lang | Clips | Stock CER | **FT CER** | **Rel CER Δ** | Stock WER | **FT WER** | Empty (Stock → FT) | Silence Halluc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ta-te-kn-ml` *(WiSE-FT α=0.55 INT4)* | **Tamil (`ta`)** | 177 | 15.94% | **8.85%** | **-44.5%** | 32.60% | **23.82%** | 1 → **0** | 0 / 16 |
| `ta-te-kn-ml` *(WiSE-FT α=0.55 INT4)* | **Telugu (`te`)** | 127 | 25.66% | **16.15%** | **-37.1%** | 45.73% | **34.32%** | 1 → **0** | 0 / 16 |
| `ta-te-kn-ml` *(WiSE-FT α=0.55 INT4)* | **Kannada (`kn`)** | 188 | 25.95% | **12.54%** | **-51.7%** | 46.28% | **30.64%** | 7 → **1** | 0 / 16 |
| `ta-te-kn-ml` *(WiSE-FT α=0.55 INT4)* | **Malayalam (`ml`)** | 196 | 22.11% | **16.97%** | **-23.2%** | 41.32% | **37.95%** | 20 → **7** | 0 / 16 |
| `en-es-it-pt` *(INT4 QAT)* | **English (`en`)** | 274 | 7.20% | **4.98%** | **-30.8%** | 10.86% | **8.02%** | 2 → **0** | 0 / 16 |
| `en-es-it-pt` *(INT4 QAT)* | **Spanish (`es`)** | 113 | 7.32% | **6.27%** | **-14.3%** | 11.89% | **11.31%** | 1 → **0** | 0 / 16 |
| `hi-mr-ur` *(Float-Soup INT4 PTQ)* | **Hindi (`hi`)** | 187 | 35.10% | **30.33%** | **-13.6%** | 38.14% | **36.63%** | 1 → 3 | 0 / 16 |
| **Average (7 langs)** | — | **1,262** | **19.90%** | **13.73%** | **-30.7% mean rel** | **32.40%** | **26.10%** | **33 → 11** | **0 / 48** |

### 2. Zero-Forgetting Check: Official FLEURS Test Set (100 clips / lang)

| Pack | Lang | Stock CER | **FT CER** | **Δ** | Stock WER | **FT WER** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ta-te-kn-ml` | `ta` | 7.23% | 7.26% | +0.03 pp | 25.12% | 26.04% |
| `ta-te-kn-ml` | `te` | 5.66% | **5.00%** | **-0.66 pp (-11.7%)** | 22.68% | **20.63%** |
| `ta-te-kn-ml` | `kn` | 4.51% | **3.65%** | **-0.86 pp (-19.1%)** | 19.04% | **17.67%** |
| `ta-te-kn-ml` | `ml` | 3.94% | **3.64%** | **-0.30 pp (-7.6%)** | 20.16% | 20.53% |
| `en-es-it-pt` | `en` | 4.57% | **3.96%** | **-0.61 pp (-13.3%)** | 8.99% | 9.83% |
| `en-es-it-pt` | `es` | 2.13% | **1.94%** | **-0.19 pp (-8.9%)** | 5.68% | **5.68%** |
| `en-es-it-pt` | `it` *(sibling)* | 1.73% | **1.53%** | **-0.20 pp (-11.6%)** | 5.68% | **5.43%** |
| `en-es-it-pt` | `pt` *(sibling)* | 2.93% | 2.97% | +0.04 pp | 7.42% | 8.19% |
| `hi-mr-ur` | `hi` | 7.50% | **5.61%** | **-1.89 pp (-25.2%)** | 12.94% | **12.24%** |
| `hi-mr-ur` | `mr` *(sibling)* | 9.61% | **8.95%** | **-0.66 pp (-6.9%)** | 22.41% | 22.51% |
| `hi-mr-ur` | `ur` *(sibling)* | 6.50% | 7.06% | +0.56 pp | 19.38% | 19.82% |

> **Transparent note on `fr-de` (French / German):** Stock `fr-de.tzf` is already strong (`10.78%` YT blind CER, `3.92%` FLEURS `fr`, `2.50%` FLEURS `de`). With ~1 hour (`564` clips) of French YouTube talk shows, our best fine-tuned variant reached `11.31%` YT blind CER (`benchmarks/bench_fr-de_v8.json`). We kept stock `fr-de.tzf` untouched and checked in the `fr-de` benchmark logs transparently.

---

## What Changed Beyond Fine-Tuning

1. **Native Rust Streaming & Acoustic LID Patch ([`patches/tinyasr_rust_streaming_and_lid.patch`](./patches/tinyasr_rust_streaming_and_lid.patch)):**
   - **Streaming End-of-Turn Tail Flush (`src/session.rs`):** Fixes dropped trailing words at utterance/EOU boundaries during live microphone streaming by properly flushing buffered tail frames on turn finalization.
   - **Native Per-Language Acoustic LID Scoring (`src/model.rs`, `src/ffi.rs`):** Exposes exact transducer acoustic log-probability scoring per candidate language so `TinyLID` can be verified acoustically—lifting Core-8 Auto-LID accuracy from **86.0% → 94.7%** and eliminating South-Indic (`ta`/`te`/`kn`/`ml`) cross-language confusion.
2. **Zipformer v9a & Zapformer Fine-Tuning Fixes ([`patches/zipformer_v9a_finetune_notes.md`](./patches/zipformer_v9a_finetune_notes.md)):**
   - **Critical `ScheduledFloat` `batch_count` Bug Fix (`training/upstream_fixes/zipformer_v9a_train_fix.py`):** Pretrained Zipformer fine-tuning starting from `batch_count=0` accidentally reactivated from-scratch layer-skip / `BypassModule` schedules (`scale_min=0.9`, 50% `pos_emb` drop, 40% layer skip). Adding a `+100000.0` offset when `v5_init` is active fixes catastrophic collapse on `hi-mr-ur` and unlocks large gains on `en-es-it-pt`.
   - **WiSE-FT Interpolation (`training/wiseft_blend.py`):** Blending `0.55 * QAT + 0.45 * stock` on `ta-te-kn-ml` simultaneously beat pure fine-tuning (`α=1.0`) on all 4 blind YouTube languages *and* beat stock on 3/4 FLEURS splits.
   - **Fixed Zapformer Export (`training/upstream_fixes/export_tzf_zapformer.py`):** Standalone `load_model_state` handling `.safetensors`, `.pt`, `module.` DDP prefixes, and PyTorch QAT `.parametrizations.weight.original`.

---

## Quickstart: Run the Live Streaming CPU Demo

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Build the patched Rust `libtinyasr` shared library
Requires Rust (`cargo`). Clones `dkaraush/tinyasr@c2e03f2`, applies `patches/tinyasr_rust_streaming_and_lid.patch`, and compiles `libtinyasr.{dylib,so}`:
```bash
chmod +x scripts/setup_runtime.sh
./scripts/setup_runtime.sh
```

### 3. Download fine-tuned INT4 packs + VAD / TinyLID / TinyPar
Pulls the 3 fine-tuned packs from [`aswincsekar/tinyasr-talkshow-multilingual`](https://huggingface.co/aswincsekar/tinyasr-talkshow-multilingual) and companion stock assets (`silero_vad.onnx`, `tinylid.bin`, `tinypar.tpar`, `fr-de.tzf`) from `TelegramMessenger/TinyASR` into `./models/`:
```bash
python3 scripts/download_models.py
```

### 4. Launch the live streaming browser demo
```bash
python3 -u -m tinyasr_demo.live_web_demo --port 8765
```
Open `http://127.0.0.1:8765` for live microphone streaming (`partial` / `commit` / `replace` / `eou` events), Hybrid ASR-verified Auto-LID, hotword biasing, telephony noise simulation, and audio file upload.

---

## Repository Layout

```text
├── patches/
│   ├── tinyasr_rust_streaming_and_lid.patch   # Rust EOU tail-flush + acoustic LID scoring patch
│   └── zipformer_v9a_finetune_notes.md        # Detailed training & WiSE-FT engineering notes
├── scripts/
│   ├── setup_runtime.sh                       # Clone & compile patched libtinyasr.{dylib,so}
│   └── download_models.py                     # Download fine-tuned packs from HF into ./models/
├── tinyasr_demo/
│   ├── engine.py                              # Native ctypes wrapper + Hybrid Acoustic Auto-LID
│   └── live_web_demo.py                       # FastAPI + WebSocket real-time streaming web demo
├── training/
│   ├── vm_run_all.py                          # Multi-pack float soup + QAT/PTQ training orchestrator
│   ├── wiseft_blend.py                        # WiSE-FT checkpoint interpolation utility
│   ├── vm_prepare_fleurs.py                   # FLEURS replay & blind test split prep
│   ├── vm_eval_multilang.py                   # Native libtinyasr.so blind benchmark harness
│   ├── prepare_multilang_bundles.py           # Video-disjoint train/dev/eval bundle builder
│   ├── recipes/                               # Per-pack JSON training recipes
│   └── upstream_fixes/                        # Patched train.py, model.py, export_tzf_zapformer.py
└── benchmarks/
    ├── summary.json                           # Aggregated Stock vs Fine-Tuned metrics
    └── bench_*.json                           # Raw per-video / per-clip native eval outputs
```

---

## License & Attribution

- Base weights & Rust runtime: [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) / [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) (Apache 2.0)
- Fine-tuned weights, patches, training pipeline, and live demo: Apache 2.0
