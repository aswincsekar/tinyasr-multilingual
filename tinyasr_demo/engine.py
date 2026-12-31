"""Python ctypes wrapper around native Telegram TinyASR + TinyLID (`libtinyasr.dylib`).

Features:
  - 4 Core-8 INT4 Zipformer/Zapformer packs (~159 MB total, 0% GPU, ~100x RT on Apple Silicon CPU):
      * en-es-it-pt.tzf  (en, es, it, pt)
      * fr-de.tzf        (fr, de)
      * hi-mr-ur.tzf     (hi, mr, ur)
      * ta-te-kn-ml.tzf  (ta, te, kn, ml)
  - TinyLID (4.2 MB, 78 languages) + Silero VAD (2.1 MB) + TinyPar (0.8 MB paragraphing)
  - True streaming sessions (`tinyasr_session_*`) with live partial/commit/EOU/replace events
  - Continuous bounded-RAM file transcription (`tinyasr_file_*`) with automatic beam=1 fallback
  - Context / hotword biasing (`tinyasr_*_set_context`)
"""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import platform
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
_LIB_NAME = "libtinyasr.dylib" if platform.system() == "Darwin" else "libtinyasr.so"
DEFAULT_DYLIB = REPO_ROOT / "third_party" / "tinyasr" / "target" / "release" / _LIB_NAME
DEFAULT_MODELS_DIR = (
    REPO_ROOT / "models"
    if (REPO_ROOT / "models").exists()
    else REPO_ROOT / "third_party" / "tinyasr_models" / "models"
)

CORE8_PACK_MAP: Dict[str, str] = {
    "en": "en-es-it-pt",
    "es": "en-es-it-pt",
    "fr": "fr-de",
    "de": "fr-de",
    "hi": "hi-mr-ur",
    "ta": "ta-te-kn-ml",
    "te": "ta-te-kn-ml",
    "kn": "ta-te-kn-ml",
    "ml": "ta-te-kn-ml",
}

LANG_LABELS: Dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "nospeech": "Silence",
}

CORE8_CANDIDATES = "en,hi,ta,te,kn,ml,fr,de,es"
SOUTH_INDIC_LANGS = ("ta", "te", "kn", "ml")


class CLangScore(ctypes.Structure):
    _fields_ = [
        ("total_logp", ctypes.c_float),
        ("tok_logp", ctypes.c_float),
        ("blank_logp", ctypes.c_float),
        ("tok_count", ctypes.c_uint32),
        ("blank_count", ctypes.c_uint32),
        ("frames", ctypes.c_uint32),
    ]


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


class TinyASREngine:
    """Thread-managed Core-8 Telegram TinyASR + TinyLID engine."""

    def __init__(
        self,
        dylib_path: Path = DEFAULT_DYLIB,
        models_dir: Path = DEFAULT_MODELS_DIR,
        threads: int = 4,
    ) -> None:
        t0 = time.monotonic()
        self.dylib_path = Path(dylib_path)
        self.models_dir = Path(models_dir)
        self.threads = int(threads)
        self.lib = ctypes.CDLL(str(self.dylib_path))
        self._bind()

        self.vad_path = self.models_dir / "silero_vad.onnx"
        self.para_path = self.models_dir / "tinypar.tpar"
        self.lid_path = self.models_dir / "tinylid.bin"
        self._vad_bytes = self.vad_path.read_bytes()
        self._lid_bytes = self.lid_path.read_bytes()

        self.lid = self.lib.tinylid_load(self._lid_bytes, len(self._lid_bytes))
        if not self.lid:
            raise RuntimeError(f"tinylid_load failed for {self.lid_path}")
        if self.lib.tinylid_set_vad(self.lid, self._vad_bytes, len(self._vad_bytes)) != 0:
            raise RuntimeError(f"tinylid_set_vad failed for {self.vad_path}")
        self.lib.tinylid_set_threads(self.lid, self.threads)
        n_lid = int(self.lib.tinylid_num_languages(self.lid))
        self.lid_langs: List[str] = [
            self.lib.tinylid_language(self.lid, i).decode("utf-8") for i in range(n_lid)
        ]

        self.models: Dict[str, ctypes.c_void_p] = {}
        err = ctypes.create_string_buffer(512)
        for pack in sorted(set(CORE8_PACK_MAP.values())):
            p = self.models_dir / f"{pack}.tzf"
            m = self.lib.tinyasr_load_file(str(p).encode(), str(self.vad_path).encode(), err, 512)
            if not m:
                raise RuntimeError(f"tinyasr_load_file({pack}) failed: {err.value.decode()}")
            self.lib.tinyasr_set_para_file(m, str(self.para_path).encode(), err, 512)
            self.lib.tinyasr_set_threads(m, self.threads)
            self.models[pack] = m

        self.version = int(self.lib.tinyasr_version())
        self.load_sec = time.monotonic() - t0

    def _bind(self) -> None:
        L = self.lib
        c_vp = ctypes.c_void_p
        c_cp = ctypes.c_char_p
        c_fp = ctypes.POINTER(ctypes.c_float)
        c_sz = ctypes.c_size_t
        c_u32 = ctypes.c_uint32
        c_i32 = ctypes.c_int32
        c_f32 = ctypes.c_float

        L.tinyasr_version.restype = c_u32
        L.tinyasr_load_file.argtypes = [c_cp, c_cp, c_cp, c_sz]
        L.tinyasr_load_file.restype = c_vp
        L.tinyasr_set_para_file.argtypes = [c_vp, c_cp, c_cp, c_sz]
        L.tinyasr_set_para_file.restype = c_i32
        L.tinyasr_set_threads.argtypes = [c_vp, c_u32]
        L.tinyasr_free.argtypes = [c_vp]

        # Streaming session API
        L.tinyasr_session_new.argtypes = [c_vp, c_cp, c_vp, c_u32, c_i32, c_cp, c_sz]
        L.tinyasr_session_new.restype = c_vp
        L.tinyasr_session_push.argtypes = [c_vp, c_fp, c_sz]
        L.tinyasr_session_push.restype = c_cp
        L.tinyasr_session_finish.argtypes = [c_vp]
        L.tinyasr_session_finish.restype = c_cp
        L.tinyasr_session_set_context.argtypes = [c_vp, c_cp, c_cp, c_cp, c_f32]
        L.tinyasr_session_free.argtypes = [c_vp]

        # File API
        L.tinyasr_file_new.argtypes = [c_vp, c_cp, c_u32, c_cp, c_sz]
        L.tinyasr_file_new.restype = c_vp
        L.tinyasr_file_set_context.argtypes = [c_vp, c_cp, c_cp, c_cp, c_f32]
        L.tinyasr_file_push.argtypes = [c_vp, c_fp, c_sz]
        L.tinyasr_file_finish.argtypes = [c_vp]
        L.tinyasr_file_next.argtypes = [c_vp]
        L.tinyasr_file_next.restype = c_cp
        L.tinyasr_file_free.argtypes = [c_vp]

        # Fast ASR language-likelihood scoring API
        L.tinyasr_score_lang.argtypes = [c_vp, c_cp, c_fp, c_sz, ctypes.POINTER(CLangScore)]
        L.tinyasr_score_lang.restype = c_i32

        # TinyLID API
        L.tinylid_load.argtypes = [c_cp, c_sz]
        L.tinylid_load.restype = c_vp
        L.tinylid_free.argtypes = [c_vp]
        L.tinylid_num_languages.argtypes = [c_vp]
        L.tinylid_num_languages.restype = c_u32
        L.tinylid_language.argtypes = [c_vp, c_u32]
        L.tinylid_language.restype = c_cp
        L.tinylid_set_vad.argtypes = [c_vp, c_cp, c_sz]
        L.tinylid_set_vad.restype = c_i32
        L.tinylid_set_threads.argtypes = [c_vp, c_u32]
        L.tinylid_predict_parallel.argtypes = [c_vp, c_fp, c_sz, c_u32, c_i32, c_fp]
        L.tinylid_predict_parallel.restype = c_i32
        L.tinylid_restrict.argtypes = [c_vp, c_fp, c_cp, c_fp]
        L.tinylid_restrict.restype = c_i32
        L.tinylid_detect.argtypes = [c_vp, c_fp, c_sz, c_cp, c_cp, c_sz, ctypes.POINTER(c_f32)]
        L.tinylid_detect.restype = c_i32
        L.tinylid_speech.argtypes = [c_vp, c_fp, c_sz, c_fp]
        L.tinylid_speech.restype = ctypes.c_int64

    def default_beam_for(self, lang: str, requested_beam: int = 0) -> int:
        if requested_beam > 0:
            return int(requested_beam)
        # South-Indic `ta-te-kn-ml` uses greedy beam=1 to avoid beam=4 empty drops on uninterrupted audio
        return 1 if CORE8_PACK_MAP.get(lang) == "ta-te-kn-ml" else 4

    def detect_lang(
        self,
        wav_16k: np.ndarray,
        candidates: str = CORE8_CANDIDATES,
    ) -> Tuple[str, float, float]:
        w = np.ascontiguousarray(wav_16k, dtype=np.float32).reshape(-1)
        if len(w) == 0:
            return "nospeech", 0.0, 0.0
        lang_buf = ctypes.create_string_buffer(32)
        prob = ctypes.c_float(0.0)
        t0 = time.monotonic()
        rc = self.lib.tinylid_detect(
            self.lid,
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(w),
            candidates.encode(),
            lang_buf,
            32,
            ctypes.byref(prob),
        )
        ms = (time.monotonic() - t0) * 1000.0
        if rc != 1:
            return "nospeech", 0.0, ms
        return lang_buf.value.decode(), float(prob.value), ms

    def extract_speech(self, wav_16k: np.ndarray) -> np.ndarray:
        w = np.ascontiguousarray(wav_16k, dtype=np.float32).reshape(-1)
        if len(w) == 0:
            return w
        out = np.empty_like(w)
        n = int(
            self.lib.tinylid_speech(
                self.lid,
                w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                len(w),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if n <= 0:
            return np.empty(0, dtype=np.float32)
        return np.ascontiguousarray(out[:n], dtype=np.float32)

    def speech_seconds(self, wav_16k: np.ndarray) -> float:
        return float(len(self.extract_speech(wav_16k))) / 16000.0

    def predict_lid_probs(
        self,
        wav_16k: np.ndarray,
        candidates: str = CORE8_CANDIDATES,
        *,
        exact: bool = False,
        use_vad: bool = True,
    ) -> Tuple[List[Tuple[str, float]], float]:
        w = np.ascontiguousarray(wav_16k, dtype=np.float32).reshape(-1)
        if len(w) == 0:
            return [], 0.0
        t0 = time.monotonic()
        x = self.extract_speech(w) if use_vad else w
        if len(x) == 0:
            return [], (time.monotonic() - t0) * 1000.0
        n_langs = len(self.lid_langs)
        raw_probs = np.zeros(n_langs, dtype=np.float32)
        rc = self.lib.tinylid_predict_parallel(
            self.lid,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(x),
            16000,
            1 if exact else 0,
            raw_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            return [], (time.monotonic() - t0) * 1000.0
        cand_set = [c.strip().lower() for c in candidates.split(",") if c.strip()] if candidates else []
        if cand_set:
            res_probs = np.zeros(n_langs, dtype=np.float32)
            self.lib.tinylid_restrict(
                self.lid,
                raw_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ",".join(cand_set).encode(),
                res_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            # Renormalize strictly over requested candidates (same semantics as Model::detect pick())
            pairs = [
                (self.lid_langs[i], float(res_probs[i]))
                for i in range(n_langs)
                if self.lid_langs[i].lower() in cand_set
            ]
            tot = sum(p for _, p in pairs)
            if tot > 1e-9:
                pairs = [(lg, p / tot) for lg, p in pairs]
        else:
            pairs = [(self.lid_langs[i], float(raw_probs[i])) for i in range(n_langs)]
        pairs.sort(key=lambda kv: kv[1], reverse=True)
        ms = (time.monotonic() - t0) * 1000.0
        return pairs, ms

    def score_lang(self, wav_16k: np.ndarray, lang: str) -> Optional[Dict[str, float]]:
        pack = CORE8_PACK_MAP.get(lang)
        if not pack:
            return None
        w = np.ascontiguousarray(wav_16k, dtype=np.float32).reshape(-1)
        if len(w) < 2800:
            return None
        out = CLangScore()
        t0 = time.monotonic()
        rc = self.lib.tinyasr_score_lang(
            self.models[pack],
            lang.encode(),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(w),
            ctypes.byref(out),
        )
        ms = (time.monotonic() - t0) * 1000.0
        if rc != 1 or out.frames == 0:
            return None
        tok_n = int(out.tok_count)
        frames = int(out.frames)
        return {
            "lang": lang,
            "total_logp": float(out.total_logp),
            "tok_logp": float(out.tok_logp),
            "blank_logp": float(out.blank_logp),
            "tok_count": tok_n,
            "blank_count": int(out.blank_count),
            "frames": frames,
            "logp_per_frame": float(out.total_logp) / frames,
            "mean_tok_logp": (float(out.tok_logp) / tok_n) if tok_n > 0 else -10.0,
            "tok_per_sec": float(tok_n) / (frames / 25.0),
            "ms": ms,
        }

    def detect_lang_hybrid(
        self,
        wav_16k: np.ndarray,
        candidates: str = CORE8_CANDIDATES,
        *,
        use_vad: bool = True,
    ) -> Tuple[str, float, float, Dict[str, Any]]:
        """ASR-verified Hybrid LID: TinyLID shortlist + TinyASR greedy token/frame log-likelihood.

        Dramatically fixes TinyLID confusions on colloquial/conversational speech (especially Tamil vs
        Telugu/Malayalam/Spanish/Hindi) by letting the 70M ASR models compete head-to-head on speech audio.
        Returns `(lang_code, confidence, elapsed_ms, debug_info)`.
        """
        t0 = time.monotonic()
        w = np.ascontiguousarray(wav_16k, dtype=np.float32).reshape(-1)
        if len(w) == 0:
            return "nospeech", 0.0, 0.0, {}

        sp = self.extract_speech(w) if use_vad else w
        if len(sp) < 2800:
            return "nospeech", 0.0, (time.monotonic() - t0) * 1000.0, {}
        # Cap verification slice at 4.0s of speech so latency stays ~40-65ms even on long files
        sp_eval = sp[: 16000 * 4]

        allowed = [c.strip().lower() for c in candidates.split(",") if c.strip() and c.strip().lower() in CORE8_PACK_MAP]
        if not allowed:
            allowed = list(CORE8_PACK_MAP.keys())
        if len(allowed) == 1:
            return allowed[0], 1.0, (time.monotonic() - t0) * 1000.0, {"ranked": [(allowed[0], 1.0)]}

        cand_str = ",".join(allowed)
        probs, _ = self.predict_lid_probs(sp_eval, cand_str, exact=False, use_vad=False)
        if not probs:
            return "nospeech", 0.0, (time.monotonic() - t0) * 1000.0, {}

        pdict = dict(probs)
        top1, p1 = probs[0]

        # Ultra-confident non-South-Indic fast path (~4ms): South-Indic always gets ASR sibling verification
        if p1 >= 0.94 and top1 not in SOUTH_INDIC_LANGS:
            ms = (time.monotonic() - t0) * 1000.0
            return top1, p1, ms, {
                "fast_path": True,
                "lid": [(k, round(v, 2)) for k, v in probs[:3]],
                "ranked": [(k, round(v, 2)) for k, v in probs[:3]],
            }

        # Shortlist: top-3 with p >= 0.03 + always include all allowed South-Indic siblings when any has p >= 0.04
        shortlist = [lg for lg, p in probs[:3] if p >= 0.03 and lg in allowed]
        if not shortlist:
            shortlist = [top1]
        if any(pdict.get(x, 0.0) >= 0.04 for x in SOUTH_INDIC_LANGS if x in allowed):
            for x in SOUTH_INDIC_LANGS:
                if x in allowed and x not in shortlist:
                    shortlist.append(x)

        if len(shortlist) == 1:
            ms = (time.monotonic() - t0) * 1000.0
            return shortlist[0], pdict.get(shortlist[0], 1.0), ms, {
                "lid": [(k, round(v, 2)) for k, v in probs[:3]],
                "ranked": [(shortlist[0], round(pdict.get(shortlist[0], 1.0), 2))],
            }

        top1_is_south = top1 in SOUTH_INDIC_LANGS
        combined: Dict[str, float] = {}
        asr_dbg: Dict[str, Dict[str, float]] = {}
        for c in shortlist:
            sc = self.score_lang(sp_eval, c)
            if sc is None:
                continue
            p_raw = pdict.get(c, 0.0)
            p_floor = 0.08 if (top1_is_south and c in SOUTH_INDIC_LANGS) else 0.015
            p_eff = max(p_raw, p_floor)
            lpf = max(sc["logp_per_frame"], -1.0)
            mtl = max(sc["mean_tok_logp"], -1.2)
            pen = -1.2 if sc["tok_per_sec"] < 1.2 else 0.0
            combined[c] = 0.45 * math.log(p_eff) + 5.0 * lpf + 5.5 * mtl + pen
            asr_dbg[c] = {
                "lpf": round(sc["logp_per_frame"], 3),
                "mtl": round(sc["mean_tok_logp"], 3),
                "tps": round(sc["tok_per_sec"], 1),
            }

        if not combined:
            ms = (time.monotonic() - t0) * 1000.0
            return top1, p1, ms, {"lid": [(k, round(v, 2)) for k, v in probs[:3]]}

        ranked = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)
        m = ranked[0][1]
        exps = {k: math.exp(max(v - m, -20.0)) for k, v in ranked}
        z = sum(exps.values())
        best_lg = ranked[0][0]
        best_conf = exps[best_lg] / max(z, 1e-9)
        ms = (time.monotonic() - t0) * 1000.0
        return best_lg, best_conf, ms, {
            "lid": [(k, round(v, 2)) for k, v in probs[:3]],
            "ranked": [(k, round(exps[k] / z, 2)) for k, _ in ranked[:3]],
            "asr": asr_dbg,
        }

    def _run_file_pass(
        self,
        wav: np.ndarray,
        lang: str,
        beam: int,
        context_prompt: str = "",
    ) -> Tuple[str, List[Dict[str, Any]]]:
        pack = CORE8_PACK_MAP[lang]
        m = self.models[pack]
        err = ctypes.create_string_buffer(512)
        f = self.lib.tinyasr_file_new(m, lang.encode(), int(beam), err, 512)
        if not f:
            raise RuntimeError(f"tinyasr_file_new({lang}) failed: {err.value.decode()}")
        try:
            if context_prompt.strip():
                b_ctx = context_prompt.strip().encode("utf-8")
                self.lib.tinyasr_file_set_context(f, b_ctx, None, None, ctypes.c_float(0.0))
            all_words: List[Dict[str, Any]] = []

            def drain() -> None:
                while True:
                    raw = self.lib.tinyasr_file_next(f)
                    if not raw:
                        break
                    all_words.extend(json.loads(raw.decode("utf-8")))

            # Feed in 1s chunks so the bounded sliding window drains cleanly on long recordings
            step = 16000
            for i in range(0, len(wav), step):
                chunk = np.ascontiguousarray(wav[i : i + step], dtype=np.float32)
                self.lib.tinyasr_file_push(f, chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(chunk))
                drain()
            self.lib.tinyasr_file_finish(f)
            drain()
            return _join_words(all_words).strip(), all_words
        finally:
            self.lib.tinyasr_file_free(f)

    def transcribe_file(
        self,
        wav_16k: np.ndarray,
        *,
        language: Optional[str] = None,
        prompt: str = "",
        beam: int = 0,
    ) -> Dict[str, Any]:
        w = np.ascontiguousarray(wav_16k, dtype=np.float32).reshape(-1)
        audio_sec = len(w) / 16000.0
        lid_ms = 0.0
        lid_prob = 1.0

        if not language or language == "auto":
            lang, lid_prob, lid_ms, _ = self.detect_lang_hybrid(w)
            if lang == "nospeech" or lang not in CORE8_PACK_MAP:
                return {
                    "lang_code": "nospeech",
                    "language": "Silence",
                    "lid_prob": round(lid_prob, 3),
                    "lid_ms": round(lid_ms, 1),
                    "text": "",
                    "words": [],
                    "audio_sec": round(audio_sec, 2),
                    "infer_ms": round(lid_ms, 1),
                    "rtf": round((lid_ms / 1000.0) / max(audio_sec, 1e-3), 4),
                    "beam": 0,
                }
        else:
            lang = language.lower()
            if lang not in CORE8_PACK_MAP:
                lang = "en"

        eff_beam = self.default_beam_for(lang, beam)
        t0 = time.monotonic()
        text, words = self._run_file_pass(w, lang, eff_beam, context_prompt=prompt)
        # Safety fallback: if beam > 1 dropped output on an uninterrupted clip, retry greedy beam=1
        if not text and eff_beam > 1 and audio_sec >= 1.0:
            eff_beam = 1
            text, words = self._run_file_pass(w, lang, 1, context_prompt=prompt)
        asr_ms = (time.monotonic() - t0) * 1000.0
        tot_ms = lid_ms + asr_ms
        return {
            "lang_code": lang,
            "language": LANG_LABELS.get(lang, lang),
            "lid_prob": round(lid_prob, 3),
            "lid_ms": round(lid_ms, 1),
            "text": text,
            "words": words,
            "audio_sec": round(audio_sec, 2),
            "infer_ms": round(tot_ms, 1),
            "asr_ms": round(asr_ms, 1),
            "rtf": round((tot_ms / 1000.0) / max(audio_sec, 1e-3), 4),
            "beam": eff_beam,
        }

    def open_stream(
        self,
        lang: str,
        *,
        beam: int = 0,
        prompt: str = "",
        low_cpu: bool = False,
    ) -> "TinyASRStreamSession":
        eff_beam = self.default_beam_for(lang, beam)
        return TinyASRStreamSession(self, lang, beam=eff_beam, prompt=prompt, low_cpu=low_cpu)


class TinyASRStreamSession:
    """Native incremental streaming session (`tinyasr_session_*`) with partial/commit/EOU/replace."""

    def __init__(
        self,
        engine: TinyASREngine,
        lang: str,
        *,
        beam: int = 1,
        prompt: str = "",
        low_cpu: bool = False,
    ) -> None:
        self.engine = engine
        self.lang = lang
        self.beam = int(beam)
        pack = CORE8_PACK_MAP[lang]
        m = engine.models[pack]
        err = ctypes.create_string_buffer(512)
        self._ptr = engine.lib.tinyasr_session_new(
            m,
            lang.encode(),
            None,
            int(beam),
            1 if low_cpu else 0,
            err,
            512,
        )
        if not self._ptr:
            raise RuntimeError(f"tinyasr_session_new({lang}) failed: {err.value.decode()}")
        if prompt.strip():
            self.set_context(prompt)

    def set_context(self, prompt: str, score: float = 0.0) -> None:
        if not self._ptr:
            return
        if prompt.strip():
            b = prompt.strip().encode("utf-8")
            self.engine.lib.tinyasr_session_set_context(self._ptr, b, None, None, ctypes.c_float(score))
        else:
            self.engine.lib.tinyasr_session_set_context(self._ptr, None, None, None, ctypes.c_float(0.0))

    def push(self, pcm_16k: np.ndarray) -> List[Dict[str, Any]]:
        if not self._ptr or len(pcm_16k) == 0:
            return []
        w = np.ascontiguousarray(pcm_16k, dtype=np.float32).reshape(-1)
        raw = self.engine.lib.tinyasr_session_push(
            self._ptr, w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(w)
        )
        if not raw:
            return []
        return json.loads(raw.decode("utf-8"))

    def finish(self) -> List[Dict[str, Any]]:
        if not self._ptr:
            return []
        raw = self.engine.lib.tinyasr_session_finish(self._ptr)
        if not raw:
            return []
        return json.loads(raw.decode("utf-8"))

    def close(self) -> None:
        if self._ptr:
            self.engine.lib.tinyasr_session_free(self._ptr)
            self._ptr = None
