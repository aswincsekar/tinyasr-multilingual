"""Live Multilingual Streaming Web Demo for Telegram TinyASR + TinyLID (Core-8, 100x RT on CPU).

Starts a local FastAPI + WebSocket server (`http://127.0.0.1:8765`) with:
  - True incremental live streaming via native `libtinyasr.dylib` (`tinyasr_session_push`):
      * Real-time `open` + `tail` partials as you speak
      * Punctuated, capitalized, numeral-normalized `commit` turns with word timestamps
      * Built-in Silero VAD (0% silence hallucinations) + End-of-Turn (`EOU`) probability badges
      * Automatic `TinyLID` language detection (or explicit language lock across Core-8)
  - Live Context / Hotwords Biasing (`tinyasr_session_set_context`)
  - Harsh 8 kHz G.711 u-law Telephony + 10 dB Noise simulator toggle
  - Audio file upload (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`, `.webm`) — continuous bounded-RAM decoding
  - Instant test gallery: all 19 Core-8 clips + the 2-minute YouTube Tamil test clip!

Run:
  python3 -u -m tinyasr_demo.live_web_demo --port 8765
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
import numpy as np
from scipy.signal import butter, filtfilt, resample_poly
import soundfile as sf
import uvicorn

from tinyasr_demo.engine import CORE8_CANDIDATES, CORE8_PACK_MAP, LANG_LABELS, TinyASREngine, TinyASRStreamSession, _join_words


def decode_audio_16k(item: Dict[str, Any]) -> Optional[np.ndarray]:
    """Decode uploaded audio bytes (wav/flac/ogg/mp3/m4a/webm) into 16 kHz mono float32."""
    raw_bytes = item.get("bytes")
    if not raw_bytes:
        return None
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if sr != 16000:
            g = math.gcd(int(sr), 16000)
            wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
        return np.ascontiguousarray(wav, dtype=np.float32)
    except Exception:
        pass
    suffix = Path(str(item.get("path") or "upload.bin")).suffix or ".bin"
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp.flush()
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", tmp.name, "-ar", "16000", "-ac", "1", "-f", "f32le", "-"],
                capture_output=True,
                check=True,
            )
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()
    except Exception:
        return None

AUTO_CANDIDATE_PRESETS: Dict[str, str] = {
    "auto": CORE8_CANDIDATES,
    "auto:india": "en,hi,ta,te,kn,ml",
    "auto:en_ta_hi": "en,ta,hi",
}


def _resolve_auto_candidates(lang_setting: str) -> Optional[str]:
    if lang_setting in AUTO_CANDIDATE_PRESETS:
        return AUTO_CANDIDATE_PRESETS[lang_setting]
    if lang_setting.startswith("auto:"):
        return CORE8_CANDIDATES
    return None

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES_DIR = REPO_ROOT / "samples"


def simulate_telephony_8k(wav_16k: np.ndarray, snr_db: float = 10.0) -> np.ndarray:
    if len(wav_16k) < 128:
        return wav_16k
    rng = np.random.default_rng(42)
    b, a = butter(4, [300.0 / 8000.0, 3400.0 / 8000.0], btype="band")
    y = filtfilt(b, a, wav_16k).astype(np.float32)
    y8 = resample_poly(y, 1, 2)
    y = resample_poly(y8, 2, 1)[: len(wav_16k)].astype(np.float32)
    mu = 255.0
    peak = max(float(np.max(np.abs(y))), 1e-5)
    yn = np.clip(y / peak, -1.0, 1.0)
    enc = np.sign(yn) * np.log1p(mu * np.abs(yn)) / np.log1p(mu)
    enc_q = np.round(enc * 127.0) / 127.0
    y = np.sign(enc_q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(enc_q) - 1.0) * peak
    sig_p = float(np.mean(y**2)) + 1e-9
    noise = rng.standard_normal(len(y)).astype(np.float32)
    noise = np.convolve(noise, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    noise_p = float(np.mean(noise**2)) + 1e-9
    gain = math.sqrt(sig_p / (noise_p * (10.0 ** (snr_db / 10.0))))
    return np.clip(y + gain * noise, -1.0, 1.0).astype(np.float32)


def _load_samples(samples_dir: Path) -> List[Dict[str, Any]]:
    """Load optional local sample clips (*.wav / *.flac) from `samples/`."""
    samples: List[Dict[str, Any]] = []
    if not samples_dir.exists() or not samples_dir.is_dir():
        return samples
    for ap in sorted(list(samples_dir.glob("*.wav")) + list(samples_dir.glob("*.flac"))):
        try:
            yw, sr = sf.read(str(ap), dtype="float32", always_2d=False)
            if yw.ndim == 2:
                yw = yw.mean(axis=1)
            if sr != 16000:
                g = math.gcd(int(sr), 16000)
                yw = resample_poly(yw, 16000 // g, int(sr) // g).astype(np.float32)
            stem = ap.stem
            prefix = stem.split("_")[0].lower()
            lang = prefix if prefix in CORE8_PACK_MAP else "auto"
            samples.append(
                {
                    "id": len(samples),
                    "source": stem,
                    "domain": "local_sample",
                    "lang": lang,
                    "ref": "",
                    "wav": np.ascontiguousarray(yw, dtype=np.float32),
                    "dur": round(len(yw) / 16000.0, 2),
                }
            )
        except Exception:
            pass
    return samples


def _wav_to_data_url(wav_16k: np.ndarray) -> str:
    buf = io.BytesIO()
    sf.write(buf, wav_16k, 16000, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Telegram TinyASR · Live Core-8 Streaming Demo (100x RT CPU)</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #131824; --panel2: #192031; --border: #253049;
    --text: #e6edf7; --muted: #8a9bb8; --accent: #38bdf8; --accent2: #818cf8;
    --green: #34d399; --amber: #fbbf24; --red: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 20px 18px 56px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 1.35rem; font-weight: 700; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); font-size: 0.86rem; margin-top: 3px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px;
    border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    background: rgba(56,189,248,0.12); color: var(--accent); border: 1px solid rgba(56,189,248,0.3);
  }
  .pill.ok { background: rgba(52,211,153,0.12); color: var(--green); border-color: rgba(52,211,153,0.3); }
  .grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; }
  @media (max-width: 880px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 16px;
  }
  .card h2 {
    margin: 0 0 12px; font-size: 0.92rem; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--muted);
  }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 12px; }
  button {
    cursor: pointer; border: 1px solid var(--border); background: var(--panel2);
    color: var(--text); padding: 9px 15px; border-radius: 10px; font-weight: 600;
    font-size: 0.88rem; transition: 0.15s ease;
  }
  button:hover { border-color: var(--accent); }
  button.primary {
    background: linear-gradient(135deg, #0284c7, #6366f1); border: none; color: #fff;
  }
  button.recording {
    background: linear-gradient(135deg, #dc2626, #f97316); border: none; color: #fff;
    box-shadow: 0 0 0 4px rgba(239,68,68,0.22);
  }
  select, input[type="text"] {
    background: var(--panel2); border: 1px solid var(--border); color: var(--text);
    padding: 8px 11px; border-radius: 9px; font-size: 0.88rem;
  }
  input[type="text"] { width: 100%; }
  label.chk {
    display: inline-flex; align-items: center; gap: 6px; font-size: 0.84rem;
    color: var(--muted); cursor: pointer; user-select: none;
  }
  .meter-wrap {
    height: 8px; background: #0c111b; border-radius: 99px; overflow: hidden;
    border: 1px solid var(--border); margin: 8px 0 12px;
  }
  .meter-bar { height: 100%; width: 0%; background: linear-gradient(90deg, var(--green), var(--accent), var(--amber)); transition: width 0.06s; }
  .live-box {
    min-height: 74px; padding: 12px 14px; border-radius: 10px;
    background: #0d121d; border: 1px dashed var(--border); margin-bottom: 12px;
  }
  .live-label { font-size: 0.74rem; color: var(--accent); font-weight: 600; margin-bottom: 4px; display: flex; justify-content: space-between; }
  .live-open { font-size: 1.05rem; color: #cbd5e1; }
  .live-tail { font-size: 1.05rem; color: var(--muted); font-style: italic; }
  .feed { display: flex; flex-direction: column; gap: 10px; max-height: 520px; overflow-y: auto; }
  .item {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 11px;
    padding: 12px 14px;
  }
  .item-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
  .badge {
    font-size: 0.74rem; font-weight: 700; padding: 2px 9px; border-radius: 999px;
    background: rgba(129,140,248,0.18); color: #c7d2fe; border: 1px solid rgba(129,140,248,0.35);
  }
  .badge.eou { background: rgba(52,211,153,0.15); color: var(--green); border-color: rgba(52,211,153,0.35); }
  .meta { font-size: 0.76rem; color: var(--muted); }
  .txt { font-size: 1.03rem; font-weight: 500; word-break: break-word; white-space: pre-wrap; }
  .ref-line { margin-top: 6px; font-size: 0.78rem; color: var(--muted); }
  audio { width: 100%; height: 32px; margin-top: 8px; }
  .samples { display: flex; flex-direction: column; gap: 7px; max-height: 560px; overflow-y: auto; }
  .sample-btn {
    text-align: left; display: flex; justify-content: space-between; align-items: center;
    padding: 9px 11px; font-size: 0.83rem; font-weight: 500;
  }
  .sample-btn.highlight { border-color: rgba(56,189,248,0.55); background: rgba(56,189,248,0.08); }
  .upload-row { display: flex; gap: 8px; align-items: center; margin-top: 10px; }
  input[type="file"] { font-size: 0.82rem; color: var(--muted); max-width: 240px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Telegram TinyASR · Live Core-8 Streaming Demo</h1>
      <div class="subtitle">Native Apple Silicon SIMD (`libtinyasr.dylib`) · INT4 37–43 MB packs · TinyLID + Silero VAD + EOU + TinyPar · Apache 2.0</div>
    </div>
    <div style="display:flex; gap:8px; align-items:center;">
      <span class="pill ok" id="engineBadge">Loading...</span>
    </div>
  </header>

  <div class="grid">
    <!-- Left: Live Mic Streaming + Transcript Feed -->
    <div class="card">
      <h2>Live Streaming Microphone &amp; Transcripts</h2>
      <div class="controls">
        <button id="micBtn" class="primary" onclick="toggleMic()">Start Microphone</button>
        <button id="tabBtn" onclick="toggleTabAudio()" title="Capture clean digital audio directly from a browser tab (e.g. YouTube) without speakers/mic">Capture Tab Audio</button>
        <button id="newTurnBtn" onclick="resetTurn()" title="Flush current utterance and re-detect language">New Turn / Re-LID</button>
        <select id="langSel" onchange="pushConfig()">
          <option value="auto" selected>Auto-LID (Core-8 · Hybrid ASR-Verified)</option>
          <option value="auto:india">Auto-LID (India: EN/HI/TA/TE/KN/ML)</option>
          <option value="auto:en_ta_hi">Auto-LID (EN + TA + HI)</option>
          <option value="en">English (en)</option>
          <option value="ta">Tamil (ta)</option>
          <option value="te">Telugu (te)</option>
          <option value="kn">Kannada (kn)</option>
          <option value="ml">Malayalam (ml)</option>
          <option value="hi">Hindi (hi)</option>
          <option value="fr">French (fr)</option>
          <option value="de">German (de)</option>
          <option value="es">Spanish (es)</option>
        </select>
        <select id="beamSel" onchange="pushConfig()">
          <option value="0" selected>Beam: Auto (Safe)</option>
          <option value="1">Beam: 1 (Greedy · Fastest)</option>
          <option value="4">Beam: 4 (Max Accuracy)</option>
        </select>
        <button onclick="clearFeed()">Clear</button>
      </div>

      <div style="margin-bottom:10px;">
        <input id="promptInp" type="text" placeholder="Optional Context / Hotwords Biasing (e.g. Christy Kumarasamy, TVK, Hoysala, Bengaluru, UPI)" onchange="pushConfig()" />
      </div>

      <div class="controls" style="margin-bottom:4px;">
        <label class="chk" title="Keep OFF when playing YouTube/speakers into your mic so Chrome does not cancel speaker audio"><input type="checkbox" id="aecChk" /> Browser AEC / Noise Suppression (off = raw mic for speakers)</label>
        <label class="chk"><input type="checkbox" id="harshChk" onchange="pushConfig()" /> Simulate Harsh 8 kHz Telephony (+10 dB noise)</label>
      </div>

      <div class="meter-wrap"><div class="meter-bar" id="meterBar"></div></div>

      <div class="live-box">
        <div class="live-label">
          <span id="liveStatus">Idle — click Start Microphone (native streaming + Silero VAD + EOU)</span>
          <span id="liveMetrics"></span>
        </div>
        <div><span class="live-open" id="liveOpen"></span> <span class="live-tail" id="liveTail"></span></div>
      </div>

      <div class="feed" id="feed"></div>
    </div>

    <!-- Right: Upload + Instant Core-8 + YouTube Test Gallery -->
    <div class="card">
      <h2>Audio File Upload &amp; Instant Test Clips</h2>
      <div class="upload-row">
        <input type="file" id="fileInp" accept="audio/*,.wav,.mp3,.flac,.m4a,.ogg,.webm" />
        <button onclick="uploadFile()">Transcribe File</button>
      </div>
      <div style="margin:14px 0 8px; font-size:0.8rem; color:var(--muted);">
        Click any clip (incl. the full 2-min YouTube Tamil clip!) to run native TinyASR + TinyLID:
      </div>
      <div class="samples" id="samplesList">Loading clips...</div>
    </div>
  </div>
</div>

<script>
let ws = null, audioCtx = null, mediaStream = null, processorNode = null, silentGain = null, recording = false, captureMode = null;
let committedStreamText = "";
let activeStreamCard = null;
let activeStreamLang = "";
let pendingStopAction = null; // 'stop' | 'reset' | null
let stopFallbackTimer = null;

async function init() {
  const r = await fetch('/api/info');
  const info = await r.json();
  document.getElementById('engineBadge').textContent = `CPU SIMD · v${info.version} · ${info.threads} threads · ${info.load_ms}ms load`;
  const sr = await fetch('/api/samples');
  const samples = await sr.json();
  const box = document.getElementById('samplesList');
  box.innerHTML = '';
  for (const s of samples) {
    const b = document.createElement('button');
    b.className = 'sample-btn' + (s.domain.startsWith('youtube') ? ' highlight' : '');
    b.innerHTML = `<span><b>${s.source}</b></span><span class="meta">${s.dur}s · ${s.lang.toUpperCase()}</span>`;
    b.onclick = () => runSample(s.id, b);
    box.appendChild(b);
  }
}

function getCfg() {
  return {
    type: 'config',
    language: document.getElementById('langSel').value,
    beam: parseInt(document.getElementById('beamSel').value, 10) || 0,
    prompt: document.getElementById('promptInp').value.trim(),
    harsh: document.getElementById('harshChk').checked,
  };
}

function pushConfig() {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(getCfg()));
  }
}

function resetTurn() {
  if (ws && ws.readyState === WebSocket.OPEN) {
    pendingStopAction = 'reset';
    document.getElementById('liveStatus').textContent = 'Flushing current turn...';
    ws.send(JSON.stringify({ type: 'reset' }));
    clearTimeout(stopFallbackTimer);
    stopFallbackTimer = setTimeout(() => {
      if (pendingStopAction === 'reset') {
        pendingStopAction = null;
        activeStreamCard = null;
        committedStreamText = "";
        document.getElementById('liveOpen').textContent = '';
        document.getElementById('liveTail').textContent = '';
      }
    }, 3000);
  } else {
    activeStreamCard = null;
    committedStreamText = "";
    document.getElementById('liveOpen').textContent = '';
    document.getElementById('liveTail').textContent = '';
  }
}

function clearFeed() {
  document.getElementById('feed').innerHTML = '';
  activeStreamCard = null;
  committedStreamText = "";
}

function escapeHtml(s) {
  return (s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function prependResult(title, res, refText, audioUrl, extraTag) {
  const feed = document.getElementById('feed');
  const div = document.createElement('div');
  div.className = 'item';
  const rtf = res.rtf || 0;
  const xrt = rtf > 0 ? (1.0 / rtf).toFixed(1) + 'x RT' : '';
  const lidInfo = res.lid_ms ? ` · LID p=${res.lid_prob} (${res.lid_ms}ms)` : '';
  div.innerHTML = `
    <div class="item-top">
      <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
        <span class="badge">${escapeHtml(res.language)}</span>
        ${extraTag ? `<span class="badge eou">${escapeHtml(extraTag)}</span>` : ''}
        ${title ? `<span class="meta"><b>${escapeHtml(title)}</b></span>` : ''}
      </div>
      <span class="meta">${res.audio_sec}s → ${res.infer_ms}ms (${xrt})${lidInfo} · beam=${res.beam}</span>
    </div>
    <div class="txt">${escapeHtml(res.text || '(no speech detected)')}</div>
    ${refText ? `<div class="ref-line">Ref: ${escapeHtml(refText)}</div>` : ''}
    ${audioUrl ? `<audio controls src="${audioUrl}"></audio>` : ''}
  `;
  feed.prepend(div);
}

function ensureStreamCard(langLabel, lidInfo) {
  if (!activeStreamCard || activeStreamLang !== langLabel) {
    const feed = document.getElementById('feed');
    const div = document.createElement('div');
    div.className = 'item';
    div.innerHTML = `
      <div class="item-top">
        <div style="display:flex; gap:6px; align-items:center;">
          <span class="badge">${escapeHtml(langLabel)}</span>
          <span class="badge eou" style="display:none;" data-role="eou"></span>
        </div>
        <span class="meta" data-role="meta">${escapeHtml(lidInfo || 'Live stream')}</span>
      </div>
      <div class="txt" data-role="txt"></div>
    `;
    feed.prepend(div);
    activeStreamCard = div;
    activeStreamLang = langLabel;
    committedStreamText = "";
  }
  return activeStreamCard;
}

async function runSample(id, btn) {
  const old = btn.innerHTML;
  btn.disabled = true;
  btn.style.opacity = '0.6';
  try {
    const cfg = getCfg();
    const r = await fetch(`/api/sample/${id}?language=${encodeURIComponent(cfg.language)}&beam=${cfg.beam}&prompt=${encodeURIComponent(cfg.prompt)}&harsh=${cfg.harsh}`);
    const data = await r.json();
    prependResult(data.source, data.result, data.ref, data.audio_url, cfg.harsh ? '8kHz Harsh' : '');
  } finally {
    btn.disabled = false;
    btn.style.opacity = '1';
    btn.innerHTML = old;
  }
}

async function uploadFile() {
  const inp = document.getElementById('fileInp');
  if (!inp.files || !inp.files[0]) return alert('Pick an audio file first.');
  const cfg = getCfg();
  const fd = new FormData();
  fd.append('file', inp.files[0]);
  fd.append('language', cfg.language);
  fd.append('beam', String(cfg.beam));
  fd.append('prompt', cfg.prompt);
  fd.append('harsh', cfg.harsh ? '1' : '0');
  document.getElementById('liveStatus').textContent = `Transcribing ${inp.files[0].name}...`;
  const r = await fetch('/api/transcribe_file', { method: 'POST', body: fd });
  const data = await r.json();
  document.getElementById('liveStatus').textContent = 'Idle';
  if (data.error) return alert(data.error);
  prependResult(inp.files[0].name, data.result, '', data.audio_url, cfg.harsh ? '8kHz Harsh' : '');
}

async function startStreamCapture(mode) {
  if (recording) return stopMic();
  const micBtn = document.getElementById('micBtn');
  const tabBtn = document.getElementById('tabBtn');
  try {
    if (mode === 'tab') {
      mediaStream = await navigator.mediaDevices.getDisplayMedia({
        video: true,
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      if (!mediaStream.getAudioTracks().length) {
        mediaStream.getTracks().forEach(t => t.stop());
        mediaStream = null;
        return alert('No audio track shared. Select a browser tab (e.g. YouTube) and check "Share tab audio".');
      }
      // Drop unneeded video track if supported, or keep track listener to stop cleanly when user ends share
      mediaStream.getAudioTracks()[0].onended = () => stopMic();
    } else {
      const useAec = document.getElementById('aecChk').checked;
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: useAec,
          noiseSuppression: useAec,
          autoGainControl: useAec,
          channelCount: 1,
        },
      });
    }

    // Prefer native 16 kHz AudioContext so CoreAudio does continuous hardware-quality resampling (zero chunk clicks)
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    try {
      audioCtx = new AudioCtx({ sampleRate: 16000 });
    } catch (_) {
      audioCtx = new AudioCtx();
    }
    const audioOnlyStream = new MediaStream(mediaStream.getAudioTracks());
    const src = audioCtx.createMediaStreamSource(audioOnlyStream);
    processorNode = audioCtx.createScriptProcessor(2048, 1, 1);
    silentGain = audioCtx.createGain();
    silentGain.gain.value = 0.0;

    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(`${proto}://${location.host}/ws/mic`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {
      const cfg = getCfg();
      cfg.sample_rate = audioCtx.sampleRate;
      ws.send(JSON.stringify(cfg));
      const srcLabel = mode === 'tab' ? 'Tab Audio (digital)' : (document.getElementById('aecChk').checked ? 'Mic (AEC on)' : 'Raw Mic (AEC off)');
      document.getElementById('liveStatus').textContent = `Listening via ${srcLabel} @ ${audioCtx.sampleRate}Hz (Silero VAD + TinyLID + native streaming)...`;
    };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'lid') {
        const topStr = msg.top ? ` (${msg.top})` : '';
        document.getElementById('liveStatus').textContent = `Streaming [${msg.language}] · Hybrid ASR-LID p=${msg.prob}${topStr} (${msg.ms}ms)`;
        ensureStreamCard(msg.language, `Hybrid LID p=${msg.prob}${topStr} (${msg.ms}ms) · beam=${msg.beam}`);
      } else if (msg.type === 'lid_correct') {
        const topStr = msg.top ? ` (${msg.top})` : '';
        document.getElementById('liveStatus').textContent = `Auto-corrected ${msg.prev_language} → [${msg.language}] · Hybrid p=${msg.prob}${topStr} (${msg.ms}ms)`;
        if (activeStreamCard) {
          activeStreamCard.querySelector('.badge').textContent = msg.language;
          activeStreamCard.querySelector('[data-role="meta"]').textContent = `Corrected ${msg.prev_language} → ${msg.language} · p=${msg.prob}${topStr} (${msg.ms}ms) · beam=${msg.beam}`;
          activeStreamCard.querySelector('[data-role="txt"]').textContent = '';
          activeStreamLang = msg.language;
          committedStreamText = '';
        } else {
          ensureStreamCard(msg.language, `Hybrid LID p=${msg.prob}${topStr} (${msg.ms}ms) · beam=${msg.beam}`);
        }
        document.getElementById('liveOpen').textContent = '';
        document.getElementById('liveTail').textContent = '';
      } else if (msg.type === 'partial') {
        document.getElementById('liveOpen').textContent = msg.open || '';
        document.getElementById('liveTail').textContent = msg.tail || '';
        if (msg.push_ms !== undefined) {
          document.getElementById('liveMetrics').textContent = `chunk ${msg.push_ms}ms`;
        }
      } else if (msg.type === 'commit') {
        const card = ensureStreamCard(msg.language, `beam=${msg.beam}`);
        committedStreamText = msg.full_text;
        card.querySelector('[data-role="txt"]').textContent = committedStreamText;
        document.getElementById('liveOpen').textContent = '';
        document.getElementById('liveTail').textContent = '';
      } else if (msg.type === 'eou') {
        if (activeStreamCard) {
          const eb = activeStreamCard.querySelector('[data-role="eou"]');
          eb.style.display = 'inline-block';
          eb.textContent = `EOU p=${msg.p}`;
        }
        if (msg.re_lid) {
          activeStreamCard = null;
          committedStreamText = "";
          document.getElementById('liveStatus').textContent = 'Turn ended — listening for next turn (Auto-LID)...';
        }
      } else if (msg.type === 'finished') {
        clearTimeout(stopFallbackTimer);
        const action = pendingStopAction;
        pendingStopAction = null;
        document.getElementById('liveOpen').textContent = '';
        document.getElementById('liveTail').textContent = '';
        activeStreamCard = null;
        committedStreamText = "";
        if (action === 'stop') {
          if (ws) { try { ws.close(); } catch (_) {} ws = null; }
          document.getElementById('liveStatus').textContent = 'Idle';
        } else if (action === 'reset') {
          document.getElementById('liveStatus').textContent = 'Turn flushed — listening for next turn...';
        }
      } else if (msg.type === 'status') {
        document.getElementById('liveStatus').textContent = msg.text;
      }
    };

    processorNode.onaudioprocess = (e) => {
      const pcm = e.inputBuffer.getChannelData(0);
      let sum = 0;
      for (let i = 0; i < pcm.length; i++) sum += pcm[i] * pcm[i];
      const rms = Math.sqrt(sum / pcm.length);
      document.getElementById('meterBar').style.width = Math.min(100, rms * 420) + '%';
      if (ws && ws.readyState === WebSocket.OPEN) {
        const copy = new Float32Array(pcm.length);
        copy.set(pcm);
        ws.send(copy.buffer);
      }
    };
    src.connect(processorNode);
    processorNode.connect(silentGain);
    silentGain.connect(audioCtx.destination);
    recording = true;
    captureMode = mode;
    if (mode === 'tab') {
      tabBtn.className = 'recording';
      tabBtn.textContent = 'Stop Tab Audio';
    } else {
      micBtn.className = 'recording';
      micBtn.textContent = 'Stop Microphone';
    }
  } catch (err) {
    alert((mode === 'tab' ? 'Tab audio error: ' : 'Mic error: ') + err);
    stopMic();
  }
}

async function toggleMic() { return startStreamCapture('mic'); }
async function toggleTabAudio() { return startStreamCapture('tab'); }

function stopMic() {
  recording = false;
  captureMode = null;
  const micBtn = document.getElementById('micBtn');
  const tabBtn = document.getElementById('tabBtn');
  micBtn.className = 'primary';
  micBtn.textContent = 'Start Microphone';
  tabBtn.className = '';
  tabBtn.textContent = 'Capture Tab Audio';
  document.getElementById('meterBar').style.width = '0%';
  document.getElementById('liveStatus').textContent = 'Finishing last words...';

  // Let the last ~200ms audio buffer flush to the server before disconnecting & sending 'finish',
  // then wait for the server's 'finished' ACK so final committed words are never cut off!
  const curWs = ws;
  const curProc = processorNode;
  const curGain = silentGain;
  const curCtx = audioCtx;
  const curStream = mediaStream;
  processorNode = null;
  silentGain = null;
  audioCtx = null;
  mediaStream = null;

  setTimeout(() => {
    if (curProc) { try { curProc.disconnect(); } catch (_) {} }
    if (curGain) { try { curGain.disconnect(); } catch (_) {} }
    if (curCtx) { try { curCtx.close(); } catch (_) {} }
    if (curStream) { curStream.getTracks().forEach(t => t.stop()); }
    if (curWs && curWs.readyState === WebSocket.OPEN) {
      pendingStopAction = 'stop';
      try { curWs.send(JSON.stringify({ type: 'finish' })); } catch (_) {}
      clearTimeout(stopFallbackTimer);
      stopFallbackTimer = setTimeout(() => {
        if (pendingStopAction === 'stop') {
          pendingStopAction = null;
          activeStreamCard = null;
          committedStreamText = "";
          try { curWs.close(); } catch (_) {}
          if (ws === curWs) ws = null;
          document.getElementById('liveStatus').textContent = 'Idle';
        }
      }, 3000);
    } else {
      activeStreamCard = null;
      committedStreamText = "";
      document.getElementById('liveStatus').textContent = 'Idle';
    }
  }, 200);
}

init();
</script>
</body>
</html>
"""

app = FastAPI(title="Telegram TinyASR Live Core-8 Demo")
ENGINE: Optional[TinyASREngine] = None
SAMPLES: List[Dict[str, Any]] = []


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(HTML_PAGE)


@app.get("/api/info")
async def api_info() -> JSONResponse:
    assert ENGINE is not None
    return JSONResponse(
        {
            "version": ENGINE.version,
            "threads": ENGINE.threads,
            "load_ms": round(ENGINE.load_sec * 1000.0, 1),
            "packs": sorted(ENGINE.models.keys()),
        }
    )


@app.get("/api/samples")
async def api_samples() -> JSONResponse:
    return JSONResponse(
        [
            {"id": s["id"], "source": s["source"], "domain": s["domain"], "lang": s["lang"], "dur": s["dur"]}
            for s in SAMPLES
        ]
    )


@app.get("/api/sample/{sample_id}")
async def api_run_sample(
    sample_id: int,
    language: str = "auto",
    beam: int = 0,
    prompt: str = "",
    harsh: bool = False,
) -> JSONResponse:
    assert ENGINE is not None
    if sample_id < 0 or sample_id >= len(SAMPLES):
        return JSONResponse({"error": "Invalid sample ID"}, status_code=404)
    s = SAMPLES[sample_id]
    wav = simulate_telephony_8k(s["wav"]) if harsh else s["wav"]
    cands = _resolve_auto_candidates(language)
    if cands is not None:
        lg, prob, lid_ms, _ = await asyncio.to_thread(ENGINE.detect_lang_hybrid, wav, cands)
        eff_lang = lg if lg in CORE8_PACK_MAP else "en"
        res = await asyncio.to_thread(ENGINE.transcribe_file, wav, language=eff_lang, prompt=prompt, beam=beam)
        res["lid_prob"] = round(prob, 3)
        res["lid_ms"] = round(lid_ms, 1)
    else:
        res = await asyncio.to_thread(ENGINE.transcribe_file, wav, language=language, prompt=prompt, beam=beam)
    print(f"[Sample {sample_id}] [{res['language']}] ({res['audio_sec']}s -> {res['infer_ms']}ms): {res['text'][:90]}", flush=True)
    return JSONResponse(
        {
            "source": s["source"],
            "ref": s["ref"],
            "result": res,
            "audio_url": _wav_to_data_url(wav) if len(wav) <= 16000 * 35 else "",
        }
    )


@app.post("/api/transcribe_file")
async def api_transcribe_file(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    beam: int = Form(0),
    prompt: str = Form(""),
    harsh: str = Form("0"),
) -> JSONResponse:
    assert ENGINE is not None
    raw_bytes = await file.read()
    wav = decode_audio_16k({"bytes": raw_bytes, "path": file.filename or "upload.wav"})
    if wav is None or len(wav) < 1600:
        return JSONResponse({"error": "Could not decode audio file (try wav/mp3/flac/m4a)."}, status_code=400)
    if harsh == "1":
        wav = simulate_telephony_8k(wav)
    cands = _resolve_auto_candidates(language)
    if cands is not None:
        lg, prob, lid_ms, _ = await asyncio.to_thread(ENGINE.detect_lang_hybrid, wav, cands)
        eff_lang = lg if lg in CORE8_PACK_MAP else "en"
        res = await asyncio.to_thread(ENGINE.transcribe_file, wav, language=eff_lang, prompt=prompt, beam=beam)
        res["lid_prob"] = round(prob, 3)
        res["lid_ms"] = round(lid_ms, 1)
    else:
        res = await asyncio.to_thread(ENGINE.transcribe_file, wav, language=language, prompt=prompt, beam=beam)
    print(f"[Upload] [{res['language']}] ({res['audio_sec']}s -> {res['infer_ms']}ms): {res['text'][:90]}", flush=True)
    return JSONResponse(
        {
            "result": res,
            "audio_url": _wav_to_data_url(wav) if len(wav) <= 16000 * 60 else "",
        }
    )


@app.websocket("/ws/mic")
async def ws_mic(ws: WebSocket) -> None:
    assert ENGINE is not None
    await ws.accept()
    cfg: Dict[str, Any] = {
        "language": "auto",
        "beam": 0,
        "prompt": "",
        "harsh": False,
        "sample_rate": 48000,
    }
    session: Optional[TinyASRStreamSession] = None
    active_lang: Optional[str] = None
    last_known_lang: Optional[str] = None
    active_prob: float = 0.0
    committed_words: List[Dict[str, Any]] = []
    lid_buffer: List[np.ndarray] = []
    lid_samples = 0
    # Rolling turn + recent audio buffers for continuous self-correcting Auto-LID
    turn_audio: List[np.ndarray] = []
    turn_samples = 0
    next_early_recheck_samples = int(2.2 * 16000)
    recent_audio: List[np.ndarray] = []
    recent_samples = 0
    since_mid_recheck_samples = 0
    since_idle_check_samples = 0
    switch_streak_lang: Optional[str] = None
    switch_streak_count = 0
    has_open_partial = False
    resamp_phase = 0.0
    resamp_last: Optional[float] = None

    def _to_16k(pcm: np.ndarray) -> np.ndarray:
        nonlocal resamp_phase, resamp_last
        sr = int(cfg.get("sample_rate") or 16000)
        if sr != 16000 and len(pcm) > 0:
            # Phase-continuous linear resampling across chunk boundaries (zero clicks/pops)
            step = sr / 16000.0
            if resamp_last is not None:
                ext = np.concatenate(([np.float32(resamp_last)], pcm))
                idx = np.arange(resamp_phase + 1.0, len(ext) - 1.0 + 1e-9, step, dtype=np.float64)
            else:
                ext = pcm
                idx = np.arange(resamp_phase, len(ext) - 1.0 + 1e-9, step, dtype=np.float64)
            resamp_last = float(pcm[-1])
            if len(idx) > 0:
                i0 = np.floor(idx).astype(np.int64)
                frac = (idx - i0).astype(np.float32)
                out = ext[i0] * (1.0 - frac) + ext[np.minimum(i0 + 1, len(ext) - 1)] * frac
                next_pos = float(idx[-1] + step) - (len(ext) - 1)
                resamp_phase = max(0.0, next_pos)
                pcm = out.astype(np.float32)
            else:
                resamp_phase = max(0.0, resamp_phase - len(pcm))
                pcm = np.empty(0, dtype=np.float32)
        if cfg["harsh"] and len(pcm) >= 128:
            pcm = simulate_telephony_8k(pcm)
        return pcm

    async def handle_events(events: List[Dict[str, Any]], push_ms: float) -> None:
        nonlocal committed_words, has_open_partial
        assert active_lang is not None and session is not None
        for ev in events:
            et = ev.get("type")
            if et == "partial":
                open_txt = _join_words(ev.get("open") or [])
                tail_txt = _join_words(ev.get("tail") or [], open_txt)
                has_open_partial = bool(open_txt.strip() or tail_txt.strip())
                await ws.send_text(
                    json.dumps(
                        {"type": "partial", "open": open_txt, "tail": tail_txt, "push_ms": round(push_ms, 1)},
                        ensure_ascii=False,
                    )
                )
            elif et == "commit":
                committed_words.extend(ev.get("words") or [])
                full_txt = _join_words(committed_words).strip()
                has_open_partial = False
                print(f"[StreamCommit] [{LANG_LABELS.get(active_lang, active_lang)}]: {full_txt[-100:]}", flush=True)
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "commit",
                            "language": LANG_LABELS.get(active_lang, active_lang),
                            "beam": session.beam,
                            "full_text": full_txt,
                        },
                        ensure_ascii=False,
                    )
                )
            elif et == "replace":
                committed_words = list(ev.get("words") or [])
                full_txt = _join_words(committed_words).strip()
                has_open_partial = False
                print(f"[StreamReplace] [{LANG_LABELS.get(active_lang, active_lang)}]: {full_txt[-100:]}", flush=True)
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "commit",
                            "language": LANG_LABELS.get(active_lang, active_lang),
                            "beam": session.beam,
                            "full_text": full_txt,
                        },
                        ensure_ascii=False,
                    )
                )
            elif et == "eou":
                p_eou = round(float(ev.get("p") or 0.0), 2)
                await ws.send_text(json.dumps({"type": "eou", "p": p_eou, "re_lid": False}))

    async def flush_and_close_session(re_lid_notice: bool = False, send_finished_ack: bool = False) -> None:
        nonlocal session, active_lang, last_known_lang, active_prob, committed_words, lid_buffer, lid_samples
        nonlocal turn_audio, turn_samples, next_early_recheck_samples
        nonlocal recent_audio, recent_samples, since_mid_recheck_samples, since_idle_check_samples
        nonlocal switch_streak_lang, switch_streak_count, has_open_partial

        # Never drop short buffered speech (<0.9s) if user stops/resets before Auto-LID locked!
        if session is None and lid_buffer:
            buf = np.concatenate(lid_buffer)
            sp_sec = await asyncio.to_thread(ENGINE.speech_seconds, buf)
            if sp_sec >= 0.20:
                auto_cands = _resolve_auto_candidates(str(cfg.get("language") or "auto"))
                lg = last_known_lang
                prob = 1.0
                lid_ms = 0.0
                if auto_cands is not None:
                    det_lg, det_p, det_ms, _ = await asyncio.to_thread(ENGINE.detect_lang_hybrid, buf, auto_cands)
                    if det_lg in CORE8_PACK_MAP and (lg is None or det_p >= 0.55):
                        lg, prob, lid_ms = det_lg, det_p, det_ms
                elif str(cfg.get("language")) in CORE8_PACK_MAP:
                    lg = str(cfg.get("language"))
                active_lang = lg if lg in CORE8_PACK_MAP else "en"
                session = ENGINE.open_stream(active_lang, beam=int(cfg["beam"]), prompt=cfg["prompt"])
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "lid",
                            "language": LANG_LABELS.get(active_lang, active_lang),
                            "prob": round(prob, 2),
                            "ms": round(lid_ms, 1),
                            "beam": session.beam,
                        }
                    )
                )
                t0 = time.monotonic()
                evs = await asyncio.to_thread(session.push, buf)
                await handle_events(evs, (time.monotonic() - t0) * 1000.0)

        if session is not None:
            if active_lang in CORE8_PACK_MAP:
                last_known_lang = active_lang
            t0 = time.monotonic()
            # Append 0.24s of silence before finish() so streaming encoder + VAD cleanly close the final word
            pad_evs = await asyncio.to_thread(session.push, np.zeros(3840, dtype=np.float32))
            await handle_events(pad_evs, (time.monotonic() - t0) * 1000.0)
            evs = await asyncio.to_thread(session.finish)
            await handle_events(evs, (time.monotonic() - t0) * 1000.0)
            session.close()
            session = None
        if re_lid_notice:
            await ws.send_text(json.dumps({"type": "eou", "p": 1.0, "re_lid": True}))
        if send_finished_ack:
            await ws.send_text(json.dumps({"type": "finished"}))
        active_lang = None
        active_prob = 0.0
        committed_words = []
        lid_buffer = []
        lid_samples = 0
        turn_audio = []
        turn_samples = 0
        next_early_recheck_samples = int(2.2 * 16000)
        recent_audio = []
        recent_samples = 0
        since_mid_recheck_samples = 0
        since_idle_check_samples = 0
        switch_streak_lang = None
        switch_streak_count = 0
        has_open_partial = False

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if "text" in msg and msg["text"]:
                data = json.loads(msg["text"])
                mtype = data.get("type")
                if mtype == "config":
                    prev_lang = cfg.get("language")
                    prev_beam = cfg.get("beam")
                    cfg.update(data)
                    if session is not None:
                        if cfg.get("language") != prev_lang or cfg.get("beam") != prev_beam:
                            await flush_and_close_session(re_lid_notice=True)
                        else:
                            session.set_context(cfg.get("prompt") or "")
                elif mtype in ("reset", "finish"):
                    await flush_and_close_session(re_lid_notice=(mtype == "reset"), send_finished_ack=True)
                continue

            if "bytes" not in msg or not msg["bytes"]:
                continue

            raw_chunk = np.frombuffer(msg["bytes"], dtype=np.float32).copy()
            pcm16 = _to_16k(raw_chunk)
            rms = float(np.sqrt(np.mean(pcm16**2))) if len(pcm16) else 0.0

            auto_cands = _resolve_auto_candidates(str(cfg.get("language") or "auto"))

            # If explicit language is selected and no session yet, open immediately!
            if session is None and auto_cands is None:
                active_lang = cfg["language"] if cfg["language"] in CORE8_PACK_MAP else "en"
                active_prob = 1.0
                session = ENGINE.open_stream(active_lang, beam=int(cfg["beam"]), prompt=cfg["prompt"])
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "lid",
                            "language": LANG_LABELS.get(active_lang, active_lang),
                            "prob": 1.0,
                            "ms": 0.0,
                            "beam": session.beam,
                        }
                    )
                )

            # In Auto-LID mode, wait for >=0.90s of speech + Hybrid ASR-LID confidence gate (or 1.50s max)
            # so 1-syllable starts ("Hello", "இல்ல") and South-Indic siblings are verified by the 70M ASR!
            if session is None:
                lid_buffer.append(pcm16)
                lid_samples += len(pcm16)
                if lid_samples > 16000 * 4:
                    joined = np.concatenate(lid_buffer)[-16000 * 3 :]
                    lid_buffer = [joined]
                    lid_samples = len(joined)
                if lid_samples >= int(1.0 * 16000):
                    buf = np.concatenate(lid_buffer)
                    sp_sec = await asyncio.to_thread(ENGINE.speech_seconds, buf)
                    if sp_sec >= 0.90:
                        lg, prob, lid_ms, dbg = await asyncio.to_thread(ENGINE.detect_lang_hybrid, buf, auto_cands)
                        if lg in CORE8_PACK_MAP and (prob >= 0.55 or sp_sec >= 1.50):
                            active_lang = lg
                            active_prob = prob
                            top_str = ", ".join(f"{k}:{v:.2f}" for k, v in (dbg.get("ranked") or [])[:2])
                            raw_lid = ", ".join(f"{k}:{v:.2f}" for k, v in (dbg.get("lid") or [])[:3])
                            session = ENGINE.open_stream(active_lang, beam=int(cfg["beam"]), prompt=cfg["prompt"])
                            print(
                                f"[AutoLID-Init] [{LANG_LABELS.get(active_lang, active_lang)}] "
                                f"hyb=({top_str}) raw=({raw_lid}) sp={sp_sec:.2f}s ({lid_ms:.1f}ms)",
                                flush=True,
                            )
                            await ws.send_text(
                                json.dumps(
                                    {
                                        "type": "lid",
                                        "language": LANG_LABELS.get(active_lang, active_lang),
                                        "prob": round(prob, 2),
                                        "top": top_str,
                                        "ms": round(lid_ms, 1),
                                        "beam": session.beam,
                                    }
                                )
                            )
                            turn_audio = [buf]
                            turn_samples = len(buf)
                            next_early_recheck_samples = max(turn_samples + int(1.2 * 16000), int(2.4 * 16000))
                            recent_audio = [buf[-16000 * 4 :]]
                            recent_samples = len(recent_audio[0])
                            since_mid_recheck_samples = 0
                            t0 = time.monotonic()
                            evs = await asyncio.to_thread(session.push, buf)
                            await handle_events(evs, (time.monotonic() - t0) * 1000.0)
                            lid_buffer = []
                            lid_samples = 0
                continue

            # Active streaming session: push chunk immediately!
            t0 = time.monotonic()
            evs = await asyncio.to_thread(session.push, pcm16)
            await handle_events(evs, (time.monotonic() - t0) * 1000.0)

            # Continuous Self-Correcting Hybrid Auto-LID while streaming:
            # Always keep recent_audio rolling from t=0; run early full-turn checks (2.4s, 3.8s, 5.4s)
            # and mid-stream checks (>6.2s) using ASR-verified Hybrid LID!
            if auto_cands is not None and active_lang is not None:
                recent_audio.append(pcm16)
                recent_samples += len(pcm16)
                if recent_samples > int(5.0 * 16000):
                    joined = np.concatenate(recent_audio)[-int(4.5 * 16000) :]
                    recent_audio = [joined]
                    recent_samples = len(joined)

                if turn_samples < int(6.2 * 16000):
                    turn_audio.append(pcm16)
                    turn_samples += len(pcm16)
                    if turn_samples >= next_early_recheck_samples and turn_samples <= int(6.0 * 16000):
                        next_early_recheck_samples = turn_samples + int(1.4 * 16000)
                        tbuf = np.concatenate(turn_audio)
                        sp_sec = await asyncio.to_thread(ENGINE.speech_seconds, tbuf)
                        if sp_sec >= 1.60:
                            new_lg, new_prob, lid_ms, dbg = await asyncio.to_thread(
                                ENGINE.detect_lang_hybrid, tbuf, auto_cands
                            )
                            top_str = ", ".join(f"{k}:{v:.2f}" for k, v in (dbg.get("ranked") or [])[:2])
                            raw_lid = ", ".join(f"{k}:{v:.2f}" for k, v in (dbg.get("lid") or [])[:3])
                            print(
                                f"[AutoLID-Check] active={active_lang} -> hyb=({top_str}) raw=({raw_lid}) "
                                f"sp={sp_sec:.2f}s ({lid_ms:.1f}ms)",
                                flush=True,
                            )
                            if new_lg == active_lang:
                                active_prob = max(active_prob, new_prob)
                            elif new_lg in CORE8_PACK_MAP and new_prob >= 0.58:
                                prev_label = LANG_LABELS.get(active_lang, active_lang)
                                new_label = LANG_LABELS.get(new_lg, new_lg)
                                print(
                                    f"[AutoLID-Correct] {prev_label} -> {new_label} "
                                    f"(hyb=({top_str}), sp={sp_sec:.2f}s, replaying {len(tbuf)/16000:.1f}s)",
                                    flush=True,
                                )
                                session.close()
                                active_lang = new_lg
                                last_known_lang = new_lg
                                active_prob = new_prob
                                committed_words = []
                                has_open_partial = False
                                since_idle_check_samples = 0
                                session = ENGINE.open_stream(active_lang, beam=int(cfg["beam"]), prompt=cfg["prompt"])
                                await ws.send_text(
                                    json.dumps(
                                        {
                                            "type": "lid_correct",
                                            "prev_language": prev_label,
                                            "language": new_label,
                                            "prob": round(new_prob, 2),
                                            "top": top_str,
                                            "ms": round(lid_ms, 1),
                                            "beam": session.beam,
                                        }
                                    )
                                )
                                t_rep = time.monotonic()
                                rep_evs = await asyncio.to_thread(session.push, tbuf)
                                await handle_events(rep_evs, (time.monotonic() - t_rep) * 1000.0)
                else:
                    since_mid_recheck_samples += len(pcm16)
                    if since_mid_recheck_samples >= int(2.5 * 16000):
                        since_mid_recheck_samples = 0
                        rbuf = np.concatenate(recent_audio)
                        sp_sec = await asyncio.to_thread(ENGINE.speech_seconds, rbuf)
                        if sp_sec >= 2.0:
                            new_lg, new_prob, lid_ms, dbg = await asyncio.to_thread(
                                ENGINE.detect_lang_hybrid, rbuf, auto_cands
                            )
                            top_str = ", ".join(f"{k}:{v:.2f}" for k, v in (dbg.get("ranked") or [])[:2])
                            if new_lg in CORE8_PACK_MAP and new_lg != active_lang and new_prob >= 0.65:
                                if switch_streak_lang == new_lg:
                                    switch_streak_count += 1
                                else:
                                    switch_streak_lang = new_lg
                                    switch_streak_count = 1
                                if switch_streak_count >= 2 or (new_prob >= 0.85 and sp_sec >= 2.8):
                                    print(
                                        f"[AutoLID-Switch] {LANG_LABELS.get(active_lang, active_lang)} -> "
                                        f"{LANG_LABELS.get(new_lg, new_lg)} (hyb=({top_str}), streak={switch_streak_count})",
                                        flush=True,
                                    )
                                    await flush_and_close_session(re_lid_notice=True)
                                    active_lang = new_lg
                                    active_prob = new_prob
                                    session = ENGINE.open_stream(active_lang, beam=int(cfg["beam"]), prompt=cfg["prompt"])
                                    await ws.send_text(
                                        json.dumps(
                                            {
                                                "type": "lid",
                                                "language": LANG_LABELS.get(active_lang, active_lang),
                                                "prob": round(new_prob, 2),
                                                "top": top_str,
                                                "ms": round(lid_ms, 1),
                                                "beam": session.beam,
                                            }
                                        )
                                    )
                                    turn_audio = [rbuf[-int(2.0 * 16000) :]]
                                    turn_samples = len(turn_audio[0])
                                    next_early_recheck_samples = int(6.5 * 16000)
                                    recent_audio = [rbuf[-int(2.0 * 16000) :]]
                                    recent_samples = len(recent_audio[0])
                            else:
                                switch_streak_lang = None
                                switch_streak_count = 0

            # In Auto-LID mode, only reset for a fresh turn after >=4.5s of REAL Silero-VAD silence
            # AND once all open partial words are already committed (never cut off soft trailing words!).
            if auto_cands is not None and not has_open_partial and recent_samples >= int(4.5 * 16000):
                since_idle_check_samples += len(pcm16)
                if since_idle_check_samples >= int(1.0 * 16000):
                    since_idle_check_samples = 0
                    rbuf = np.concatenate(recent_audio)[-int(4.5 * 16000) :]
                    sp_idle = await asyncio.to_thread(ENGINE.speech_seconds, rbuf)
                    if sp_idle == 0.0:
                        await flush_and_close_session(re_lid_notice=True)
    except WebSocketDisconnect:
        pass
    finally:
        if session is not None:
            session.close()


def main() -> None:
    global ENGINE, SAMPLES
    p = argparse.ArgumentParser(description="Live Multilingual Web Demo for Telegram TinyASR Core-8")
    p.add_argument("--samples-dir", type=str, default=str(DEFAULT_SAMPLES_DIR))
    p.add_argument("--models-dir", type=str, default="")
    p.add_argument("--dylib", type=str, default="")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    eng_kwargs: Dict[str, Any] = {"threads": args.threads}
    if args.models_dir:
        eng_kwargs["models_dir"] = Path(args.models_dir)
    if args.dylib:
        eng_kwargs["dylib_path"] = Path(args.dylib)
    ENGINE = TinyASREngine(**eng_kwargs)
    SAMPLES = _load_samples(Path(args.samples_dir))
    print(
        f"[TinyASRWebDemo] Loaded 4 Core-8 packs + TinyLID + Silero VAD + TinyPar in {ENGINE.load_sec*1000:.0f}ms "
        f"({len(SAMPLES)} clips). Open http://{args.host}:{args.port}",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
