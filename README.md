# AccentFlow

[![CI](https://github.com/ImmadMansoor/AccentFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/ImmadMansoor/AccentFlow/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-cyan.svg)](./LICENSE-MIT)

**100% Free, Local, Open-Source Studio Accent & Dubbing Workbench + Zero-VRAM Broadcast Mic Cleaner.**

Convert Indian / regional English into crisp, commercial-safe **British (`en-GB`)** or **American (`en-US`)** studio narration — **100% offline on any laptop CPU**.

**Zero Python · Zero PyTorch · Zero CUDA · Zero CMake · Zero GPL · Zero `CC-BY-NC` · Zero Cloud Credits.**

---

## Verified Real-Hardware Benchmarks (Laptop CPU, `0 MB` GPU VRAM)

| Mode | Measured Performance | RAM / VRAM |
| :--- | :--- | :--- |
| **Live Broadcast Mic Cleaner** (`audio-daemon.exe`) | **`31.5 ms`** local latency, `0` xruns (48 kHz WASAPI + RNNoise + EQ/Gate/Comp) | **`17 MB` RAM · `0 MB` VRAM** |
| **Live Phrase Accent Mode** (Push-to-Speak → British RP) | **`1.28 s` total** (`218 ms` Parakeet-TDT ASR + `1,056 ms` Zero-Copy Pocket TTS = **`2.05×` RT**) | `~1.5 GB` RAM · **`0 MB` VRAM** |
| **Studio Accent Transcription** (Parakeet-TDT 0.6B v2 INT8) | **`2.71×` faster than real-time** on CPU w/ word timestamps & glossary flags | `1.2–1.6 GB` RAM · **`0 MB` VRAM** |
| **Studio British/US Dubbing** (Zero-Copy Pocket TTS + `timestretch` + `flacenc`) | Pure-Rust `.WAV` / `.FLAC` + FFmpeg `.MP4` video remux (`-c:v copy`) | `1.2–1.6 GB` RAM (Base) / `3.5–5 GB` (Opt-in HTDemucs) |

---

## Three Modes in One Clean App

1. **Live Broadcast Mic Cleaner (Real-Time, 0 MB VRAM):**
   - Runs inside an isolated pure-Rust system tray daemon (`audio-daemon.exe` — zero WebView2, zero `ort`, zero GPU context).
   - Pure-Rust `nnnoiseless` (RNNoise) + 0 ms 80 Hz HPF, Noise Gate (140 ms hold), 3-Band Studio EQ, Soft-Knee Compressor, and -1.0 dBFS safety limiter.
   - Windows MMCSS `"Pro Audio"` thread priority, hot-plug recovery, Closed-Loop `rubato` Cubic Poly ASRC for VB-Cable virtual mic routing, safe **5-Second Mic Test** (no Delayed Auditory Feedback stuttering), and direct 48 kHz WAV recording.
   - Click **`0-VRAM Tray`** to close the UI via `app.exit(0)` (reaping 100% of `msedgewebview2.exe`) while live mic audio keeps running in the tray at ~17 MB RAM.

2. **Live Phrase Accent Mode (Consistent 1–2s, CPU-Only):**
   - Hold the **Push-to-Speak** button, say 1–2 sentences, release → AccentFlow transcribes via **NVIDIA Parakeet-TDT 0.6B v2 INT8** and speaks in a curated **British (`en-GB`) or American (`en-US`)** voice straight to your speakers and/or Virtual Mic (Discord/Zoom/Meet).

3. **Studio Accent & Dubbing Workbench (Fast vs. Quality):**
   - **Step 1 — Ingest & Transcribe:** Pure-Rust `symphonia` audio decode (`.wav`/`.mp3`/`.flac`/`.ogg`/`.aac`) + FFmpeg video extract (`.mp4`/`.mkv`) → `Silero VAD v5` (`<= 20 s` natural-pause chunking) → `Parakeet-TDT 0.6B v2 INT8`.
   - **Step 2 — Interactive Transcript & Glossary Review:** Low-confidence (`<72%`) and Indian-English / technical watchwords (`UPI`, `API`, `K8s`, `SQL`, `Bengaluru`, `lakh`, `crore`) are highlighted in amber for 1-click fixes before synthesis.
   - **Step 3 — Dub & Export:** Deterministic pure-Rust Text Normalizer → `sentencepiece-rust` (`<= 50`-token chunking) → Zero-Copy **Kyutai Pocket TTS** (ungated, cloning encoder excluded, audited **CC0 & CC-BY-4.0** voices only) → **3-Stage Isochronous Timeline Aligner** (silence absorption → bounded `<= 1.25×` pure-Rust `timestretch` → conflict flags) → optional **HTDemucs v4** background-music preservation & **Meta AudioSeal** 16 kHz residual watermarking (preserving 8–24 kHz studio air) → `.WAV` / `.FLAC` / `.MP3` / `.MP4` export!

---

## Architecture (Two-Process Split, Pure-Rust Core)

```text
AccentFlow/
├── crates/
│   ├── accentflow-protocol/   # Shared Named Pipe IPC & Studio transcript/dubbing types
│   ├── accentflow-dsp/        # Zero-allocation 48 kHz RNNoise + EQ/Gate/Comp/Limiter + WAV
│   ├── accentflow-audio/      # Windows WASAPI + MMCSS + Closed-Loop ASRC + Phrase Capture/Inject
│   ├── accentflow-ai/         # Unified `ort` (load-dynamic): Silero VAD, Parakeet-TDT,
│   │                          # Text Normalizer, Zero-Copy Pocket TTS, Timeline Aligner,
│   │                          # Meta AudioSeal 16 kHz Residual, Opt-in HTDemucs v4
│   └── audio-daemon/          # Standalone pure-Rust tray daemon (~17 MB RAM, 0 MB VRAM)
├── src-tauri/                 # Tauri v2 shell (`accentflow.exe`, calls app.exit(0) for 0-VRAM tray)
└── src/                       # React 19 + TypeScript + Tailwind CSS v4 Studio UI
```

---

## Quick Start (Windows Dev)

Prerequisites: **Rust (stable MSVC)** + **Node.js 20+** (NO Python, NO CUDA, NO CMake, NO LLVM required!).

```powershell
git clone https://github.com/ImmadMansoor/AccentFlow.git
cd AccentFlow
npm install
cargo build --bin audio-daemon
npm run tauri dev
```

On first run, click **1-Click Download Missing Models** in the Studio tab to fetch the verified local ONNX pack (`ONNX Runtime v1.32.0 CPU`, `Silero VAD v5`, `Parakeet-TDT 0.6B v2 INT8`, and `Kyutai Pocket TTS INT8 + 8 Audited US/UK Voices`).

---

## Commercial-Safe Licensing & Safety Guardrails

- **Core Code:** Dual-licensed under `MIT OR Apache-2.0`.
- **Zero Non-Commercial Voices:** `cosette` (Expresso) and `jean` (EARS) are hard-banned by code and CI gate; only audited `CC0` and `CC-BY-4.0` voices are allowlisted.
- **Anti-Impersonation by Design:** Zero-shot arbitrary-person voice cloning (`mimi_encoder`) is physically absent; optional MIT **Meta AudioSeal** watermarking provides transparent provenance.
- See [NOTICE](./NOTICE) for full third-party attributions.
