# <img src="public/accentflow.svg" width="40" height="40" alt="" align="absmiddle"> AccentFlow

[![CI](https://github.com/ImmadMansoor/AccentFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/ImmadMansoor/AccentFlow/actions/workflows/ci.yml)
[![License: AGPL-3.0-only](https://img.shields.io/badge/license-AGPL--3.0--only-80e0b7.svg)](./LICENSE)

**100% Free, Local, Open-Source Studio Accent & Dubbing Workbench + Zero-VRAM Broadcast Mic Cleaner.**

Convert Indian / regional English into crisp, commercial-safe **British (`en-GB`)** or **American (`en-US`)** studio narration — **100% offline on Windows x86-64 laptop CPUs (0 MB GPU VRAM)**.

**Zero Python · Zero PyTorch · Zero CUDA · Zero CMake · Zero `CC-BY-NC` · Zero Cloud Credits.**

---

## Try a voice or join a call

Open **Live Phrase Accent** and download the voice models once if prompted. The default microphone and a British voice are preselected.

- **Practice** — Click **Start Hands-Free Practice**. Speak and pause to hear the result locally. Practice needs no virtual cable.
- **Live Call** — Choose **Live Call (Virtual Mic)**. If the cable is missing, use **Download VB-CABLE** to open [VB-Audio](https://vb-audio.com/Cable/). Extract the Windows ZIP, run Setup as administrator and restart Windows. Reopen AccentFlow and choose Live Call.
- In Discord, choose **Settings → Voice & Video → Input Device → CABLE Output**. In Zoom, choose **Audio → Microphone → CABLE Output**. Keep your physical microphone selected in AccentFlow. Click **Start Hands-Free Live Call** and pause between phrases.

AccentFlow starts capture, loads the voice and sets up the cable automatically when you start a session. Leave Broadcast Mic routing off for accent conversion. If Discord uses your laptop mic directly, it can still transmit your original voice even when the cable is muted.

## Performance & Timing Boundaries (Windows x86-64 Laptop CPU, `0 MiB` GPU VRAM)

| Mode | Reported Metric & Exact Measurement Boundary | RAM / VRAM (`MiB` = 1,048,576 B) |
| :--- | :--- | :--- |
| **Live Broadcast Mic Cleaner** (`audio-daemon.exe`) | **Estimated local DSP/buffer budget:** **`31.5 ms`** local DSP (10 ms capture + 17.5 ms RNNoise + 4 ms framing) / **`57.0 ms`** w/ Virtual Cable ASRC (`0` xruns; excludes call app & network) | **`11.8 MiB` measured** local portable smoke idle / `~17 MiB` active · **`0 MiB` VRAM** |
| **Push-to-Speak Phrase Mode** (British RP `stuart_bell`) | **Warm post-release conversion time:** **`1.28 s`** WAV→WAV (`218 ms` Parakeet-TDT ASR + `1,056 ms` Zero-Copy Pocket TTS on Pass 2 warm cache in `smoke_dub`; excludes speaking/hold duration & playback buffering) | `~1.2–1.5 GiB` warm RAM · **`0 MiB` VRAM** |
| **Studio Accent Transcription** (Parakeet-TDT 0.6B v2 INT8) | **Run-specific `4.4–5.4×` faster than real-time** on 1-min repeated speech (`bench_memory --mode asr`, `11.1–13.5 s`) / **`2.71×`** on short clips w/ word timestamps & glossary flags | **`796.9 MiB` single-process peak** (`37.6 MiB` after unload) · **`0 MiB` VRAM** |
| **Studio British/US Dubbing** (Fast Mode: repeated-phrase align + FLAC/WAV export) | Pure-Rust 48 kHz mono `.WAV` / `.FLAC` + FFmpeg `.MP3` / `.MP4` video remux (strict video-end boundary guard). Timings in `bench_memory` cover post-synthesis align + export, not full dubbing synthesis. | **Independent per-process `accentflow-ai` OS Peak Working Set (`bench_memory`):** `991.2 MiB` (`--mode 1m`, w/ AudioSeal) · `1,074.8 MiB` (`--mode 10m`) · `1,700.2 MiB` (`--mode 20m`) *(excludes UI WebView2 & daemon RAM)* · **`0 MiB` VRAM** |
| **Studio Quality Mode** (Opt-in HTDemucs v4 music separation) | Optional add-on pack (uninstalled / unmeasured locally; ≤20 min recommended on 8 GiB PCs) | Unmeasured locally (opt-in) · **`0 MiB` VRAM** |

*Note: External LGPL `ffmpeg`/`ffprobe` (optional for `.mp3`/`.mp4` video remux) and downloaded ONNX model packs are installed separately from the pure-Rust Cargo workspace.*

---

## Three Modes in One Clean App

1. **Live Broadcast Mic Cleaner (Real-Time, 0 MB VRAM):**
   - Runs inside an isolated pure-Rust system tray daemon (`audio-daemon.exe` — zero WebView2, zero `ort`, zero GPU context).
   - Pure-Rust `nnnoiseless` (RNNoise) + 0 ms 80 Hz HPF, Noise Gate (140 ms hold), 3-Band Studio EQ, Soft-Knee Compressor, and -1.0 dBFS safety limiter.
   - Windows MMCSS `"Pro Audio"` thread priority, hot-plug recovery, Closed-Loop `rubato` Cubic Poly ASRC for VB-Cable virtual mic routing, safe **5-Second Mic Test** (no Delayed Auditory Feedback stuttering), and off-realtime bounded-queue 48 kHz WAV recording with explicit drop/error counters.
   - **Exclusive Virtual Cable Ownership:** The daemon enforces a single exclusive `OutputMode` (`Muted` | `Enhanced` | `Converted`) with strict non-fallback virtual device lookup and synchronous generation-tagged FIFO flush on mute/mode switch/device loss so original mic speech and converted speech can never play simultaneously into a call.
   - Click **`0-VRAM Tray`** to close the UI via `app.exit(0)` (reaping 100% of `msedgewebview2.exe`) while live mic audio keeps running in the tray at ~17 MB RAM.

2. **Push-to-Speak Live Phrase Mode (Exclusive Converted Output, CPU-Only):**
   - Hold the pointer-captured **Hold to Speak** button (up to 15 s preallocated capture with live countdown and blur-safe cancellation), release → AccentFlow transcribes via **NVIDIA Parakeet-TDT 0.6B v2 INT8** and speaks in a curated **British (`en-GB`) or American (`en-US`)** voice via the daemon's backpressured `Converted` queue and/or local headphones.

3. **Studio Accent & Dubbing Workbench (Fast vs. Quality):**
   - **Step 1 — Ingest & Transcribe:** Pure-Rust `symphonia` audio decode (`.wav`/`.mp3`/`.flac`/`.ogg`/`.aac`) + FFmpeg video extract (`.mp4`/`.mkv`) → `Silero VAD v5` (strict `<= 20.000 s` post-padding chunking) → `Parakeet-TDT 0.6B v2 INT8`.
   - **Step 2 — Interactive Transcript & Spoken Preview:** Low-confidence (`<72%`) and Indian-English / technical watchwords are highlighted in amber. Your editable captions & `.SRT` subtitles (`C++`, `C#`, `.NET`, `SQL`) remain strictly separate from the live read-only Rust `normalize_for_tts` spoken preview (single-pass longest-match glossary + exact currency/year/leading-zero normalization).
   - **Step 3 — Dub & Export:** `sentencepiece-rust` → Zero-Copy **Kyutai Pocket TTS** (ungated, cloning encoder excluded, audited **CC0 & CC-BY-4.0** voices only) → flushed stateful `rubato` 48 kHz resampling → **3-Stage Isochronous Timeline Aligner** with exact post-placement start-slip & overrun reporting → optional **HTDemucs v4** background-music preservation (mono bed in v0.1, peak-safe float mixing) & **Meta AudioSeal** 16 kHz residual watermarking (full-file windowed verification) → `.WAV` / `.FLAC` / `.MP3` / `.MP4` export with exact sample-level video-end overrun protection (never silently truncates speech).

---

## Architecture (Two-Process Split, Pure-Rust Core)

```text
AccentFlow/
├── crates/
│   ├── accentflow-protocol/   # Shared Named Pipe IPC, OutputMode & Studio dubbing types
│   ├── accentflow-dsp/        # Zero-allocation 48 kHz RNNoise + EQ/Gate/Comp/Limiter + WAV
│   ├── accentflow-audio/      # Windows WASAPI + MMCSS + ExclusiveOutputMixer + Bounded WAV Writer
│   ├── accentflow-ai/         # Unified `ort` (load-dynamic): Flushed Resampler, Silero VAD,
│   │                          # Parakeet-TDT, Text Normalizer, Zero-Copy Pocket TTS,
│   │                          # Timeline Aligner, Meta AudioSeal 16 kHz Residual, Opt-in HTDemucs v4
│   └── audio-daemon/          # Standalone pure-Rust tray daemon (~17 MB RAM, 0 MB VRAM)
├── src-tauri/                 # Tauri v2 shell (`accentflow.exe`, calls app.exit(0) for 0-VRAM tray)
├── scripts/package-windows.ps1# Locked Windows x64 portable bundler (both EXEs + SHA256SUMS)
└── src/                       # React 19 + TypeScript + Tailwind CSS v4 Studio UI
```

---

## Quick Start (Windows Dev & Portable Release)

Prerequisites: **Rust (stable MSVC)** + **Node.js 20+** (NO Python, NO CUDA, NO CMake, NO LLVM required!).

```powershell
git clone https://github.com/ImmadMansoor/AccentFlow.git
cd AccentFlow
npm install
cargo build --bin audio-daemon
npm run tauri dev
```

To build and verify a standalone portable Windows x64 package containing both `accentflow.exe` and `audio-daemon.exe` with SHA-256 checksums:

```powershell
.\scripts\package-windows.ps1
.\scripts\verify-portable-package.ps1
```

On first run, click **1-Click Download Missing Models** in the Studio tab to fetch the verified local ONNX pack (`ONNX Runtime v1.32.0 CPU`, `Silero VAD v5`, `Parakeet-TDT 0.6B v2 INT8`, and `Kyutai Pocket TTS INT8 + 8 Audited US/UK Voices`).

---

## License

Copyright © 2026 AccentFlow Contributors. AccentFlow is free software under the
[GNU Affero General Public License version 3 only](./LICENSE) (`AGPL-3.0-only`).
It comes without warranty to the extent permitted by law.

- You can run, study, modify and sell AccentFlow. Private modifications alone do not require publication.
- If you distribute a modified version or a combined work covered by the license, license the whole covered work under the AGPL. Preserve notices, identify changes and dates, and provide corresponding source to recipients as required by the license.
- If users interact with your modified version over a network, prominently offer those users free access to its corresponding source under section 13.
- Independent programs and ordinary audio output do not become AGPL-covered simply because you use AccentFlow. Third-party code, fonts, models and voices retain their respective terms.

Clean Windows portable packages include `SOURCE.zip` with the source and build scripts for the commit in `BUILD-INFO.txt`. Earlier versions released under MIT or Apache-2.0 remain available under their original terms. The full license governs.

## Voice licenses and safety
- **Exhaustive Voice Allowlist Gate:** Every voice in `AUDITED_VOICE_ALLOWLIST` is verified in Rust unit tests & CI for permitted licenses (`CC0` / `CC-BY-4.0`), non-empty provenance, uniqueness, and exact frontend parity (`cosette` and `jean` remain explicitly banned).
- **Anti-Impersonation by Design:** Zero-shot arbitrary-person voice cloning (`mimi_encoder`) is physically absent; optional MIT **Meta AudioSeal** watermarking provides transparent provenance.
- See [NOTICE](./NOTICE) for full third-party attributions.
