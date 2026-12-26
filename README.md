# AccentFlow

**100% Free, Local, Open-Source Studio Accent & Dubbing Workbench + Zero-VRAM Broadcast Mic Cleaner.**

Dual-licensed under `MIT OR Apache-2.0`. Zero Python · Zero CUDA · Zero CMake · Zero GPL · Zero Cloud Credits.

## Three Modes
1. **Live Broadcast Mic Cleaner (Real-Time, 0 MB VRAM):** Pure-Rust `nnnoiseless` (RNNoise) + 0 ms 80 Hz HPF, Noise Gate, 3-Band Broadcast EQ, Soft-Knee Vocal Compressor & Brickwall Limiter running in a dedicated background daemon (`audio-daemon.exe`, ~15–30 MB RAM, literally **0 MB GPU VRAM**), with Windows MMCSS `"Pro Audio"` priority, hot-plug recovery, Closed-Loop Cubic Poly ASRC for VB-Cable virtual mic routing, safe 5-second Record & Playback Mic Test (no DAF stuttering), and direct 48 kHz WAV recording.
2. **Live Phrase Accent Mode (Consistent 1–2s, Phase 2/3):** Speak a phrase or hold Push-to-Talk → `Parakeet-TDT 0.6B v2` + `Kyutai Pocket TTS` outputs crisp British (`en-GB`) or American (`en-US`) English directly to your call on CPU.
3. **Studio Accent & Dubbing Workbench (Fast vs. Quality, Phase 2/3):** Offline screencast, tutorial, course & demo dubbing with interactive transcript + technical glossary review, commercial-safe CC0/CC-BY-4.0 voices only, bounded `<=1.25x` timeline alignment, and opt-in `HTDemucs v4` music preservation.

## Architecture (Two-Process Split)
- `crates/accentflow-protocol`: Shared IPC protocol (`\\.\pipe\accentflow-daemon-v1`) & DSP types.
- `crates/accentflow-dsp`: Pure-Rust zero-allocation 48 kHz broadcast DSP chain + `hound` WAV recorder.
- `crates/accentflow-audio`: Windows WASAPI native-format capture, conditional Sinc resampler, MMCSS `"Pro Audio"`, and closed-loop `rubato` Cubic Poly ASRC virtual-mic render loop.
- `crates/audio-daemon`: Standalone pure-Rust tray daemon (**zero WebView2, zero `ort`, zero VRAM**).
- `src-tauri` + `src/`: Tauri v2 + React/TypeScript/Tailwind Studio UI (`0-VRAM Tray` button calls `app.exit(0)` to unconditionally reap 100% of `msedgewebview2.exe`).

## Quick Start (Dev)
```powershell
npm install
cargo build --bin audio-daemon
npm run tauri dev
```
