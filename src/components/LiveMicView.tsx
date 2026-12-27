import React from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Circle,
  ExternalLink,
  Headphones,
  Mic,
  Play,
  Power,
  RefreshCw,
  ShieldCheck,
  Sliders,
  Square,
  Volume2,
} from "lucide-react";
import {
  PRESET_CONFIGS,
  type DeviceList,
  type DiagnosticsReport,
  type DspConfig,
  type DspPreset,
  type LiveTelemetry,
} from "../types";
import { WaveformCanvas } from "./WaveformCanvas";

interface Props {
  devices: DeviceList;
  diagnostics: DiagnosticsReport | null;
  dspConfig: DspConfig;
  telemetry: LiveTelemetry;
  selectedInputId: string;
  selectedOutputId: string;
  virtualRouting: boolean;
  onSelectInput: (id: string) => void;
  onSelectOutput: (id: string) => void;
  onToggleVirtualRouting: (enabled: boolean) => void;
  onUpdateDsp: (config: DspConfig) => void;
  onStartStop: () => void;
  onToggleRecording: () => void;
  onRunMicTest: () => void;
  onReplayMicTest: () => void;
  onRefreshDevices: () => void;
  onOpenVbCableDownload: () => void;
}

const PRESET_META: { id: DspPreset; label: string; desc: string }[] = [
  { id: "studio_broadcast", label: "Studio Broadcast", desc: "RNNoise + Warm EQ + Vocal Comp" },
  { id: "clean_call", label: "Clean Call", desc: "Crisp Discord / Zoom clarity" },
  { id: "podcast_warm", label: "Podcast Warm", desc: "Deep low-end & silky leveling" },
  { id: "raw_bypass", label: "Raw Bypass", desc: "Unprocessed dry mic signal" },
];

export const LiveMicView: React.FC<Props> = ({
  devices,
  diagnostics,
  dspConfig,
  telemetry,
  selectedInputId,
  selectedOutputId,
  virtualRouting,
  onSelectInput,
  onSelectOutput,
  onToggleVirtualRouting,
  onUpdateDsp,
  onStartStop,
  onToggleRecording,
  onRunMicTest,
  onReplayMicTest,
  onRefreshDevices,
  onOpenVbCableDownload,
}) => {
  const isRunning = telemetry.status === "running";
  const isTestBusy =
    telemetry.mic_test_phase === "recording" || telemetry.mic_test_phase === "playing_back";

  const patchDsp = (partial: Partial<DspConfig>) => {
    onUpdateDsp({ ...dspConfig, ...partial });
  };

  return (
    <div className="space-y-5">
      {/* Top Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800/90 bg-[#111622] p-4">
        <div className="flex items-center gap-3">
          <button
            onClick={onStartStop}
            className={`inline-flex cursor-pointer items-center gap-2.5 rounded-xl px-5 py-2.5 text-sm font-semibold transition ${
              isRunning
                ? "bg-rose-500/15 text-rose-300 ring-1 ring-rose-500/40 hover:bg-rose-500/25"
                : "bg-cyan-500 text-slate-950 shadow-[0_0_24px_rgba(6,182,212,0.35)] hover:bg-cyan-400"
            }`}
          >
            <Power className="h-4 w-4" />
            {isRunning ? "Stop Live Mic Engine" : "Start Live Mic Engine"}
          </button>

          <button
            onClick={onToggleRecording}
            disabled={!isRunning}
            className={`inline-flex cursor-pointer items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
              telemetry.is_recording
                ? "bg-rose-600 text-white hover:bg-rose-500"
                : "border border-slate-700 bg-slate-800/70 text-slate-200 hover:border-slate-600 hover:bg-slate-800"
            }`}
          >
            {telemetry.is_recording ? (
              <>
                <Square className="h-3.5 w-3.5 fill-current" />
                Stop Rec ({telemetry.recording_seconds.toFixed(1)}s)
              </>
            ) : (
              <>
                <Circle className="h-3.5 w-3.5 fill-rose-500 text-rose-500" />
                Record Clean WAV
              </>
            )}
          </button>

          <button
            onClick={onRunMicTest}
            disabled={!isRunning || isTestBusy}
            className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-cyan-500/30 bg-cyan-500/10 px-4 py-2.5 text-sm font-medium text-cyan-200 transition hover:bg-cyan-500/20 disabled:cursor-not-allowed disabled:opacity-40"
            title="Records 5s of processed audio and plays it back — eliminates Delayed Auditory Feedback (DAF) speech stuttering"
          >
            <Headphones className="h-4 w-4" />
            {telemetry.mic_test_phase === "recording"
              ? `Listening... ${Math.round(telemetry.mic_test_progress * 100)}%`
              : telemetry.mic_test_phase === "playing_back"
              ? `Playing Back... ${Math.round(telemetry.mic_test_progress * 100)}%`
              : "5s Safe Mic Test"}
          </button>

          {telemetry.mic_test_phase === "ready" && (
            <button
              onClick={onReplayMicTest}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800/80 px-3 py-2.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              <Play className="h-3.5 w-3.5" /> Replay
            </button>
          )}
        </div>

        {/* Live Telemetry Chips */}
        <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
          <span
            className="rounded-lg border border-slate-800 bg-[#0b0f19] px-2.5 py-1.5 text-slate-300"
            title="Estimated local DSP + WASAPI buffer budget (not an acoustic loopback measurement)"
          >
            Est. Local:{" "}
            <strong className="text-cyan-300">
              {isRunning ? `${telemetry.estimated_local_latency_ms.toFixed(1)} ms` : "—"}
            </strong>
          </span>
          <span className="rounded-lg border border-slate-800 bg-[#0b0f19] px-2.5 py-1.5 text-slate-300">
            Cable:{" "}
            <strong
              className={
                telemetry.output_mode === "converted"
                  ? "text-emerald-300"
                  : telemetry.output_mode === "enhanced"
                  ? "text-cyan-300"
                  : "text-slate-400"
              }
            >
              {telemetry.output_mode.toUpperCase()}
            </strong>
          </span>
          <span className="rounded-lg border border-slate-800 bg-[#0b0f19] px-2.5 py-1.5 text-slate-300">
            ASRC:{" "}
            <strong className="text-emerald-300">
              {telemetry.output_mode === "enhanced" && isRunning
                ? `${telemetry.asrc_ppm_offset >= 0 ? "+" : ""}${telemetry.asrc_ppm_offset.toFixed(1)} ppm`
                : "BYPASS"}
            </strong>
          </span>
          <span className="rounded-lg border border-slate-800 bg-[#0b0f19] px-2.5 py-1.5 text-slate-300">
            VRAM: <strong className="text-emerald-400">0 MB</strong>
          </span>
          <span className="rounded-lg border border-slate-800 bg-[#0b0f19] px-2.5 py-1.5 text-slate-400">
            Xruns: <strong className="text-slate-200">{telemetry.xrun_count}</strong>
          </span>
        </div>
      </div>

      {telemetry.last_recording_path && !telemetry.is_recording && (
        <div className="flex items-center justify-between rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          <span>
            Saved 48 kHz clean studio take:{" "}
            <code className="font-mono text-emerald-100">{telemetry.last_recording_path}</code>
          </span>
          <span className="text-emerald-300/80">Ready for Studio Mode</span>
        </div>
      )}

      {(telemetry.last_error || telemetry.recording_error || telemetry.last_playback_error) && (
        <div className="flex items-center gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>
            {telemetry.last_error ?? telemetry.recording_error ?? telemetry.last_playback_error}
          </span>
        </div>
      )}

      {telemetry.recording_dropped_frames > 0 && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>
            WAV recorder dropped {telemetry.recording_dropped_frames} frames (10 ms each) due to
            disk stalls.
          </span>
        </div>
      )}

      {/* Waveform & Meters */}
      <WaveformCanvas telemetry={telemetry} />

      {/* Main 2-Column Rack: Routing + DSP Controls */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: Audio Devices + Diagnostics */}
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-4">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                <Mic className="h-4 w-4 text-cyan-400" />
                Audio I/O & Virtual Mic Routing
              </div>
              <button
                onClick={onRefreshDevices}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg px-2 py-1 text-xs text-slate-400 hover:bg-slate-800 hover:text-slate-200"
              >
                <RefreshCw className="h-3.5 w-3.5" /> Refresh
              </button>
            </div>

            <div className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-400">
                  Input Microphone (WASAPI Native MixFormat)
                </label>
                <select
                  value={selectedInputId}
                  onChange={(e) => onSelectInput(e.target.value)}
                  className="w-full rounded-xl border border-slate-700/80 bg-[#0b0f19] px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                >
                  <option value="">System Default Microphone</option>
                  {devices.inputs.map((dev) => (
                    <option key={dev.id} value={dev.id}>
                      {dev.name} ({dev.sample_rate / 1000} kHz{dev.is_bluetooth_hfp ? " • BT HFP!" : ""})
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-[#0b0f19] px-3 py-2.5">
                <div>
                  <div className="text-xs font-medium text-slate-200">
                    Route to Virtual Microphone (Discord / Zoom)
                  </div>
                  <div className="text-[11px] text-slate-400">
                    Uses Closed-Loop Cubic Poly ASRC to prevent dual-clock drift
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={virtualRouting}
                  onChange={(e) => onToggleVirtualRouting(e.target.checked)}
                  className="h-4 w-4 cursor-pointer accent-cyan-500"
                />
              </div>

              {virtualRouting && (
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-400">
                    Virtual Cable Render Endpoint (e.g. CABLE Input)
                  </label>
                  <select
                    value={selectedOutputId}
                    onChange={(e) => onSelectOutput(e.target.value)}
                    className="w-full rounded-xl border border-slate-700/80 bg-[#0b0f19] px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                  >
                    <option value="">-- Select Explicit Virtual Cable (No Speaker Fallback) --</option>
                    {devices.outputs.filter((dev) => dev.is_virtual_cable).map((dev) => (
                      <option key={dev.id} value={dev.id}>
                        {dev.is_virtual_cable ? "★ " : ""}
                        {dev.name} ({dev.sample_rate / 1000} kHz)
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>
          </div>

          {/* Diagnostics Panel */}
          <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-4">
            <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-200">
              <ShieldCheck className="h-4 w-4 text-emerald-400" />
              Audio Chain Diagnostics
            </div>
            <div className="space-y-2.5">
              {diagnostics?.items.map((item, idx) => (
                <div
                  key={idx}
                  className={`rounded-xl border p-3 text-xs ${
                    item.severity === "ok"
                      ? "border-emerald-500/20 bg-emerald-500/5 text-emerald-100"
                      : item.severity === "warn"
                      ? "border-amber-500/25 bg-amber-500/5 text-amber-100"
                      : "border-rose-500/30 bg-rose-500/10 text-rose-100"
                  }`}
                >
                  <div className="mb-1 flex items-center gap-1.5 font-semibold">
                    {item.severity === "ok" ? (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    ) : (
                      <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                    )}
                    {item.title}
                  </div>
                  <p className="leading-relaxed text-slate-300/90">{item.detail}</p>
                  {!diagnostics.vb_cable_detected &&
                    item.title.toLowerCase().includes("virtual microphone") && (
                      <div className="mt-2.5 flex flex-wrap gap-2">
                        <button
                          onClick={onOpenVbCableDownload}
                          className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-cyan-500 px-3 py-1.5 text-[11px] font-bold text-slate-950 hover:bg-cyan-400"
                        >
                          <ExternalLink className="h-3.5 w-3.5" />
                          Download VB-Cable (Free)
                        </button>
                        <button
                          onClick={onRefreshDevices}
                          className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-slate-700"
                        >
                          <RefreshCw className="h-3.5 w-3.5" />
                          Re-check Devices
                        </button>
                      </div>
                    )}
                </div>
              ))}
              {!diagnostics && (
                <div className="text-xs text-slate-500">
                  Start AccentFlow desktop app to inspect WASAPI devices.
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right: Broadcast DSP Rack */}
        <div className="space-y-4 lg:col-span-7">
          <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-4">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                <Sliders className="h-4 w-4 text-cyan-400" />
                Pure-Rust Broadcast DSP Chain (0 MB VRAM)
              </div>
              <span className="rounded-full bg-cyan-500/10 px-2.5 py-0.5 text-[11px] font-medium text-cyan-300">
                Zero-Allocation RT
              </span>
            </div>

            {/* Presets */}
            <div className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
              {PRESET_META.map((p) => {
                const active = dspConfig.preset === p.id;
                return (
                  <button
                    key={p.id}
                    onClick={() => onUpdateDsp(PRESET_CONFIGS[p.id])}
                    className={`cursor-pointer rounded-xl border p-2.5 text-left transition ${
                      active
                        ? "border-cyan-400/70 bg-cyan-500/15 text-cyan-100"
                        : "border-slate-800 bg-[#0b0f19] text-slate-300 hover:border-slate-700"
                    }`}
                  >
                    <div className="text-xs font-semibold">{p.label}</div>
                    <div className="mt-0.5 text-[10px] text-slate-400">{p.desc}</div>
                  </button>
                );
              })}
            </div>

            {/* Toggle Modules */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="rounded-xl border border-slate-800 bg-[#0b0f19] p-3">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-xs font-semibold text-slate-200">
                      RNNoise AI Denoiser
                    </div>
                    <div className="text-[11px] text-slate-400">
                      Kills fan, AC & keyboard noise (15–20 ms)
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={dspConfig.rnnoise_enabled}
                    onChange={(e) => patchDsp({ rnnoise_enabled: e.target.checked })}
                    className="h-4 w-4 cursor-pointer accent-cyan-500"
                  />
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0b0f19] p-3">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-xs font-semibold text-slate-200">
                      High-Pass Rumble Filter ({dspConfig.highpass_hz} Hz)
                    </div>
                    <div className="text-[11px] text-slate-400">
                      Removes desk thumps & plosives (0 ms)
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={dspConfig.highpass_enabled}
                    onChange={(e) => patchDsp({ highpass_enabled: e.target.checked })}
                    className="h-4 w-4 cursor-pointer accent-cyan-500"
                  />
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0b0f19] p-3">
                <div className="mb-2 flex items-center justify-between">
                  <div className="text-xs font-semibold text-slate-200">
                    Noise Gate ({dspConfig.gate_threshold_db.toFixed(0)} dB)
                  </div>
                  <input
                    type="checkbox"
                    checked={dspConfig.gate_enabled}
                    onChange={(e) => patchDsp({ gate_enabled: e.target.checked })}
                    className="h-4 w-4 cursor-pointer accent-cyan-500"
                  />
                </div>
                <input
                  type="range"
                  min={-65}
                  max={-24}
                  step={1}
                  value={dspConfig.gate_threshold_db}
                  disabled={!dspConfig.gate_enabled}
                  onChange={(e) => patchDsp({ gate_threshold_db: Number(e.target.value) })}
                  className="w-full accent-cyan-500 disabled:opacity-40"
                />
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0b0f19] p-3">
                <div className="mb-2 flex items-center justify-between">
                  <div className="text-xs font-semibold text-slate-200">
                    Input Trim ({dspConfig.input_gain_db >= 0 ? "+" : ""}
                    {dspConfig.input_gain_db.toFixed(1)} dB)
                  </div>
                  <Volume2 className="h-3.5 w-3.5 text-slate-400" />
                </div>
                <input
                  type="range"
                  min={-12}
                  max={18}
                  step={0.5}
                  value={dspConfig.input_gain_db}
                  onChange={(e) => patchDsp({ input_gain_db: Number(e.target.value) })}
                  className="w-full accent-cyan-500"
                />
              </div>
            </div>

            {/* 3-Band Broadcast EQ */}
            <div className="mt-3 rounded-xl border border-slate-800 bg-[#0b0f19] p-3">
              <div className="mb-2.5 flex items-center justify-between">
                <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                  <Activity className="h-3.5 w-3.5 text-cyan-400" />
                  3-Band Studio Broadcast EQ (0 ms)
                </div>
                <input
                  type="checkbox"
                  checked={dspConfig.eq_enabled}
                  onChange={(e) => patchDsp({ eq_enabled: e.target.checked })}
                  className="h-4 w-4 cursor-pointer accent-cyan-500"
                />
              </div>
              <div className="grid grid-cols-3 gap-4">
                <div>
                  <div className="mb-1 flex justify-between text-[11px] text-slate-400">
                    <span>Warmth (140 Hz)</span>
                    <span className="font-mono text-cyan-300">
                      {dspConfig.eq_low_db >= 0 ? "+" : ""}
                      {dspConfig.eq_low_db.toFixed(1)} dB
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-6}
                    max={8}
                    step={0.5}
                    disabled={!dspConfig.eq_enabled}
                    value={dspConfig.eq_low_db}
                    onChange={(e) => patchDsp({ eq_low_db: Number(e.target.value) })}
                    className="w-full accent-cyan-500 disabled:opacity-40"
                  />
                </div>
                <div>
                  <div className="mb-1 flex justify-between text-[11px] text-slate-400">
                    <span>Presence (2.8 kHz)</span>
                    <span className="font-mono text-cyan-300">
                      {dspConfig.eq_mid_db >= 0 ? "+" : ""}
                      {dspConfig.eq_mid_db.toFixed(1)} dB
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-6}
                    max={8}
                    step={0.5}
                    disabled={!dspConfig.eq_enabled}
                    value={dspConfig.eq_mid_db}
                    onChange={(e) => patchDsp({ eq_mid_db: Number(e.target.value) })}
                    className="w-full accent-cyan-500 disabled:opacity-40"
                  />
                </div>
                <div>
                  <div className="mb-1 flex justify-between text-[11px] text-slate-400">
                    <span>Air (8 kHz)</span>
                    <span className="font-mono text-cyan-300">
                      {dspConfig.eq_high_db >= 0 ? "+" : ""}
                      {dspConfig.eq_high_db.toFixed(1)} dB
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-6}
                    max={8}
                    step={0.5}
                    disabled={!dspConfig.eq_enabled}
                    value={dspConfig.eq_high_db}
                    onChange={(e) => patchDsp({ eq_high_db: Number(e.target.value) })}
                    className="w-full accent-cyan-500 disabled:opacity-40"
                  />
                </div>
              </div>
            </div>

            {/* Vocal Compressor */}
            <div className="mt-3 rounded-xl border border-slate-800 bg-[#0b0f19] p-3">
              <div className="mb-2.5 flex items-center justify-between">
                <div className="text-xs font-semibold text-slate-200">
                  Soft-Knee Vocal Compressor + Brickwall Limiter (-1.0 dBFS)
                </div>
                <input
                  type="checkbox"
                  checked={dspConfig.compressor_enabled}
                  onChange={(e) => patchDsp({ compressor_enabled: e.target.checked })}
                  className="h-4 w-4 cursor-pointer accent-cyan-500"
                />
              </div>
              <div className="grid grid-cols-3 gap-4">
                <div>
                  <div className="mb-1 flex justify-between text-[11px] text-slate-400">
                    <span>Threshold</span>
                    <span className="font-mono">{dspConfig.compressor_threshold_db.toFixed(0)} dB</span>
                  </div>
                  <input
                    type="range"
                    min={-36}
                    max={-6}
                    step={1}
                    disabled={!dspConfig.compressor_enabled}
                    value={dspConfig.compressor_threshold_db}
                    onChange={(e) =>
                      patchDsp({ compressor_threshold_db: Number(e.target.value) })
                    }
                    className="w-full accent-cyan-500 disabled:opacity-40"
                  />
                </div>
                <div>
                  <div className="mb-1 flex justify-between text-[11px] text-slate-400">
                    <span>Ratio</span>
                    <span className="font-mono">{dspConfig.compressor_ratio.toFixed(1)}:1</span>
                  </div>
                  <input
                    type="range"
                    min={1.2}
                    max={8}
                    step={0.2}
                    disabled={!dspConfig.compressor_enabled}
                    value={dspConfig.compressor_ratio}
                    onChange={(e) => patchDsp({ compressor_ratio: Number(e.target.value) })}
                    className="w-full accent-cyan-500 disabled:opacity-40"
                  />
                </div>
                <div>
                  <div className="mb-1 flex justify-between text-[11px] text-slate-400">
                    <span>Makeup</span>
                    <span className="font-mono">+{dspConfig.makeup_gain_db.toFixed(1)} dB</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={12}
                    step={0.5}
                    disabled={!dspConfig.compressor_enabled}
                    value={dspConfig.makeup_gain_db}
                    onChange={(e) => patchDsp({ makeup_gain_db: Number(e.target.value) })}
                    className="w-full accent-cyan-500 disabled:opacity-40"
                  />
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
