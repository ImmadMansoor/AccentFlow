import { DownloadStatus, useModelDownloads } from "./useModelDownloads";
import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Cpu,
  Film,
  Mic,
  Minimize2,
  PowerOff,
  Radio,
  Square,
  Waves,
} from "lucide-react";
import { daemonApi, isTauriRuntime } from "./api";
import { LiveMicView } from "./components/LiveMicView";
import { LivePhraseView } from "./components/LivePhraseView";
import { StudioWorkbenchView } from "./components/StudioWorkbenchView";
import {
  PRESET_CONFIGS,
  type DeviceList,
  type DiagnosticsReport,
  type DspConfig,
  type HandsFreeSessionSnapshot,
  type LiveTelemetry,
} from "./types";

type ActiveTab = "live_mic" | "live_phrase" | "studio";

const EMPTY_TELEMETRY: LiveTelemetry = {
  status: "stopped",
  last_error: null,
  active_input_id: null,
  active_output_id: null,
  capture_sample_rate: 48000,
  render_sample_rate: 48000,
  input_resampler_active: false,
  virtual_routing_enabled: false,
  output_mode: "muted",
  output_generation: 0,
  converted_playback_active: false,
  render_stream_healthy: false,
  render_frames_submitted: 0,
  render_event_timeouts: 0,
  render_last_turn_peak: 0,
  last_playback_error: null,
  input_rms_db: -96,
  output_rms_db: -96,
  output_peak_db: -96,
  vad_probability: 0,
  gate_open: false,
  gain_reduction_db: 0,
  asrc_ppm_offset: 0,
  ringbuf_fill_ms: 0,
  xrun_count: 0,
  estimated_local_latency_ms: 0,
  wasapi_capture_latency_ms: 0,
  wasapi_render_latency_ms: 0,
  is_recording: false,
  recording_seconds: 0,
  recording_dropped_frames: 0,
  recording_error: null,
  last_recording_path: null,
  phrase_capturing: false,
  phrase_capture_seconds: 0,
  phrase_capture_capped: false,
  mic_test_phase: "idle",
  mic_test_progress: 0,
  waveform: new Array(64).fill(0),
  daemon_pid: 0,
};

const EMPTY_HANDSFREE_SNAPSHOT: HandsFreeSessionSnapshot = {
  state: "idle",
  voice_id: null,
  route_to_virtual: false,
  preview_on_speakers: false,
};

export const App: React.FC = () => {
  const downloads = useModelDownloads();
  const [tab, setTab] = useState<ActiveTab>("live_mic");
  const [daemonConnected, setDaemonConnected] = useState(false);
  const [daemonPid, setDaemonPid] = useState<number | null>(null);
  const [devices, setDevices] = useState<DeviceList>({ inputs: [], outputs: [] });
  const [diagnostics, setDiagnostics] = useState<DiagnosticsReport | null>(null);
  const [dspConfig, setDspConfig] = useState<DspConfig>(PRESET_CONFIGS.studio_broadcast);
  const [telemetry, setTelemetry] = useState<LiveTelemetry>(EMPTY_TELEMETRY);
  const [selectedInputId, setSelectedInputId] = useState<string>("");
  const [selectedOutputId, setSelectedOutputId] = useState<string>("");
  const [virtualRouting, setVirtualRouting] = useState<boolean>(false);
  const [handsFreeSnapshot, setHandsFreeSnapshot] = useState<HandsFreeSessionSnapshot>(
    EMPTY_HANDSFREE_SNAPSHOT
  );
  const [handsFreeSnapshotKnown, setHandsFreeSnapshotKnown] = useState<boolean>(!isTauriRuntime());
  const [sidebarStoppingHf, setSidebarStoppingHf] = useState<boolean>(false);

  const refreshDevicesAndDiagnostics = useCallback(async () => {
    if (!isTauriRuntime()) return;
    try {
      const [pid] = await daemonApi.ping();
      setDaemonConnected(true);
      setDaemonPid(pid);
      const [devs, diag, cfg, tel] = await Promise.all([
        daemonApi.listDevices(),
        daemonApi.getDiagnostics(),
        daemonApi.getDspConfig(),
        daemonApi.getTelemetry(),
      ]);
      setDevices(devs);
      setDiagnostics(diag);
      setDspConfig(cfg);
      setTelemetry(tel);

      // Auto-select stereo virtual cable output (e.g. CABLE Input over CABLE In 16ch) ONLY when unset
      setSelectedOutputId((prev) => {
        if (prev) return prev;
        const stereoVb = devs.outputs.find(
          (o) => o.channels === 2 && o.name.toLowerCase() === "cable input (vb-audio virtual cable)"
        ) ?? devs.outputs.find((o) => o.is_virtual_cable && o.channels === 2);
        const anyVb = stereoVb ?? devs.outputs.find((o) => o.is_virtual_cable);
        return anyVb ? anyVb.id : "";
      });
    } catch {
      setDaemonConnected(false);
    }
  }, []);

  useEffect(() => {
    refreshDevicesAndDiagnostics();
  }, [refreshDevicesAndDiagnostics]);

  // Keep one owner for session state. Ignore late reads after a newer event.
  const snapshotVersion = useRef(0);
  const refreshHandsFreeSnapshot = useCallback(async () => {
    if (!isTauriRuntime()) return;
    const version = ++snapshotVersion.current;
    try {
      const snapshot = await daemonApi.getHandsFreeSessionSnapshot();
      if (version !== snapshotVersion.current) return;
      setHandsFreeSnapshot(snapshot);
      setHandsFreeSnapshotKnown(true);
    } catch (err) {
      if (version === snapshotVersion.current) setHandsFreeSnapshotKnown(false);
      throw err;
    }
  }, []);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    let active = true;
    const subscriptions = [
      daemonApi.onHandsFreeSnapshot((snapshot) => {
        if (!active) return;
        snapshotVersion.current++;
        setHandsFreeSnapshot(snapshot);
        setHandsFreeSnapshotKnown(true);
      }),
      daemonApi.onHandsFreeState((state) => {
        if (!active) return;
        snapshotVersion.current++;
        setHandsFreeSnapshot((prev) => state === "idle"
          ? EMPTY_HANDSFREE_SNAPSHOT
          : { ...prev, state });
        if (state === "idle") setHandsFreeSnapshotKnown(true);
      }),
    ];
    // Subscribe before reading so a transition during initialization is observed.
    void Promise.allSettled(subscriptions).then(() => {
      if (active) void refreshHandsFreeSnapshot().catch(() => {});
    });
    return () => {
      active = false;
      snapshotVersion.current++;
      subscriptions.forEach((sub) => void sub.then((stop) => stop(), () => {}));
    };
  }, [refreshHandsFreeSnapshot]);

  const handleStopHandsFreeGlobal = useCallback(async () => {
    if (!isTauriRuntime() || sidebarStoppingHf) return;
    setSidebarStoppingHf(true);
    try {
      await daemonApi.stopHandsFreeLiveAccent();
    } catch {
      // Reconcile failures with the authoritative state below.
    } finally {
      await refreshHandsFreeSnapshot().catch(() =>
        setHandsFreeSnapshot((prev) => ({ ...prev, state: "stop_unconfirmed" }))
      );
      setSidebarStoppingHf(false);
    }
  }, [sidebarStoppingHf, refreshHandsFreeSnapshot]);

  // Poll live telemetry at 20 Hz while UI window is open
  useEffect(() => {
    if (!isTauriRuntime()) return;
    const timer = window.setInterval(async () => {
      try {
        const tel = await daemonApi.getTelemetry();
        setTelemetry(tel);
        setDaemonConnected(true);
        if (tel.daemon_pid) setDaemonPid(tel.daemon_pid);
      } catch {
        setDaemonConnected(false);
      }
    }, 50);
    return () => window.clearInterval(timer);
  }, []);

  const handleUpdateDsp = async (next: DspConfig) => {
    setDspConfig(next);
    if (!isTauriRuntime()) return;
    try {
      await daemonApi.setDspConfig(next);
    } catch {
      // handled by status pill
    }
  };

  const handleStartStop = async () => {
    if (!isTauriRuntime()) return;
    try {
      if (telemetry.status === "running" || telemetry.status === "recovering_hot_plug") {
        const tel = await daemonApi.stopEngine();
        setTelemetry(tel);
      } else {
        const tel = await daemonApi.startEngine(
          selectedInputId || null,
          selectedOutputId || null,
          virtualRouting
        );
        setTelemetry(tel);
        const diag = await daemonApi.getDiagnostics();
        setDiagnostics(diag);
      }
    } catch (err) {
      setTelemetry((prev) => ({
        ...prev,
        last_error: String(err),
      }));
    }
  };

  const handleToggleRecording = async () => {
    if (!isTauriRuntime()) return;
    try {
      const tel = telemetry.is_recording
        ? await daemonApi.stopStudioRecording()
        : await daemonApi.startStudioRecording();
      setTelemetry(tel);
    } catch (err) {
      setTelemetry((prev) => ({ ...prev, last_error: String(err) }));
    }
  };

  const handleRunMicTest = async () => {
    if (!isTauriRuntime()) return;
    try {
      // Play back on default headphones/speakers (null), never into virtual cable
      const tel = await daemonApi.runMicTest(5.0, null);
      setTelemetry(tel);
    } catch (err) {
      setTelemetry((prev) => ({ ...prev, last_error: String(err) }));
    }
  };

  const handleSetOutputMode = async (
    mode: "muted" | "enhanced" | "converted",
    outputIdOverride?: string | null
  ) => {
    if (!isTauriRuntime()) return;
    const targetOut =
      outputIdOverride !== undefined
        ? outputIdOverride
        : selectedOutputId || telemetry.active_output_id || null;
    try {
      const tel = await daemonApi.setOutputMode(mode, targetOut);
      setTelemetry(tel);
      setVirtualRouting(tel.output_mode === "enhanced");
      if (tel.output_mode !== mode || (mode === "converted" && tel.active_output_id !== targetOut)) {
        throw new Error("The audio engine did not confirm the selected route. Retry before speaking.");
      }
    } catch (err) {
      setTelemetry((prev) => ({
        ...prev,
        last_playback_error: String(err),
      }));
      throw err;
    }
  };

  const handleCancelConvertedPlayback = async () => {
    if (!isTauriRuntime()) return;
    try {
      const tel = await daemonApi.cancelConvertedPlayback();
      setTelemetry(tel);
    } catch (err) {
      setTelemetry((prev) => ({ ...prev, last_playback_error: String(err) }));
    }
  };

  // Safely starts the capture engine in Muted cable mode (never auto-enables Enhanced passthrough!).
  const handleEnsureEngineStartedMuted = async () => {
    if (!isTauriRuntime()) return;
    if (telemetry.status === "running" || telemetry.status === "recovering_hot_plug") return;
    const tel = await daemonApi.startEngine(
      selectedInputId || null,
      selectedOutputId || null,
      false
    );
    setTelemetry(tel);
    setVirtualRouting(false);
    if (tel.output_mode !== "muted") throw new Error("Microphone started without confirmed mute.");
    const diag = await daemonApi.getDiagnostics();
    setDiagnostics(diag);
  };

  const handleOpenVbCableDownload = async () => {
    if (!isTauriRuntime()) {
      window.open("https://vb-audio.com/Cable/", "_blank", "noopener,noreferrer");
      return;
    }
    try {
      await daemonApi.openVbCableDownload();
    } catch (err) {
      setTelemetry((prev) => ({ ...prev, last_error: String(err) }));
    }
  };

  const handleReplayMicTest = async () => {
    if (!isTauriRuntime()) return;
    try {
      const tel = await daemonApi.replayMicTest(null);
      setTelemetry(tel);
    } catch (err) {
      setTelemetry((prev) => ({ ...prev, last_error: String(err) }));
    }
  };

  return (
    <div className="flex min-h-screen bg-[#0b0e14] text-slate-100">
      {/* Left Navigation Sidebar */}
      <aside className="flex w-64 shrink-0 flex-col border-r border-slate-800/90 bg-[#0d111a] p-4">
        <div className="mb-6 flex items-center gap-3 px-1">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-sky-600 text-slate-950 shadow-[0_0_20px_rgba(6,182,212,0.3)]">
            <Waves className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight text-white">AccentFlow</h1>
            <p className="text-[11px] text-slate-400">v0.1 • MIT / Apache-2.0</p>
          </div>
        </div>

        <nav className="flex-1 space-y-1.5">
          <button
            onClick={() => setTab("live_mic")}
            className={`flex w-full cursor-pointer items-center gap-3 rounded-xl px-3.5 py-2.5 text-left text-sm font-medium transition ${
              tab === "live_mic"
                ? "bg-cyan-500/15 text-cyan-200 ring-1 ring-cyan-500/40"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
          >
            <Mic className="h-4 w-4" />
            <div>
              <div>Broadcast Mic</div>
              <div className="text-[10px] text-slate-400">Real-Time • 0 VRAM</div>
            </div>
          </button>

          <button
            onClick={() => setTab("live_phrase")}
            className={`flex w-full cursor-pointer items-center gap-3 rounded-xl px-3.5 py-2.5 text-left text-sm font-medium transition ${
              tab === "live_phrase"
                ? "bg-cyan-500/15 text-cyan-200 ring-1 ring-cyan-500/40"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
          >
            <Radio className="h-4 w-4" />
            <div>
              <div>Live Phrase Accent</div>
              <div className="text-[10px] text-slate-400">Consistent 1–2s • US / UK</div>
            </div>
          </button>

          <button
            onClick={() => setTab("studio")}
            className={`flex w-full cursor-pointer items-center gap-3 rounded-xl px-3.5 py-2.5 text-left text-sm font-medium transition ${
              tab === "studio"
                ? "bg-cyan-500/15 text-cyan-200 ring-1 ring-cyan-500/40"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
          >
            <Film className="h-4 w-4" />
            <div>
              <div>Studio Dubbing</div>
              <div className="text-[10px] text-slate-400">Fast vs. Quality • Video/Audio</div>
            </div>
          </button>
          <DownloadStatus job={downloads} />

          {/* Persistent Cross-Tab Hands-Free Active Control */}
          {handsFreeSnapshot.state !== "idle" && (
            <div
              className={`mt-2 rounded-xl border p-3 text-xs ${
                handsFreeSnapshot.state === "stop_unconfirmed"
                  ? "border-rose-500/50 bg-rose-500/15 text-rose-100"
                  : handsFreeSnapshot.route_to_virtual
                    ? "border-emerald-500/45 bg-emerald-500/12 text-emerald-100"
                    : "border-cyan-500/40 bg-cyan-500/10 text-cyan-100"
              }`}
            >
              <div className="flex items-center justify-between gap-2 font-semibold">
                <span className="truncate">
                  {handsFreeSnapshot.state === "stop_unconfirmed"
                    ? "Cable Unconfirmed"
                    : handsFreeSnapshot.route_to_virtual
                      ? "Hands-Free: Live Call"
                      : "Hands-Free: Practice"}
                </span>
                <span className="rounded bg-slate-900/70 px-1.5 py-0.5 font-mono text-[10px] uppercase">
                  {handsFreeSnapshot.state}
                </span>
              </div>
              {handsFreeSnapshot.voice_id && (
                <div className="mt-1 text-[10px] opacity-85">
                  Voice: {handsFreeSnapshot.voice_id}
                  {handsFreeSnapshot.route_to_virtual && handsFreeSnapshot.preview_on_speakers
                    ? " • Cable + Monitor"
                    : handsFreeSnapshot.route_to_virtual
                      ? " • Virtual Mic"
                      : " • Speakers Only"}
                </div>
              )}
              <button
                onClick={() => void handleStopHandsFreeGlobal()}
                disabled={
                  sidebarStoppingHf ||
                  handsFreeSnapshot.state === "starting" ||
                  handsFreeSnapshot.state === "stopping"
                }
                className="mt-2 inline-flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg bg-rose-500/90 px-2.5 py-1.5 text-[11px] font-bold text-white hover:bg-rose-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Square className="h-3 w-3 fill-current" />
                {handsFreeSnapshot.state === "stop_unconfirmed"
                  ? "Retry Stop"
                  : handsFreeSnapshot.state === "stopping" || sidebarStoppingHf
                    ? "Stopping…"
                    : "Stop Hands-Free"}
              </button>
            </div>
          )}
        </nav>

        {/* Two-Process Split Daemon Status + Zero-VRAM Tray Action */}
        <div className="space-y-2 border-t border-slate-800/90 pt-4">
          <div className="rounded-xl border border-slate-800 bg-[#090c12] p-3 text-xs">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-medium text-slate-300">
                <Cpu className="h-3.5 w-3.5 text-cyan-400" />
                audio-daemon
              </span>
              <span
                className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                  daemonConnected
                    ? "bg-emerald-500/15 text-emerald-300"
                    : "bg-slate-800 text-slate-400"
                }`}
              >
                {daemonConnected ? `PID ${daemonPid ?? ""}` : isTauriRuntime() ? "Offline" : "Web Preview"}
              </span>
            </div>
            <p className="mt-1.5 text-[10px] leading-relaxed text-slate-400">
              Pure-Rust daemon runs independently at 15–30 MB RAM & 0 MB GPU VRAM.
            </p>
          </div>

          {isTauriRuntime() && (
            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={() => daemonApi.minimizeToZeroVramTray()}
                className="inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-2 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/20"
                title="Exits WebView2 UI process (reclaiming 100% VRAM) while audio-daemon keeps running in system tray"
              >
                <Minimize2 className="h-3.5 w-3.5" />
                0-VRAM Tray
              </button>
              <button
                onClick={() => daemonApi.quitAll()}
                className="inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900 px-2.5 py-2 text-[11px] font-medium text-slate-400 hover:border-rose-500/40 hover:text-rose-300"
              >
                <PowerOff className="h-3.5 w-3.5" />
                Quit All
              </button>
            </div>
          )}
        </div>
      </aside>

      {/* Main Content Workspace */}
      <main className="flex-1 overflow-y-auto p-6">
        <div className="mx-auto max-w-6xl">
          <header className="mb-5 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xl font-bold text-white">
                {tab === "live_mic" && "Live Broadcast Mic Cleaner"}
                {tab === "live_phrase" && "Live Phrase Accent Mode (1–2s)"}
                {tab === "studio" && "Studio Accent & Dubbing Workbench"}
              </h2>
              <p className="text-xs text-slate-400">
                {tab === "live_mic" &&
                  "Zero-VRAM pure-Rust RNNoise + EQ/Gate/Compressor + Closed-Loop ASRC Virtual Mic routing"}
                {tab === "live_phrase" &&
                  "Speak a phrase → consistent 1–2s Indian-to-British/American conversion on CPU"}
                {tab === "studio" &&
                  "Offline Fast vs. Quality accent dubbing for tutorials, courses, demos & voiceovers"}
              </p>
            </div>
          </header>

          <div className={tab === "live_mic" ? "" : "hidden"}>
            <LiveMicView
              devices={devices}
              diagnostics={diagnostics}
              dspConfig={dspConfig}
              telemetry={telemetry}
              selectedInputId={selectedInputId}
              selectedOutputId={selectedOutputId}
              virtualRouting={virtualRouting}
              onSelectInput={setSelectedInputId}
              onSelectOutput={setSelectedOutputId}
              onToggleVirtualRouting={setVirtualRouting}
              onUpdateDsp={handleUpdateDsp}
              onStartStop={handleStartStop}
              onToggleRecording={handleToggleRecording}
              onRunMicTest={handleRunMicTest}
              onReplayMicTest={handleReplayMicTest}
              onRefreshDevices={refreshDevicesAndDiagnostics}
              onOpenVbCableDownload={handleOpenVbCableDownload}
            />
          </div>

          <div className={tab === "live_phrase" ? "" : "hidden"}>
            <LivePhraseView
              isActiveTab={tab === "live_phrase"}
              downloads={downloads}
              devices={devices}
              telemetry={telemetry}
              selectedOutputId={selectedOutputId}
              handsFreeSnapshot={handsFreeSnapshot}
              handsFreeSnapshotKnown={handsFreeSnapshotKnown}
              onRefreshHandsFreeSnapshot={refreshHandsFreeSnapshot}
              onEnsureEngineStartedMuted={handleEnsureEngineStartedMuted}
              onRefreshDevices={refreshDevicesAndDiagnostics}
              onOpenVbCableDownload={handleOpenVbCableDownload}
              onSetOutputMode={handleSetOutputMode}
              onCancelPlayback={handleCancelConvertedPlayback}
            />
          </div>

          <div className={tab === "studio" ? "" : "hidden"}>
            <StudioWorkbenchView
              downloads={downloads}
              lastRecordingPath={telemetry.last_recording_path}
            />
          </div>
        </div>
      </main>
    </div>
  );
};
export default App;
