import { DownloadStatus, useModelDownloads } from "./useModelDownloads";
import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AudioLines,
  Film,
  Mic,
  Minimize2,
  PowerOff,
  Radio,
  Square,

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
  const workspace = useRef<HTMLElement>(null);
  const [tab, setTab] = useState<ActiveTab>("live_phrase");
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

  const deviceScan = useRef(0);
  const refreshDevices = useCallback(async () => {
    if (!isTauriRuntime()) return;
    const scan = ++deviceScan.current;
    const devs = await daemonApi.listDevices();
    if (scan !== deviceScan.current) return;
    setDevices(devs);
    // Auto-select stereo virtual cable output (e.g. CABLE Input over CABLE In 16ch) when unset or disconnected
    setSelectedOutputId((prev) => {
      if (prev && devs.outputs.some(o => o.id === prev && o.is_virtual_cable)) return prev;
      const stereoVb = devs.outputs.find(
        (o) => o.is_virtual_cable && o.channels === 2 && o.name.toLowerCase() === "cable input (vb-audio virtual cable)"
      ) ?? devs.outputs.find((o) => o.is_virtual_cable && o.channels === 2);
      const anyVb = stereoVb ?? devs.outputs.find((o) => o.is_virtual_cable);
      return anyVb ? anyVb.id : "";
    });
  }, []);

  useEffect(() => {
    const rescan = () => void refreshDevices().catch(() => {});
    window.addEventListener("focus", rescan);
    return () => window.removeEventListener("focus", rescan);
  }, [refreshDevices]);

  const refreshDevicesAndDiagnostics = useCallback(async () => {
    if (!isTauriRuntime()) return;
    try {
      const [pid] = await daemonApi.ping();
      setDaemonConnected(true);
      setDaemonPid(pid);
      const [, diag, cfg, tel] = await Promise.all([
        refreshDevices(),
        daemonApi.getDiagnostics(),
        daemonApi.getDspConfig(),
        daemonApi.getTelemetry(),
      ]);
      setDiagnostics(diag);
      setDspConfig(cfg);
      setTelemetry(tel);
    } catch {
      setDaemonConnected(false);
    }
  }, [refreshDevices]);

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
      window.alert("Open https://vb-audio.com/Cable/ in your browser to download VB-CABLE.");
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
    <div className="workbench">
      <aside className="sidebar">
        <div className="wordmark">
          <AudioLines strokeWidth={2.7} aria-hidden="true" />
          <h1>AccentFlow</h1>
        </div>
        <nav aria-label="Workspace">
          <p className="rail-label">Workspace</p>
          {([
            ["live_phrase", Radio, "Live Phrase Accent"],
            ["live_mic", Mic, "Broadcast Mic"],
            ["studio", Film, "Studio Dubbing"],
          ] as const).map(([id, Icon, name]) => (
            <button key={id} className="rail-link"
              aria-current={tab === id ? "page" : undefined}
              onClick={() => {
                if (tab !== id) workspace.current?.scrollTo(0, 0);
                setTab(id);
              }}>
              <Icon size={18} aria-hidden="true" />
              <span>{name}</span>
            </button>
          ))}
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

        <footer className="rail-footer">
          <div className="engine-health" title={daemonPid ? `Audio service PID ${daemonPid}` : undefined}>
            <i data-online={daemonConnected} />
            {daemonConnected ? "Audio service online" : isTauriRuntime() ? "Audio service offline" : "Web preview"}
          </div>
          {isTauriRuntime() && (
            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={() => daemonApi.minimizeToZeroVramTray()}
                className="inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-2 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/20"
                title="Close the window and keep the audio service running in the system tray"
              >
                <Minimize2 className="h-3.5 w-3.5" />
                Tray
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
        </footer>
      </aside>

      <main ref={workspace} className="workspace">
        <div className="workspace-inner">
          <div className={tab === "live_mic" ? "workspace-view" : "hidden"}>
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

          <div className={tab === "live_phrase" ? "workspace-view" : "hidden"}>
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
              selectedInputId={selectedInputId}
              onSelectInput={setSelectedInputId}
              onRefreshDevices={refreshDevices}
              onOpenVbCableDownload={handleOpenVbCableDownload}
              onSetOutputMode={handleSetOutputMode}
              onCancelPlayback={handleCancelConvertedPlayback}
            />
          </div>

          <div className={tab === "studio" ? "workspace-view" : "hidden"}>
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
