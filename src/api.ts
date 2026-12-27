import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  DeviceList,
  DiagnosticsReport,
  DownloadProgressEvent,
  DspConfig,
  DubExportFormat,
  DubProgressEvent,
  HandsFreeClauseEvent,
  HandsFreeLifecycleState,
  HandsFreeSessionSnapshot,
  LivePhraseResult,
  LiveTelemetry,
  ModelPackStatus,
  OutputMode,
  StudioDubResult,
  StudioTranscript,
  TranscriptSegment,
  TranscriptionProgressEvent,
  VideoOverrunPolicy,
  VirtualCableLoopbackResult,
} from "./types";

export const isTauriRuntime = (): boolean =>
  typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

export const daemonApi = {
  ping: () => invoke<[number, string]>("daemon_ping"),
  listDevices: () => invoke<DeviceList>("list_devices"),
  getDiagnostics: () => invoke<DiagnosticsReport>("get_diagnostics"),
  getTelemetry: () => invoke<LiveTelemetry>("get_telemetry"),
  getDspConfig: () => invoke<DspConfig>("get_dsp_config"),
  setDspConfig: (config: DspConfig) => invoke<DspConfig>("set_dsp_config", { config }),
  startEngine: (
    inputId: string | null,
    outputId: string | null,
    virtualRouting: boolean
  ) =>
    invoke<LiveTelemetry>("start_engine", {
      inputId,
      outputId,
      virtualRouting,
    }),
  stopEngine: () => invoke<LiveTelemetry>("stop_engine"),
  setOutputMode: (mode: OutputMode, outputId: string | null) =>
    invoke<LiveTelemetry>("set_output_mode", { mode, outputId }),
  cancelConvertedPlayback: () => invoke<LiveTelemetry>("cancel_converted_playback"),
  openVbCableDownload: () => invoke<void>("open_vbcable_download_page"),
  testVirtualCableLoopback: (outputId: string | null) =>
    invoke<VirtualCableLoopbackResult>("test_virtual_cable_loopback", { outputId }),
  startStudioRecording: () => invoke<LiveTelemetry>("start_studio_recording"),
  stopStudioRecording: () => invoke<LiveTelemetry>("stop_studio_recording"),
  runMicTest: (durationSecs: number, playbackDeviceId: string | null) =>
    invoke<LiveTelemetry>("run_mic_test", { durationSecs, playbackDeviceId }),
  replayMicTest: (playbackDeviceId: string | null) =>
    invoke<LiveTelemetry>("replay_mic_test", { playbackDeviceId }),
  minimizeToZeroVramTray: () => invoke<void>("minimize_to_zero_vram_tray"),
  quitAll: () => invoke<void>("quit_all"),
  // Phase 2 Studio AI commands
  getModelStatus: () => invoke<ModelPackStatus>("get_model_status"),
  downloadCoreModels: () => invoke<ModelPackStatus>("download_core_models"),
  downloadAudioSeal: () => invoke<ModelPackStatus>("download_audioseal"),
  downloadHtDemucs: () => invoke<ModelPackStatus>("download_htdemucs"),
  pickMediaFile: () => invoke<string | null>("pick_media_file"),
  transcribeStudioMedia: (mediaPath: string, glossaryTerms: string[]) =>
    invoke<StudioTranscript>("transcribe_studio_media", {
      mediaPath,
      glossaryTerms,
    }),
  exportTranscriptSrt: (segments: TranscriptSegment[]) =>
    invoke<string | null>("export_transcript_srt", { segments }),
  onDownloadProgress: (cb: (ev: DownloadProgressEvent) => void): Promise<UnlistenFn> =>
    listen<DownloadProgressEvent>("model-download-progress", (e) => cb(e.payload)),
  onTranscriptionProgress: (
    cb: (ev: TranscriptionProgressEvent) => void
  ): Promise<UnlistenFn> =>
    listen<TranscriptionProgressEvent>("transcription-progress", (e) => cb(e.payload)),
  // Phase 3 Studio Dubbing & Live Phrase 1-2s commands
  previewNormalizedSegments: (texts: string[], glossary: [string, string][]) =>
    invoke<string[]>("preview_normalized_segments", { texts, glossary }),
  dubAndExportStudio: (
    segments: TranscriptSegment[],
    voiceId: string,
    glossary: [string, string][],
    format: DubExportFormat,
    originalMediaPath: string | null,
    minDurationSec: number,
    keepMusic: boolean,
    watermarkEnabled: boolean,
    videoOverrunPolicy: VideoOverrunPolicy = "reject"
  ) =>
    invoke<StudioDubResult | null>("dub_and_export_studio", {
      segments,
      voiceId,
      glossary,
      format,
      originalMediaPath,
      minDurationSec,
      keepMusic,
      watermarkEnabled,
      videoOverrunPolicy,
    }),
  onDubProgress: (cb: (ev: DubProgressEvent) => void): Promise<UnlistenFn> =>
    listen<DubProgressEvent>("dub-progress", (e) => cb(e.payload)),
  playWavPreview: (
    wavPath: string,
    routeToVirtual: boolean,
    previewOnSpeakers: boolean
  ) =>
    invoke<void>("play_wav_preview", {
      wavPath,
      routeToVirtual,
      previewOnSpeakers,
    }),
  warmupLivePhrase: () => invoke<boolean>("warmup_live_phrase"),
  unloadLivePhrase: () => invoke<boolean>("unload_live_phrase"),
  isLivePhraseWarm: () => invoke<boolean>("is_live_phrase_warm"),
  livePhrasePttStart: (routeToVirtual: boolean) => invoke<void>("live_phrase_ptt_start", { routeToVirtual }),
  livePhrasePttCancel: () => invoke<void>("live_phrase_ptt_cancel"),
  livePhrasePttStop: (
    voiceId: string,
    glossary: [string, string][],
    routeToVirtual: boolean,
    previewOnSpeakers: boolean
  ) =>
    invoke<LivePhraseResult>("live_phrase_ptt_stop", {
      voiceId,
      glossary,
      routeToVirtual,
      previewOnSpeakers,
    }),
  // Gate 2 Hands-Free Live Streaming Mode (Silero VAD Clauses + Stateful Mimi Streaming)
  startHandsFreeLiveAccent: (
    voiceId: string,
    glossary: [string, string][],
    routeToVirtual: boolean,
    previewOnSpeakers: boolean
  ) =>
    invoke<HandsFreeLifecycleState>("start_handsfree_live_accent", {
      voiceId,
      glossary,
      routeToVirtual,
      previewOnSpeakers,
    }),
  stopHandsFreeLiveAccent: () =>
    invoke<HandsFreeLifecycleState>("stop_handsfree_live_accent"),
  isHandsFreeLiveRunning: () => invoke<boolean>("is_handsfree_live_running"),
  getHandsFreeLiveState: () =>
    invoke<HandsFreeLifecycleState>("get_handsfree_live_state"),
  getHandsFreeSessionSnapshot: () =>
    invoke<HandsFreeSessionSnapshot>("get_handsfree_session_snapshot"),
  onHandsFreeClause: (cb: (ev: HandsFreeClauseEvent) => void): Promise<UnlistenFn> =>
    listen<HandsFreeClauseEvent>("handsfree-live-event", (e) => cb(e.payload)),
  onHandsFreeState: (
    cb: (state: HandsFreeLifecycleState) => void
  ): Promise<UnlistenFn> =>
    listen<HandsFreeLifecycleState>("handsfree-live-state", (e) => cb(e.payload)),
  onHandsFreeSnapshot: (
    cb: (snapshot: HandsFreeSessionSnapshot) => void
  ): Promise<UnlistenFn> =>
    listen<HandsFreeSessionSnapshot>("handsfree-live-snapshot", (e) => cb(e.payload)),
  onHandsFreeWarning: (cb: (msg: string) => void): Promise<UnlistenFn> =>
    listen<string>("handsfree-live-warning", (e) => cb(e.payload)),
  onHandsFreeError: (cb: (msg: string) => void): Promise<UnlistenFn> =>
    listen<string>("handsfree-live-error", (e) => cb(e.payload)),
};
