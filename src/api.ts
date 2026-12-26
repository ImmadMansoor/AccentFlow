import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  DeviceList,
  DiagnosticsReport,
  DownloadProgressEvent,
  DspConfig,
  LiveTelemetry,
  ModelPackStatus,
  StudioTranscript,
  TranscriptSegment,
  TranscriptionProgressEvent,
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
};
