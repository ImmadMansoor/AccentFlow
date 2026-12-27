export type DspPreset =
  | "studio_broadcast"
  | "clean_call"
  | "podcast_warm"
  | "raw_bypass";

export interface DspConfig {
  preset: DspPreset;
  rnnoise_enabled: boolean;
  highpass_enabled: boolean;
  highpass_hz: number;
  gate_enabled: boolean;
  gate_threshold_db: number;
  eq_enabled: boolean;
  eq_low_db: number;
  eq_mid_db: number;
  eq_high_db: number;
  compressor_enabled: boolean;
  compressor_threshold_db: number;
  compressor_ratio: number;
  makeup_gain_db: number;
  input_gain_db: number;
}

export interface AudioDeviceInfo {
  id: string;
  name: string;
  is_default: boolean;
  sample_rate: number;
  channels: number;
  is_virtual_cable: boolean;
  is_bluetooth_hfp: boolean;
}

export interface DeviceList {
  inputs: AudioDeviceInfo[];
  outputs: AudioDeviceInfo[];
}

export type EngineStatus = "stopped" | "running" | "recovering_hot_plug" | "error";
export type MicTestPhase = "idle" | "recording" | "playing_back" | "ready";
export type OutputMode = "muted" | "enhanced" | "converted";

export interface LiveTelemetry {
  status: EngineStatus;
  last_error: string | null;
  active_input_id: string | null;
  active_output_id: string | null;
  capture_sample_rate: number;
  render_sample_rate: number;
  input_resampler_active: boolean;
  virtual_routing_enabled: boolean;
  output_mode: OutputMode;
  output_generation: number;
  converted_playback_active: boolean;
  render_stream_healthy?: boolean;
  render_frames_submitted?: number;
  render_event_timeouts?: number;
  render_last_turn_peak?: number;
  last_playback_error: string | null;
  input_rms_db: number;
  output_rms_db: number;
  output_peak_db: number;
  vad_probability: number;
  gate_open: boolean;
  gain_reduction_db: number;
  asrc_ppm_offset: number;
  ringbuf_fill_ms: number;
  xrun_count: number;
  estimated_local_latency_ms: number;
  wasapi_capture_latency_ms: number;
  wasapi_render_latency_ms: number;
  is_recording: boolean;
  recording_seconds: number;
  recording_dropped_frames: number;
  recording_error: string | null;
  last_recording_path: string | null;
  phrase_capturing: boolean;
  phrase_capture_seconds: number;
  phrase_capture_capped: boolean;
  mic_test_phase: MicTestPhase;
  mic_test_progress: number;
  waveform: number[];
  daemon_pid: number;
}

export interface DiagnosticItem {
  severity: "ok" | "warn" | "error";
  title: string;
  detail: string;
}

export interface DiagnosticsReport {
  vb_cable_detected: boolean;
  vb_cable_device_name: string | null;
  bluetooth_hfp_warning: boolean;
  sample_rate_mismatch: boolean;
  items: DiagnosticItem[];
}

export interface VirtualCableLoopbackResult {
  passed: boolean;
  cable_in_name: string;
  cable_out_name: string;
  peak_amplitude: number;
  tone_amplitude: number;
  render_stream_healthy: boolean;
  render_frames_submitted: number;
  detail: string;
}

export const PRESET_CONFIGS: Record<DspPreset, DspConfig> = {
  studio_broadcast: {
    preset: "studio_broadcast",
    rnnoise_enabled: true,
    highpass_enabled: true,
    highpass_hz: 80,
    gate_enabled: true,
    gate_threshold_db: -46,
    eq_enabled: true,
    eq_low_db: 2.5,
    eq_mid_db: 2.0,
    eq_high_db: 2.5,
    compressor_enabled: true,
    compressor_threshold_db: -20,
    compressor_ratio: 3.2,
    makeup_gain_db: 3.0,
    input_gain_db: 0,
  },
  clean_call: {
    preset: "clean_call",
    rnnoise_enabled: true,
    highpass_enabled: true,
    highpass_hz: 90,
    gate_enabled: true,
    gate_threshold_db: -44,
    eq_enabled: true,
    eq_low_db: 0.5,
    eq_mid_db: 2.5,
    eq_high_db: 1.5,
    compressor_enabled: true,
    compressor_threshold_db: -18,
    compressor_ratio: 2.8,
    makeup_gain_db: 2.0,
    input_gain_db: 0,
  },
  podcast_warm: {
    preset: "podcast_warm",
    rnnoise_enabled: true,
    highpass_enabled: true,
    highpass_hz: 70,
    gate_enabled: true,
    gate_threshold_db: -50,
    eq_enabled: true,
    eq_low_db: 4.0,
    eq_mid_db: 1.0,
    eq_high_db: 2.0,
    compressor_enabled: true,
    compressor_threshold_db: -22,
    compressor_ratio: 3.5,
    makeup_gain_db: 3.5,
    input_gain_db: 0,
  },
  raw_bypass: {
    preset: "raw_bypass",
    rnnoise_enabled: false,
    highpass_enabled: false,
    highpass_hz: 80,
    gate_enabled: false,
    gate_threshold_db: -50,
    eq_enabled: false,
    eq_low_db: 0,
    eq_mid_db: 0,
    eq_high_db: 0,
    compressor_enabled: false,
    compressor_threshold_db: -18,
    compressor_ratio: 2.0,
    makeup_gain_db: 0,
    input_gain_db: 0,
  },
};

export interface CuratedVoice {
  id: string;
  label: string;
  accent: "en-GB" | "en-US";
  regionTag: string;
  gender: "Female" | "Male";
  license: "CC0" | "CC-BY-4.0";
  style: string;
}

/** Audited commercial-safe allowlist from kyutai/tts-voices (ZERO CC-BY-NC voices!) */
export const AUDITED_VOICES: CuratedVoice[] = [
  {
    id: "stuart_bell",
    label: "Stuart Bell",
    accent: "en-GB",
    regionTag: "British (RP)",
    gender: "Male",
    license: "CC0",
    style: "Crisp Studio Narration",
  },
  {
    id: "peter_yearsley",
    label: "Peter Yearsley",
    accent: "en-GB",
    regionTag: "British (RP)",
    gender: "Male",
    license: "CC0",
    style: "Warm Documentary",
  },
  {
    id: "alba",
    label: "Alba",
    accent: "en-GB",
    regionTag: "British (UK)",
    gender: "Female",
    license: "CC-BY-4.0",
    style: "Clear Explainer",
  },
  {
    id: "eve",
    label: "Eve",
    accent: "en-GB",
    regionTag: "British (VCTK)",
    gender: "Female",
    license: "CC-BY-4.0",
    style: "Conversational",
  },
  {
    id: "bill_boerst",
    label: "Bill Boerst",
    accent: "en-US",
    regionTag: "General American",
    gender: "Male",
    license: "CC0",
    style: "Broadcast Tech Presenter",
  },
  {
    id: "marius",
    label: "Marius",
    accent: "en-US",
    regionTag: "General American",
    gender: "Male",
    license: "CC0",
    style: "Neutral Studio",
  },
  {
    id: "jane",
    label: "Jane",
    accent: "en-US",
    regionTag: "American (VCTK)",
    gender: "Female",
    license: "CC-BY-4.0",
    style: "Natural Conversational",
  },
  {
    id: "caro_davy",
    label: "Caro Davy",
    accent: "en-US",
    regionTag: "General American",
    gender: "Female",
    license: "CC0",
    style: "Course Instructor",
  },
];

// ============================================================================
// Phase 2: Studio Model Pack & Interactive Transcript Editor Types
// ============================================================================

export interface ModelAssetStatus {
  id: string;
  label: string;
  license: string;
  installed: boolean;
  size_bytes: number;
  expected_mb: number;
}

export interface ModelPackStatus {
  models_dir: string;
  runtime_ready: boolean;
  vad_ready: boolean;
  asr_ready: boolean;
  tts_ready: boolean;
  audioseal_ready: boolean;
  htdemucs_ready: boolean;
  all_phase2_ready: boolean;
  all_phase3_ready: boolean;
  total_installed_mb: number;
  assets: ModelAssetStatus[];
}

export interface DownloadProgressEvent {
  asset_id: string;
  asset_label: string;
  bytes_downloaded: number;
  total_bytes: number;
  overall_percent: number;
  stage: string;
  step_index?: number;
  total_steps?: number;
}

export interface TranscriptionProgressEvent {
  stage: string;
  detail: string;
  percent: number;
}

export interface TranscriptWord {
  text: string;
  start_sec: number;
  end_sec: number;
  confidence: number;
  flagged: boolean;
  flag_reason: string | null;
}

export interface TranscriptSegment {
  id: number;
  start_sec: number;
  end_sec: number;
  text: string;
  original_text: string;
  avg_confidence: number;
  flagged_count: number;
  words: TranscriptWord[];
}

export interface StudioTranscript {
  source_path: string;
  duration_sec: number;
  sample_rate_original: number;
  vad_chunk_count: number;
  processing_time_sec: number;
  rtf: number;
  segments: TranscriptSegment[];
}

// ============================================================================
// Phase 3: Studio Dubbing & Live Phrase 1-2s Accent Types
// ============================================================================

export type DubExportFormat = "wav" | "flac" | "mp3" | "video_remux";
export type VideoOverrunPolicy = "reject" | "extend_freeze_frame";

export interface DubProgressEvent {
  stage: string;
  detail: string;
  percent: number;
}

export interface DubbedSegmentReport {
  id: number;
  target_start_sec: number;
  target_end_sec: number;
  actual_start_sec: number;
  actual_end_sec: number;
  actual_start_sample: number;
  actual_end_sample: number;
  raw_tts_sec: number;
  stretch_ratio: number;
  start_slip_ms: number;
  end_overrun_ms: number;
  overflow_conflict: boolean;
  normalized_text: string;
}

export interface StudioDubResult {
  output_path: string;
  preview_wav_path: string;
  voice_id: string;
  voice_license: string;
  total_duration_sec: number;
  processing_time_sec: number;
  overflow_count: number;
  music_preserved: boolean;
  watermark_applied: boolean;
  output_channels: number;
  segments: DubbedSegmentReport[];
}

export interface LivePhraseResult {
  transcript: string;
  normalized_text: string;
  voice_id: string;
  asr_ms: number;
  tts_ms: number;
  total_ms: number;
  audio_duration_sec: number;
  wav_path: string;
  playback_error: string | null;
}

export type HandsFreeLifecycleState =
  | "idle"
  | "starting"
  | "running"
  | "stopping"
  | "stop_unconfirmed";

export type LiveDestination = "practice" | "live_call";

export interface HandsFreeSessionSnapshot {
  state: HandsFreeLifecycleState;
  voice_id: string | null;
  route_to_virtual: boolean;
  preview_on_speakers: boolean;
}

export interface HandsFreeClauseEvent {
  clause_id: number;
  transcript: string;
  normalized_text: string;
  voice_id: string;
  split_reason: string;
  input_duration_sec: number;
  output_duration_sec: number;
  asr_ms: number;
  tts_first_chunk_ms?: number | null;
  first_audio_from_start_ms?: number | null;
  tts_total_ms: number;
  cumulative_backlog_sec: number;
  backlog_warning: boolean;
  playback_error: string | null;
  route_to_virtual?: boolean;
  preview_on_speakers?: boolean;
}
