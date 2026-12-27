use serde::{Deserialize, Serialize};

/// Canonical Windows Named Pipe for UI <-> Zero-VRAM audio-daemon IPC.
pub const DAEMON_PIPE_NAME: &str = r"\\.\pipe\accentflow-daemon-v1";

/// Canonical internal DSP sample rate (matches Windows default, RNNoise, and Discord Opus).
pub const CANONICAL_SAMPLE_RATE: u32 = 48_000;

/// Exact RNNoise frame hop size at 48 kHz (10.0 ms).
pub const RNNOISE_FRAME_SIZE: usize = 480;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DspPreset {
    StudioBroadcast,
    CleanCall,
    PodcastWarm,
    RawBypass,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DspConfig {
    pub preset: DspPreset,
    pub rnnoise_enabled: bool,
    pub highpass_enabled: bool,
    pub highpass_hz: f32,
    pub gate_enabled: bool,
    pub gate_threshold_db: f32,
    pub eq_enabled: bool,
    pub eq_low_db: f32,
    pub eq_mid_db: f32,
    pub eq_high_db: f32,
    pub compressor_enabled: bool,
    pub compressor_threshold_db: f32,
    pub compressor_ratio: f32,
    pub makeup_gain_db: f32,
    pub input_gain_db: f32,
}

impl DspConfig {
    pub fn from_preset(preset: DspPreset) -> Self {
        match preset {
            DspPreset::StudioBroadcast => Self {
                preset,
                rnnoise_enabled: true,
                highpass_enabled: true,
                highpass_hz: 80.0,
                gate_enabled: true,
                gate_threshold_db: -46.0,
                eq_enabled: true,
                eq_low_db: 2.5,
                eq_mid_db: 2.0,
                eq_high_db: 2.5,
                compressor_enabled: true,
                compressor_threshold_db: -20.0,
                compressor_ratio: 3.2,
                makeup_gain_db: 3.0,
                input_gain_db: 0.0,
            },
            DspPreset::CleanCall => Self {
                preset,
                rnnoise_enabled: true,
                highpass_enabled: true,
                highpass_hz: 90.0,
                gate_enabled: true,
                gate_threshold_db: -44.0,
                eq_enabled: true,
                eq_low_db: 0.5,
                eq_mid_db: 2.5,
                eq_high_db: 1.5,
                compressor_enabled: true,
                compressor_threshold_db: -18.0,
                compressor_ratio: 2.8,
                makeup_gain_db: 2.0,
                input_gain_db: 0.0,
            },
            DspPreset::PodcastWarm => Self {
                preset,
                rnnoise_enabled: true,
                highpass_enabled: true,
                highpass_hz: 70.0,
                gate_enabled: true,
                gate_threshold_db: -50.0,
                eq_enabled: true,
                eq_low_db: 4.0,
                eq_mid_db: 1.0,
                eq_high_db: 2.0,
                compressor_enabled: true,
                compressor_threshold_db: -22.0,
                compressor_ratio: 3.5,
                makeup_gain_db: 3.5,
                input_gain_db: 0.0,
            },
            DspPreset::RawBypass => Self {
                preset,
                rnnoise_enabled: false,
                highpass_enabled: false,
                highpass_hz: 80.0,
                gate_enabled: false,
                gate_threshold_db: -50.0,
                eq_enabled: false,
                eq_low_db: 0.0,
                eq_mid_db: 0.0,
                eq_high_db: 0.0,
                compressor_enabled: false,
                compressor_threshold_db: -18.0,
                compressor_ratio: 2.0,
                makeup_gain_db: 0.0,
                input_gain_db: 0.0,
            },
        }
    }
}

impl Default for DspConfig {
    fn default() -> Self {
        Self::from_preset(DspPreset::StudioBroadcast)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
    pub sample_rate: u32,
    pub channels: u16,
    pub is_virtual_cable: bool,
    pub is_bluetooth_hfp: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceList {
    pub inputs: Vec<AudioDeviceInfo>,
    pub outputs: Vec<AudioDeviceInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineStatus {
    Stopped,
    Running,
    RecoveringHotPlug,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicTestPhase {
    Idle,
    Recording,
    PlayingBack,
    Ready,
}

/// Exclusive owner of the Virtual Microphone cable output.
/// Enforces at the daemon level that Enhanced mic audio and Converted TTS audio
/// can NEVER play simultaneously into the same call endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputMode {
    Muted,
    Enhanced,
    Converted,
}

impl Default for OutputMode {
    fn default() -> Self {
        Self::Muted
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveTelemetry {
    pub status: EngineStatus,
    pub last_error: Option<String>,
    pub active_input_id: Option<String>,
    pub active_output_id: Option<String>,
    pub capture_sample_rate: u32,
    pub render_sample_rate: u32,
    pub input_resampler_active: bool,
    pub virtual_routing_enabled: bool,
    #[serde(default)]
    pub output_mode: OutputMode,
    #[serde(default)]
    pub output_generation: u64,
    #[serde(default)]
    pub converted_playback_active: bool,
    #[serde(default)]
    pub render_stream_healthy: bool,
    #[serde(default)]
    pub render_frames_submitted: u64,
    #[serde(default)]
    pub render_event_timeouts: u64,
    #[serde(default)]
    pub render_last_turn_peak: f32,
    #[serde(default)]
    pub last_playback_error: Option<String>,
    pub input_rms_db: f32,
    pub output_rms_db: f32,
    pub output_peak_db: f32,
    pub vad_probability: f32,
    pub gate_open: bool,
    pub gain_reduction_db: f32,
    pub asrc_ppm_offset: f32,
    pub ringbuf_fill_ms: f32,
    pub xrun_count: u64,
    pub estimated_local_latency_ms: f32,
    pub wasapi_capture_latency_ms: f32,
    pub wasapi_render_latency_ms: f32,
    pub is_recording: bool,
    pub recording_seconds: f32,
    #[serde(default)]
    pub recording_dropped_frames: u64,
    #[serde(default)]
    pub recording_error: Option<String>,
    pub last_recording_path: Option<String>,
    #[serde(default)]
    pub phrase_capturing: bool,
    #[serde(default)]
    pub phrase_capture_seconds: f32,
    #[serde(default)]
    pub phrase_capture_capped: bool,
    pub mic_test_phase: MicTestPhase,
    pub mic_test_progress: f32,
    pub waveform: Vec<f32>,
    pub daemon_pid: u32,
}

impl Default for LiveTelemetry {
    fn default() -> Self {
        Self {
            status: EngineStatus::Stopped,
            last_error: None,
            active_input_id: None,
            active_output_id: None,
            capture_sample_rate: CANONICAL_SAMPLE_RATE,
            render_sample_rate: CANONICAL_SAMPLE_RATE,
            input_resampler_active: false,
            virtual_routing_enabled: false,
            output_mode: OutputMode::Muted,
            output_generation: 0,
            converted_playback_active: false,
            render_stream_healthy: false,
            render_frames_submitted: 0,
            render_event_timeouts: 0,
            render_last_turn_peak: 0.0,
            last_playback_error: None,
            input_rms_db: -96.0,
            output_rms_db: -96.0,
            output_peak_db: -96.0,
            vad_probability: 0.0,
            gate_open: false,
            gain_reduction_db: 0.0,
            asrc_ppm_offset: 0.0,
            ringbuf_fill_ms: 0.0,
            xrun_count: 0,
            estimated_local_latency_ms: 0.0,
            wasapi_capture_latency_ms: 0.0,
            wasapi_render_latency_ms: 0.0,
            is_recording: false,
            recording_seconds: 0.0,
            recording_dropped_frames: 0,
            recording_error: None,
            last_recording_path: None,
            phrase_capturing: false,
            phrase_capture_seconds: 0.0,
            phrase_capture_capped: false,
            mic_test_phase: MicTestPhase::Idle,
            mic_test_progress: 0.0,
            waveform: vec![0.0; 64],
            daemon_pid: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticItem {
    pub severity: String, // "ok" | "warn" | "error"
    pub title: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticsReport {
    pub vb_cable_detected: bool,
    pub vb_cable_device_name: Option<String>,
    pub bluetooth_hfp_warning: bool,
    pub sample_rate_mismatch: bool,
    pub items: Vec<DiagnosticItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum DaemonCommand {
    Ping,
    ListDevices,
    GetDiagnostics,
    GetTelemetry,
    GetDspConfig,
    SetDspConfig { config: DspConfig },
    StartEngine {
        input_id: Option<String>,
        output_id: Option<String>,
        virtual_routing: bool,
    },
    StopEngine,
    StartRecording { output_path: String },
    StopRecording,
    RunMicTest {
        duration_secs: f32,
        playback_device_id: Option<String>,
    },
    ReplayMicTest {
        playback_device_id: Option<String>,
    },
    /// Atomically switch the exclusive Virtual Mic output owner (`Muted`, `Enhanced`, or `Converted`),
    /// incrementing output generation and flushing stale audio immediately.
    SetOutputMode {
        mode: OutputMode,
        output_id: Option<String>,
    },
    /// Immediately cancel pending/playing converted speech, increment generation, and flush output FIFO.
    CancelConvertedPlayback,
    /// Phase 3 Live Phrase Mode (1-2s): start capturing clean denoised broadcast speech
    StartPhraseCapture { route_to_virtual: bool },
    /// Phase 3 Live Phrase Mode: stop capture and write a 48 kHz mono WAV ready for ASR
    StopPhraseCapture {
        output_path: String,
    },
    /// Discard an in-progress phrase capture without writing or transmitting.
    CancelPhraseCapture,
    /// Phase 3 Live Phrase Mode: inject synthesized 24 kHz British/US audio into Virtual Mic &/or speakers.
    /// `expected_generation`: when `Some(gen)`, the daemon rejects the injection if mute, mode change,
    /// or device loss occurred since capture started (prevents stale in-flight turns from playing).
    /// Explicit user Replay passes `None`.
    InjectAudioFile {
        wav_path: String,
        route_to_virtual: bool,
        preview_on_speakers: bool,
        #[serde(default)]
        expected_generation: Option<u64>,
    },
    /// Gate 2 Hands-Free Live Mode: start tapping cleaned 48 kHz frames into a bounded IPC ring.
    /// `allow_when_muted` must be `false` for virtual call transmission (so muted speech NEVER
    /// buffers into the tap), and `true` ONLY for explicit local-only speaker preview when
    /// virtual routing is disabled.
    StartLiveStreamTap {
        #[serde(default)]
        allow_when_muted: bool,
    },
    /// Gate 2 Hands-Free Live Mode: drain available cleaned 48 kHz frames for streaming Silero VAD.
    PollLiveStreamAudio,
    /// Gate 2 Hands-Free Live Mode: stop tapping live capture frames.
    StopLiveStreamTap,
    /// Gate 2 Hands-Free Live Mode: query authoritative daemon tap state and renderer flush
    /// acknowledgement (used to reconcile lost replies or unconfirmed Stop calls).
    GetLiveTapStatus,
    /// Gate 2 Streaming Playback: push a streaming PCM chunk (e.g. 4-frame 24 kHz Mimi batch) directly
    /// through the daemon's persistent 24->48 kHz resampler and backpressured Converted ring.
    PushConvertedPcm {
        generation: u64,
        sample_rate: u32,
        samples: Vec<f32>,
        is_final: bool,
    },
    /// Explicit user-triggered local loopback check (`CABLE Input -> CABLE Output`).
    TestVirtualCableLoopback {
        output_id: Option<String>,
    },
    Shutdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualCableLoopbackResult {
    pub passed: bool,
    pub cable_in_name: String,
    pub cable_out_name: String,
    pub peak_amplitude: f32,
    pub tone_amplitude: f32,
    pub render_stream_healthy: bool,
    pub render_frames_submitted: u64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonResponse {
    Pong { pid: u32, version: String },
    Devices(DeviceList),
    Diagnostics(DiagnosticsReport),
    Telemetry(LiveTelemetry),
    DspConfig(DspConfig),
    PhraseCaptureStarted { generation: u64 },
    LiveTapStarted { generation: u64 },
    LiveTapStatus {
        tap_active: bool,
        generation: u64,
        flush_confirmed: bool,
    },
    LiveAudioChunk {
        samples_48k: Vec<f32>,
        generation: u64,
        #[serde(default)]
        tap_active: bool,
        #[serde(default)]
        dropped_blocks: u64,
    },
    VirtualCableLoopback(VirtualCableLoopbackResult),
    Ok { message: String },
    Error { message: String },
}

// ============================================================================
// Phase 2: Studio Model Pack, VAD Chunking & Parakeet-TDT Transcript Types
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelAssetStatus {
    pub id: String,
    pub label: String,
    pub license: String,
    pub installed: bool,
    pub size_bytes: u64,
    pub expected_mb: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPackStatus {
    pub models_dir: String,
    pub runtime_ready: bool,
    pub vad_ready: bool,
    pub asr_ready: bool,
    pub tts_ready: bool,
    pub audioseal_ready: bool,
    pub htdemucs_ready: bool,
    pub all_phase2_ready: bool,
    pub all_phase3_ready: bool,
    pub total_installed_mb: f32,
    pub assets: Vec<ModelAssetStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadProgressEvent {
    pub asset_id: String,
    pub asset_label: String,
    pub bytes_downloaded: u64,
    pub total_bytes: u64,
    pub overall_percent: f32,
    pub stage: String,
    #[serde(default)]
    pub step_index: usize,
    #[serde(default)]
    pub total_steps: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionProgressEvent {
    pub stage: String, // "decoding" | "vad" | "transcribing" | "done"
    pub detail: String,
    pub percent: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptWord {
    pub text: String,
    pub start_sec: f32,
    pub end_sec: f32,
    pub confidence: f32,
    pub flagged: bool,
    pub flag_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub id: usize,
    pub start_sec: f32,
    pub end_sec: f32,
    pub text: String,
    pub original_text: String,
    pub avg_confidence: f32,
    pub flagged_count: usize,
    pub words: Vec<TranscriptWord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioTranscript {
    pub source_path: String,
    pub duration_sec: f32,
    pub sample_rate_original: u32,
    pub vad_chunk_count: usize,
    pub processing_time_sec: f32,
    pub rtf: f32,
    pub segments: Vec<TranscriptSegment>,
}

// ============================================================================
// Phase 3: Kyutai Pocket TTS Dubbing, Timeline Alignment & Live Phrase Mode
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DubExportFormat {
    Wav,
    Flac,
    Mp3,
    VideoRemux,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoOverrunPolicy {
    /// Fail before remux if rendered audio exceeds the video stream end by even 1 sample.
    Reject,
    /// Explicitly freeze-extend the final video frame so speech is never truncated.
    ExtendFreezeFrame,
}

impl Default for VideoOverrunPolicy {
    fn default() -> Self {
        Self::Reject
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubProgressEvent {
    pub stage: String, // "loading_tts" | "synthesizing" | "aligning" | "exporting" | "done"
    pub detail: String,
    pub percent: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubbedSegmentReport {
    pub id: usize,
    pub target_start_sec: f32,
    pub target_end_sec: f32,
    pub actual_start_sec: f32,
    pub actual_end_sec: f32,
    #[serde(default)]
    pub actual_start_sample: usize,
    #[serde(default)]
    pub actual_end_sample: usize,
    pub raw_tts_sec: f32,
    pub stretch_ratio: f32,
    #[serde(default)]
    pub start_slip_ms: f32,
    #[serde(default)]
    pub end_overrun_ms: f32,
    pub overflow_conflict: bool,
    pub normalized_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioDubResult {
    pub output_path: String,
    pub preview_wav_path: String,
    pub voice_id: String,
    pub voice_license: String,
    pub total_duration_sec: f32,
    pub processing_time_sec: f32,
    pub overflow_count: usize,
    pub music_preserved: bool,
    pub watermark_applied: bool,
    #[serde(default = "default_mono_channels")]
    pub output_channels: u16,
    pub segments: Vec<DubbedSegmentReport>,
}

fn default_mono_channels() -> u16 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivePhraseResult {
    pub transcript: String,
    pub normalized_text: String,
    pub voice_id: String,
    pub asr_ms: u64,
    pub tts_ms: u64,
    pub total_ms: u64,
    pub audio_duration_sec: f32,
    pub wav_path: String,
    #[serde(default)]
    pub playback_error: Option<String>,
}

/// Confirmed lifecycle state of the Gate 2 Hands-Free Live Streaming worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandsFreeLifecycleState {
    Idle,
    Starting,
    Running,
    Stopping,
    /// Local conversion stopped, but daemon tap deactivation / renderer flush confirmation
    /// has not been verified yet. Blocks restart until reconciled via Retry Stop.
    StopUnconfirmed,
}

impl Default for HandsFreeLifecycleState {
    fn default() -> Self {
        Self::Idle
    }
}

/// Authoritative backend snapshot of the active Hands-Free session (lifecycle + confirmed routing).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandsFreeSessionSnapshot {
    pub state: HandsFreeLifecycleState,
    pub voice_id: Option<String>,
    pub route_to_virtual: bool,
    pub preview_on_speakers: bool,
}

impl Default for HandsFreeSessionSnapshot {
    fn default() -> Self {
        Self {
            state: HandsFreeLifecycleState::Idle,
            voice_id: None,
            route_to_virtual: false,
            preview_on_speakers: false,
        }
    }
}

/// Real-time telemetry event emitted per clause in Gate 2 Hands-Free Live Streaming Mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandsFreeClauseEvent {
    pub clause_id: usize,
    pub transcript: String,
    pub normalized_text: String,
    pub voice_id: String,
    pub split_reason: String,
    pub input_duration_sec: f32,
    pub output_duration_sec: f32,
    pub asr_ms: u64,
    #[serde(default)]
    pub tts_first_chunk_ms: Option<u64>,
    #[serde(default)]
    pub first_audio_from_start_ms: Option<u64>,
    pub tts_total_ms: u64,
    pub cumulative_backlog_sec: f32,
    pub backlog_warning: bool,
    pub playback_error: Option<String>,
    #[serde(default)]
    pub route_to_virtual: bool,
    #[serde(default)]
    pub preview_on_speakers: bool,
}
