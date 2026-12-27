use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use accentflow_dsp::{BroadcastDspChain, StudioWavRecorder};
use accentflow_protocol::{
    DspConfig, EngineStatus, LiveTelemetry, MicTestPhase, OutputMode, VirtualCableLoopbackResult,
    CANONICAL_SAMPLE_RATE, RNNOISE_FRAME_SIZE,
};
use ringbuf::traits::{Producer, Split};
use ringbuf::HeapRb;
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use thiserror::Error;
use wasapi::{
    get_default_device, Device, DeviceCollection, Direction, SampleType, ShareMode, WaveFormat,
};

use crate::devices::{loopback_pair, is_virtual_cable_name, list_audio_devices};
use crate::mixer::{
    ExclusiveOutputMixer, StreamingToCanonicalResampler, CONVERTED_RINGBUF_CAPACITY_SAMPLES,
    RINGBUF_CAPACITY_SAMPLES,
};
use crate::mmcss::MmcssGuard;

/// Hard maximum Live Phrase Push-to-Talk capture duration (15 s @ 48 kHz = 720,000 samples).
pub const MAX_PHRASE_CAPTURE_SECS: usize = 15;
const MAX_PHRASE_CAPTURE_SAMPLES: usize = CANONICAL_SAMPLE_RATE as usize * MAX_PHRASE_CAPTURE_SECS;

/// Bounded capacity of the off-realtime Studio WAV writer channel (256 * 10 ms = 2.56 s disk stall headroom).
const WAV_WRITER_QUEUE_FRAMES: usize = 256;
/// Bounded capacity of the Gate 2 Hands-Free live capture tap queue (400 * 10 ms = 4.0 s @ 48 kHz).
const LIVE_TAP_MAX_BLOCKS: usize = 400;

#[derive(Debug, Clone)]
struct LiveTapBlock {
    generation: u64,
    #[allow(dead_code)]
    seq: u64,
    samples: [f32; RNNOISE_FRAME_SIZE],
}

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("WASAPI error: {0}")]
    Wasapi(String),
    #[error("Resampler error: {0}")]
    Resampler(String),
    #[error("Recorder error: {0}")]
    Recorder(String),
    #[error("Virtual audio endpoint not found or disconnected: {0}")]
    DeviceNotFound(String),
    #[error("Routing conflict: {0}")]
    RoutingConflict(String),
    #[error("Stale take rejected: capture belonged to output generation {expected}, but current generation is {current} (route was muted, switched, or lost while converting)")]
    StaleGeneration { expected: u64, current: u64 },
    #[error("Renderer flush acknowledgement timed out (expected generation {expected}, renderer applied {applied}); virtual transmission remains disabled until confirmed")]
    FlushTimeout { expected: u64, applied: u64 },
    #[error("Virtual cable renderer is not healthy ({detail}); audio paused until the stream recovers")]
    RendererUnhealthy { detail: String },
    #[error("Audio engine is not running")]
    NotRunning,
}

fn mode_to_u8(m: OutputMode) -> u8 {
    match m {
        OutputMode::Muted => 0,
        OutputMode::Enhanced => 1,
        OutputMode::Converted => 2,
    }
}

fn u8_to_mode(v: u8) -> OutputMode {
    match v {
        1 => OutputMode::Enhanced,
        2 => OutputMode::Converted,
        _ => OutputMode::Muted,
    }
}

struct ConvertedJob {
    generation: u64,
    samples_48k: Vec<f32>,
}

struct WavWriterHandle {
    tx: SyncSender<[f32; RNNOISE_FRAME_SIZE]>,
    join: JoinHandle<Result<(), String>>,
}

struct MicTestBuffer {
    samples: Vec<f32>,
    target_samples: usize,
    playback_device_id: Option<String>,
}

struct LiveTapBuffer {
    blocks: VecDeque<LiveTapBlock>,
    allow_when_muted: bool,
}

struct SharedState {
    dsp_config: Mutex<DspConfig>,
    telemetry: Mutex<LiveTelemetry>,
    output_mode: AtomicU8,
    output_generation: AtomicU64,
    applied_generation: AtomicU64,
    flush_confirmed: AtomicBool,
    render_stream_healthy: AtomicBool,
    render_frames_submitted: AtomicU64,
    render_event_timeouts: AtomicU64,
    render_last_turn_peak: Mutex<f32>,
    converted_expected: AtomicBool,
    recording_dropped_frames: AtomicU64,
    recording_frames_written: AtomicU64,
    wav_tx: Mutex<Option<SyncSender<[f32; RNNOISE_FRAME_SIZE]>>>,
    mic_test_capture: Mutex<Option<MicTestBuffer>>,
    last_mic_test_audio: Mutex<Vec<f32>>,
    phrase_capture: Mutex<Option<Vec<f32>>>,
    live_tap_buf: Mutex<Option<LiveTapBuffer>>,
    live_tap_active: AtomicBool,
    live_tap_allow_when_muted: AtomicBool,
    live_tap_seq: AtomicU64,
    live_tap_dropped_blocks: AtomicU64,
    converted_stream_resampler: Mutex<Option<(u64, u32, StreamingToCanonicalResampler)>>,
}

impl SharedState {
    fn current_mode(&self) -> OutputMode {
        u8_to_mode(self.output_mode.load(Ordering::Acquire))
    }

    fn current_generation(&self) -> u64 {
        self.output_generation.load(Ordering::Acquire)
    }

    fn advance_generation(&self, next_mode: OutputMode, require_render_ack: bool) -> u64 {
        if require_render_ack {
            self.flush_confirmed.store(false, Ordering::Release);
        }
        self.output_mode.store(mode_to_u8(next_mode), Ordering::Release);
        self.converted_expected.store(false, Ordering::Release);
        let next_gen = self.output_generation.fetch_add(1, Ordering::SeqCst) + 1;
        // Clear any buffered pre-transition live tap blocks and streaming resampler state immediately
        // so audio captured while Muted or in a previous turn can NEVER leak after unmute/mode switch!
        if let Ok(mut tap) = self.live_tap_buf.lock() {
            if let Some(ref mut buf) = *tap {
                buf.blocks.clear();
            }
        }
        if let Ok(mut resamp) = self.converted_stream_resampler.lock() {
            *resamp = None;
        }
        if let Ok(mut t) = self.telemetry.lock() {
            t.output_mode = next_mode;
            t.output_generation = next_gen;
            t.virtual_routing_enabled = next_mode != OutputMode::Muted;
            if next_mode != OutputMode::Converted {
                t.converted_playback_active = false;
            }
        }
        next_gen
    }

    fn wait_for_render_ack(&self, expected_gen: u64, timeout: Duration) -> Result<(), AudioError> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if self.applied_generation.load(Ordering::Acquire) >= expected_gen {
                self.flush_confirmed.store(true, Ordering::Release);
                return Ok(());
            }
            thread::sleep(Duration::from_millis(4));
        }
        let applied = self.applied_generation.load(Ordering::Acquire);
        if applied >= expected_gen {
            self.flush_confirmed.store(true, Ordering::Release);
            return Ok(());
        }
        self.flush_confirmed.store(false, Ordering::Release);
        let err = AudioError::FlushTimeout {
            expected: expected_gen,
            applied,
        };
        if let Ok(mut t) = self.telemetry.lock() {
            t.last_playback_error = Some(err.to_string());
        }
        Err(err)
    }
}

struct RenderCluster {
    output_id: String,
    stop: Arc<AtomicBool>,
    converted_tx: SyncSender<ConvertedJob>,
    render_handle: JoinHandle<()>,
    feeder_handle: JoinHandle<()>,
}

impl RenderCluster {
    fn shutdown(self) {
        self.stop.store(true, Ordering::SeqCst);
        drop(self.converted_tx);
        let _ = self.feeder_handle.join();
        let _ = self.render_handle.join();
    }
}

pub struct AudioEngine {
    shared: Arc<SharedState>,
    capture_stop: Arc<AtomicBool>,
    capture_thread: Option<JoinHandle<()>>,
    /// Shared handle so `capture_dsp_loop` pushes into the active render cluster's Enhanced ring.
    enhanced_prod_slot: Arc<Mutex<Option<ringbuf::HeapProd<f32>>>>,
    render_cluster: Option<RenderCluster>,
    wav_writer: Mutex<Option<WavWriterHandle>>,
}

impl AudioEngine {
    pub fn new() -> Self {
        let mut telemetry = LiveTelemetry::default();
        telemetry.daemon_pid = std::process::id();
        Self {
            shared: Arc::new(SharedState {
                dsp_config: Mutex::new(DspConfig::default()),
                telemetry: Mutex::new(telemetry),
                output_mode: AtomicU8::new(mode_to_u8(OutputMode::Muted)),
                output_generation: AtomicU64::new(0),
                applied_generation: AtomicU64::new(0),
                flush_confirmed: AtomicBool::new(true),
                render_stream_healthy: AtomicBool::new(false),
                render_frames_submitted: AtomicU64::new(0),
                render_event_timeouts: AtomicU64::new(0),
                render_last_turn_peak: Mutex::new(0.0),
                converted_expected: AtomicBool::new(false),
                recording_dropped_frames: AtomicU64::new(0),
                recording_frames_written: AtomicU64::new(0),
                wav_tx: Mutex::new(None),
                mic_test_capture: Mutex::new(None),
                last_mic_test_audio: Mutex::new(Vec::new()),
                phrase_capture: Mutex::new(None),
                live_tap_buf: Mutex::new(None),
                live_tap_active: AtomicBool::new(false),
                live_tap_allow_when_muted: AtomicBool::new(false),
                live_tap_seq: AtomicU64::new(0),
                live_tap_dropped_blocks: AtomicU64::new(0),
                converted_stream_resampler: Mutex::new(None),
            }),
            capture_stop: Arc::new(AtomicBool::new(false)),
            capture_thread: None,
            enhanced_prod_slot: Arc::new(Mutex::new(None)),
            render_cluster: None,
            wav_writer: Mutex::new(None),
        }
    }

    pub fn get_dsp_config(&self) -> DspConfig {
        self.shared.dsp_config.lock().unwrap().clone()
    }

    pub fn set_dsp_config(&self, config: DspConfig) {
        *self.shared.dsp_config.lock().unwrap() = config;
    }

    pub fn get_telemetry(&self) -> LiveTelemetry {
        let mut t = self.shared.telemetry.lock().unwrap().clone();
        t.output_mode = self.shared.current_mode();
        t.output_generation = self.shared.current_generation();
        t.recording_dropped_frames = self.shared.recording_dropped_frames.load(Ordering::Relaxed);
        t.render_stream_healthy = self.shared.render_stream_healthy.load(Ordering::Acquire);
        t.render_frames_submitted = self.shared.render_frames_submitted.load(Ordering::Relaxed);
        t.render_event_timeouts = self.shared.render_event_timeouts.load(Ordering::Relaxed);
        t.render_last_turn_peak = *self.shared.render_last_turn_peak.lock().unwrap();
        t
    }

    pub fn start(
        &mut self,
        input_id: Option<String>,
        output_id: Option<String>,
        virtual_routing: bool,
    ) -> Result<(), AudioError> {
        self.stop();

        let normalized_out_id = output_id.filter(|s| !s.trim().is_empty());
        if virtual_routing {
            let target = normalized_out_id.as_deref().ok_or_else(|| {
                AudioError::DeviceNotFound(
                    "Select an explicit Virtual Microphone endpoint (e.g. VB-Cable) before enabling virtual routing.".into(),
                )
            })?;
            // Validate explicit virtual render device exists (NEVER fall back to default speakers)
            let _ = virtual_render_device(target)?;
        }

        let initial_mode = if virtual_routing {
            OutputMode::Enhanced
        } else {
            OutputMode::Muted
        };

        self.capture_stop.store(false, Ordering::SeqCst);
        let gen = self.shared.advance_generation(initial_mode, false);
        self.shared.flush_confirmed.store(true, Ordering::Release);
        {
            let mut t = self.shared.telemetry.lock().unwrap();
            t.status = EngineStatus::Running;
            t.last_error = None;
            t.last_playback_error = None;
            t.active_input_id = input_id.clone();
            t.active_output_id = normalized_out_id.clone();
            t.virtual_routing_enabled = virtual_routing;
            t.output_mode = initial_mode;
            t.output_generation = gen;
            t.xrun_count = 0;
        }

        if let Some(out_id) = normalized_out_id {
            if virtual_routing {
                self.spawn_render_cluster(out_id)?;
            }
        }

        let shared_cap = Arc::clone(&self.shared);
        let stop_cap = Arc::clone(&self.capture_stop);
        let enh_slot = Arc::clone(&self.enhanced_prod_slot);

        let cap_handle = thread::Builder::new()
            .name("accentflow-capture-dsp".into())
            .spawn(move || {
                capture_dsp_loop(shared_cap, stop_cap, input_id, enh_slot);
            })
            .map_err(|e| AudioError::Wasapi(e.to_string()))?;
        self.capture_thread = Some(cap_handle);

        Ok(())
    }

    /// Exclusively switches the Virtual Microphone owner (`Muted`, `Enhanced`, or `Converted`),
    /// incrementing the generation, flushing stale samples/FIFO, and acknowledging the new state.
    pub fn set_output_mode(
        &mut self,
        mode: OutputMode,
        output_id: Option<String>,
    ) -> Result<(), AudioError> {
        {
            let t = self.shared.telemetry.lock().unwrap();
            if t.status != EngineStatus::Running && t.status != EngineStatus::RecoveringHotPlug {
                return Err(AudioError::NotRunning);
            }
        }

        if mode != OutputMode::Muted && mode != self.shared.current_mode()
            && (self.shared.live_tap_active.load(Ordering::Acquire)
                || self.shared.phrase_capture.lock().unwrap().is_some())
        {
            return Err(AudioError::RoutingConflict("Stop active capture before changing routes.".into()));
        }

        let requested_id = output_id
            .filter(|s| !s.trim().is_empty())
            .or_else(|| self.shared.telemetry.lock().unwrap().active_output_id.clone());

        if mode != OutputMode::Muted {
            let target_id = requested_id.as_deref().ok_or_else(|| {
                AudioError::DeviceNotFound(
                    "No explicit Virtual Microphone endpoint selected. Choose VB-Cable in Broadcast Mic first.".into(),
                )
            })?;
            // Strict non-fallback lookup: never silently route to speakers!
            let _ = virtual_render_device(target_id)?;

            let needs_cluster = match &self.render_cluster {
                Some(c) => c.output_id != target_id,
                None => true,
            };
            if needs_cluster {
                self.stop_render_cluster();
                {
                    let mut t = self.shared.telemetry.lock().unwrap();
                    t.active_output_id = Some(target_id.to_string());
                    t.last_playback_error = None;
                }
                self.spawn_render_cluster(target_id.to_string())?;
            }
        }

        let has_cluster = self.render_cluster.is_some();
        let new_gen = self.shared.advance_generation(mode, has_cluster);
        {
            let mut t = self.shared.telemetry.lock().unwrap();
            if let Some(id) = requested_id {
                t.active_output_id = Some(id);
            }
            t.last_playback_error = None;
        }

        // Synchronously require renderer acknowledgement when active; surface timeout as explicit error
        // and keep transmission disabled until acknowledged.
        if has_cluster {
            self.shared
                .wait_for_render_ack(new_gen, Duration::from_millis(250))?;
        } else {
            self.shared.flush_confirmed.store(true, Ordering::Release);
        }

        Ok(())
    }

    /// Immediately cancels pending/playing converted speech, increments generation, and verifies FIFO flush.
    pub fn cancel_converted_playback(&self) -> Result<(), AudioError> {
        let mode = self.shared.current_mode();
        let has_cluster = self.render_cluster.is_some();
        let new_gen = self.shared.advance_generation(mode, has_cluster);
        if has_cluster {
            self.shared
                .wait_for_render_ack(new_gen, Duration::from_millis(250))?;
        } else {
            self.shared.flush_confirmed.store(true, Ordering::Release);
        }
        Ok(())
    }

    fn spawn_render_cluster(&mut self, output_id: String) -> Result<(), AudioError> {
        self.stop_render_cluster();

        let enh_rb = HeapRb::<f32>::new(RINGBUF_CAPACITY_SAMPLES);
        let (enh_prod, enh_cons) = enh_rb.split();
        *self.enhanced_prod_slot.lock().unwrap() = Some(enh_prod);

        let conv_rb = HeapRb::<f32>::new(CONVERTED_RINGBUF_CAPACITY_SAMPLES);
        let (conv_prod, conv_cons) = conv_rb.split();

        let (converted_tx, converted_rx) = mpsc::sync_channel::<ConvertedJob>(8);
        let stop = Arc::new(AtomicBool::new(false));

        let shared_ren = Arc::clone(&self.shared);
        let stop_ren = Arc::clone(&stop);
        let out_id_ren = output_id.clone();
        let render_handle = thread::Builder::new()
            .name("accentflow-virtual-render".into())
            .spawn(move || {
                virtual_render_loop(shared_ren, stop_ren, out_id_ren, enh_cons, conv_cons);
            })
            .map_err(|e| AudioError::Wasapi(e.to_string()))?;

        let shared_feed = Arc::clone(&self.shared);
        let stop_feed = Arc::clone(&stop);
        let feeder_handle = thread::Builder::new()
            .name("accentflow-converted-feeder".into())
            .spawn(move || {
                converted_feeder_loop(shared_feed, stop_feed, converted_rx, conv_prod);
            })
            .map_err(|e| AudioError::Wasapi(e.to_string()))?;

        self.render_cluster = Some(RenderCluster {
            output_id,
            stop,
            converted_tx,
            render_handle,
            feeder_handle,
        });
        Ok(())
    }

    fn stop_render_cluster(&mut self) {
        *self.enhanced_prod_slot.lock().unwrap() = None;
        self.shared
            .render_stream_healthy
            .store(false, Ordering::Release);
        if let Some(cluster) = self.render_cluster.take() {
            cluster.shutdown();
        }
    }

    pub fn stop(&mut self) {
        let _ = self.shared.advance_generation(OutputMode::Muted, false);
        self.shared.flush_confirmed.store(true, Ordering::Release);
        self.capture_stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.capture_thread.take() {
            let _ = handle.join();
        }
        self.stop_render_cluster();
        let _ = self.stop_recording();
        *self.shared.phrase_capture.lock().unwrap() = None;
        self.shared.live_tap_active.store(false, Ordering::Release);
        self.shared
            .live_tap_allow_when_muted
            .store(false, Ordering::Release);
        *self.shared.live_tap_buf.lock().unwrap() = None;
        *self.shared.converted_stream_resampler.lock().unwrap() = None;

        let mut t = self.shared.telemetry.lock().unwrap();
        t.status = EngineStatus::Stopped;
        t.output_mode = OutputMode::Muted;
        t.virtual_routing_enabled = false;
        t.converted_playback_active = false;
        t.phrase_capturing = false;
        t.phrase_capture_seconds = 0.0;
        t.phrase_capture_capped = false;
        t.input_rms_db = -96.0;
        t.output_rms_db = -96.0;
        t.output_peak_db = -96.0;
        t.vad_probability = 0.0;
        t.gate_open = false;
        t.gain_reduction_db = 0.0;
        t.ringbuf_fill_ms = 0.0;
    }

    pub fn start_recording(&self, output_path: String) -> Result<(), AudioError> {
        {
            let t = self.shared.telemetry.lock().unwrap();
            if t.status != EngineStatus::Running {
                return Err(AudioError::NotRunning);
            }
        }
        // Stop any existing writer cleanly first
        let _ = self.stop_recording();

        let rec = StudioWavRecorder::create(&output_path, CANONICAL_SAMPLE_RATE)
            .map_err(|e| AudioError::Recorder(e.to_string()))?;

        let (tx, rx) = mpsc::sync_channel::<[f32; RNNOISE_FRAME_SIZE]>(WAV_WRITER_QUEUE_FRAMES);
        self.shared.recording_dropped_frames.store(0, Ordering::Relaxed);
        self.shared.recording_frames_written.store(0, Ordering::Relaxed);

        let shared_w = Arc::clone(&self.shared);
        let join = thread::Builder::new()
            .name("accentflow-wav-writer".into())
            .spawn(move || wav_writer_loop(rec, rx, shared_w))
            .map_err(|e| AudioError::Recorder(e.to_string()))?;

        *self.shared.wav_tx.lock().unwrap() = Some(tx.clone());
        *self.wav_writer.lock().unwrap() = Some(WavWriterHandle { tx, join });

        let mut t = self.shared.telemetry.lock().unwrap();
        t.is_recording = true;
        t.recording_seconds = 0.0;
        t.recording_dropped_frames = 0;
        t.recording_error = None;
        t.last_recording_path = Some(output_path);
        Ok(())
    }

    pub fn stop_recording(&self) -> Result<Option<String>, AudioError> {
        // Drop channel sender from real-time capture loop first so writer drains cleanly
        *self.shared.wav_tx.lock().unwrap() = None;
        let handle = self.wav_writer.lock().unwrap().take();
        let mut final_err: Option<String> = None;

        if let Some(h) = handle {
            drop(h.tx);
            match h.join.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => final_err = Some(e),
                Err(_) => final_err = Some("WAV writer thread panicked".into()),
            }
        }

        let dropped = self.shared.recording_dropped_frames.load(Ordering::Relaxed);
        let mut t = self.shared.telemetry.lock().unwrap();
        t.is_recording = false;
        t.recording_dropped_frames = dropped;
        if let Some(err) = final_err {
            t.recording_error = Some(err.clone());
            return Err(AudioError::Recorder(err));
        }
        if dropped > 0 {
            t.recording_error = Some(format!(
                "Recording completed with {dropped} dropped 10 ms frames due to disk stall."
            ));
        }
        Ok(t.last_recording_path.clone())
    }

    /// Safe 5-second Record-and-Playback Mic Test (eliminates live DAF stuttering!).
    pub fn run_mic_test(
        &self,
        duration_secs: f32,
        playback_device_id: Option<String>,
    ) -> Result<(), AudioError> {
        {
            let t = self.shared.telemetry.lock().unwrap();
            if t.status != EngineStatus::Running {
                return Err(AudioError::NotRunning);
            }
        }
        let clamped = duration_secs.clamp(1.0, 10.0);
        let target_samples = (clamped * CANONICAL_SAMPLE_RATE as f32) as usize;
        *self.shared.mic_test_capture.lock().unwrap() = Some(MicTestBuffer {
            samples: Vec::with_capacity(target_samples),
            target_samples,
            playback_device_id,
        });
        let mut t = self.shared.telemetry.lock().unwrap();
        t.mic_test_phase = MicTestPhase::Recording;
        t.mic_test_progress = 0.0;
        Ok(())
    }

    pub fn replay_mic_test(&self, playback_device_id: Option<String>) -> Result<(), AudioError> {
        let samples = self.shared.last_mic_test_audio.lock().unwrap().clone();
        if samples.is_empty() {
            return Err(AudioError::Wasapi(
                "No mic test clip recorded yet. Run a 5-second test first.".into(),
            ));
        }
        spawn_test_playback(Arc::clone(&self.shared), samples, playback_device_id);
        Ok(())
    }

    fn require_phrase_mode(&self, virtual_call: bool) -> Result<(), AudioError> {
        let required = if virtual_call { OutputMode::Converted } else { OutputMode::Muted };
        if self.shared.current_mode() != required
            || !self.shared.flush_confirmed.load(Ordering::Acquire)
        {
            let mode = if virtual_call { "Converted Accent" } else { "Muted" };
            return Err(AudioError::RoutingConflict(format!(
                "Wait for confirmed {mode} cable mode before starting this phrase."
            )));
        }
        Ok(())
    }

    /// Phase 3 Live Phrase Mode: start capturing clean 48 kHz broadcast speech into a preallocated
    /// 15-second buffer (zero reallocation on the real-time capture thread) and return the daemon's
    /// current output generation token so stale in-flight takes cannot play after an intervening mute.
    pub fn start_phrase_capture(&self, route_to_virtual: bool) -> Result<u64, AudioError> {
        {
            let t = self.shared.telemetry.lock().unwrap();
            if t.status != EngineStatus::Running {
                return Err(AudioError::NotRunning);
            }
        }
        self.require_phrase_mode(route_to_virtual)?;
        let gen = self.shared.current_generation();
        *self.shared.phrase_capture.lock().unwrap() =
            Some(Vec::with_capacity(MAX_PHRASE_CAPTURE_SAMPLES));
        let mut t = self.shared.telemetry.lock().unwrap();
        t.phrase_capturing = true;
        t.phrase_capture_seconds = 0.0;
        t.phrase_capture_capped = false;
        Ok(gen)
    }

    /// Discard an in-progress Push-to-Talk phrase capture without affecting any active Hands-Free tap.
    pub fn cancel_phrase_capture(&self) {
        *self.shared.phrase_capture.lock().unwrap() = None;
        let mut t = self.shared.telemetry.lock().unwrap();
        t.phrase_capturing = false;
        t.phrase_capture_seconds = 0.0;
        t.phrase_capture_capped = false;
    }

    /// Phase 3 Live Phrase Mode: stop capture and write the phrase to a 48 kHz WAV file for ASR.
    pub fn stop_phrase_capture(&self, output_path: &str) -> Result<usize, AudioError> {
        let samples = self
            .shared
            .phrase_capture
            .lock()
            .unwrap()
            .take()
            .unwrap_or_default();
        {
            let mut t = self.shared.telemetry.lock().unwrap();
            t.phrase_capturing = false;
            t.phrase_capture_seconds = samples.len() as f32 / CANONICAL_SAMPLE_RATE as f32;
            t.phrase_capture_capped = samples.len() >= MAX_PHRASE_CAPTURE_SAMPLES;
        }
        let mut rec = StudioWavRecorder::create(output_path, CANONICAL_SAMPLE_RATE)
            .map_err(|e| AudioError::Recorder(e.to_string()))?;
        rec.write_samples(&samples)
            .map_err(|e| AudioError::Recorder(e.to_string()))?;
        rec.finalize()
            .map_err(|e| AudioError::Recorder(e.to_string()))?;
        Ok(samples.len())
    }

    /// Gate 2 Hands-Free Live Mode: start tapping cleaned 48 kHz frames into a generation-tagged
    /// bounded IPC queue.
    ///
    /// - When `allow_when_muted == false` (virtual call transmission), requires `OutputMode::Converted`
    ///   at start and suppresses all tap capture whenever `OutputMode::Muted` is active.
    /// - When `allow_when_muted == true` (explicit local-only speaker preview), allows capturing
    ///   while the virtual cable remains safely `OutputMode::Muted` without enabling the cable.
    pub fn start_live_stream_tap(&self, allow_when_muted: bool) -> Result<u64, AudioError> {
        {
            let t = self.shared.telemetry.lock().unwrap();
            if t.status != EngineStatus::Running {
                return Err(AudioError::NotRunning);
            }
        }
        self.require_phrase_mode(!allow_when_muted)?;
        self.shared.live_tap_dropped_blocks.store(0, Ordering::Relaxed);
        *self.shared.live_tap_buf.lock().unwrap() = Some(LiveTapBuffer {
            blocks: VecDeque::with_capacity(LIVE_TAP_MAX_BLOCKS),
            allow_when_muted,
        });
        self.shared
            .live_tap_allow_when_muted
            .store(allow_when_muted, Ordering::Release);
        self.shared.live_tap_active.store(true, Ordering::Release);
        Ok(self.shared.current_generation())
    }

    /// Gate 2 Hands-Free Live Mode: drain available generation-matching cleaned 48 kHz frames
    /// (up to 10 blocks = 4,800 samples = 100 ms per poll). Never re-tags stale blocks with a newer generation!
    pub fn poll_live_stream_audio(&self) -> (Vec<f32>, u64, bool, u64) {
        let cur_gen = self.shared.current_generation();
        let dropped = self
            .shared
            .live_tap_dropped_blocks
            .swap(0, Ordering::Relaxed);
        let mut guard = self.shared.live_tap_buf.lock().unwrap();
        let Some(ref mut tap) = *guard else {
            return (Vec::new(), cur_gen, false, dropped);
        };
        let mut samples = Vec::with_capacity(RNNOISE_FRAME_SIZE * 10);
        let mut blocks_taken = 0usize;
        while blocks_taken < 10 {
            let Some(block) = tap.blocks.pop_front() else {
                break;
            };
            // Strictly discard any block captured under an older generation (never re-tag as current!)
            if block.generation != cur_gen {
                continue;
            }
            samples.extend_from_slice(&block.samples);
            blocks_taken += 1;
        }
        (samples, cur_gen, true, dropped)
    }

    /// Gate 2 Hands-Free Live Mode: stop tapping live capture frames, invalidate the active stream
    /// generation, and flush queued converted playback immediately.
    pub fn stop_live_stream_tap(&self) -> Result<(), AudioError> {
        self.shared.live_tap_active.store(false, Ordering::Release);
        self.shared
            .live_tap_allow_when_muted
            .store(false, Ordering::Release);
        *self.shared.live_tap_buf.lock().unwrap() = None;
        *self.shared.converted_stream_resampler.lock().unwrap() = None;
        let mode = self.shared.current_mode();
        let has_cluster = self.render_cluster.is_some();
        let new_gen = self.shared.advance_generation(mode, has_cluster);
        if has_cluster {
            self.shared
                .wait_for_render_ack(new_gen, Duration::from_millis(250))?;
        } else {
            self.shared.flush_confirmed.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Gate 2 Hands-Free Live Mode: query authoritative daemon tap state, current generation,
    /// and renderer flush acknowledgement (for Stop reconciliation after IPC failures/lost replies).
    pub fn get_live_tap_status(&self) -> (bool, u64, bool) {
        (
            self.shared.live_tap_active.load(Ordering::Acquire),
            self.shared.current_generation(),
            self.shared.flush_confirmed.load(Ordering::Acquire),
        )
    }

    #[doc(hidden)]
    pub fn set_status_running_for_test(&self) {
        self.shared.telemetry.lock().unwrap().status = EngineStatus::Running;
    }

    #[doc(hidden)]
    pub fn advance_mode_for_test(&self, next_mode: OutputMode) -> u64 {
        let g = self.shared.advance_generation(next_mode, false);
        self.shared.applied_generation.store(g, Ordering::Release);
        self.shared.flush_confirmed.store(true, Ordering::Release);
        g
    }

    #[doc(hidden)]
    pub fn push_live_tap_frame_for_test(&self, frame_480: [f32; RNNOISE_FRAME_SIZE]) {
        let mode = self.shared.current_mode();
        push_live_tap_frame(&self.shared, mode, frame_480);
    }

    /// Gate 2 Streaming Playback: push a streaming PCM chunk (e.g. 4-frame 24 kHz Mimi batch)
    /// through a persistent stateful 24→48 kHz resampler into the exclusive backpressured Converted queue.
    pub fn push_converted_pcm(
        &self,
        generation: u64,
        sample_rate: u32,
        samples: &[f32],
        is_final: bool,
    ) -> Result<(), AudioError> {
        let job_generation = self.validate_virtual_injection_gate(Some(generation))?;
        let cluster = self.render_cluster.as_ref().ok_or_else(|| {
            let msg = "Virtual render session is not active. Switch Virtual Cable to Converted mode first.".to_string();
            self.shared.telemetry.lock().unwrap().last_playback_error = Some(msg.clone());
            AudioError::DeviceNotFound(msg)
        })?;

        let mut samples_48k = Vec::with_capacity(
            ((samples.len() as f64 * CANONICAL_SAMPLE_RATE as f64) / sample_rate.max(1) as f64)
                .ceil() as usize
                + 512,
        );

        {
            let mut slot = self.shared.converted_stream_resampler.lock().unwrap();
            let needs_new = match slot.as_ref() {
                Some((g, sr, _)) => *g != job_generation || *sr != sample_rate,
                None => true,
            };
            if needs_new {
                let r = StreamingToCanonicalResampler::new(sample_rate)
                    .map_err(AudioError::Resampler)?;
                *slot = Some((job_generation, sample_rate, r));
            }
            if is_final {
                if let Some((_, _, mut r)) = slot.take() {
                    if !samples.is_empty() {
                        r.push(samples, &mut samples_48k)
                            .map_err(AudioError::Resampler)?;
                    }
                    r.finish(&mut samples_48k)
                        .map_err(AudioError::Resampler)?;
                }
            } else if let Some((_, _, ref mut r)) = slot.as_mut() {
                if !samples.is_empty() {
                    r.push(samples, &mut samples_48k)
                        .map_err(AudioError::Resampler)?;
                }
            }
        }

        if samples_48k.is_empty() {
            return Ok(());
        }

        // Re-check generation right before queueing
        let _ = self.validate_virtual_injection_gate(Some(generation))?;
        cluster
            .converted_tx
            .try_send(ConvertedJob {
                generation: job_generation,
                samples_48k,
            })
            .map_err(|e| {
                let msg = format!("Converted streaming queue busy/closed: {e}");
                self.shared.telemetry.lock().unwrap().last_playback_error = Some(msg.clone());
                AudioError::Wasapi(msg)
            })?;
        Ok(())
    }

    /// Validates whether a virtual injection is permitted for `expected_generation` under the
    /// daemon's current mode, generation, and flush-confirmation state.
    fn validate_virtual_injection_gate(
        &self,
        expected_generation: Option<u64>,
    ) -> Result<u64, AudioError> {
        let mode = self.shared.current_mode();
        if mode != OutputMode::Converted {
            let msg = format!(
                "Virtual cable is currently in {:?} mode. Switch Virtual Output Mode to 'Converted Accent' before routing converted speech (prevents dual-audio leak).",
                mode
            );
            self.shared.telemetry.lock().unwrap().last_playback_error = Some(msg.clone());
            return Err(AudioError::RoutingConflict(msg));
        }

        let current_gen = self.shared.current_generation();
        if !self.shared.flush_confirmed.load(Ordering::Acquire) {
            let applied = self.shared.applied_generation.load(Ordering::Acquire);
            let err = AudioError::FlushTimeout {
                expected: current_gen,
                applied,
            };
            self.shared.telemetry.lock().unwrap().last_playback_error = Some(err.to_string());
            return Err(err);
        }

        if self.render_cluster.is_some()
            && !self.shared.render_stream_healthy.load(Ordering::Acquire)
        {
            let err = AudioError::RendererUnhealthy {
                detail: "WASAPI render stream not started or recovering from stall/disconnect"
                    .into(),
            };
            self.shared.telemetry.lock().unwrap().last_playback_error = Some(err.to_string());
            return Err(err);
        }

        if let Some(expected) = expected_generation {
            if expected != current_gen {
                let err = AudioError::StaleGeneration {
                    expected,
                    current: current_gen,
                };
                self.shared.telemetry.lock().unwrap().last_playback_error = Some(err.to_string());
                return Err(err);
            }
        }

        Ok(expected_generation.unwrap_or(current_gen))
    }

    /// Injects a synthesized WAV file into the exclusive Virtual Mic queue (ONLY when daemon
    /// `OutputMode::Converted` owns a valid explicit virtual cable and generation matches) and/or
    /// local speaker monitor.
    pub fn inject_audio_file(
        &self,
        wav_path: &str,
        route_to_virtual: bool,
        preview_on_speakers: bool,
        expected_generation: Option<u64>,
    ) -> Result<(), AudioError> {
        if !route_to_virtual && preview_on_speakers {
            // Hands-free monitoring uses a separate local-only WAV even in Live Call.
            let monitor = self.shared.current_mode() == OutputMode::Converted
                && self.shared.live_tap_active.load(Ordering::Acquire)
                && !self.shared.live_tap_allow_when_muted.load(Ordering::Acquire);
            if !monitor {
                self.require_phrase_mode(false)?;
            }
        }
        let mut reader = hound::WavReader::open(wav_path)
            .map_err(|e| AudioError::Recorder(format!("Failed to open WAV {wav_path}: {e}")))?;
        let spec = reader.spec();
        let raw_samples: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => reader.samples::<f32>().filter_map(Result::ok).collect(),
            hound::SampleFormat::Int => {
                let scale = (1_i64 << (spec.bits_per_sample - 1)) as f32;
                reader
                    .samples::<i32>()
                    .filter_map(Result::ok)
                    .map(|v| v as f32 / scale)
                    .collect()
            }
        };
        if raw_samples.is_empty() {
            return Ok(());
        }

        let channels = spec.channels.max(1) as usize;
        let mono: Vec<f32> = if channels == 1 {
            raw_samples
        } else {
            raw_samples
                .chunks(channels)
                .map(|f| f.iter().copied().sum::<f32>() / channels as f32)
                .collect()
        };
        let sr = spec.sample_rate;

        if route_to_virtual {
            let job_generation = self.validate_virtual_injection_gate(expected_generation)?;

            let cluster = self.render_cluster.as_ref().ok_or_else(|| {
                let msg = "Virtual render session is not active. Select a Virtual Cable and switch to Converted mode first.".to_string();
                self.shared.telemetry.lock().unwrap().last_playback_error = Some(msg.clone());
                AudioError::DeviceNotFound(msg)
            })?;

            // Re-verify explicit virtual endpoint exists before queuing (never fall back to speakers!)
            virtual_render_device(&cluster.output_id).map_err(|e| {
                self.shared.telemetry.lock().unwrap().last_playback_error = Some(e.to_string());
                e
            })?;

            // Upsample to canonical 48 kHz using the flushed streaming resampler
            let mut resampler =
                StreamingToCanonicalResampler::new(sr).map_err(AudioError::Resampler)?;
            let mut samples_48k = Vec::with_capacity(
                ((mono.len() as f64 * CANONICAL_SAMPLE_RATE as f64) / sr as f64).ceil() as usize
                    + 512,
            );
            resampler
                .push(&mono, &mut samples_48k)
                .map_err(AudioError::Resampler)?;
            resampler
                .finish(&mut samples_48k)
                .map_err(AudioError::Resampler)?;

            // Final generation check immediately before enqueueing (closes resample window too)
            let _ = self.validate_virtual_injection_gate(expected_generation)?;

            cluster
                .converted_tx
                .try_send(ConvertedJob {
                    generation: job_generation,
                    samples_48k,
                })
                .map_err(|e| {
                    let msg = format!("Converted playback queue busy/closed: {e}");
                    self.shared.telemetry.lock().unwrap().last_playback_error = Some(msg.clone());
                    AudioError::Wasapi(msg)
                })?;

            self.shared.telemetry.lock().unwrap().last_playback_error = None;
        }

        if preview_on_speakers {
            let active_call_out = self
                .render_cluster
                .as_ref()
                .map(|c| c.output_id.clone())
                .or_else(|| self.shared.telemetry.lock().unwrap().active_output_id.clone());
            // Synchronously resolve & validate local listening endpoint BEFORE spawning playback so
            // Practice / Monitor / Replay NEVER route to a virtual cable (even if Windows default
            // speakers is set to CABLE Input!).
            let (validated_id, _validated_device) =
                resolve_local_preview_device(None, active_call_out.as_deref()).map_err(|e| {
                    self.shared.telemetry.lock().unwrap().last_playback_error = Some(e.to_string());
                    e
                })?;

            let shared_preview = Arc::clone(&self.shared);
            let s_clone = mono;
            thread::Builder::new()
                .name("accentflow-inject-preview".into())
                .spawn(move || {
                    let _ = wasapi::initialize_mta();
                    if let Err(err) = play_pcm_on_validated_local_endpoint(
                        &s_clone,
                        sr,
                        &validated_id,
                        active_call_out.as_deref(),
                    ) {
                        tracing::warn!("Local speaker preview failed: {err}");
                        if let Ok(mut t) = shared_preview.telemetry.lock() {
                            t.last_playback_error =
                                Some(format!("Local speaker preview failed: {err}"));
                        }
                    }
                })
                .map_err(|e| AudioError::Wasapi(format!("Failed to spawn speaker preview: {e}")))?;
        }

        Ok(())
    }

    /// Isolated render-only session. No physical microphone or DSP capture thread.
    pub fn cable_probe(output_id: &str) -> Result<Self, AudioError> {
        loopback_pair(&list_audio_devices(), Some(output_id))
            .map_err(|msg| AudioError::DeviceNotFound(msg.into()))?;
        let mut probe = Self::new();
        probe.shared.telemetry.lock().unwrap().status = EngineStatus::Running;
        probe.set_output_mode(OutputMode::Converted, Some(output_id.to_owned()))?;
        Ok(probe)
    }

    /// Explicit user-triggered local virtual cable check (`CABLE Input -> CABLE Output`):
    /// Plays a short 440 Hz tone through the live `OutputMode::Converted` render path (never speakers)
    /// while capturing `CABLE Output`, proving locally whether audio traverses VB-Cable.
    pub fn test_virtual_cable_loopback(
        &mut self,
        output_id: Option<String>,
    ) -> Result<VirtualCableLoopbackResult, AudioError> {
        let tel = self.get_telemetry();
        if tel.output_mode == OutputMode::Enhanced || tel.phrase_capturing
            || tel.converted_playback_active || self.shared.live_tap_active.load(Ordering::Acquire)
        {
            return Err(AudioError::RoutingConflict(
                "Stop active audio and mute Enhanced mic before testing the cable.".into(),
            ));
        }
        let devs = list_audio_devices();
        let (cable_in, cable_out) = loopback_pair(&devs, output_id.as_deref())
            .map_err(|msg| AudioError::DeviceNotFound(msg.into()))?;
        // Never borrow or reconfigure the user's session. Drop closes this
        // independent renderer on every exit path, including failed setup.
        let probe = Self::cable_probe(&cable_in.id)?;

        let cap_stop = Arc::new(AtomicBool::new(false));
        let cap_buf = Arc::new(Mutex::new(Vec::<f32>::new()));
        let cap_sr = Arc::new(Mutex::new(CANONICAL_SAMPLE_RATE));
        let cap_err = Arc::new(Mutex::new(Option::<String>::None));

        let cap_handle = {
            let id = cable_out.id.clone();
            let stop_c = Arc::clone(&cap_stop);
            let buf_c = Arc::clone(&cap_buf);
            let sr_c = Arc::clone(&cap_sr);
            let err_c = Arc::clone(&cap_err);
            thread::Builder::new()
                .name("accentflow-vbcable-test-cap".into())
                .spawn(move || {
                    if let Err(e) = capture_loopback_endpoint(&id, &stop_c, &buf_c, &sr_c) {
                        *err_c.lock().unwrap() = Some(e.to_string());
                    }
                })
                .map_err(|e| AudioError::Wasapi(e.to_string()))?
        };

        thread::sleep(Duration::from_millis(120));

        // Synthesize a 0.55 s 440 Hz test tone @ 24 kHz (same rate as Pocket TTS)
        let sr_in = 24_000u32;
        let n = (sr_in as f32 * 0.55) as usize;
        let mut tone = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr_in as f32;
            let env = if i < 240 {
                i as f32 / 240.0
            } else if i + 240 > n {
                (n - i) as f32 / 240.0
            } else {
                1.0
            };
            tone.push(0.45 * env * (2.0 * std::f32::consts::PI * 440.0 * t).sin());
        }

        let gen = probe.shared.current_generation();
        let push_res = probe.push_converted_pcm(gen, sr_in, &tone, true);
        thread::sleep(Duration::from_millis(820));

        cap_stop.store(true, Ordering::Release);
        cap_handle.join().map_err(|_| AudioError::Wasapi("Cable capture stopped unexpectedly".into()))?;
        let tel_after = probe.get_telemetry();
        push_res?;
        if let Some(err) = cap_err.lock().unwrap().take() {
            return Err(AudioError::Wasapi(format!(
                "Failed to capture from '{}': {err}",
                cable_out.name
            )));
        }

        let captured = cap_buf.lock().unwrap().clone();
        let sr_out = *cap_sr.lock().unwrap();
        let peak_amplitude = captured.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        let tone_amplitude = goertzel_amplitude(&captured, sr_out, 440.0);
        let passed = captured.len() >= sr_out as usize * 3 / 4
            && peak_amplitude > 0.12 && tone_amplitude > 0.06
            && tel_after.render_stream_healthy && tel_after.render_frames_submitted > 0;

        let detail = if passed {
            format!(
                "Local VB-Cable loopback PASSED (peak {:.2}, 440 Hz {:.2}). Next, select '{}' as your Input Device in Discord/Zoom and run Discord's Mic Test.",
                peak_amplitude, tone_amplitude, cable_out.name
            )
        } else {
            format!(
                "Local VB-Cable loopback did NOT detect the 440 Hz tone on '{}' (peak {:.3}, 440 Hz {:.3}, stream_healthy={}). Check that CABLE Input/Output are enabled, unmuted in Windows Sound Settings, and reboot if VB-Cable was just installed.",
                cable_out.name, peak_amplitude, tone_amplitude, tel_after.render_stream_healthy
            )
        };

        Ok(VirtualCableLoopbackResult {
            passed,
            cable_in_name: cable_in.name.clone(),
            cable_out_name: cable_out.name.clone(),
            peak_amplitude,
            tone_amplitude,
            render_stream_healthy: tel_after.render_stream_healthy,
            render_frames_submitted: tel_after.render_frames_submitted,
            detail,
        })
    }
}

fn goertzel_amplitude(samples: &[f32], sr: u32, target_hz: f32) -> f32 {
    let n = samples.len() as f32;
    if n < 1.0 {
        return 0.0;
    }
    let mut re = 0.0_f32;
    let mut im = 0.0_f32;
    for (i, &s) in samples.iter().enumerate() {
        let angle = 2.0 * std::f32::consts::PI * target_hz * (i as f32) / (sr as f32);
        re += s * angle.cos();
        im -= s * angle.sin();
    }
    (re * re + im * im).sqrt() * (2.0 / n)
}

fn capture_loopback_endpoint(
    capture_id: &str,
    stop: &AtomicBool,
    out_buf: &Mutex<Vec<f32>>,
    out_sr: &Mutex<u32>,
) -> Result<(), AudioError> {
    let _ = wasapi::initialize_mta();
    let dev = find_explicit_device(&Direction::Capture, capture_id)?;
    let mut client = dev
        .get_iaudioclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let fmt = client
        .get_mixformat()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let sr = fmt.get_samplespersec();
    *out_sr.lock().unwrap() = sr;
    let ch = fmt.get_nchannels() as usize;
    let block_align = fmt.get_blockalign() as usize;
    let is_float = fmt.get_subformat().ok() == Some(SampleType::Float);
    let bps = (fmt.get_bitspersample() / 8).max(1) as usize;
    let (def_period, _) = client
        .get_periods()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    client
        .initialize_client(&fmt, def_period, &Direction::Capture, &ShareMode::Shared, false)
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let ev = client
        .set_get_eventhandle()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let cap = client
        .get_audiocaptureclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    client
        .start_stream()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let mut raw = VecDeque::<u8>::with_capacity(block_align * 1024);
    while !stop.load(Ordering::Acquire) {
        let _ = ev.wait_for_event(40);
        cap.read_from_device_to_deque(&mut raw).map_err(|e| AudioError::Wasapi(e.to_string()))?;
        let mut mono_batch = Vec::new();
        while raw.len() >= block_align {
            let mut sum = 0.0_f32;
            for c in 0..ch {
                let s = decode_sample(&mut raw, bps, is_float);
                if c < 2 {
                    sum += s;
                }
            }
            mono_batch.push(sum / ch.min(2).max(1) as f32);
        }
        if !mono_batch.is_empty() {
            out_buf.lock().unwrap().extend_from_slice(&mono_batch);
        }
    }
    let _ = client.stop_stream();
    Ok(())
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

fn virtual_render_device(id: &str) -> Result<Device, AudioError> {
    let device = find_explicit_device(&Direction::Render, id)?;
    let name = device.get_friendlyname().map_err(|e| AudioError::Wasapi(e.to_string()))?;
    if !is_virtual_cable_name(&name) {
        return Err(AudioError::RoutingConflict(
            "Select a virtual microphone output instead of speakers or headphones.".into(),
        ));
    }
    Ok(device)
}

/// Strict explicit device lookup used for ALL virtual microphone routing.
/// NEVER falls back to the system default endpoint.
fn find_explicit_device(direction: &Direction, target_id: &str) -> Result<Device, AudioError> {
    if target_id.trim().is_empty() {
        return Err(AudioError::DeviceNotFound(
            "Empty virtual output device ID".into(),
        ));
    }
    let col = DeviceCollection::new(direction).map_err(|e| AudioError::Wasapi(e.to_string()))?;
    for dev in (&col).into_iter().flatten() {
        if dev.get_id().ok().as_deref() == Some(target_id) {
            return Ok(dev);
        }
    }
    Err(AudioError::DeviceNotFound(format!(
        "Device '{target_id}' is missing or disconnected (refusing fallback to default speakers)"
    )))
}

/// Pure endpoint safety check for ALL local speaker/headphone monitoring, replay, and mic-test paths.
/// Prevents Practice mode or local monitoring from accidentally opening a Virtual Cable (e.g. when
/// VB-Cable's installer set `CABLE Input` as the Windows Default Playback device) and prevents
/// doubling audio onto the active virtual call destination.
pub fn validate_local_preview_endpoint(
    endpoint_id: &str,
    endpoint_name: &str,
    active_call_output_id: Option<&str>,
) -> Result<(), AudioError> {
    if endpoint_id.trim().is_empty() {
        return Err(AudioError::DeviceNotFound(
            "Local preview audio device ID is empty".into(),
        ));
    }
    if active_call_output_id
        .filter(|id| !id.trim().is_empty())
        .is_some_and(|call_id| call_id == endpoint_id)
    {
        return Err(AudioError::RoutingConflict(format!(
            "Local speaker preview device '{endpoint_name}' is the same endpoint as your Virtual Microphone call cable. Change Windows Default Playback to physical headphones/speakers so private preview cannot leak into calls."
        )));
    }
    if is_virtual_cable_name(endpoint_name) {
        return Err(AudioError::RoutingConflict(format!(
            "Refusing local speaker preview on virtual audio device '{endpoint_name}'. Switch Windows Default Playback to your physical headphones or speakers."
        )));
    }
    Ok(())
}

/// Resolves the requested (or default) local listening render endpoint, verifies it is NOT a
/// virtual cable or the active call destination, and returns `(validated_id, device)`.
fn resolve_local_preview_device(
    requested_id: Option<&str>,
    active_call_output_id: Option<&str>,
) -> Result<(String, Device), AudioError> {
    let device = find_default_or_explicit_device(&Direction::Render, requested_id)?;
    let id = device
        .get_id()
        .map_err(|e| AudioError::Wasapi(format!("Could not read preview device ID: {e}")))?;
    let name = device.get_friendlyname().unwrap_or_else(|_| id.clone());
    validate_local_preview_endpoint(&id, &name, active_call_output_id)?;
    Ok((id, device))
}

/// Device lookup for capture microphone or local headphone/speaker preview where system default is valid.
fn find_default_or_explicit_device(
    direction: &Direction,
    id: Option<&str>,
) -> Result<Device, AudioError> {
    if let Some(target_id) = id.filter(|s| !s.trim().is_empty()) {
        return find_explicit_device(direction, target_id);
    }
    get_default_device(direction).map_err(|e| AudioError::Wasapi(e.to_string()))
}

fn wav_writer_loop(
    mut rec: StudioWavRecorder,
    rx: mpsc::Receiver<[f32; RNNOISE_FRAME_SIZE]>,
    shared: Arc<SharedState>,
) -> Result<(), String> {
    let mut frames_written: u64 = 0;
    while let Ok(frame) = rx.recv() {
        if let Err(e) = rec.write_samples(&frame) {
            let msg = format!("WAV disk write failed: {e}");
            if let Ok(mut t) = shared.telemetry.lock() {
                t.recording_error = Some(msg.clone());
            }
            return Err(msg);
        }
        frames_written += 1;
        shared
            .recording_frames_written
            .store(frames_written, Ordering::Relaxed);
    }
    rec.finalize().map_err(|e| format!("WAV finalize failed: {e}"))
}

fn converted_feeder_loop(
    shared: Arc<SharedState>,
    stop: Arc<AtomicBool>,
    rx: mpsc::Receiver<ConvertedJob>,
    mut conv_prod: ringbuf::HeapProd<f32>,
) {
    while !stop.load(Ordering::Relaxed) {
        let job = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(j) => j,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };

        if job.generation != shared.current_generation()
            || shared.current_mode() != OutputMode::Converted
        {
            continue;
        }

        shared.converted_expected.store(true, Ordering::Release);
        *shared.render_last_turn_peak.lock().unwrap() = 0.0;
        let mut cursor = 0usize;
        while cursor < job.samples_48k.len() && !stop.load(Ordering::Relaxed) {
            if job.generation != shared.current_generation()
                || shared.current_mode() != OutputMode::Converted
            {
                break;
            }
            let end = (cursor + RNNOISE_FRAME_SIZE).min(job.samples_48k.len());
            let pushed = conv_prod.push_slice(&job.samples_48k[cursor..end]);
            if pushed > 0 {
                cursor += pushed;
            } else {
                // Explicit backpressure: wait for the render thread to drain the ring without dropping samples
                thread::sleep(Duration::from_millis(2));
            }
        }
        shared.converted_expected.store(false, Ordering::Release);
    }
    shared.converted_expected.store(false, Ordering::Release);
}

fn capture_dsp_loop(
    shared: Arc<SharedState>,
    stop: Arc<AtomicBool>,
    input_id: Option<String>,
    enhanced_prod_slot: Arc<Mutex<Option<ringbuf::HeapProd<f32>>>>,
) {
    let _ = wasapi::initialize_mta();
    let mut dsp = BroadcastDspChain::new(shared.dsp_config.lock().unwrap().clone());

    while !stop.load(Ordering::Relaxed) {
        let _mmcss = MmcssGuard::enter_pro_audio();

        if let Err(err) = run_capture_session(
            &shared,
            &stop,
            input_id.as_deref(),
            &mut dsp,
            &enhanced_prod_slot,
        ) {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            tracing::warn!("WASAPI capture interrupted ({err}); entering hot-plug recovery");
            {
                let mut t = shared.telemetry.lock().unwrap();
                t.status = EngineStatus::RecoveringHotPlug;
                t.last_error = Some(err.to_string());
            }
            drop(_mmcss);
            thread::sleep(Duration::from_millis(400));
        }
    }
}

fn run_capture_session(
    shared: &Arc<SharedState>,
    stop: &Arc<AtomicBool>,
    input_id: Option<&str>,
    dsp: &mut BroadcastDspChain,
    enhanced_prod_slot: &Arc<Mutex<Option<ringbuf::HeapProd<f32>>>>,
) -> Result<(), AudioError> {
    let device = find_default_or_explicit_device(&Direction::Capture, input_id)?;
    let mut audio_client = device
        .get_iaudioclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let mix_format = audio_client
        .get_mixformat()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let native_sr = mix_format.get_samplespersec();
    let channels = mix_format.get_nchannels() as usize;
    let block_align = mix_format.get_blockalign() as usize;
    let is_float = mix_format.get_subformat().ok() == Some(SampleType::Float);
    let bits_per_sample = mix_format.get_bitspersample();

    let (def_period, _min_period) = audio_client
        .get_periods()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    audio_client
        .initialize_client(
            &mix_format,
            def_period,
            &Direction::Capture,
            &ShareMode::Shared,
            false,
        )
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let event_handle = audio_client
        .set_get_eventhandle()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let capture_client = audio_client
        .get_audiocaptureclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let capture_latency_ms = (def_period as f32 / 10_000.0).max(10.0);

    let input_resampler_active = native_sr != CANONICAL_SAMPLE_RATE;
    let resampler_chunk_in = ((native_sr as f64 * 0.010).round() as usize).max(64);
    let mut input_resampler = if input_resampler_active {
        let sinc_params = SincInterpolationParameters {
            sinc_len: 64,
            f_cutoff: 0.92,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };
        let ratio = CANONICAL_SAMPLE_RATE as f64 / native_sr as f64;
        Some(
            SincFixedIn::<f32>::new(ratio, 1.05, sinc_params, resampler_chunk_in, 1)
                .map_err(|e| AudioError::Resampler(e.to_string()))?,
        )
    } else {
        None
    };

    {
        let mut t = shared.telemetry.lock().unwrap();
        t.status = EngineStatus::Running;
        t.last_error = None;
        t.capture_sample_rate = native_sr;
        t.input_resampler_active = input_resampler_active;
        t.wasapi_capture_latency_ms = capture_latency_ms;
    }

    audio_client
        .start_stream()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let mut raw_bytes: VecDeque<u8> = VecDeque::with_capacity(block_align * 2048);
    let mut native_mono_fifo: VecDeque<f32> = VecDeque::with_capacity(4096);
    let mut canonical_48k_fifo: VecDeque<f32> = VecDeque::with_capacity(4096);
    let mut frame_480 = [0.0_f32; RNNOISE_FRAME_SIZE];
    let mut resamp_in_buf = vec![vec![0.0_f32; resampler_chunk_in]];
    let mut last_telemetry_push = Instant::now();

    while !stop.load(Ordering::Relaxed) {
        if event_handle.wait_for_event(250).is_err() {
            continue;
        }

        let _info = capture_client
            .read_from_device_to_deque(&mut raw_bytes)
            .map_err(|e| AudioError::Wasapi(e.to_string()))?;

        while raw_bytes.len() >= block_align {
            let mut sum = 0.0_f32;
            let bytes_per_sample = (bits_per_sample / 8).max(1) as usize;
            for ch in 0..channels {
                let sample = decode_sample(&mut raw_bytes, bytes_per_sample, is_float);
                if ch < 2 {
                    sum += sample;
                }
            }
            let mono = sum / (channels.min(2).max(1) as f32);
            if input_resampler_active {
                native_mono_fifo.push_back(mono);
            } else {
                canonical_48k_fifo.push_back(mono);
            }
        }

        if let Some(ref mut resampler) = input_resampler {
            while native_mono_fifo.len() >= resampler_chunk_in {
                for i in 0..resampler_chunk_in {
                    resamp_in_buf[0][i] = native_mono_fifo.pop_front().unwrap_or(0.0);
                }
                if let Ok(out) = resampler.process(&resamp_in_buf, None) {
                    if let Some(ch0) = out.first() {
                        for &s in ch0 {
                            canonical_48k_fifo.push_back(s);
                        }
                    }
                }
            }
        }

        if let Ok(cfg) = shared.dsp_config.try_lock() {
            dsp.update_config(cfg.clone());
        }

        while canonical_48k_fifo.len() >= RNNOISE_FRAME_SIZE {
            for s in &mut frame_480 {
                *s = canonical_48k_fifo.pop_front().unwrap_or(0.0);
            }

            let metrics = dsp.process_frame_480(&mut frame_480);

            // ONLY push cleaned microphone frames to the Enhanced SPSC ring when OutputMode::Enhanced
            // is the exclusive owner of the virtual cable!
            let current_mode = shared.current_mode();
            if current_mode == OutputMode::Enhanced {
                if let Ok(mut guard) = enhanced_prod_slot.try_lock() {
                    if let Some(ref mut ring_prod) = *guard {
                        let pushed = ring_prod.push_slice(&frame_480);
                        if pushed < RNNOISE_FRAME_SIZE {
                            if let Ok(mut t) = shared.telemetry.try_lock() {
                                t.xrun_count += 1;
                            }
                        }
                    }
                }
            }

            // Offload Studio WAV writes to bounded writer thread (zero disk I/O in RT DSP loop!)
            if let Ok(tx_guard) = shared.wav_tx.try_lock() {
                if let Some(ref tx) = *tx_guard {
                    match tx.try_send(frame_480) {
                        Ok(()) => {}
                        Err(TrySendError::Full(_)) => {
                            shared
                                .recording_dropped_frames
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        Err(TrySendError::Disconnected(_)) => {}
                    }
                }
            }

            // Capture Live Phrase Push-to-Talk speech into preallocated 15 s buffer
            let mut phrase_secs_opt: Option<(f32, bool)> = None;
            if let Ok(mut phrase_guard) = shared.phrase_capture.try_lock() {
                if let Some(ref mut buf) = *phrase_guard {
                    let remaining = MAX_PHRASE_CAPTURE_SAMPLES.saturating_sub(buf.len());
                    let take = remaining.min(RNNOISE_FRAME_SIZE);
                    if take > 0 {
                        buf.extend_from_slice(&frame_480[..take]);
                    }
                    let secs = buf.len() as f32 / CANONICAL_SAMPLE_RATE as f32;
                    let capped = buf.len() >= MAX_PHRASE_CAPTURE_SAMPLES;
                    phrase_secs_opt = Some((secs, capped));
                }
            }

            // Tap cleaned 48 kHz frames for Gate 2 Hands-Free Live Streaming Mode:
            push_live_tap_frame(shared, current_mode, frame_480);

            // Capture 5-second Mic Test clip if active
            let mut completed_test: Option<(Vec<f32>, Option<String>)> = None;
            let mut test_progress: Option<f32> = None;
            if let Ok(mut test_guard) = shared.mic_test_capture.try_lock() {
                if let Some(ref mut buf) = *test_guard {
                    let remaining = buf.target_samples.saturating_sub(buf.samples.len());
                    let take = remaining.min(RNNOISE_FRAME_SIZE);
                    buf.samples.extend_from_slice(&frame_480[..take]);
                    test_progress =
                        Some((buf.samples.len() as f32 / buf.target_samples as f32).min(1.0));
                    if buf.samples.len() >= buf.target_samples {
                        let finished = test_guard.take().unwrap();
                        completed_test = Some((finished.samples, finished.playback_device_id));
                    }
                }
            }

            if let Some((samples, playback_id)) = completed_test {
                *shared.last_mic_test_audio.lock().unwrap() = samples.clone();
                spawn_test_playback(Arc::clone(shared), samples, playback_id);
            }

            if last_telemetry_push.elapsed() >= Duration::from_millis(33) {
                last_telemetry_push = Instant::now();
                if let Ok(mut t) = shared.telemetry.try_lock() {
                    t.input_rms_db = metrics.input_rms_db;
                    t.output_rms_db = metrics.output_rms_db;
                    t.output_peak_db = metrics.output_peak_db;
                    t.vad_probability = metrics.vad_probability;
                    t.gate_open = metrics.gate_open;
                    t.gain_reduction_db = metrics.gain_reduction_db;
                    t.waveform = dsp.waveform_snapshot();

                    // Estimated local DSP + WASAPI buffer latency budget (not an acoustic loopback measurement)
                    let rnnoise_ms = if dsp.config().rnnoise_enabled {
                        17.5
                    } else {
                        0.0
                    };
                    let input_resamp_ms = if input_resampler_active { 2.0 } else { 0.0 };
                    let base_local =
                        4.0 + capture_latency_ms.max(10.0) + rnnoise_ms + input_resamp_ms;
                    t.estimated_local_latency_ms = if current_mode == OutputMode::Enhanced {
                        base_local + 15.5 + t.wasapi_render_latency_ms.max(10.0)
                    } else {
                        base_local
                    };

                    let written = shared.recording_frames_written.load(Ordering::Relaxed);
                    if t.is_recording {
                        t.recording_seconds =
                            (written * RNNOISE_FRAME_SIZE as u64) as f32 / CANONICAL_SAMPLE_RATE as f32;
                        t.recording_dropped_frames =
                            shared.recording_dropped_frames.load(Ordering::Relaxed);
                    }
                    if let Some((secs, capped)) = phrase_secs_opt {
                        t.phrase_capturing = true;
                        t.phrase_capture_seconds = secs;
                        t.phrase_capture_capped = capped;
                    }
                    if let Some(prog) = test_progress {
                        t.mic_test_progress = prog;
                    }
                }
            }
        }
    }

    let _ = audio_client.stop_stream();
    Ok(())
}

/// Exclusive Virtual Microphone Render Thread backed by `ExclusiveOutputMixer`.
/// Never falls back to default speakers if the selected virtual cable disappears.
fn virtual_render_loop(
    shared: Arc<SharedState>,
    stop: Arc<AtomicBool>,
    output_id: String,
    mut enh_cons: ringbuf::HeapCons<f32>,
    mut conv_cons: ringbuf::HeapCons<f32>,
) {
    let _ = wasapi::initialize_mta();

    while !stop.load(Ordering::Relaxed) {
        let _mmcss = MmcssGuard::enter_pro_audio();
        if let Err(err) = run_render_session(
            &shared,
            &stop,
            &output_id,
            &mut enh_cons,
            &mut conv_cons,
        ) {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            tracing::warn!("WASAPI virtual render lost ({err}); flushing & reporting error");
            shared.render_stream_healthy.store(false, Ordering::Release);
            // Advance generation on device loss so stale queued converted audio cannot replay on reconnect;
            // still acknowledge software queue invalidation immediately so Mute/Stop never hang while disconnected.
            let lost_gen = shared.advance_generation(shared.current_mode(), false);
            shared.applied_generation.store(lost_gen, Ordering::Release);
            shared.flush_confirmed.store(true, Ordering::Release);
            {
                let mut t = shared.telemetry.lock().unwrap();
                t.last_playback_error = Some(format!(
                    "Virtual cable render interrupted ({err}). Audio paused — refusing speaker fallback."
                ));
                t.converted_playback_active = false;
                t.render_stream_healthy = false;
            }
            drop(_mmcss);
            thread::sleep(Duration::from_millis(500));
        }
    }
}

fn run_render_session(
    shared: &Arc<SharedState>,
    stop: &Arc<AtomicBool>,
    output_id: &str,
    enh_cons: &mut ringbuf::HeapCons<f32>,
    conv_cons: &mut ringbuf::HeapCons<f32>,
) -> Result<(), AudioError> {
    shared.render_stream_healthy.store(false, Ordering::Release);
    shared.render_frames_submitted.store(0, Ordering::Relaxed);
    shared.render_event_timeouts.store(0, Ordering::Relaxed);
    *shared.render_last_turn_peak.lock().unwrap() = 0.0;

    // STRICT explicit lookup — NEVER fall back to default speakers!
    let device = virtual_render_device(output_id)?;
    let mut audio_client = device
        .get_iaudioclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let mix_format = audio_client
        .get_mixformat()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let render_sr = mix_format.get_samplespersec();
    let channels = mix_format.get_nchannels() as usize;
    let is_float = mix_format.get_subformat().ok() == Some(SampleType::Float);
    let bits_per_sample = mix_format.get_bitspersample();
    let (def_period, _) = audio_client
        .get_periods()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    audio_client
        .initialize_client(
            &mix_format,
            def_period,
            &Direction::Render,
            &ShareMode::Shared,
            false,
        )
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let event_handle = audio_client
        .set_get_eventhandle()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let render_client = audio_client
        .get_audiorenderclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let buffer_frames = audio_client
        .get_bufferframecount()
        .map_err(|e| AudioError::Wasapi(e.to_string()))? as usize;

    let render_latency_ms = (def_period as f32 / 10_000.0).max(10.0);
    let bytes_per_sample = (bits_per_sample / 8).max(1) as usize;
    let period_ms = ((def_period as u64) / 10_000).clamp(10, 25);
    // Pace event wait to device period (2x period, 20–50 ms) so timeout fallback never starves a 10 ms buffer.
    let event_wait_ms = (period_ms * 2).clamp(20, 50) as u32;
    const MAX_CONSECUTIVE_STALLED_WAITS: u32 = 25;

    let mut mixer = ExclusiveOutputMixer::new(render_sr).map_err(AudioError::Resampler)?;
    let init_mode = shared.current_mode();
    let init_gen = shared.current_generation();
    mixer.flush_all(enh_cons, conv_cons, init_mode, init_gen);

    // Pre-fill the WASAPI render buffer with silence BEFORE `start_stream()` (per Microsoft
    // IAudioClient::Start guidance) to prevent startup glitches and initial VB-Cable stalls.
    let mut prefill_silence = VecDeque::from(vec![0u8; buffer_frames * channels * bytes_per_sample]);
    render_client
        .write_to_device_from_deque(buffer_frames, &mut prefill_silence, None)
        .map_err(|e| AudioError::Wasapi(format!("initial prefill write failed: {e}")))?;

    audio_client
        .start_stream()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    // Publish initial flush acknowledgement & stream health ONLY AFTER prefill + start_stream succeed!
    shared
        .applied_generation
        .store(mixer.applied_generation(), Ordering::Release);
    shared.flush_confirmed.store(true, Ordering::Release);
    shared.render_stream_healthy.store(true, Ordering::Release);
    shared
        .render_frames_submitted
        .fetch_add(buffer_frames as u64, Ordering::Relaxed);
    {
        let mut t = shared.telemetry.lock().unwrap();
        t.render_sample_rate = render_sr;
        t.wasapi_render_latency_ms = render_latency_ms;
        t.last_playback_error = None;
        t.render_stream_healthy = true;
    }

    let mut rendered_mono: Vec<f32> = Vec::with_capacity(buffer_frames.max(1024));
    let mut render_bytes: Vec<u8> = Vec::with_capacity(buffer_frames * channels * 4);
    let mut consecutive_stalled_waits: u32 = 0;

    while !stop.load(Ordering::Relaxed) {
        let timed_out = event_handle.wait_for_event(event_wait_ms).is_err();
        if timed_out {
            shared.render_event_timeouts.fetch_add(1, Ordering::Relaxed);
            // Acknowledge software queue flush immediately even if the event timed out,
            // then fall through to a real `get_current_padding()` check rather than skipping writes!
            let mode = shared.current_mode();
            let gen = shared.current_generation();
            if gen != mixer.applied_generation() {
                mixer.flush_all(enh_cons, conv_cons, mode, gen);
                shared.applied_generation.store(gen, Ordering::Release);
                shared.flush_confirmed.store(true, Ordering::Release);
            }
        }

        // Propagate padding query errors directly into stream recovery (never hide with unwrap_or(0)!)
        let padding = audio_client
            .get_current_padding()
            .map_err(|e| AudioError::Wasapi(format!("get_current_padding failed: {e}")))?
            as usize;
        let frames_needed = buffer_frames.saturating_sub(padding);
        if frames_needed == 0 {
            if timed_out {
                consecutive_stalled_waits += 1;
                if consecutive_stalled_waits >= MAX_CONSECUTIVE_STALLED_WAITS {
                    shared.render_stream_healthy.store(false, Ordering::Release);
                    let _ = audio_client.stop_stream();
                    return Err(AudioError::Wasapi(format!(
                        "WASAPI render stalled: zero buffer progress across {consecutive_stalled_waits} consecutive period waits"
                    )));
                }
            }
            continue;
        }

        let mode = shared.current_mode();
        let gen = shared.current_generation();
        let conv_expected = shared.converted_expected.load(Ordering::Acquire);

        let step = mixer.render_frames(
            mode,
            gen,
            conv_expected,
            enh_cons,
            conv_cons,
            frames_needed,
            &mut rendered_mono,
        );

        render_bytes.clear();
        let mut step_peak = 0.0_f32;
        for &s in &rendered_mono {
            let abs_s = s.abs();
            if abs_s > step_peak {
                step_peak = abs_s;
            }
            for _ in 0..channels {
                encode_sample(&mut render_bytes, s, bytes_per_sample, is_float);
            }
        }

        let mut deque: VecDeque<u8> = render_bytes.iter().copied().collect();
        render_client
            .write_to_device_from_deque(frames_needed, &mut deque, None)
            .map_err(|e| {
                shared.render_stream_healthy.store(false, Ordering::Release);
                AudioError::Wasapi(format!("write_to_device_from_deque failed: {e}"))
            })?;

        // Only update health, write progress, and playback telemetry AFTER device write succeeds!
        consecutive_stalled_waits = 0;
        shared.render_stream_healthy.store(true, Ordering::Release);
        shared
            .render_frames_submitted
            .fetch_add(frames_needed as u64, Ordering::Relaxed);
        if mode == OutputMode::Converted && step_peak > 0.0 {
            if let Ok(mut peak_guard) = shared.render_last_turn_peak.try_lock() {
                if step_peak > *peak_guard {
                    *peak_guard = step_peak;
                }
            }
        }
        shared
            .applied_generation
            .store(mixer.applied_generation(), Ordering::Release);
        if mixer.applied_generation() >= gen {
            shared.flush_confirmed.store(true, Ordering::Release);
        }

        if let Ok(mut t) = shared.telemetry.try_lock() {
            t.ringbuf_fill_ms = step.ringbuf_fill_ms;
            t.asrc_ppm_offset = step.asrc_ppm_offset;
            t.xrun_count += step.xruns_added;
            t.converted_playback_active = step.converted_active;
            t.render_stream_healthy = true;
        }
    }

    shared.render_stream_healthy.store(false, Ordering::Release);
    let _ = audio_client.stop_stream();
    Ok(())
}

/// Plays back the recorded 5-second processed mic test clip cleanly to headphones/speakers.
fn spawn_test_playback(
    shared: Arc<SharedState>,
    samples_48k: Vec<f32>,
    playback_device_id: Option<String>,
) {
    thread::Builder::new()
        .name("accentflow-test-playback".into())
        .spawn(move || {
            let _ = wasapi::initialize_mta();
            {
                let mut t = shared.telemetry.lock().unwrap();
                t.mic_test_phase = MicTestPhase::PlayingBack;
                t.mic_test_progress = 0.0;
            }

            let res = play_samples_once(&shared, &samples_48k, playback_device_id.as_deref());
            let mut t = shared.telemetry.lock().unwrap();
            if let Err(err) = res {
                t.last_error = Some(format!("Mic test playback failed: {err}"));
            }
            t.mic_test_phase = MicTestPhase::Ready;
            t.mic_test_progress = 1.0;
        })
        .ok();
}

fn play_samples_once(
    shared: &Arc<SharedState>,
    samples_48k: &[f32],
    playback_device_id: Option<&str>,
) -> Result<(), AudioError> {
    let active_call_out = shared.telemetry.lock().unwrap().active_output_id.clone();
    let (_id, device) =
        resolve_local_preview_device(playback_device_id, active_call_out.as_deref())?;
    let mut audio_client = device
        .get_iaudioclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let wave_format = WaveFormat::new(
        32,
        32,
        &SampleType::Float,
        CANONICAL_SAMPLE_RATE as usize,
        1,
        None,
    );
    let (def_period, _) = audio_client
        .get_periods()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    audio_client
        .initialize_client(
            &wave_format,
            def_period,
            &Direction::Render,
            &ShareMode::Shared,
            true,
        )
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let event_handle = audio_client
        .set_get_eventhandle()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let render_client = audio_client
        .get_audiorenderclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let buffer_frames = audio_client
        .get_bufferframecount()
        .map_err(|e| AudioError::Wasapi(e.to_string()))? as usize;

    audio_client
        .start_stream()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let mut cursor = 0usize;
    let total = samples_48k.len().max(1);
    while cursor < samples_48k.len() {
        let _ = event_handle.wait_for_event(200);
        let padding = audio_client.get_current_padding().unwrap_or(0) as usize;
        let avail = buffer_frames.saturating_sub(padding);
        if avail == 0 {
            continue;
        }
        let chunk = avail.min(samples_48k.len() - cursor);
        let mut bytes = VecDeque::with_capacity(chunk * 4);
        for &s in &samples_48k[cursor..cursor + chunk] {
            for b in s.clamp(-1.0, 1.0).to_le_bytes() {
                bytes.push_back(b);
            }
        }
        render_client
            .write_to_device_from_deque(chunk, &mut bytes, None)
            .map_err(|e| AudioError::Wasapi(e.to_string()))?;
        cursor += chunk;

        if let Ok(mut t) = shared.telemetry.try_lock() {
            t.mic_test_progress = (cursor as f32 / total as f32).min(1.0);
        }
    }

    thread::sleep(Duration::from_millis(120));
    let _ = audio_client.stop_stream();
    Ok(())
}

/// Local speaker/headphone monitor preview ONLY (explicitly validated against virtual cables).
fn play_pcm_on_validated_local_endpoint(
    samples: &[f32],
    sample_rate: u32,
    validated_device_id: &str,
    active_call_output_id: Option<&str>,
) -> Result<(), AudioError> {
    let (_id, device) =
        resolve_local_preview_device(Some(validated_device_id), active_call_output_id)?;
    let mut audio_client = device
        .get_iaudioclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let wave_format = WaveFormat::new(32, 32, &SampleType::Float, sample_rate as usize, 1, None);
    let (def_period, _) = audio_client
        .get_periods()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    audio_client
        .initialize_client(
            &wave_format,
            def_period,
            &Direction::Render,
            &ShareMode::Shared,
            true,
        )
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let event_handle = audio_client
        .set_get_eventhandle()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let render_client = audio_client
        .get_audiorenderclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    let buffer_frames = audio_client
        .get_bufferframecount()
        .map_err(|e| AudioError::Wasapi(e.to_string()))? as usize;

    audio_client
        .start_stream()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let mut cursor = 0usize;
    while cursor < samples.len() {
        let _ = event_handle.wait_for_event(200);
        let padding = audio_client.get_current_padding().unwrap_or(0) as usize;
        let avail = buffer_frames.saturating_sub(padding);
        if avail == 0 {
            continue;
        }
        let chunk = avail.min(samples.len() - cursor);
        let mut bytes = VecDeque::with_capacity(chunk * 4);
        for &s in &samples[cursor..cursor + chunk] {
            for b in s.clamp(-1.0, 1.0).to_le_bytes() {
                bytes.push_back(b);
            }
        }
        render_client
            .write_to_device_from_deque(chunk, &mut bytes, None)
            .map_err(|e| AudioError::Wasapi(e.to_string()))?;
        cursor += chunk;
    }

    thread::sleep(Duration::from_millis(120));
    let _ = audio_client.stop_stream();
    Ok(())
}

fn push_live_tap_frame(
    shared: &SharedState,
    current_mode: OutputMode,
    frame_480: [f32; RNNOISE_FRAME_SIZE],
) {
    // - Suppressed while OutputMode::Muted for virtual calls (`allow_when_muted == false`)
    //   so muted speech NEVER buffers into the call tap.
    // - Allowed while OutputMode::Muted ONLY when explicit local-only speaker preview was
    //   requested (`allow_when_muted == true`, virtual cable stays safely Muted).
    // - Every 10 ms block is stamped at capture time with generation & sequence number.
    // - Overflows and lock-contention skips are counted explicitly in `live_tap_dropped_blocks`.
    if shared.live_tap_active.load(Ordering::Acquire)
        && (current_mode != OutputMode::Muted
            || shared.live_tap_allow_when_muted.load(Ordering::Acquire))
    {
        let cap_gen = shared.current_generation();
        match shared.live_tap_buf.try_lock() {
            Ok(mut tap_guard) => {
                if let Some(ref mut tap) = *tap_guard {
                    if current_mode != OutputMode::Muted || tap.allow_when_muted {
                        while tap.blocks.len() >= LIVE_TAP_MAX_BLOCKS {
                            tap.blocks.pop_front();
                            shared
                                .live_tap_dropped_blocks
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        let seq = shared.live_tap_seq.fetch_add(1, Ordering::Relaxed);
                        tap.blocks.push_back(LiveTapBlock {
                            generation: cap_gen,
                            seq,
                            samples: frame_480,
                        });
                    }
                }
            }
            Err(_) => {
                shared
                    .live_tap_dropped_blocks
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

#[inline]
fn decode_sample(bytes: &mut VecDeque<u8>, width: usize, is_float: bool) -> f32 {
    match (width, is_float) {
        (4, true) => {
            let b = [
                bytes.pop_front().unwrap_or(0),
                bytes.pop_front().unwrap_or(0),
                bytes.pop_front().unwrap_or(0),
                bytes.pop_front().unwrap_or(0),
            ];
            f32::from_le_bytes(b)
        }
        (2, false) => {
            let b = [
                bytes.pop_front().unwrap_or(0),
                bytes.pop_front().unwrap_or(0),
            ];
            i16::from_le_bytes(b) as f32 / 32768.0
        }
        (3, false) => {
            let b0 = bytes.pop_front().unwrap_or(0) as i32;
            let b1 = bytes.pop_front().unwrap_or(0) as i32;
            let b2 = bytes.pop_front().unwrap_or(0) as i32;
            let val = ((b2 << 24) | (b1 << 16) | (b0 << 8)) >> 8;
            val as f32 / 8_388_608.0
        }
        (4, false) => {
            let b = [
                bytes.pop_front().unwrap_or(0),
                bytes.pop_front().unwrap_or(0),
                bytes.pop_front().unwrap_or(0),
                bytes.pop_front().unwrap_or(0),
            ];
            i32::from_le_bytes(b) as f32 / 2_147_483_648.0
        }
        _ => {
            for _ in 0..width {
                let _ = bytes.pop_front();
            }
            0.0
        }
    }
}

#[inline]
fn encode_sample(out: &mut Vec<u8>, sample: f32, width: usize, is_float: bool) {
    match (width, is_float) {
        (4, true) => out.extend_from_slice(&sample.to_le_bytes()),
        (2, false) => {
            let v = (sample * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        (3, false) => {
            let v = (sample * 8_388_607.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
            let b = v.to_le_bytes();
            out.extend_from_slice(&b[0..3]);
        }
        (4, false) => {
            let v = (sample * 2_147_483_647.0).round() as i32;
            out.extend_from_slice(&v.to_le_bytes());
        }
        _ => {
            for _ in 0..width {
                out.push(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_virtual_device_lookup_rejects_missing_or_empty_id() {
        let _ = wasapi::initialize_mta();
        assert!(find_explicit_device(&Direction::Render, "").is_err());
        assert!(find_explicit_device(&Direction::Render, "nonexistent-cable-id-12345").is_err());
    }

    #[test]
    fn local_preview_validator_rejects_virtual_cable_and_call_destination_and_unplugged_device() {
        let _ = wasapi::initialize_mta();

        // 1. Default set to VB-Cable (even while cable is muted / active_call_output_id is None)
        assert!(matches!(
            validate_local_preview_endpoint(
                "{0.0.0.00000000}.{cable-1}",
                "CABLE Input (VB-Audio Virtual Cable)",
                None
            ),
            Err(AudioError::RoutingConflict(_))
        ));

        // 2. Endpoint matching active call destination is rejected even if name is generic
        assert!(matches!(
            validate_local_preview_endpoint(
                "{0.0.0.00000000}.{custom-call-out}",
                "Custom Call Bus",
                Some("{0.0.0.00000000}.{custom-call-out}")
            ),
            Err(AudioError::RoutingConflict(_))
        ));

        // 3. Physical speakers/headphones distinct from call cable are accepted
        assert!(validate_local_preview_endpoint(
            "{0.0.0.00000000}.{speakers-1}",
            "Speakers (Realtek(R) Audio)",
            Some("{0.0.0.00000000}.{cable-1}")
        )
        .is_ok());

        // 4. Unplugged explicit headset fails with DeviceNotFound (never falls back silently)
        assert!(matches!(
            resolve_local_preview_device(Some("unplugged-headset-id-9999"), None),
            Err(AudioError::DeviceNotFound(_))
        ));

        // 5. Stereo CABLE Input is preferred over CABLE In 16ch for auto-selection
        assert!(crate::devices::is_preferred_stereo_virtual_cable(
            "CABLE Input (VB-Audio Virtual Cable)"
        ));
        assert!(!crate::devices::is_preferred_stereo_virtual_cable(
            "CABLE In 16ch (VB-Audio Virtual Cable)"
        ));
        assert!(is_virtual_cable_name(
            "CABLE In 16ch (VB-Audio Virtual Cable)"
        ));
    }

    #[test]
    fn inject_audio_rejects_virtual_route_when_not_in_converted_mode() {
        let eng = AudioEngine::new();
        let tmp = std::env::temp_dir().join("accentflow-reject-test.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 24_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(&tmp, spec).unwrap();
        for _ in 0..240 {
            w.write_sample(0.1_f32).unwrap();
        }
        w.finalize().unwrap();

        let err = eng
            .inject_audio_file(&tmp.to_string_lossy(), true, false, None)
            .unwrap_err();
        assert!(
            matches!(err, AudioError::RoutingConflict(_)),
            "expected RoutingConflict, got {err:?}"
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn in_flight_inference_paused_across_mute_and_return_to_converted_is_rejected_while_new_take_succeeds() {
        use std::sync::Barrier;

        let eng = Arc::new(AudioEngine::new());
        // Simulate running Converted mode at generation G1
        let g1 = eng.shared.advance_generation(OutputMode::Converted, false);
        eng.shared.applied_generation.store(g1, Ordering::Release);
        eng.shared.flush_confirmed.store(true, Ordering::Release);

        let b_start = Arc::new(Barrier::new(2));
        let b_release = Arc::new(Barrier::new(2));

        let eng_worker = Arc::clone(&eng);
        let bs = Arc::clone(&b_start);
        let br = Arc::clone(&b_release);
        let inference_handle = thread::spawn(move || {
            // Take captured at G1, then paused mid-inference
            let captured_gen = g1;
            bs.wait();
            br.wait();
            // Inference finishes AFTER mute -> back to Converted; attempts automatic injection with G1
            eng_worker.validate_virtual_injection_gate(Some(captured_gen))
        });

        // Wait until worker is paused mid-inference
        b_start.wait();

        // User mutes (G2), then returns to Converted (G3)
        let g2 = eng.shared.advance_generation(OutputMode::Muted, false);
        eng.shared.applied_generation.store(g2, Ordering::Release);
        let g3 = eng.shared.advance_generation(OutputMode::Converted, false);
        eng.shared.applied_generation.store(g3, Ordering::Release);
        eng.shared.flush_confirmed.store(true, Ordering::Release);

        // Release paused stale inference -> MUST be rejected with StaleGeneration(G1 != G3)!
        b_release.wait();
        let stale_res = inference_handle.join().unwrap();
        assert!(
            matches!(
                stale_res,
                Err(AudioError::StaleGeneration { expected, current })
                    if expected == g1 && current == g3
            ),
            "stale in-flight take MUST be rejected across mute->converted cycle, got {stale_res:?}"
        );

        // A new deliberate take at G3 (or explicit Replay with None) MUST pass the gate!
        assert_eq!(eng.validate_virtual_injection_gate(Some(g3)).unwrap(), g3);
        assert_eq!(eng.validate_virtual_injection_gate(None).unwrap(), g3);
    }

    #[test]
    fn stalled_renderer_flush_timeout_fails_explicitly_and_blocks_virtual_transmission() {
        let eng = AudioEngine::new();
        let g1 = eng.shared.advance_generation(OutputMode::Converted, false);
        eng.shared.applied_generation.store(g1, Ordering::Release);
        eng.shared.flush_confirmed.store(true, Ordering::Release);

        // Advance generation requiring render ack, while stalled renderer never updates applied_generation
        let g2 = eng.shared.advance_generation(OutputMode::Converted, true);
        let err = eng
            .shared
            .wait_for_render_ack(g2, Duration::from_millis(30))
            .unwrap_err();
        assert!(
            matches!(
                err,
                AudioError::FlushTimeout { expected, applied } if expected == g2 && applied == g1
            ),
            "expected FlushTimeout, got {err:?}"
        );

        // While flush is unconfirmed, virtual transmission MUST stay blocked even for generation g2!
        let blocked = eng.validate_virtual_injection_gate(Some(g2)).unwrap_err();
        assert!(
            matches!(blocked, AudioError::FlushTimeout { .. }),
            "unconfirmed flush must keep virtual transmission disabled, got {blocked:?}"
        );

        // Once renderer acknowledges g2, transmission resumes cleanly
        eng.shared.applied_generation.store(g2, Ordering::Release);
        eng.shared
            .wait_for_render_ack(g2, Duration::from_millis(30))
            .unwrap();
        assert_eq!(eng.validate_virtual_injection_gate(Some(g2)).unwrap(), g2);
    }

    #[test]
    fn buffered_audio_across_mute_is_cleared_and_never_retagged_as_current() {
        let eng = AudioEngine::new();
        eng.shared.telemetry.lock().unwrap().status = EngineStatus::Running;
        eng.shared.advance_generation(OutputMode::Converted, false);
        eng.start_live_stream_tap(false).unwrap();

        // Enter Muted and simulate a FULL 4-second queue (400 blocks) of muted marker samples
        let muted_gen = eng.shared.advance_generation(OutputMode::Muted, false);
        {
            let mut tap = eng.shared.live_tap_buf.lock().unwrap();
            let q = &mut tap.as_mut().unwrap().blocks;
            for seq in 0..LIVE_TAP_MAX_BLOCKS {
                q.push_back(LiveTapBlock {
                    generation: muted_gen,
                    seq: seq as u64,
                    samples: [0.25_f32; RNNOISE_FRAME_SIZE],
                });
            }
        }

        // Return to Converted (new generation) -> advance_generation clears buffered muted blocks
        let fresh = eng.shared.advance_generation(OutputMode::Converted, false);

        // Even if a stray old-generation block somehow lingered, poll MUST discard it and NEVER re-tag as `fresh`
        {
            let mut tap = eng.shared.live_tap_buf.lock().unwrap();
            let q = &mut tap.as_mut().unwrap().blocks;
            q.push_back(LiveTapBlock {
                generation: muted_gen,
                seq: 9999,
                samples: [0.25_f32; RNNOISE_FRAME_SIZE],
            });
            // Followed by genuinely new speech captured under `fresh` generation
            q.push_back(LiveTapBlock {
                generation: fresh,
                seq: 10000,
                samples: [0.75_f32; RNNOISE_FRAME_SIZE],
            });
        }

        let (polled, gen, active, _) = eng.poll_live_stream_audio();
        assert!(active);
        assert_eq!(gen, fresh);
        assert!(
            polled.iter().all(|&v| (v - 0.75).abs() < 1e-6),
            "muted marker samples must NEVER appear after unmute"
        );
        assert_eq!(
            polled.len(),
            RNNOISE_FRAME_SIZE,
            "first genuinely new block after unmute must survive intact"
        );
    }

    #[test]
    fn stop_live_stream_tap_invalidates_inflight_generation_and_allows_clean_restart() {
        let eng = AudioEngine::new();
        eng.shared.telemetry.lock().unwrap().status = EngineStatus::Running;
        let g1 = eng.shared.advance_generation(OutputMode::Converted, false);
        eng.start_live_stream_tap(false).unwrap();
        assert_eq!(eng.validate_virtual_injection_gate(Some(g1)).unwrap(), g1);

        // Stop live stream tap -> MUST invalidate g1 immediately!
        eng.stop_live_stream_tap().unwrap();
        let stale = eng.validate_virtual_injection_gate(Some(g1)).unwrap_err();
        assert!(
            matches!(stale, AudioError::StaleGeneration { expected, .. } if expected == g1),
            "old token MUST be rejected after stop_live_stream_tap, got {stale:?}"
        );

        // Polling an absent tap must explicitly report tap_active == false
        let (samples, _, active, _) = eng.poll_live_stream_audio();
        assert!(!active && samples.is_empty());

        // Rapid restart obtains a fresh generation that passes admission cleanly
        let g2 = eng.start_live_stream_tap(false).unwrap();
        assert!(g2 > g1);
        assert_eq!(eng.validate_virtual_injection_gate(Some(g2)).unwrap(), g2);
    }

    #[test]
    fn practice_requires_acknowledged_mute_and_blocks_live_route_changes() {
        let mut eng = AudioEngine::new();
        eng.set_status_running_for_test();
        for mode in [OutputMode::Enhanced, OutputMode::Converted] {
            eng.advance_mode_for_test(mode);
            assert!(matches!(
                eng.inject_audio_file("unused.wav", false, true, None),
                Err(AudioError::RoutingConflict(_))
            ));
            assert!(eng.start_phrase_capture(false).is_err());
            assert!(eng.start_live_stream_tap(true).is_err());
        }
        eng.shared.advance_generation(OutputMode::Muted, true);
        assert!(eng.start_phrase_capture(false).is_err());
        assert!(eng.start_live_stream_tap(true).is_err());
        eng.advance_mode_for_test(OutputMode::Muted);
        eng.start_phrase_capture(false).unwrap();
        assert!(matches!(eng.set_output_mode(OutputMode::Enhanced, None), Err(AudioError::RoutingConflict(_))));
        eng.cancel_phrase_capture();
        eng.start_live_stream_tap(true).unwrap();
        assert!(matches!(eng.set_output_mode(OutputMode::Converted, None), Err(AudioError::RoutingConflict(_))));
    }

    #[test]
    fn cancelling_ptt_preserves_handsfree_tap() {
        let eng = AudioEngine::new();
        eng.shared.telemetry.lock().unwrap().status = EngineStatus::Running;
        eng.shared.advance_generation(OutputMode::Converted, false);
        eng.start_live_stream_tap(false).unwrap();

        eng.start_phrase_capture(true).unwrap();
        eng.cancel_phrase_capture();

        assert!(
            eng.shared.live_tap_buf.lock().unwrap().is_some(),
            "PTT cancellation must NOT remove an active hands-free tap"
        );
    }

    #[test]
    fn preview_only_tap_captures_while_muted_while_virtual_tap_requires_converted_mode() {
        let eng = AudioEngine::new();
        eng.shared.telemetry.lock().unwrap().status = EngineStatus::Running;
        // Default fresh launch starts with virtual cable Muted
        assert_eq!(eng.shared.current_mode(), OutputMode::Muted);

        // Virtual-call tap (allow_when_muted=false) MUST refuse to start while Muted
        let virtual_err = eng.start_live_stream_tap(false).unwrap_err();
        assert!(
            matches!(virtual_err, AudioError::RoutingConflict(_)),
            "virtual tap must reject Muted mode, got {virtual_err:?}"
        );

        // Explicit local preview-only tap (allow_when_muted=true) starts cleanly while Muted
        let gen = eng.start_live_stream_tap(true).unwrap();
        assert_eq!(eng.shared.current_mode(), OutputMode::Muted);
        assert!(eng.shared.live_tap_active.load(Ordering::Acquire));
        assert!(eng.shared.live_tap_allow_when_muted.load(Ordering::Acquire));

        // Virtual cable injection gate MUST STILL reject virtual transmission while Muted!
        assert!(matches!(
            eng.validate_virtual_injection_gate(Some(gen)),
            Err(AudioError::RoutingConflict(_))
        ));

        // Simulate capture frame pushed in Muted mode under preview-only tap
        {
            let mut guard = eng.shared.live_tap_buf.lock().unwrap();
            let tap = guard.as_mut().unwrap();
            assert!(tap.allow_when_muted);
            tap.blocks.push_back(LiveTapBlock {
                generation: gen,
                seq: 1,
                samples: [0.5_f32; RNNOISE_FRAME_SIZE],
            });
        }
        let (polled, polled_gen, active, _) = eng.poll_live_stream_audio();
        assert!(active);
        assert_eq!(polled_gen, gen);
        assert_eq!(polled.len(), RNNOISE_FRAME_SIZE);
    }
}
