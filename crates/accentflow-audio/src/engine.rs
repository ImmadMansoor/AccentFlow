use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use accentflow_dsp::{BroadcastDspChain, StudioWavRecorder};
use accentflow_protocol::{
    DspConfig, EngineStatus, LiveTelemetry, MicTestPhase, CANONICAL_SAMPLE_RATE, RNNOISE_FRAME_SIZE,
};
use ringbuf::traits::{Consumer, Producer, Split};
use ringbuf::HeapRb;
use rubato::{
    FastFixedOut, PolynomialDegree, Resampler, SincFixedIn, SincInterpolationParameters,
    SincInterpolationType, WindowFunction,
};
use thiserror::Error;
use wasapi::{
    get_default_device, Device, DeviceCollection, Direction, SampleType, ShareMode, WaveFormat,
};

use crate::mmcss::MmcssGuard;

/// Target fill level of the dual-clock SPSC ring buffer (15 ms @ 48 kHz = 720 samples).
const TARGET_FILL_SAMPLES: usize = 720;
/// Total capacity of the dual-clock SPSC ring buffer (30 ms @ 48 kHz = 1,440 samples).
const RINGBUF_CAPACITY_SAMPLES: usize = 1_440;
/// Maximum allowed relative ASRC ratio swing (+/- 2,000 ppm = +/- 0.002).
const MAX_ASRC_RATIO_DELTA: f64 = 0.002;
/// Maximum slew rate per 10 ms frame (<10 ppm/s -> 0.1 ppm per 10 ms).
const MAX_ASRC_SLEW_PER_FRAME: f64 = 1e-7;
/// 5 ms raised-cosine xrun smoothing ramp @ 48 kHz.
const XRUN_FADE_SAMPLES: usize = 240;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("WASAPI error: {0}")]
    Wasapi(String),
    #[error("Resampler error: {0}")]
    Resampler(String),
    #[error("Recorder error: {0}")]
    Recorder(String),
    #[error("Audio engine is not running")]
    NotRunning,
}

#[derive(Clone)]
struct RunParams {
    input_id: Option<String>,
    output_id: Option<String>,
    virtual_routing: bool,
}

struct SharedState {
    dsp_config: Mutex<DspConfig>,
    telemetry: Mutex<LiveTelemetry>,
    recorder: Mutex<Option<StudioWavRecorder>>,
    mic_test_capture: Mutex<Option<MicTestBuffer>>,
    last_mic_test_audio: Mutex<Vec<f32>>,
    phrase_capture: Mutex<Option<Vec<f32>>>,
}

struct MicTestBuffer {
    samples: Vec<f32>,
    target_samples: usize,
    playback_device_id: Option<String>,
}

pub struct AudioEngine {
    shared: Arc<SharedState>,
    stop_flag: Arc<AtomicBool>,
    worker_threads: Vec<JoinHandle<()>>,
}

impl AudioEngine {
    pub fn new() -> Self {
        let mut telemetry = LiveTelemetry::default();
        telemetry.daemon_pid = std::process::id();
        Self {
            shared: Arc::new(SharedState {
                dsp_config: Mutex::new(DspConfig::default()),
                telemetry: Mutex::new(telemetry),
                recorder: Mutex::new(None),
                mic_test_capture: Mutex::new(None),
                last_mic_test_audio: Mutex::new(Vec::new()),
                phrase_capture: Mutex::new(None),
            }),
            stop_flag: Arc::new(AtomicBool::new(false)),
            worker_threads: Vec::new(),
        }
    }

    pub fn get_dsp_config(&self) -> DspConfig {
        self.shared.dsp_config.lock().unwrap().clone()
    }

    pub fn set_dsp_config(&self, config: DspConfig) {
        *self.shared.dsp_config.lock().unwrap() = config;
    }

    pub fn get_telemetry(&self) -> LiveTelemetry {
        self.shared.telemetry.lock().unwrap().clone()
    }

    pub fn start(
        &mut self,
        input_id: Option<String>,
        output_id: Option<String>,
        virtual_routing: bool,
    ) -> Result<(), AudioError> {
        self.stop();

        self.stop_flag.store(false, Ordering::SeqCst);
        {
            let mut t = self.shared.telemetry.lock().unwrap();
            t.status = EngineStatus::Running;
            t.last_error = None;
            t.active_input_id = input_id.clone();
            t.active_output_id = output_id.clone();
            t.virtual_routing_enabled = virtual_routing;
            t.xrun_count = 0;
        }

        let rb = HeapRb::<f32>::new(RINGBUF_CAPACITY_SAMPLES);
        let (prod, cons) = rb.split();

        let params = RunParams {
            input_id,
            output_id,
            virtual_routing,
        };

        let shared_cap = Arc::clone(&self.shared);
        let stop_cap = Arc::clone(&self.stop_flag);
        let params_cap = params.clone();

        let cap_handle = thread::Builder::new()
            .name("accentflow-capture-dsp".into())
            .spawn(move || {
                capture_dsp_loop(shared_cap, stop_cap, params_cap, prod);
            })
            .map_err(|e| AudioError::Wasapi(e.to_string()))?;
        self.worker_threads.push(cap_handle);

        if virtual_routing {
            let shared_ren = Arc::clone(&self.shared);
            let stop_ren = Arc::clone(&self.stop_flag);
            let ren_handle = thread::Builder::new()
                .name("accentflow-virtual-render".into())
                .spawn(move || {
                    virtual_render_loop(shared_ren, stop_ren, params, cons);
                })
                .map_err(|e| AudioError::Wasapi(e.to_string()))?;
            self.worker_threads.push(ren_handle);
        }

        Ok(())
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        for handle in self.worker_threads.drain(..) {
            let _ = handle.join();
        }
        let _ = self.stop_recording();
        let mut t = self.shared.telemetry.lock().unwrap();
        t.status = EngineStatus::Stopped;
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
        let rec = StudioWavRecorder::create(&output_path, CANONICAL_SAMPLE_RATE)
            .map_err(|e| AudioError::Recorder(e.to_string()))?;
        *self.shared.recorder.lock().unwrap() = Some(rec);
        let mut t = self.shared.telemetry.lock().unwrap();
        t.is_recording = true;
        t.recording_seconds = 0.0;
        t.last_recording_path = Some(output_path);
        Ok(())
    }

    pub fn stop_recording(&self) -> Result<Option<String>, AudioError> {
        let rec_opt = self.shared.recorder.lock().unwrap().take();
        if let Some(rec) = rec_opt {
            rec.finalize()
                .map_err(|e| AudioError::Recorder(e.to_string()))?;
        }
        let mut t = self.shared.telemetry.lock().unwrap();
        t.is_recording = false;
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

    /// Phase 3 Live Phrase Mode: start capturing clean 48 kHz broadcast speech into memory.
    pub fn start_phrase_capture(&self) -> Result<(), AudioError> {
        {
            let t = self.shared.telemetry.lock().unwrap();
            if t.status != EngineStatus::Running {
                return Err(AudioError::NotRunning);
            }
        }
        *self.shared.phrase_capture.lock().unwrap() = Some(Vec::with_capacity(CANONICAL_SAMPLE_RATE as usize * 8));
        Ok(())
    }

    /// Phase 3 Live Phrase Mode: stop capture and write the phrase to a WAV file for ASR.
    pub fn stop_phrase_capture(&self, output_path: &str) -> Result<usize, AudioError> {
        let samples = self
            .shared
            .phrase_capture
            .lock()
            .unwrap()
            .take()
            .unwrap_or_default();
        let mut rec = StudioWavRecorder::create(output_path, CANONICAL_SAMPLE_RATE)
            .map_err(|e| AudioError::Recorder(e.to_string()))?;
        rec.write_samples(&samples)
            .map_err(|e| AudioError::Recorder(e.to_string()))?;
        rec.finalize()
            .map_err(|e| AudioError::Recorder(e.to_string()))?;
        Ok(samples.len())
    }

    /// Phase 3: play a synthesized WAV file directly to speakers and/or the selected Virtual Mic.
    pub fn inject_audio_file(
        &self,
        wav_path: &str,
        route_to_virtual: bool,
        preview_on_speakers: bool,
    ) -> Result<(), AudioError> {
        let mut reader = hound::WavReader::open(wav_path)
            .map_err(|e| AudioError::Recorder(format!("Failed to open WAV {wav_path}: {e}")))?;
        let spec = reader.spec();
        let samples: Vec<f32> = match spec.sample_format {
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
        if samples.is_empty() {
            return Ok(());
        }

        let sr = spec.sample_rate;
        let virtual_out_id = self.shared.telemetry.lock().unwrap().active_output_id.clone();

        if route_to_virtual {
            let s_clone = samples.clone();
            let v_id = virtual_out_id;
            thread::Builder::new()
                .name("accentflow-inject-virtual".into())
                .spawn(move || {
                    let _ = wasapi::initialize_mta();
                    let _ = play_pcm_at_rate(&s_clone, sr, v_id.as_deref());
                })
                .ok();
        }

        if preview_on_speakers {
            let s_clone = samples;
            thread::Builder::new()
                .name("accentflow-inject-preview".into())
                .spawn(move || {
                    let _ = wasapi::initialize_mta();
                    let _ = play_pcm_at_rate(&s_clone, sr, None);
                })
                .ok();
        }

        Ok(())
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

fn find_device(direction: &Direction, id: Option<&str>) -> Result<Device, AudioError> {
    if let Some(target_id) = id {
        let col =
            DeviceCollection::new(direction).map_err(|e| AudioError::Wasapi(e.to_string()))?;
        for dev in (&col).into_iter().flatten() {
            if dev.get_id().ok().as_deref() == Some(target_id) {
                return Ok(dev);
            }
        }
    }
    get_default_device(direction).map_err(|e| AudioError::Wasapi(e.to_string()))
}

fn capture_dsp_loop<P: Producer<Item = f32>>(
    shared: Arc<SharedState>,
    stop: Arc<AtomicBool>,
    params: RunParams,
    mut ring_prod: P,
) {
    let _ = wasapi::initialize_mta();
    let mut dsp = BroadcastDspChain::new(shared.dsp_config.lock().unwrap().clone());

    while !stop.load(Ordering::Relaxed) {
        // Enter MMCSS "Pro Audio" for this capture session (reverted automatically on drop/reconnect)
        let _mmcss = MmcssGuard::enter_pro_audio();

        if let Err(err) = run_capture_session(&shared, &stop, &params, &mut dsp, &mut ring_prod) {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            tracing::warn!("WASAPI capture interrupted ({err}); entering hot-plug recovery");
            {
                let mut t = shared.telemetry.lock().unwrap();
                t.status = EngineStatus::RecoveringHotPlug;
                t.last_error = Some(err.to_string());
            }
            // Drop MMCSS & COM cleanly, wait 400 ms before reconnect attempt
            drop(_mmcss);
            thread::sleep(Duration::from_millis(400));
        }
    }
}

fn run_capture_session<P: Producer<Item = f32>>(
    shared: &Arc<SharedState>,
    stop: &Arc<AtomicBool>,
    params: &RunParams,
    dsp: &mut BroadcastDspChain,
    ring_prod: &mut P,
) -> Result<(), AudioError> {
    let device = find_device(&Direction::Capture, params.input_id.as_deref())?;
    let mut audio_client = device
        .get_iaudioclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    // CRITICAL v3.0 RULE: Always open Shared Mode at the device's exact native GetMixFormat()
    // (IAudioClient3 / InitializeSharedAudioStream does NOT support AUTOCONVERTPCM).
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

    // Initialize event-driven Shared Mode at native format (10 ms default period matches 480-sample RNNoise).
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

    // Conditional band-limited Sinc input resampler ONLY when capture rate != 48,000 Hz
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

        // Convert raw WASAPI bytes -> normalized mono f32 at native_sr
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

        // Run conditional Sinc resampler (only when native_sr != 48_000)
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

        // Refresh DSP config if user changed sliders/presets
        if let Ok(cfg) = shared.dsp_config.try_lock() {
            dsp.update_config(cfg.clone());
        }

        // Process exact 480-sample (10 ms) frames through the pure-Rust Broadcast DSP chain
        while canonical_48k_fifo.len() >= RNNOISE_FRAME_SIZE {
            for s in &mut frame_480 {
                *s = canonical_48k_fifo.pop_front().unwrap_or(0.0);
            }

            let metrics = dsp.process_frame_480(&mut frame_480);

            // Push to lock-free SPSC ringbuf for Virtual Mic render thread (if routing active)
            if params.virtual_routing {
                let pushed = ring_prod.push_slice(&frame_480);
                if pushed < RNNOISE_FRAME_SIZE {
                    if let Ok(mut t) = shared.telemetry.try_lock() {
                        t.xrun_count += 1;
                    }
                }
            }

            // Write to Studio WAV recorder if active
            let mut rec_secs = None;
            if let Ok(mut rec_guard) = shared.recorder.try_lock() {
                if let Some(ref mut rec) = *rec_guard {
                    if rec.write_samples(&frame_480).is_ok() {
                        rec_secs = Some(rec.duration_secs());
                    }
                }
            }

            // Capture Live Phrase Push-to-Talk speech if active (capped at 15 seconds)
            if let Ok(mut phrase_guard) = shared.phrase_capture.try_lock() {
                if let Some(ref mut buf) = *phrase_guard {
                    if buf.len() < (CANONICAL_SAMPLE_RATE as usize * 15) {
                        buf.extend_from_slice(&frame_480);
                    }
                }
            }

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

            // Update live telemetry at ~30 Hz (smooth 60 fps interpolation in UI, minimal lock traffic)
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

                    // Truthful Architecture v3.0 local latency estimate
                    let rnnoise_ms = if dsp.config().rnnoise_enabled {
                        17.5
                    } else {
                        0.0
                    };
                    let input_resamp_ms = if input_resampler_active { 2.0 } else { 0.0 };
                    let base_local = 4.0 + capture_latency_ms.max(10.0) + rnnoise_ms + input_resamp_ms;
                    t.estimated_local_latency_ms = if params.virtual_routing {
                        base_local + 15.5 + t.wasapi_render_latency_ms.max(10.0)
                    } else {
                        base_local
                    };

                    if let Some(secs) = rec_secs {
                        t.recording_seconds = secs;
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

/// Virtual Microphone Render Thread with Closed-Loop PI DLL + `rubato::FastFixedOut` Cubic Poly ASRC.
fn virtual_render_loop<C: Consumer<Item = f32>>(
    shared: Arc<SharedState>,
    stop: Arc<AtomicBool>,
    params: RunParams,
    mut ring_cons: C,
) {
    let _ = wasapi::initialize_mta();

    while !stop.load(Ordering::Relaxed) {
        let _mmcss = MmcssGuard::enter_pro_audio();
        if let Err(err) = run_render_session(&shared, &stop, &params, &mut ring_cons) {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            tracing::warn!("WASAPI virtual render interrupted ({err}); retrying in 500 ms");
            drop(_mmcss);
            thread::sleep(Duration::from_millis(500));
        }
    }
}

fn run_render_session<C: Consumer<Item = f32>>(
    shared: &Arc<SharedState>,
    stop: &Arc<AtomicBool>,
    params: &RunParams,
    ring_cons: &mut C,
) -> Result<(), AudioError> {
    let device = find_device(&Direction::Render, params.output_id.as_deref())?;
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

    // Open Virtual Mic in Shared Mode (NEVER Exclusive Mode — Discord/Zoom must share it!)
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
    {
        let mut t = shared.telemetry.lock().unwrap();
        t.render_sample_rate = render_sr;
        t.wasapi_render_latency_ms = render_latency_ms;
    }

    // Fixed-output Cubic Polynomial ASRC (locks output block size to WASAPI render period, <0.5 ms delay)
    let nominal_ratio = render_sr as f64 / CANONICAL_SAMPLE_RATE as f64;
    let out_chunk = ((render_sr as f64 * 0.010).round() as usize).max(64);
    let mut asrc = FastFixedOut::<f32>::new(
        nominal_ratio,
        1.01,
        PolynomialDegree::Cubic,
        out_chunk,
        1,
    )
    .map_err(|e| AudioError::Resampler(e.to_string()))?;

    audio_client
        .start_stream()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    // PI Delay-Locked Loop state
    let mut ewma_fill: f64 = TARGET_FILL_SAMPLES as f64;
    let mut integral_err: f64 = 0.0;
    let mut current_rel_ratio: f64 = 1.0;
    let mut in_scratch = vec![vec![0.0_f32; asrc.input_frames_max()]];
    let mut out_mono_fifo: VecDeque<f32> = VecDeque::with_capacity(4096);
    let mut render_bytes: Vec<u8> = Vec::with_capacity(buffer_frames * channels * 4);
    let mut fade_in_remaining: usize = 0;

    while !stop.load(Ordering::Relaxed) {
        if event_handle.wait_for_event(250).is_err() {
            continue;
        }

        let padding = audio_client.get_current_padding().unwrap_or(0) as usize;
        let frames_needed = buffer_frames.saturating_sub(padding);
        if frames_needed == 0 {
            continue;
        }

        while out_mono_fifo.len() < frames_needed {
            let fill = ring_cons.occupied_len();
            // Smooth ring-buffer fill level & compute PI drift correction
            ewma_fill = 0.96 * ewma_fill + 0.04 * (fill as f64);
            let err_norm = (ewma_fill - TARGET_FILL_SAMPLES as f64) / TARGET_FILL_SAMPLES as f64;
            integral_err = (integral_err + err_norm * 1e-5).clamp(-MAX_ASRC_RATIO_DELTA, MAX_ASRC_RATIO_DELTA);
            // Positive err (buffer too full) -> consume slightly faster -> slightly lower resample ratio
            let desired_delta = (-err_norm * 0.0008 - integral_err)
                .clamp(-MAX_ASRC_RATIO_DELTA, MAX_ASRC_RATIO_DELTA);
            let desired_rel = 1.0 + desired_delta;
            let step = (desired_rel - current_rel_ratio)
                .clamp(-MAX_ASRC_SLEW_PER_FRAME, MAX_ASRC_SLEW_PER_FRAME);
            current_rel_ratio += step;
            let _ = asrc.set_resample_ratio_relative(current_rel_ratio, true);

            let needed_in = asrc.input_frames_next();
            if in_scratch[0].len() < needed_in {
                in_scratch[0].resize(needed_in, 0.0);
            }

            let popped = ring_cons.pop_slice(&mut in_scratch[0][..needed_in]);
            if popped < needed_in {
                // Xrun protection: zero-pad remainder and schedule 5 ms raised-cosine fade-in
                for s in &mut in_scratch[0][popped..needed_in] {
                    *s = 0.0;
                }
                fade_in_remaining = XRUN_FADE_SAMPLES;
                if let Ok(mut t) = shared.telemetry.try_lock() {
                    t.xrun_count += 1;
                }
            }

            let in_slice = [&in_scratch[0][..needed_in]];
            if let Ok(out) = asrc.process(&in_slice, None) {
                if let Some(ch0) = out.first() {
                    for &raw in ch0 {
                        let sample = if fade_in_remaining > 0 {
                            let idx = XRUN_FADE_SAMPLES - fade_in_remaining;
                            fade_in_remaining -= 1;
                            let w = 0.5
                                * (1.0
                                    - (std::f32::consts::PI * idx as f32
                                        / XRUN_FADE_SAMPLES as f32)
                                        .cos());
                            raw * w
                        } else {
                            raw
                        };
                        out_mono_fifo.push_back(sample);
                    }
                }
            }

            if let Ok(mut t) = shared.telemetry.try_lock() {
                t.ringbuf_fill_ms = fill as f32 / (CANONICAL_SAMPLE_RATE as f32 / 1000.0);
                t.asrc_ppm_offset = ((current_rel_ratio - 1.0) * 1_000_000.0) as f32;
            }
        }

        render_bytes.clear();
        let bytes_per_sample = (bits_per_sample / 8).max(1) as usize;
        for _ in 0..frames_needed {
            let s = out_mono_fifo.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0);
            for _ in 0..channels {
                encode_sample(&mut render_bytes, s, bytes_per_sample, is_float);
            }
        }

        let mut deque: VecDeque<u8> = render_bytes.iter().copied().collect();
        render_client
            .write_to_device_from_deque(frames_needed, &mut deque, None)
            .map_err(|e| AudioError::Wasapi(e.to_string()))?;
    }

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
    let device = find_device(&Direction::Render, playback_device_id)?;
    let mut audio_client = device
        .get_iaudioclient()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    let wave_format = WaveFormat::new(32, 32, &SampleType::Float, CANONICAL_SAMPLE_RATE as usize, 1, None);
    let (def_period, _) = audio_client
        .get_periods()
        .map_err(|e| AudioError::Wasapi(e.to_string()))?;

    // Standard InitializeClient with autoconvert=true is valid here for one-shot test playback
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

fn play_pcm_at_rate(
    samples: &[f32],
    sample_rate: u32,
    device_id: Option<&str>,
) -> Result<(), AudioError> {
    let device = find_device(&Direction::Render, device_id)?;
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
