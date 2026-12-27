use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use accentflow_ai::live_vad::{LiveClause, StreamingSileroVad};
use accentflow_ai::media::ASR_SAMPLE_RATE;
use accentflow_ai::pocket_tts::POCKET_TTS_SAMPLE_RATE;
use accentflow_ai::resample::StreamingSincResampler;
use accentflow_ai::StreamingPhraseMetrics;
use accentflow_protocol::{
    HandsFreeClauseEvent, HandsFreeLifecycleState, HandsFreeSessionSnapshot, CANONICAL_SAMPLE_RATE,
};
use tokio::sync::mpsc;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Result of one `PollLiveStreamAudio` IPC poll from `audio-daemon`.
#[derive(Debug, Clone)]
pub struct PollAudioResult {
    pub samples_48k: Vec<f32>,
    pub generation: u64,
    pub tap_active: bool,
    pub dropped_blocks: u64,
}

/// Events emitted by the Hands-Free lifecycle controller and worker.
/// Warnings are strictly separated from fatal errors and lifecycle state transitions.
#[derive(Debug, Clone)]
pub enum HandsFreeEvent {
    State(HandsFreeLifecycleState),
    Snapshot(HandsFreeSessionSnapshot),
    Warning(String),
    Error(String),
    Clause(HandsFreeClauseEvent),
}

/// Sink for forwarding Hands-Free events to Tauri UI or test collectors.
pub trait HandsFreeEventSink: Send + Sync + 'static {
    fn emit(&self, event: HandsFreeEvent);
}

/// Authoritative daemon tap & flush state returned by `GetLiveTapStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TapStatus {
    pub tap_active: bool,
    pub generation: u64,
    pub flush_confirmed: bool,
}

/// Structured conversion error separating fatal engine unavailability from recoverable clause skips.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClauseConvertError {
    /// Warm AI engine is unloaded or required models are unavailable -> stop streaming cleanly.
    EngineUnavailable(String),
    /// Recoverable per-clause ASR/TTS failure -> warn with clause ID, skip without auto-replay.
    ClauseFailed(String),
}

/// Backend IPC abstraction (production Named Pipe daemon or in-process test harness).
pub trait HandsFreeBackend: Send + Sync + 'static {
    fn start_tap(&self, allow_when_muted: bool) -> BoxFuture<'_, Result<u64, String>>;
    fn stop_tap(&self) -> BoxFuture<'_, Result<(), String>>;
    fn query_tap_status(&self) -> BoxFuture<'_, Result<TapStatus, String>>;
    fn poll_audio(&self) -> BoxFuture<'_, Result<PollAudioResult, String>>;
    fn push_converted_pcm(
        &self,
        generation: u64,
        sample_rate: u32,
        samples: Vec<f32>,
        is_final: bool,
    ) -> BoxFuture<'_, Result<(), String>>;
    fn play_local_preview(&self, pcm_24k: Vec<f32>) -> BoxFuture<'_, Result<(), String>>;
}

/// Stateful streaming VAD interface (production `StreamingSileroVad` or deterministic test double).
pub trait HandsFreeVad: Send + 'static {
    fn reset(&mut self);
    fn push_samples_16k(&mut self, samples_16k: &[f32]) -> Result<Vec<LiveClause>, String>;
}

impl HandsFreeVad for StreamingSileroVad {
    fn reset(&mut self) {
        StreamingSileroVad::reset(self);
    }

    fn push_samples_16k(&mut self, samples_16k: &[f32]) -> Result<Vec<LiveClause>, String> {
        StreamingSileroVad::push_samples_16k(self, samples_16k).map_err(|e| e.to_string())
    }
}

/// Streaming ASR + TTS converter interface (production `LivePhraseEngine` or controllable test double).
pub trait HandsFreeConverter: Send + Sync + 'static {
    fn convert_clause_streaming(
        &self,
        samples_16k: &[f32],
        voice_id: &str,
        glossary: &[(String, String)],
        mimi_batch_frames: usize,
        on_chunk: &mut (dyn FnMut(&[f32]) + Send),
    ) -> Result<StreamingPhraseMetrics, ClauseConvertError>;
}

/// Downsampler factory so tests can deterministically inject resampler reset failures.
pub type DownsamplerFactory =
    Arc<dyn Fn() -> Result<StreamingSincResampler, String> + Send + Sync + 'static>;

pub fn default_downsampler_factory() -> DownsamplerFactory {
    Arc::new(|| StreamingSincResampler::new(CANONICAL_SAMPLE_RATE, ASR_SAMPLE_RATE, 1024))
}

#[derive(Debug, Clone)]
pub struct HandsFreeStartConfig {
    pub voice_id: String,
    pub glossary: Vec<(String, String)>,
    pub route_to_virtual: bool,
    pub preview_on_speakers: bool,
    pub poll_interval: Duration,
    /// Maximum consecutive `PollLiveStreamAudio` errors before aborting capture and reconciling Stop.
    pub poll_max_consecutive_failures: usize,
    /// Maximum continuous outage duration across `PollLiveStreamAudio` errors (guards against slow
    /// multi-second IPC read timeouts taking too long to hit `poll_max_consecutive_failures`).
    pub poll_max_outage_duration: Duration,
    pub mimi_batch_frames: usize,
    pub clause_queue_capacity: usize,
}

impl HandsFreeStartConfig {
    pub fn production(
        voice_id: String,
        glossary: Vec<(String, String)>,
        route_to_virtual: bool,
        preview_on_speakers: bool,
    ) -> Self {
        Self {
            voice_id,
            glossary,
            route_to_virtual,
            preview_on_speakers,
            poll_interval: Duration::from_millis(32),
            poll_max_consecutive_failures: 5,
            poll_max_outage_duration: Duration::from_secs(4),
            mimi_batch_frames: 4,
            clause_queue_capacity: 8,
        }
    }
}

struct QueuedClause {
    generation: u64,
    clause: LiveClause,
}

struct SessionInner {
    state: HandsFreeLifecycleState,
    active_session_id: u64,
    next_session_id: u64,
    active_stop_flag: Option<Arc<AtomicBool>>,
    active_join: Option<tokio::task::JoinHandle<()>>,
    active_voice_id: Option<String>,
    active_route_to_virtual: bool,
    active_preview_on_speakers: bool,
}

impl SessionInner {
    fn snapshot(&self) -> HandsFreeSessionSnapshot {
        HandsFreeSessionSnapshot {
            state: self.state,
            voice_id: self.active_voice_id.clone(),
            route_to_virtual: self.active_route_to_virtual,
            preview_on_speakers: self.active_preview_on_speakers,
        }
    }
}

/// Serialized, session-ID-owned lifecycle controller for Gate 2 Hands-Free Live Mode.
///
/// Guarantees:
/// - `start()` and `stop()` are strictly serialized via `op_lock`.
/// - `stop()` stays in `Stopping` until the old worker finishes teardown completely, so a rapid
///   `start()` waits for clean shutdown and launches a fresh replacement session rather than
///   falsely succeeding while the old worker is still exiting.
/// - Old worker cleanup checks `active_session_id == session_id` and can NEVER cancel or alter a
///   replacement session.
/// - Recoverable capture drops emit `Warning` without flipping lifecycle state to `Idle`.
pub struct HandsFreeController {
    op_lock: tokio::sync::Mutex<()>,
    inner: Arc<Mutex<SessionInner>>,
}

impl HandsFreeController {
    pub fn new() -> Self {
        Self {
            op_lock: tokio::sync::Mutex::new(()),
            inner: Arc::new(Mutex::new(SessionInner {
                state: HandsFreeLifecycleState::Idle,
                active_session_id: 0,
                next_session_id: 1,
                active_stop_flag: None,
                active_join: None,
                active_voice_id: None,
                active_route_to_virtual: false,
                active_preview_on_speakers: false,
            })),
        }
    }

    pub fn current_state(&self) -> HandsFreeLifecycleState {
        self.inner.lock().unwrap().state
    }

    pub fn session_snapshot(&self) -> HandsFreeSessionSnapshot {
        self.inner.lock().unwrap().snapshot()
    }

    pub fn is_running_or_starting(&self) -> bool {
        matches!(
            self.current_state(),
            HandsFreeLifecycleState::Starting | HandsFreeLifecycleState::Running
        )
    }

    pub async fn start<B, S, C, V>(
        &self,
        config: HandsFreeStartConfig,
        backend: Arc<B>,
        sink: Arc<S>,
        converter: Arc<C>,
        vad: V,
        downsampler_factory: DownsamplerFactory,
    ) -> Result<HandsFreeLifecycleState, String>
    where
        B: HandsFreeBackend,
        S: HandsFreeEventSink,
        C: HandsFreeConverter,
        V: HandsFreeVad,
    {
        if !config.route_to_virtual && !config.preview_on_speakers {
            return Err(
                "Enable either 'Hear Output on Headphones / Speakers' or 'Inject into Virtual Mic' before starting Hands-Free Live Mode."
                    .into(),
            );
        }

        let _op = self.op_lock.lock().await;

        // Block restart if the previous session's daemon stop/flush has not been confirmed yet!
        // If a previous worker self-exited cleanly without an explicit stop(), await its handle.
        let leftover_join = {
            let mut guard = self.inner.lock().unwrap();
            if guard.state == HandsFreeLifecycleState::StopUnconfirmed {
                return Err(
                    "Local conversion stopped. Cable status unconfirmed. Click Retry Stop to reconcile the virtual cable before starting a new session."
                        .into(),
                );
            }
            if guard.state == HandsFreeLifecycleState::Running {
                return Ok(HandsFreeLifecycleState::Running);
            }
            guard.active_join.take()
        };
        if let Some(handle) = leftover_join {
            let _ = handle.await;
            // Re-check after awaiting self-exit in case self-exit cleanup entered StopUnconfirmed!
            if self.inner.lock().unwrap().state == HandsFreeLifecycleState::StopUnconfirmed {
                return Err(
                    "Local conversion stopped. Cable status unconfirmed. Click Retry Stop to reconcile the virtual cable before starting a new session."
                        .into(),
                );
            }
        }

        let (session_id, starting_snapshot) = {
            let mut guard = self.inner.lock().unwrap();
            let id = guard.next_session_id;
            guard.next_session_id += 1;
            guard.active_session_id = id;
            guard.state = HandsFreeLifecycleState::Starting;
            guard.active_voice_id = Some(config.voice_id.clone());
            guard.active_route_to_virtual = config.route_to_virtual;
            guard.active_preview_on_speakers = config.preview_on_speakers;
            (id, guard.snapshot())
        };
        sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Starting));
        sink.emit(HandsFreeEvent::Snapshot(starting_snapshot));

        let initial_downsampler = match (downsampler_factory)() {
            Ok(ds) => ds,
            Err(e) => {
                self.rollback_failed_start(session_id, &*sink);
                return Err(format!("Failed to initialize 48->16 kHz resampler: {e}"));
            }
        };

        // Explicit local-only speaker preview (`!route_to_virtual`) is allowed while the virtual
        // cable stays safely Muted; virtual call transmission (`route_to_virtual`) requires
        // `OutputMode::Converted` and suppresses capture whenever Muted.
        let allow_when_muted = !config.route_to_virtual;
        let tap_gen = match backend.start_tap(allow_when_muted).await {
            Ok(g) => g,
            Err(e) => {
                self.rollback_failed_start(session_id, &*sink);
                return Err(e);
            }
        };

        let stop_flag = Arc::new(AtomicBool::new(false));
        let latest_gen = Arc::new(AtomicU64::new(tap_gen));
        let inner_clone = Arc::clone(&self.inner);
        let stop_clone = Arc::clone(&stop_flag);
        let sink_clone = Arc::clone(&sink);

        let handle = tokio::spawn(async move {
            run_session_worker(
                session_id,
                tap_gen,
                config,
                backend,
                Arc::clone(&sink_clone),
                converter,
                vad,
                initial_downsampler,
                downsampler_factory,
                Arc::clone(&stop_clone),
                latest_gen,
                Arc::clone(&inner_clone),
            )
            .await;
        });

        let running_snapshot = {
            let mut guard = self.inner.lock().unwrap();
            guard.active_stop_flag = Some(stop_flag);
            guard.active_join = Some(handle);
            guard.state = HandsFreeLifecycleState::Running;
            guard.snapshot()
        };
        sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Running));
        sink.emit(HandsFreeEvent::Snapshot(running_snapshot));

        Ok(HandsFreeLifecycleState::Running)
    }

    pub async fn stop<B, S>(
        &self,
        backend: Arc<B>,
        sink: Arc<S>,
    ) -> Result<HandsFreeLifecycleState, String>
    where
        B: HandsFreeBackend,
        S: HandsFreeEventSink,
    {
        let _op = self.op_lock.lock().await;

        let (session_id, join_opt, was_idle, check_status_first, transition_snapshot) = {
            let mut guard = self.inner.lock().unwrap();
            let check_status_first = matches!(
                guard.state,
                HandsFreeLifecycleState::StopUnconfirmed | HandsFreeLifecycleState::Stopping
            );
            let was_idle =
                guard.state == HandsFreeLifecycleState::Idle && guard.active_join.is_none();
            let sid = guard.active_session_id;
            // Set external_stop atomically under the inner lock so a concurrent self-exit
            // worker cleanup can never race to publish a duplicate final state!
            if let Some(flag) = guard.active_stop_flag.take() {
                flag.store(true, Ordering::SeqCst);
            }
            let join = guard.active_join.take();
            if !was_idle {
                guard.state = HandsFreeLifecycleState::Stopping;
            }
            (sid, join, was_idle, check_status_first, guard.snapshot())
        };

        if was_idle {
            sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Idle));
            sink.emit(HandsFreeEvent::Snapshot(transition_snapshot));
            return Ok(HandsFreeLifecycleState::Idle);
        }

        sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Stopping));
        sink.emit(HandsFreeEvent::Snapshot(transition_snapshot));

        // Reconcile daemon tap deactivation & renderer flush acknowledgement immediately
        // before waiting for any blocked synthesis to finish.
        let reconcile_res = reconcile_stop_tap(&*backend, check_status_first).await;

        // Wait for the local worker (capture + inference tasks) to finish completely before publishing state.
        if let Some(handle) = join_opt {
            let _ = handle.await;
        }

        match reconcile_res {
            Ok(()) => {
                let final_snap = {
                    let mut guard = self.inner.lock().unwrap();
                    if guard.active_session_id == session_id {
                        guard.state = HandsFreeLifecycleState::Idle;
                        guard.active_voice_id = None;
                        guard.active_route_to_virtual = false;
                        guard.active_preview_on_speakers = false;
                    }
                    guard.snapshot()
                };
                sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Idle));
                sink.emit(HandsFreeEvent::Snapshot(final_snap));
                Ok(HandsFreeLifecycleState::Idle)
            }
            Err(err_msg) => {
                let unconfirmed_snap = {
                    let mut guard = self.inner.lock().unwrap();
                    if guard.active_session_id == session_id {
                        guard.state = HandsFreeLifecycleState::StopUnconfirmed;
                    }
                    guard.snapshot()
                };
                sink.emit(HandsFreeEvent::State(
                    HandsFreeLifecycleState::StopUnconfirmed,
                ));
                sink.emit(HandsFreeEvent::Snapshot(unconfirmed_snap));
                sink.emit(HandsFreeEvent::Error(err_msg.clone()));
                Err(err_msg)
            }
        }
    }

    fn rollback_failed_start<S: HandsFreeEventSink>(&self, session_id: u64, sink: &S) {
        let snap = {
            let mut guard = self.inner.lock().unwrap();
            if guard.active_session_id == session_id {
                guard.state = HandsFreeLifecycleState::Idle;
                guard.active_stop_flag = None;
                guard.active_join = None;
                guard.active_voice_id = None;
                guard.active_route_to_virtual = false;
                guard.active_preview_on_speakers = false;
            }
            guard.snapshot()
        };
        sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Idle));
        sink.emit(HandsFreeEvent::Snapshot(snap));
    }
}

impl Default for HandsFreeController {
    fn default() -> Self {
        Self::new()
    }
}

/// Reconcile daemon live-tap shutdown & renderer flush confirmation:
/// - If retrying an unconfirmed stop, queries daemon status first so an already-silent daemon
///   reconciles cleanly to `Idle` without restarting capture.
/// - Calls `stop_tap()`. On error, queries `query_tap_status()` to distinguish a lost IPC reply
///   (daemon actually deactivated tap & confirmed flush -> `Ok(())`) from a genuine failure
///   before delivery or unconfirmed flush (`Err("Local conversion stopped. Cable status unconfirmed...")`).
async fn reconcile_stop_tap<B: HandsFreeBackend>(
    backend: &B,
    check_status_first: bool,
) -> Result<(), String> {
    if check_status_first {
        if let Ok(st) = backend.query_tap_status().await {
            if !st.tap_active && st.flush_confirmed {
                return Ok(());
            }
        }
    }

    match backend.stop_tap().await {
        Ok(()) => Ok(()),
        Err(stop_err) => {
            // Check whether the daemon actually processed Stop and only the reply was lost.
            match backend.query_tap_status().await {
                Ok(st) if !st.tap_active && st.flush_confirmed => Ok(()),
                Ok(st) => Err(format!(
                    "Local conversion stopped. Cable status unconfirmed ({stop_err}; daemon reports tap_active={}, flush_confirmed={}). Click Retry Stop to confirm the cable is silent.",
                    st.tap_active, st.flush_confirmed
                )),
                Err(status_err) => Err(format!(
                    "Local conversion stopped. Cable status unconfirmed ({stop_err}; status check failed: {status_err}). Click Retry Stop to confirm the cable is silent."
                )),
            }
        }
    }
}

enum ChunkMsg {
    Pcm(Vec<f32>),
    Finish,
    Abort,
}

#[allow(clippy::too_many_arguments)]
async fn run_session_worker<B, S, C, V>(
    session_id: u64,
    initial_gen: u64,
    config: HandsFreeStartConfig,
    backend: Arc<B>,
    sink: Arc<S>,
    converter: Arc<C>,
    mut vad: V,
    mut downsampler: StreamingSincResampler,
    downsampler_factory: DownsamplerFactory,
    external_stop: Arc<AtomicBool>,
    latest_gen: Arc<AtomicU64>,
    inner: Arc<Mutex<SessionInner>>,
) where
    B: HandsFreeBackend,
    S: HandsFreeEventSink,
    C: HandsFreeConverter,
    V: HandsFreeVad,
{
    let (clause_tx, mut clause_rx) =
        mpsc::channel::<QueuedClause>(config.clause_queue_capacity.max(1));
    // Internal fatal abort flag set when capture or inference hits a non-recoverable error
    // (distinct from `external_stop` so self-exit cleanup still runs and reconciles daemon stop!).
    let worker_abort = Arc::new(AtomicBool::new(false));

    // Decoupled inference + streaming playback task: runs concurrently with capture polling so
    // slow clauses do not starve `PollLiveStreamAudio`.
    let inf_backend = Arc::clone(&backend);
    let inf_sink = Arc::clone(&sink);
    let inf_converter = Arc::clone(&converter);
    let inf_ext_stop = Arc::clone(&external_stop);
    let inf_abort = Arc::clone(&worker_abort);
    let inf_latest_gen = Arc::clone(&latest_gen);
    let inf_voice = config.voice_id.clone();
    let inf_glossary = config.glossary.clone();
    let inf_route_v = config.route_to_virtual;
    let inf_preview_s = config.preview_on_speakers;
    let inf_mimi_batch = config.mimi_batch_frames;

    let inference_task = tokio::spawn(async move {
        let mut drain_gen = initial_gen;
        let mut playback_drain_deadline = Instant::now();

        while let Some(job) = clause_rx.recv().await {
            if inf_ext_stop.load(Ordering::Acquire) || inf_abort.load(Ordering::Acquire) {
                break;
            }
            let current_gen = inf_latest_gen.load(Ordering::Acquire);
            if current_gen != drain_gen {
                drain_gen = current_gen;
                playback_drain_deadline = Instant::now();
            }
            // Drop any queued clause from an older generation (before a mute/mode transition)
            if job.generation != current_gen {
                continue;
            }

            let clause = job.clause;
            let clause_id = clause.clause_id;
            let clause_gen = job.generation;
            let clause_in_sec = clause.samples_16k.len() as f32 / ASR_SAMPLE_RATE as f32;
            let samples_16k = clause.samples_16k;

            let (chunk_tx, mut chunk_rx) = mpsc::unbounded_channel::<ChunkMsg>();
            let sender_backend = Arc::clone(&inf_backend);
            let sender_ext_stop = Arc::clone(&inf_ext_stop);
            let sender_abort = Arc::clone(&inf_abort);
            let sender_latest_gen = Arc::clone(&inf_latest_gen);

            let sender_task = tokio::spawn(async move {
                let mut preview_acc: Vec<f32> = Vec::new();
                let mut first_err: Option<String> = None;
                let mut aborted = false;
                let mut emitted_any_virtual = false;
                while let Some(msg) = chunk_rx.recv().await {
                    if sender_ext_stop.load(Ordering::Acquire)
                        || sender_abort.load(Ordering::Acquire)
                        || sender_latest_gen.load(Ordering::Acquire) != clause_gen
                    {
                        preview_acc.clear();
                        aborted = true;
                        break;
                    }
                    match msg {
                        ChunkMsg::Pcm(pcm_24k) => {
                            if inf_preview_s {
                                preview_acc.extend_from_slice(&pcm_24k);
                            }
                            if inf_route_v && first_err.is_none() {
                                emitted_any_virtual = true;
                                if let Err(e) = sender_backend
                                    .push_converted_pcm(
                                        clause_gen,
                                        POCKET_TTS_SAMPLE_RATE,
                                        pcm_24k,
                                        false,
                                    )
                                    .await
                                {
                                    first_err = Some(e);
                                }
                            }
                        }
                        ChunkMsg::Finish => {
                            if inf_route_v && emitted_any_virtual && first_err.is_none() {
                                if let Err(e) = sender_backend
                                    .push_converted_pcm(
                                        clause_gen,
                                        POCKET_TTS_SAMPLE_RATE,
                                        Vec::new(),
                                        true,
                                    )
                                    .await
                                {
                                    first_err = Some(e);
                                }
                            }
                        }
                        ChunkMsg::Abort => {
                            preview_acc.clear();
                            aborted = true;
                            break;
                        }
                    }
                }
                if !aborted
                    && inf_preview_s
                    && !preview_acc.is_empty()
                    && !sender_ext_stop.load(Ordering::Acquire)
                    && !sender_abort.load(Ordering::Acquire)
                    && sender_latest_gen.load(Ordering::Acquire) == clause_gen
                {
                    if let Err(e) = sender_backend.play_local_preview(preview_acc).await {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                }
                first_err
            });

            let conv = Arc::clone(&inf_converter);
            let v_id = inf_voice.clone();
            let gl = inf_glossary.clone();
            let cb_ext_stop = Arc::clone(&inf_ext_stop);
            let cb_abort = Arc::clone(&inf_abort);
            let metrics_res = tokio::task::spawn_blocking(move || {
                let mut cb = |pcm_24k: &[f32]| {
                    if !cb_ext_stop.load(Ordering::Acquire) && !cb_abort.load(Ordering::Acquire) {
                        let _ = chunk_tx.send(ChunkMsg::Pcm(pcm_24k.to_vec()));
                    }
                };
                let res = conv.convert_clause_streaming(
                    &samples_16k,
                    &v_id,
                    &gl,
                    inf_mimi_batch,
                    &mut cb,
                );
                if cb_ext_stop.load(Ordering::Acquire) || cb_abort.load(Ordering::Acquire) {
                    let _ = chunk_tx.send(ChunkMsg::Abort);
                } else {
                    match &res {
                        Ok(_) => {
                            let _ = chunk_tx.send(ChunkMsg::Finish);
                        }
                        Err(_) => {
                            let _ = chunk_tx.send(ChunkMsg::Abort);
                        }
                    }
                }
                res
            })
            .await
            .map_err(|e| e.to_string());

            let playback_error = sender_task.await.unwrap_or(None);

            if inf_ext_stop.load(Ordering::Acquire)
                || inf_abort.load(Ordering::Acquire)
                || inf_latest_gen.load(Ordering::Acquire) != clause_gen
            {
                continue;
            }

            match metrics_res {
                Ok(Ok(m)) => {
                    if !m.transcript.trim().is_empty() {
                        let now = Instant::now();
                        playback_drain_deadline = playback_drain_deadline.max(now)
                            + Duration::from_secs_f32(m.audio_duration_sec.max(0.0));
                        let queued_backlog_sec = playback_drain_deadline
                            .saturating_duration_since(now)
                            .as_secs_f32();
                        inf_sink.emit(HandsFreeEvent::Clause(HandsFreeClauseEvent {
                            clause_id,
                            transcript: m.transcript,
                            normalized_text: m.normalized_text,
                            voice_id: m.voice_id,
                            split_reason: format!("{:?}", clause.reason),
                            input_duration_sec: clause_in_sec,
                            output_duration_sec: m.audio_duration_sec,
                            asr_ms: m.asr_ms,
                            tts_first_chunk_ms: m.tts_first_chunk_ms,
                            first_audio_from_start_ms: m.first_audio_from_start_ms,
                            tts_total_ms: m.tts_total_ms,
                            cumulative_backlog_sec: queued_backlog_sec,
                            backlog_warning: queued_backlog_sec > 3.5,
                            playback_error,
                            route_to_virtual: inf_route_v,
                            preview_on_speakers: inf_preview_s,
                        }));
                    }
                }
                Ok(Err(ClauseConvertError::EngineUnavailable(reason))) => {
                    // Set cancellation BEFORE emitting the fatal notification!
                    inf_abort.store(true, Ordering::SeqCst);
                    inf_sink.emit(HandsFreeEvent::Error(format!(
                        "Stopping Hands-Free streaming: clause #{clause_id} failed because the live engine is unavailable ({reason})."
                    )));
                    break;
                }
                Ok(Err(ClauseConvertError::ClauseFailed(reason))) => {
                    // Recoverable per-clause failure: warn with clause ID, NEVER auto-replay speech
                    // that may have partially reached the listener, and keep streaming subsequent clauses.
                    inf_sink.emit(HandsFreeEvent::Warning(format!(
                        "Skipped clause #{clause_id} due to conversion error ({reason}). Streaming is still active; audio was not auto-replayed."
                    )));
                }
                Err(join_err) => {
                    // Set cancellation BEFORE emitting the fatal notification!
                    inf_abort.store(true, Ordering::SeqCst);
                    inf_sink.emit(HandsFreeEvent::Error(format!(
                        "Stopping Hands-Free streaming: conversion task failed on clause #{clause_id} ({join_err})."
                    )));
                    break;
                }
            }
        }
    });

    // Capture + downsampling + VAD polling loop
    let mut active_gen = initial_gen;
    let mut pcm_16k_buf = Vec::with_capacity(2048);
    let mut poll_failure_count: usize = 0;
    let mut poll_outage_started: Option<Instant> = None;

    while !external_stop.load(Ordering::Acquire) && !worker_abort.load(Ordering::Acquire) {
        tokio::time::sleep(config.poll_interval).await;
        if external_stop.load(Ordering::Acquire) || worker_abort.load(Ordering::Acquire) {
            break;
        }

        let attempt_started = Instant::now();
        let polled = match backend.poll_audio().await {
            Ok(p) => {
                poll_failure_count = 0;
                poll_outage_started = None;
                p
            }
            Err(err) => {
                if external_stop.load(Ordering::Acquire) || worker_abort.load(Ordering::Acquire) {
                    break;
                }
                poll_failure_count += 1;
                let started = *poll_outage_started.get_or_insert(attempt_started);
                let elapsed = started.elapsed();
                if poll_failure_count == 1 {
                    sink.emit(HandsFreeEvent::Warning(format!(
                        "Audio daemon connection interrupted ({err}). Retrying live capture poll..."
                    )));
                }
                if poll_failure_count >= config.poll_max_consecutive_failures.max(1)
                    || elapsed >= config.poll_max_outage_duration
                {
                    worker_abort.store(true, Ordering::SeqCst);
                    sink.emit(HandsFreeEvent::Error(format!(
                        "Stopping Hands-Free streaming: audio daemon capture poll failed {} consecutive time(s) over {:.1}s ({err}).",
                        poll_failure_count,
                        elapsed.as_secs_f32()
                    )));
                    break;
                }
                continue;
            }
        };

        if !polled.tap_active {
            if !external_stop.load(Ordering::Acquire) && !worker_abort.load(Ordering::Acquire) {
                worker_abort.store(true, Ordering::SeqCst);
                sink.emit(HandsFreeEvent::Error(
                    "Stopping Hands-Free streaming: live capture tap stopped by daemon.".into(),
                ));
            }
            break;
        }

        // Recoverable overload drops emit a Warning — NEVER an Error and NEVER flip UI to Stopped!
        if polled.dropped_blocks > 0 {
            sink.emit(HandsFreeEvent::Warning(format!(
                "Overload: dropped {} captured 10 ms audio block(s) while busy. Streaming is still active.",
                polled.dropped_blocks
            )));
        }

        if polled.generation != active_gen {
            // Audio route/mute changed -> reset VAD, input downsampler history & generation token.
            // On resampler reset failure, stop explicitly instead of continuing with stale history!
            // Crucially, do NOT `continue` past `polled.samples_48k` because the daemon already
            // filtered out older generations and this batch may contain the first 100 ms of fresh speech!
            active_gen = polled.generation;
            latest_gen.store(active_gen, Ordering::Release);
            vad.reset();
            match (downsampler_factory)() {
                Ok(fresh_ds) => {
                    downsampler = fresh_ds;
                }
                Err(e) => {
                    worker_abort.store(true, Ordering::SeqCst);
                    sink.emit(HandsFreeEvent::Error(format!(
                        "Stopping Hands-Free streaming: failed to reset 48->16 kHz resampler ({e})."
                    )));
                    break;
                }
            }
        }

        if polled.samples_48k.is_empty() {
            continue;
        }

        pcm_16k_buf.clear();
        if let Err(e) = downsampler.push(&polled.samples_48k, &mut pcm_16k_buf) {
            worker_abort.store(true, Ordering::SeqCst);
            sink.emit(HandsFreeEvent::Error(format!(
                "Stopping Hands-Free streaming: resampler failed ({e})."
            )));
            break;
        }
        if pcm_16k_buf.is_empty() {
            continue;
        }

        let clauses = match vad.push_samples_16k(&pcm_16k_buf) {
            Ok(c) => c,
            Err(e) => {
                worker_abort.store(true, Ordering::SeqCst);
                sink.emit(HandsFreeEvent::Error(format!(
                    "Stopping Hands-Free streaming: VAD error ({e})."
                )));
                break;
            }
        };

        for clause in clauses {
            if external_stop.load(Ordering::Acquire) || worker_abort.load(Ordering::Acquire) {
                break;
            }
            if clause_tx
                .try_send(QueuedClause {
                    generation: active_gen,
                    clause,
                })
                .is_err()
            {
                sink.emit(HandsFreeEvent::Warning(
                    "Overload: inference queue is full; dropped one spoken clause to stay live."
                        .into(),
                ));
            }
        }
    }

    // Signal cancellation to inference & sender immediately and close the queue so queued
    // clauses cannot start and in-flight blocked synthesis drops late chunks!
    worker_abort.store(true, Ordering::SeqCst);
    drop(clause_tx);

    // Self-exit path: immediately transition to `Stopping` and invalidate/flush the daemon tap
    // BEFORE awaiting `inference_task` so an in-flight blocked conversion cannot transmit late
    // audio while capture is already failing.
    let mut self_exit_reconcile: Option<Result<(), String>> = None;
    let stopping_snap = {
        let mut guard = inner.lock().unwrap();
        if !external_stop.load(Ordering::Acquire)
            && guard.active_session_id == session_id
            && guard.state == HandsFreeLifecycleState::Running
        {
            guard.state = HandsFreeLifecycleState::Stopping;
            Some(guard.snapshot())
        } else {
            None
        }
    };
    if let Some(snap) = stopping_snap {
        sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Stopping));
        sink.emit(HandsFreeEvent::Snapshot(snap));
        self_exit_reconcile = Some(reconcile_stop_tap(&*backend, false).await);
    }

    // Always wait for inference_task + sender_task teardown to finish before publishing final state!
    let _ = inference_task.await;

    // Publish final state ONLY if an explicit `stop()` did not take over while we were tearing down!
    if let Some(reconcile_res) = self_exit_reconcile {
        let mut guard = inner.lock().unwrap();
        if !external_stop.load(Ordering::Acquire) && guard.active_session_id == session_id {
            guard.active_stop_flag = None;
            match reconcile_res {
                Ok(()) => {
                    guard.state = HandsFreeLifecycleState::Idle;
                    guard.active_voice_id = None;
                    guard.active_route_to_virtual = false;
                    guard.active_preview_on_speakers = false;
                    let snap = guard.snapshot();
                    drop(guard);
                    sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Idle));
                    sink.emit(HandsFreeEvent::Snapshot(snap));
                }
                Err(err_msg) => {
                    guard.state = HandsFreeLifecycleState::StopUnconfirmed;
                    let snap = guard.snapshot();
                    drop(guard);
                    sink.emit(HandsFreeEvent::State(
                        HandsFreeLifecycleState::StopUnconfirmed,
                    ));
                    sink.emit(HandsFreeEvent::Snapshot(snap));
                    sink.emit(HandsFreeEvent::Error(err_msg));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    use accentflow_ai::live_vad::ClauseEndReason;
    use accentflow_audio::AudioEngine;
    use accentflow_protocol::{OutputMode, RNNOISE_FRAME_SIZE};

    #[derive(Default)]
    struct CollectingSink {
        events: Mutex<Vec<HandsFreeEvent>>,
    }

    impl CollectingSink {
        fn snapshot(&self) -> Vec<HandsFreeEvent> {
            self.events.lock().unwrap().clone()
        }
    }

    impl HandsFreeEventSink for CollectingSink {
        fn emit(&self, event: HandsFreeEvent) {
            self.events.lock().unwrap().push(event);
        }
    }

    #[derive(Clone, Copy)]
    enum StopFaultMode {
        Normal,
        /// IPC fails before reaching daemon: tap remains active!
        FailBeforeDelivery,
        /// Daemon deactivates tap & confirms flush, then reply is lost over IPC.
        LostReplyAfterStop,
    }

    enum PollScriptItem {
        Ok(PollAudioResult),
        Err { msg: String, delay: Duration },
    }

    struct MockBackend {
        tap_active: AtomicBool,
        flush_confirmed: AtomicBool,
        generation: AtomicU64,
        polls: Mutex<VecDeque<PollScriptItem>>,
        default_poll_err: Mutex<Option<(String, Duration)>>,
        fail_status_queries: AtomicBool,
        pushed_pcm: Mutex<Vec<(u64, Vec<f32>)>>,
        local_previews: Mutex<Vec<Vec<f32>>>,
        start_calls: AtomicUsize,
        stop_calls: AtomicUsize,
        status_calls: AtomicUsize,
        poll_calls: AtomicUsize,
        stop_faults: Mutex<VecDeque<StopFaultMode>>,
        last_allow_when_muted: Mutex<Option<bool>>,
    }

    impl MockBackend {
        fn new(initial_gen: u64) -> Self {
            Self {
                tap_active: AtomicBool::new(false),
                flush_confirmed: AtomicBool::new(true),
                generation: AtomicU64::new(initial_gen),
                polls: Mutex::new(VecDeque::new()),
                default_poll_err: Mutex::new(None),
                fail_status_queries: AtomicBool::new(false),
                pushed_pcm: Mutex::new(Vec::new()),
                local_previews: Mutex::new(Vec::new()),
                start_calls: AtomicUsize::new(0),
                stop_calls: AtomicUsize::new(0),
                status_calls: AtomicUsize::new(0),
                poll_calls: AtomicUsize::new(0),
                stop_faults: Mutex::new(VecDeque::new()),
                last_allow_when_muted: Mutex::new(None),
            }
        }

        fn enqueue_poll(&self, res: PollAudioResult) {
            self.polls.lock().unwrap().push_back(PollScriptItem::Ok(res));
        }

        fn enqueue_poll_err(&self, msg: impl Into<String>, delay: Duration) {
            self.polls.lock().unwrap().push_back(PollScriptItem::Err {
                msg: msg.into(),
                delay,
            });
        }

        fn set_default_poll_err(&self, err: Option<(String, Duration)>) {
            *self.default_poll_err.lock().unwrap() = err;
        }

        fn enqueue_stop_fault(&self, mode: StopFaultMode) {
            self.stop_faults.lock().unwrap().push_back(mode);
        }
    }

    impl HandsFreeBackend for MockBackend {
        fn start_tap(&self, allow_when_muted: bool) -> BoxFuture<'_, Result<u64, String>> {
            Box::pin(async move {
                self.start_calls.fetch_add(1, Ordering::SeqCst);
                *self.last_allow_when_muted.lock().unwrap() = Some(allow_when_muted);
                self.tap_active.store(true, Ordering::SeqCst);
                self.flush_confirmed.store(true, Ordering::SeqCst);
                let g = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(g)
            })
        }

        fn stop_tap(&self) -> BoxFuture<'_, Result<(), String>> {
            Box::pin(async move {
                self.stop_calls.fetch_add(1, Ordering::SeqCst);
                let fault = self
                    .stop_faults
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or(StopFaultMode::Normal);
                match fault {
                    StopFaultMode::Normal => {
                        self.tap_active.store(false, Ordering::SeqCst);
                        self.flush_confirmed.store(true, Ordering::SeqCst);
                        self.generation.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    }
                    StopFaultMode::FailBeforeDelivery => {
                        // Tap stays active on daemon!
                        Err("simulated pipe error before daemon delivery".into())
                    }
                    StopFaultMode::LostReplyAfterStop => {
                        // Daemon actually deactivated tap & confirmed flush, but IPC reply was lost!
                        self.tap_active.store(false, Ordering::SeqCst);
                        self.flush_confirmed.store(true, Ordering::SeqCst);
                        self.generation.fetch_add(1, Ordering::SeqCst);
                        Err("simulated IPC timeout after daemon processed stop".into())
                    }
                }
            })
        }

        fn query_tap_status(&self) -> BoxFuture<'_, Result<TapStatus, String>> {
            Box::pin(async move {
                self.status_calls.fetch_add(1, Ordering::SeqCst);
                if self.fail_status_queries.load(Ordering::Acquire) {
                    return Err("simulated pipe unreachable on status query".into());
                }
                Ok(TapStatus {
                    tap_active: self.tap_active.load(Ordering::Acquire),
                    generation: self.generation.load(Ordering::Acquire),
                    flush_confirmed: self.flush_confirmed.load(Ordering::Acquire),
                })
            })
        }

        fn poll_audio(&self) -> BoxFuture<'_, Result<PollAudioResult, String>> {
            Box::pin(async move {
                self.poll_calls.fetch_add(1, Ordering::SeqCst);
                let next = self.polls.lock().unwrap().pop_front();
                match next {
                    Some(PollScriptItem::Ok(p)) => return Ok(p),
                    Some(PollScriptItem::Err { msg, delay }) => {
                        if !delay.is_zero() {
                            tokio::time::sleep(delay).await;
                        }
                        return Err(msg);
                    }
                    None => {}
                }
                let default_err = self.default_poll_err.lock().unwrap().clone();
                if let Some((msg, delay)) = default_err {
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    return Err(msg);
                }
                Ok(PollAudioResult {
                    samples_48k: Vec::new(),
                    generation: self.generation.load(Ordering::Acquire),
                    tap_active: self.tap_active.load(Ordering::Acquire),
                    dropped_blocks: 0,
                })
            })
        }

        fn push_converted_pcm(
            &self,
            generation: u64,
            _sample_rate: u32,
            samples: Vec<f32>,
            _is_final: bool,
        ) -> BoxFuture<'_, Result<(), String>> {
            Box::pin(async move {
                if !samples.is_empty() {
                    self.pushed_pcm.lock().unwrap().push((generation, samples));
                }
                Ok(())
            })
        }

        fn play_local_preview(&self, pcm_24k: Vec<f32>) -> BoxFuture<'_, Result<(), String>> {
            Box::pin(async move {
                self.local_previews.lock().unwrap().push(pcm_24k);
                Ok(())
            })
        }
    }

    /// Recording VAD that captures every reset and every 16 kHz sample pushed into it,
    /// optionally emitting a clause whenever non-empty samples arrive.
    struct RecordingVad {
        resets: Arc<AtomicUsize>,
        received_samples: Arc<Mutex<Vec<f32>>>,
        emit_clauses: bool,
        next_clause_id: usize,
    }

    impl RecordingVad {
        fn new(emit_clauses: bool) -> (Self, Arc<AtomicUsize>, Arc<Mutex<Vec<f32>>>) {
            let resets = Arc::new(AtomicUsize::new(0));
            let received = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    resets: Arc::clone(&resets),
                    received_samples: Arc::clone(&received),
                    emit_clauses,
                    next_clause_id: 1,
                },
                resets,
                received,
            )
        }
    }

    impl HandsFreeVad for RecordingVad {
        fn reset(&mut self) {
            self.resets.fetch_add(1, Ordering::SeqCst);
        }

        fn push_samples_16k(&mut self, samples_16k: &[f32]) -> Result<Vec<LiveClause>, String> {
            self.received_samples
                .lock()
                .unwrap()
                .extend_from_slice(samples_16k);
            if self.emit_clauses && !samples_16k.is_empty() {
                let id = self.next_clause_id;
                self.next_clause_id += 1;
                return Ok(vec![LiveClause {
                    clause_id: id,
                    start_sample: 0,
                    end_sample: samples_16k.len(),
                    start_sec: 0.0,
                    end_sec: samples_16k.len() as f32 / ASR_SAMPLE_RATE as f32,
                    peak_prob: 0.95,
                    reason: ClauseEndReason::Pause,
                    samples_16k: samples_16k.to_vec(),
                }]);
            }
            Ok(Vec::new())
        }
    }

    struct ControllableConverter {
        /// Optional gate to pause the very first synthesis call until test releases it.
        pause_first_started: Option<Arc<tokio::sync::Notify>>,
        pause_first_release: Option<Arc<std::sync::Barrier>>,
        call_count: AtomicUsize,
    }

    impl ControllableConverter {
        fn instant() -> Self {
            Self {
                pause_first_started: None,
                pause_first_release: None,
                call_count: AtomicUsize::new(0),
            }
        }

        fn blocking_first() -> (Self, Arc<tokio::sync::Notify>, Arc<std::sync::Barrier>) {
            let started = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(std::sync::Barrier::new(2));
            (
                Self {
                    pause_first_started: Some(Arc::clone(&started)),
                    pause_first_release: Some(Arc::clone(&release)),
                    call_count: AtomicUsize::new(0),
                },
                started,
                release,
            )
        }
    }

    impl HandsFreeConverter for ControllableConverter {
        fn convert_clause_streaming(
            &self,
            _samples_16k: &[f32],
            voice_id: &str,
            _glossary: &[(String, String)],
            _mimi_batch_frames: usize,
            on_chunk: &mut (dyn FnMut(&[f32]) + Send),
        ) -> Result<StreamingPhraseMetrics, ClauseConvertError> {
            let idx = self.call_count.fetch_add(1, Ordering::SeqCst);
            if idx == 0 {
                if let (Some(started), Some(release)) = (
                    self.pause_first_started.as_ref(),
                    self.pause_first_release.as_ref(),
                ) {
                    started.notify_one();
                    release.wait();
                }
            }
            let chunk = vec![0.42_f32; 2400];
            on_chunk(&chunk);
            Ok(StreamingPhraseMetrics {
                transcript: format!("clause-{}", idx + 1),
                normalized_text: format!("clause-{}", idx + 1),
                voice_id: voice_id.to_string(),
                asr_ms: 10,
                tts_first_chunk_ms: Some(15),
                tts_total_ms: 25,
                total_ms: 35,
                first_audio_from_start_ms: Some(25),
                audio_samples_24k: chunk.len(),
                audio_duration_sec: chunk.len() as f32 / POCKET_TTS_SAMPLE_RATE as f32,
            })
        }
    }

    fn fast_config(route_to_virtual: bool, preview_on_speakers: bool) -> HandsFreeStartConfig {
        HandsFreeStartConfig {
            voice_id: "stuart_bell".into(),
            glossary: Vec::new(),
            route_to_virtual,
            preview_on_speakers,
            poll_interval: Duration::from_millis(5),
            poll_max_consecutive_failures: 4,
            poll_max_outage_duration: Duration::from_secs(2),
            mimi_batch_frames: 4,
            clause_queue_capacity: 8,
        }
    }

    /// Round 13 Finding 1:
    /// An injected capture drop emits a Warning, NEVER emits Error or flips state to Idle,
    /// Stop works on the first click, and the receiver goes silent afterward.
    #[tokio::test]
    async fn injected_drop_emits_warning_keeps_running_and_first_stop_silences_receiver() {
        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());
        let (vad, _, _) = RecordingVad::new(true);

        let st = controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                default_downsampler_factory(),
            )
            .await
            .unwrap();
        assert_eq!(st, HandsFreeLifecycleState::Running);

        // Inject a poll reporting 5 dropped blocks while streaming
        backend.enqueue_poll(PollAudioResult {
            samples_48k: Vec::new(),
            generation: 1,
            tap_active: true,
            dropped_blocks: 5,
        });

        tokio::time::sleep(Duration::from_millis(40)).await;

        // MUST emit Warning, MUST emit ZERO Error, MUST remain Running!
        let events = sink.snapshot();
        assert!(
            events.iter().any(|e| matches!(e, HandsFreeEvent::Warning(m) if m.contains("5"))),
            "expected Warning for 5 dropped blocks, got {events:?}"
        );
        assert!(
            !events.iter().any(|e| matches!(e, HandsFreeEvent::Error(_))),
            "recoverable drop MUST NOT emit fatal Error: {events:?}"
        );
        assert_eq!(
            controller.current_state(),
            HandsFreeLifecycleState::Running,
            "worker MUST remain Running after recoverable capture drop"
        );

        // First click on Stop cleanly stops tap and transitions to Idle
        let after_stop = controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
        assert_eq!(after_stop, HandsFreeLifecycleState::Idle);
        assert_eq!(controller.current_state(), HandsFreeLifecycleState::Idle);
        assert_eq!(backend.stop_calls.load(Ordering::SeqCst), 1);

        // Any poll after stop produces zero receiver transmission
        let pushed_before = backend.pushed_pcm.lock().unwrap().len();
        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.5_f32; RNNOISE_FRAME_SIZE * 10],
            generation: 1,
            tap_active: false,
            dropped_blocks: 0,
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(
            backend.pushed_pcm.lock().unwrap().len(),
            pushed_before,
            "receiver MUST remain silent after first Stop click"
        );
    }

    /// Round 13 Finding 2 (actual worker + generation transition):
    /// When a poll crosses a generation boundary and returns fresh post-unmute audio (4,800 samples),
    /// the worker resets VAD + downsampler AND processes the fresh batch immediately without
    /// discarding it via `continue`, while old-generation markers never reach VAD.
    #[tokio::test]
    async fn generation_transition_resets_vad_and_preserves_fresh_samples_from_same_poll() {
        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());
        let (vad, resets, received) = RecordingVad::new(false);

        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        // Simulate daemon after unmute (gen 1 -> 2 Muted -> 3 Converted):
        // Daemon already stripped old gen-1/2 markers and returns 4,800 fresh gen-3 samples (value 0.75).
        backend.generation.store(3, Ordering::SeqCst);
        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.75_f32; RNNOISE_FRAME_SIZE * 10],
            generation: 3,
            tap_active: true,
            dropped_blocks: 0,
        });

        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(
            resets.load(Ordering::SeqCst),
            1,
            "VAD must be reset on generation transition"
        );
        let got = received.lock().unwrap().clone();
        assert!(
            got.len() > 1000,
            "fresh 4,800 samples on the transition poll MUST NOT be discarded (got {} 16k samples)",
            got.len()
        );
        // Check interior steady-state samples reflect the fresh 0.75 signal (not 0.25 old marker)
        let tail = &got[got.len() / 2..];
        let mean: f32 = tail.iter().copied().sum::<f32>() / tail.len() as f32;
        assert!(
            (mean - 0.75).abs() < 0.05,
            "expected fresh 0.75 signal in VAD, got mean={mean}"
        );

        controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
    }

    /// Round 13 Finding 2 (failure path):
    /// If recreating the downsampler fails during a generation transition, the worker MUST stop
    /// explicitly and emit a fatal Error + Idle state (never continue with stale filter history).
    #[tokio::test]
    async fn resampler_reset_failure_on_generation_change_stops_worker_explicitly() {
        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());
        let (vad, _, _) = RecordingVad::new(false);

        let factory_calls = Arc::new(AtomicUsize::new(0));
        let fc = Arc::clone(&factory_calls);
        let failing_factory: DownsamplerFactory = Arc::new(move || {
            let n = fc.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                StreamingSincResampler::new(CANONICAL_SAMPLE_RATE, ASR_SAMPLE_RATE, 1024)
            } else {
                Err("injected resampler reset failure".into())
            }
        });

        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                failing_factory,
            )
            .await
            .unwrap();

        backend.generation.store(2, Ordering::SeqCst);
        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.5_f32; RNNOISE_FRAME_SIZE * 10],
            generation: 2,
            tap_active: true,
            dropped_blocks: 0,
        });

        tokio::time::sleep(Duration::from_millis(60)).await;

        assert_eq!(
            controller.current_state(),
            HandsFreeLifecycleState::Idle,
            "worker MUST stop explicitly when resampler reset fails"
        );
        let events = sink.snapshot();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, HandsFreeEvent::Error(m) if m.contains("resampler"))),
            "expected explicit resampler reset Error, got {events:?}"
        );
        assert!(backend.stop_calls.load(Ordering::SeqCst) >= 1);
    }

    /// Round 13 Finding 3:
    /// Fresh launch defaults (`preview_on_speakers = true`, `route_to_virtual = false`, cable `Muted`)
    /// MUST capture cleanly into local speaker preview without enabling the virtual cable, while
    /// virtual-call mode (`route_to_virtual = true`) MUST reject starting while Muted.
    #[tokio::test]
    async fn default_local_preview_captures_while_virtual_cable_stays_muted() {
        struct RealEngineBackend {
            engine: Arc<AudioEngine>,
            virtual_pushes: AtomicUsize,
            local_previews: Mutex<Vec<Vec<f32>>>,
        }

        impl HandsFreeBackend for RealEngineBackend {
            fn start_tap(&self, allow_when_muted: bool) -> BoxFuture<'_, Result<u64, String>> {
                Box::pin(async move {
                    self.engine
                        .start_live_stream_tap(allow_when_muted)
                        .map_err(|e| e.to_string())
                })
            }

            fn stop_tap(&self) -> BoxFuture<'_, Result<(), String>> {
                Box::pin(async move { self.engine.stop_live_stream_tap().map_err(|e| e.to_string()) })
            }

            fn query_tap_status(&self) -> BoxFuture<'_, Result<TapStatus, String>> {
                Box::pin(async move {
                    let (tap_active, generation, flush_confirmed) =
                        self.engine.get_live_tap_status();
                    Ok(TapStatus {
                        tap_active,
                        generation,
                        flush_confirmed,
                    })
                })
            }

            fn poll_audio(&self) -> BoxFuture<'_, Result<PollAudioResult, String>> {
                Box::pin(async move {
                    let (samples_48k, generation, tap_active, dropped_blocks) =
                        self.engine.poll_live_stream_audio();
                    Ok(PollAudioResult {
                        samples_48k,
                        generation,
                        tap_active,
                        dropped_blocks,
                    })
                })
            }

            fn push_converted_pcm(
                &self,
                _generation: u64,
                _sample_rate: u32,
                _samples: Vec<f32>,
                _is_final: bool,
            ) -> BoxFuture<'_, Result<(), String>> {
                Box::pin(async move {
                    self.virtual_pushes.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
            }

            fn play_local_preview(&self, pcm_24k: Vec<f32>) -> BoxFuture<'_, Result<(), String>> {
                Box::pin(async move {
                    self.local_previews.lock().unwrap().push(pcm_24k);
                    Ok(())
                })
            }
        }

        let engine = Arc::new(AudioEngine::new());
        // Simulate running fresh-launch engine (virtual cable starts Muted!)
        engine.set_status_running_for_test();
        assert_eq!(engine.get_telemetry().output_mode, OutputMode::Muted);

        let backend = Arc::new(RealEngineBackend {
            engine: Arc::clone(&engine),
            virtual_pushes: AtomicUsize::new(0),
            local_previews: Mutex::new(Vec::new()),
        });
        let controller = HandsFreeController::new();
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());

        // 1) Virtual mode MUST refuse to start while cable is Muted
        let (vad_v, _, _) = RecordingVad::new(true);
        let err = controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad_v,
                default_downsampler_factory(),
            )
            .await
            .unwrap_err();
        assert!(
            err.contains("Converted Accent"),
            "virtual start while Muted must explain why it cannot start: {err}"
        );
        assert_eq!(controller.current_state(), HandsFreeLifecycleState::Idle);

        // 2) Both outputs disabled MUST refuse clearly
        let (vad_none, _, _) = RecordingVad::new(true);
        assert!(controller
            .start(
                fast_config(false, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad_none,
                default_downsampler_factory(),
            )
            .await
            .is_err());

        // 3) Default local speaker preview (`route_to_virtual = false, preview_on_speakers = true`)
        // starts cleanly while virtual cable remains Muted, receives input, and plays local preview ONLY!
        let (vad_p, _, _) = RecordingVad::new(true);
        controller
            .start(
                fast_config(false, true),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad_p,
                default_downsampler_factory(),
            )
            .await
            .unwrap();
        assert_eq!(
            engine.get_telemetry().output_mode,
            OutputMode::Muted,
            "local preview MUST NOT enable original mic or unmute the virtual cable"
        );

        // Push 10 captured 10 ms blocks (4,800 samples) into the real engine while Muted
        for _ in 0..10 {
            engine.push_live_tap_frame_for_test([0.6_f32; RNNOISE_FRAME_SIZE]);
        }

        tokio::time::sleep(Duration::from_millis(80)).await;

        assert!(
            !backend.local_previews.lock().unwrap().is_empty(),
            "local speaker preview must receive synthesized audio while cable is Muted"
        );
        assert_eq!(
            backend.virtual_pushes.load(Ordering::SeqCst),
            0,
            "preview-only session must NEVER transmit to the virtual cable"
        );

        controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
    }

    /// Round 13 Finding 4:
    /// Stop followed immediately by Start during delayed synthesis MUST keep state in `Stopping`
    /// until old worker teardown finishes, serialize the restart, suppress old session chunks,
    /// prevent old cleanup from touching the new session, and play ONLY the replacement session.
    #[tokio::test]
    async fn rapid_stop_then_start_during_delayed_synthesis_serializes_and_only_new_session_plays() {
        let controller = Arc::new(HandsFreeController::new());
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let (converter, first_started, first_release) = ControllableConverter::blocking_first();
        let converter = Arc::new(converter);

        // Start Session 1 (generation = 1)
        let (vad1, _, _) = RecordingVad::new(true);
        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad1,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        // Feed speech so Session 1 enters delayed synthesis and blocks inside `convert_clause_streaming`
        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.5_f32; RNNOISE_FRAME_SIZE * 10],
            generation: 1,
            tap_active: true,
            dropped_blocks: 0,
        });
        first_started.notified().await;

        // Spawn Stop while Session 1 is mid-synthesis
        let ctrl_stop = Arc::clone(&controller);
        let be_stop = Arc::clone(&backend);
        let sk_stop = Arc::clone(&sink);
        let stop_task = tokio::spawn(async move { ctrl_stop.stop(be_stop, sk_stop).await });

        // Give Stop a moment to enter `Stopping` and await old worker teardown
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(
            controller.current_state(),
            HandsFreeLifecycleState::Stopping,
            "controller MUST remain in Stopping while old worker is mid-synthesis"
        );

        // Immediately invoke Start for replacement Session 2 while Stop is still waiting!
        let start_completed = Arc::new(AtomicBool::new(false));
        let sc = Arc::clone(&start_completed);
        let ctrl_start = Arc::clone(&controller);
        let be_start = Arc::clone(&backend);
        let sk_start = Arc::clone(&sink);
        let conv_start = Arc::clone(&converter);
        let (vad2, _, _) = RecordingVad::new(true);
        let start_task = tokio::spawn(async move {
            let res = ctrl_start
                .start(
                    fast_config(true, false),
                    be_start,
                    sk_start,
                    conv_start,
                    vad2,
                    default_downsampler_factory(),
                )
                .await;
            sc.store(true, Ordering::SeqCst);
            res
        });

        // Start MUST NOT prematurely report success while Session 1 is still stopping!
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert!(
            !start_completed.load(Ordering::SeqCst),
            "rapid Start MUST wait for Stop teardown rather than reporting early success"
        );

        // Release Session 1's blocked synthesis -> Stop completes, then Start launches Session 2!
        first_release.wait();

        let stop_res = stop_task.await.unwrap().unwrap();
        assert_eq!(stop_res, HandsFreeLifecycleState::Idle);
        let start_res = start_task.await.unwrap().unwrap();
        assert_eq!(start_res, HandsFreeLifecycleState::Running);
        assert_eq!(controller.current_state(), HandsFreeLifecycleState::Running);

        // Session 1's late chunks MUST NOT have been transmitted!
        let new_gen = backend.generation.load(Ordering::Acquire);
        assert!(new_gen >= 3, "replacement session must have a fresh generation");
        assert!(
            backend
                .pushed_pcm
                .lock()
                .unwrap()
                .iter()
                .all(|(g, _)| *g != 1),
            "cancelled Session 1 (gen 1) MUST NEVER transmit after Stop"
        );

        // Feed fresh speech to replacement Session 2 -> ONLY Session 2 plays!
        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.8_f32; RNNOISE_FRAME_SIZE * 10],
            generation: new_gen,
            tap_active: true,
            dropped_blocks: 0,
        });
        tokio::time::sleep(Duration::from_millis(60)).await;

        let pushed = backend.pushed_pcm.lock().unwrap().clone();
        assert!(
            !pushed.is_empty() && pushed.iter().all(|(g, _)| *g == new_gen),
            "ONLY replacement Session 2 (gen {new_gen}) may play, got generations {:?}",
            pushed.iter().map(|(g, _)| *g).collect::<Vec<_>>()
        );

        controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
    }

    /// Round 13 Finding 2 (end-to-end with real `AudioEngine`):
    /// Feed an old marker (`0.25`) while muted, return to Converted, feed a fresh marker (`0.75`)
    /// through the REAL `AudioEngine` and REAL `HandsFreeController` worker:
    /// ONLY the fresh `0.75` reaches VAD (zero old marker, zero discarded fresh transition samples).
    #[tokio::test]
    async fn real_engine_old_marker_then_fresh_marker_delivers_only_fresh_to_vad() {
        struct RealEnginePollBackend {
            engine: Arc<AudioEngine>,
        }

        impl HandsFreeBackend for RealEnginePollBackend {
            fn start_tap(&self, allow_when_muted: bool) -> BoxFuture<'_, Result<u64, String>> {
                Box::pin(async move {
                    self.engine
                        .start_live_stream_tap(allow_when_muted)
                        .map_err(|e| e.to_string())
                })
            }

            fn stop_tap(&self) -> BoxFuture<'_, Result<(), String>> {
                Box::pin(async move {
                    self.engine
                        .stop_live_stream_tap()
                        .map_err(|e| e.to_string())
                })
            }

            fn query_tap_status(&self) -> BoxFuture<'_, Result<TapStatus, String>> {
                Box::pin(async move {
                    let (tap_active, generation, flush_confirmed) =
                        self.engine.get_live_tap_status();
                    Ok(TapStatus {
                        tap_active,
                        generation,
                        flush_confirmed,
                    })
                })
            }

            fn poll_audio(&self) -> BoxFuture<'_, Result<PollAudioResult, String>> {
                Box::pin(async move {
                    let (samples_48k, generation, tap_active, dropped_blocks) =
                        self.engine.poll_live_stream_audio();
                    Ok(PollAudioResult {
                        samples_48k,
                        generation,
                        tap_active,
                        dropped_blocks,
                    })
                })
            }

            fn push_converted_pcm(
                &self,
                _generation: u64,
                _sample_rate: u32,
                _samples: Vec<f32>,
                _is_final: bool,
            ) -> BoxFuture<'_, Result<(), String>> {
                Box::pin(async move { Ok(()) })
            }

            fn play_local_preview(&self, _pcm_24k: Vec<f32>) -> BoxFuture<'_, Result<(), String>> {
                Box::pin(async move { Ok(()) })
            }
        }

        let engine = Arc::new(AudioEngine::new());
        engine.set_status_running_for_test();
        engine.advance_mode_for_test(OutputMode::Converted);

        let backend = Arc::new(RealEnginePollBackend {
            engine: Arc::clone(&engine),
        });
        let controller = HandsFreeController::new();
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());
        let (vad, resets, received) = RecordingVad::new(false);

        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        // Mute the virtual call and speak old marker (`0.25`) while muted -> suppressed by engine!
        engine.advance_mode_for_test(OutputMode::Muted);
        for _ in 0..10 {
            engine.push_live_tap_frame_for_test([0.25_f32; RNNOISE_FRAME_SIZE]);
        }

        // Unmute back to Converted and immediately speak fresh marker (`0.75`)
        engine.advance_mode_for_test(OutputMode::Converted);
        for _ in 0..10 {
            engine.push_live_tap_frame_for_test([0.75_f32; RNNOISE_FRAME_SIZE]);
        }

        tokio::time::sleep(Duration::from_millis(70)).await;

        assert!(
            resets.load(Ordering::SeqCst) >= 1,
            "VAD must reset on mute/unmute generation transition"
        );
        let got = received.lock().unwrap().clone();
        assert!(
            got.len() > 1000,
            "fresh 4,800 post-unmute samples MUST reach VAD (got {})",
            got.len()
        );
        let tail = &got[got.len() / 2..];
        let mean: f32 = tail.iter().copied().sum::<f32>() / tail.len() as f32;
        assert!(
            (mean - 0.75).abs() < 0.05,
            "ONLY fresh 0.75 marker should reach VAD, got mean={mean}"
        );
        assert!(
            got.iter().all(|&v| (v - 0.25).abs() > 0.05 || v > 0.35),
            "old muted marker must not contaminate steady-state VAD stream"
        );

        controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
    }

    /// Round 15 Finding 1 (failure before delivery):
    /// If `stop_tap` fails while the daemon tap is still active, the controller MUST NOT emit Idle;
    /// it transitions to `StopUnconfirmed`, blocks restart until reconciled, and succeeds on Retry Stop.
    #[tokio::test]
    async fn stop_failure_before_delivery_enters_stop_unconfirmed_blocks_restart_and_recovers_on_retry_stop() {
        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());
        let (vad1, _, _) = RecordingVad::new(true);

        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad1,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        // Inject Stop failure before daemon delivery (tap remains active!)
        backend.enqueue_stop_fault(StopFaultMode::FailBeforeDelivery);

        let err = controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap_err();
        assert!(
            err.contains("Local conversion stopped. Cable status unconfirmed"),
            "expected explicit unconfirmed message, got: {err}"
        );
        assert_eq!(
            controller.current_state(),
            HandsFreeLifecycleState::StopUnconfirmed,
            "failed stop with active tap MUST enter StopUnconfirmed, NOT Idle"
        );
        assert!(
            backend.tap_active.load(Ordering::Acquire),
            "mock tap should still be active before retry"
        );
        let events_after_fail = sink.snapshot();
        assert!(
            !events_after_fail
                .iter()
                .any(|e| matches!(e, HandsFreeEvent::State(HandsFreeLifecycleState::Idle))),
            "MUST NOT emit Idle when daemon tap stop is unconfirmed: {events_after_fail:?}"
        );

        // Restart MUST be blocked until previous session is reconciled!
        let (vad_blocked, _, _) = RecordingVad::new(true);
        let restart_err = controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad_blocked,
                default_downsampler_factory(),
            )
            .await
            .unwrap_err();
        assert!(
            restart_err.contains("Cable status unconfirmed"),
            "start must be blocked while StopUnconfirmed: {restart_err}"
        );
        assert_eq!(backend.start_calls.load(Ordering::SeqCst), 1);

        // Retry Stop MUST NOT take the idle shortcut — it retries daemon stop and reconciles to Idle!
        let reconciled = controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
        assert_eq!(reconciled, HandsFreeLifecycleState::Idle);
        assert_eq!(controller.current_state(), HandsFreeLifecycleState::Idle);
        assert!(!backend.tap_active.load(Ordering::Acquire));
        assert_eq!(backend.stop_calls.load(Ordering::SeqCst), 2);

        // Next deliberate session starts cleanly after reconciliation
        let (vad2, _, _) = RecordingVad::new(true);
        let restarted = controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad2,
                default_downsampler_factory(),
            )
            .await
            .unwrap();
        assert_eq!(restarted, HandsFreeLifecycleState::Running);
        controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
    }

    /// Round 15 Finding 1 (lost reply after daemon already stopped):
    /// If the daemon deactivated its tap & confirmed flush before the reply was lost,
    /// `stop()` reconciles via `query_tap_status` directly to `Idle` without restarting capture.
    #[tokio::test]
    async fn stop_lost_reply_reconciles_to_idle_via_daemon_status_without_restarting_capture() {
        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());
        let (vad, _, _) = RecordingVad::new(true);

        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        backend.enqueue_stop_fault(StopFaultMode::LostReplyAfterStop);

        let st = controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
        assert_eq!(st, HandsFreeLifecycleState::Idle);
        assert_eq!(controller.current_state(), HandsFreeLifecycleState::Idle);
        assert!(!backend.tap_active.load(Ordering::Acquire));
        assert_eq!(
            backend.start_calls.load(Ordering::SeqCst),
            1,
            "reconciling a lost reply must NEVER restart capture"
        );
        assert!(
            backend.status_calls.load(Ordering::SeqCst) >= 1,
            "controller must query daemon status to reconcile lost stop reply"
        );
    }

    /// Round 15 Finding 1 (self-exit cleanup path):
    /// If the worker exits on a fatal error and its cleanup `stop_tap` fails while tap stays active,
    /// it MUST enter `StopUnconfirmed` rather than silently ignoring the error and emitting `Idle`.
    #[tokio::test]
    async fn self_exit_cleanup_unconfirmed_tap_stop_enters_stop_unconfirmed_instead_of_idle() {
        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());
        let (vad, _, _) = RecordingVad::new(false);

        let factory_calls = Arc::new(AtomicUsize::new(0));
        let fc = Arc::clone(&factory_calls);
        let failing_factory: DownsamplerFactory = Arc::new(move || {
            if fc.fetch_add(1, Ordering::SeqCst) == 0 {
                StreamingSincResampler::new(CANONICAL_SAMPLE_RATE, ASR_SAMPLE_RATE, 1024)
            } else {
                Err("injected resampler failure".into())
            }
        });

        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                failing_factory,
            )
            .await
            .unwrap();

        // Fail the cleanup stop_tap before delivery when self-exit triggers!
        backend.enqueue_stop_fault(StopFaultMode::FailBeforeDelivery);
        backend.generation.store(2, Ordering::SeqCst);
        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.5_f32; RNNOISE_FRAME_SIZE * 10],
            generation: 2,
            tap_active: true,
            dropped_blocks: 0,
        });

        tokio::time::sleep(Duration::from_millis(70)).await;

        assert_eq!(
            controller.current_state(),
            HandsFreeLifecycleState::StopUnconfirmed,
            "unconfirmed self-exit cleanup MUST enter StopUnconfirmed, NOT Idle"
        );

        // Retry Stop reconciles cleanly
        let st = controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
        assert_eq!(st, HandsFreeLifecycleState::Idle);
    }

    /// Round 15 Finding 2 (engine unavailable -> stop cleanly + allow next deliberate session):
    #[tokio::test]
    async fn engine_unavailable_error_stops_cleanly_reports_clause_and_allows_next_deliberate_session() {
        struct UnloadedConverter;
        impl HandsFreeConverter for UnloadedConverter {
            fn convert_clause_streaming(
                &self,
                _samples_16k: &[f32],
                _voice_id: &str,
                _glossary: &[(String, String)],
                _mimi_batch_frames: usize,
                _on_chunk: &mut (dyn FnMut(&[f32]) + Send),
            ) -> Result<StreamingPhraseMetrics, ClauseConvertError> {
                Err(ClauseConvertError::EngineUnavailable(
                    "Live engine unloaded".into(),
                ))
            }
        }

        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let (vad1, _, _) = RecordingVad::new(true);

        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::new(UnloadedConverter),
                vad1,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.5_f32; RNNOISE_FRAME_SIZE * 10],
            generation: 1,
            tap_active: true,
            dropped_blocks: 0,
        });

        tokio::time::sleep(Duration::from_millis(80)).await;

        assert_eq!(
            controller.current_state(),
            HandsFreeLifecycleState::Idle,
            "EngineUnavailable MUST stop streaming cleanly and transition to Idle"
        );
        assert!(!backend.tap_active.load(Ordering::Acquire));
        let events = sink.snapshot();
        assert!(
            events.iter().any(|e| matches!(
                e,
                HandsFreeEvent::Error(m) if m.contains("clause #1") && m.contains("unavailable")
            )),
            "expected explicit fatal Error naming clause #1, got {events:?}"
        );

        // Next deliberate session with a healthy converter starts & converts cleanly!
        let (vad2, _, _) = RecordingVad::new(true);
        let healthy = Arc::new(ControllableConverter::instant());
        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&healthy),
                vad2,
                default_downsampler_factory(),
            )
            .await
            .unwrap();
        let g = backend.generation.load(Ordering::Acquire);
        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.6_f32; RNNOISE_FRAME_SIZE * 10],
            generation: g,
            tap_active: true,
            dropped_blocks: 0,
        });
        tokio::time::sleep(Duration::from_millis(70)).await;
        assert!(
            sink.snapshot()
                .iter()
                .any(|e| matches!(e, HandsFreeEvent::Clause(c) if c.clause_id == 1)),
            "next deliberate session after recovery must convert speech cleanly"
        );
        controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
    }

    /// Round 15 Finding 2 (recoverable per-clause failure -> warn with clause ID, never auto-replay, keep running):
    #[tokio::test]
    async fn recoverable_clause_conversion_error_warns_with_clause_id_skips_without_replay_and_continues() {
        struct FailFirstThenSucceedConverter {
            calls: AtomicUsize,
        }

        impl HandsFreeConverter for FailFirstThenSucceedConverter {
            fn convert_clause_streaming(
                &self,
                _samples_16k: &[f32],
                voice_id: &str,
                _glossary: &[(String, String)],
                _mimi_batch_frames: usize,
                on_chunk: &mut (dyn FnMut(&[f32]) + Send),
            ) -> Result<StreamingPhraseMetrics, ClauseConvertError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // Emit partial chunk then fail -> MUST NOT auto-replay or play partial local preview!
                    on_chunk(&vec![0.11_f32; 480]);
                    return Err(ClauseConvertError::ClauseFailed(
                        "transient TTS decode fault".into(),
                    ));
                }
                let chunk = vec![0.88_f32; 2400];
                on_chunk(&chunk);
                Ok(StreamingPhraseMetrics {
                    transcript: "second clause ok".into(),
                    normalized_text: "second clause ok".into(),
                    voice_id: voice_id.to_string(),
                    asr_ms: 10,
                    tts_first_chunk_ms: Some(12),
                    tts_total_ms: 20,
                    total_ms: 30,
                    first_audio_from_start_ms: Some(22),
                    audio_samples_24k: chunk.len(),
                    audio_duration_sec: chunk.len() as f32 / POCKET_TTS_SAMPLE_RATE as f32,
                })
            }
        }

        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(FailFirstThenSucceedConverter {
            calls: AtomicUsize::new(0),
        });
        let (vad, _, _) = RecordingVad::new(true);

        controller
            .start(
                fast_config(true, true),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        // Clause #1 fails transiently, Clause #2 succeeds
        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.4_f32; RNNOISE_FRAME_SIZE * 10],
            generation: 1,
            tap_active: true,
            dropped_blocks: 0,
        });
        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.7_f32; RNNOISE_FRAME_SIZE * 10],
            generation: 1,
            tap_active: true,
            dropped_blocks: 0,
        });

        tokio::time::sleep(Duration::from_millis(90)).await;

        assert_eq!(
            controller.current_state(),
            HandsFreeLifecycleState::Running,
            "recoverable per-clause error must keep streaming active"
        );
        assert_eq!(
            converter.calls.load(Ordering::SeqCst),
            2,
            "failed clause #1 must NEVER be auto-replayed (expected exactly 2 converter calls)"
        );
        let events = sink.snapshot();
        assert!(
            events.iter().any(|e| matches!(
                e,
                HandsFreeEvent::Warning(m) if m.contains("clause #1") && m.contains("transient TTS decode fault")
            )),
            "expected Warning naming clause #1, got {events:?}"
        );
        assert!(
            !events.iter().any(|e| matches!(e, HandsFreeEvent::Error(_))),
            "recoverable clause skip must NOT emit fatal Error: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, HandsFreeEvent::Clause(c) if c.clause_id == 2 && c.transcript == "second clause ok")),
            "clause #2 must still convert and emit normally after clause #1 skip: {events:?}"
        );
        // Only clause #2's local preview (0.88) should play; aborted clause #1's partial preview (0.11) must be discarded!
        let previews = backend.local_previews.lock().unwrap().clone();
        assert_eq!(previews.len(), 1);
        assert!((previews[0][0] - 0.88).abs() < 1e-5);

        controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
    }

    /// Round 17 (transient disconnect followed by recovery):
    /// Two consecutive poll failures emit a single Warning, then a healthy poll resets the
    /// failure budget and converts subsequent speech cleanly without stopping.
    #[tokio::test]
    async fn poll_transient_disconnect_warns_once_recovers_and_continues_streaming() {
        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());
        let (vad, _, _) = RecordingVad::new(true);

        backend.enqueue_poll_err("transient pipe busy", Duration::ZERO);
        backend.enqueue_poll_err("transient pipe busy", Duration::ZERO);
        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.5_f32; RNNOISE_FRAME_SIZE * 10],
            generation: 1,
            tap_active: true,
            dropped_blocks: 0,
        });

        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        tokio::time::sleep(Duration::from_millis(90)).await;

        assert_eq!(
            controller.current_state(),
            HandsFreeLifecycleState::Running,
            "transient disconnect within retry budget must recover and stay Running"
        );
        let events = sink.snapshot();
        let warn_count = events
            .iter()
            .filter(|e| matches!(e, HandsFreeEvent::Warning(m) if m.contains("interrupted")))
            .count();
        assert_eq!(
            warn_count, 1,
            "transient 2-tick outage should warn once, got {events:?}"
        );
        assert!(
            !events.iter().any(|e| matches!(e, HandsFreeEvent::Error(_))),
            "transient disconnect must NOT emit fatal Error: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, HandsFreeEvent::Clause(c) if c.clause_id == 1)),
            "speech after transient recovery must convert cleanly: {events:?}"
        );

        controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
    }

    /// Round 17 (persistent outage where status query also fails -> StopUnconfirmed):
    /// When the daemon pipe disappears persistently and both `stop_tap` and `query_tap_status`
    /// fail, the worker warns, aborts with an explicit error, enters `StopUnconfirmed`,
    /// blocks restart, and recovers once daemon returns and Retry Stop runs.
    #[tokio::test]
    async fn poll_persistent_outage_with_failed_status_check_enters_stop_unconfirmed() {
        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());
        let (vad, _, _) = RecordingVad::new(false);

        backend.set_default_poll_err(Some((
            "Daemon pipe unreachable".into(),
            Duration::ZERO,
        )));
        backend.enqueue_stop_fault(StopFaultMode::FailBeforeDelivery);
        backend.fail_status_queries.store(true, Ordering::SeqCst);

        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        tokio::time::sleep(Duration::from_millis(90)).await;

        assert_eq!(
            controller.current_state(),
            HandsFreeLifecycleState::StopUnconfirmed,
            "persistent poll outage with failed stop/status check MUST enter StopUnconfirmed"
        );
        let events = sink.snapshot();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, HandsFreeEvent::Warning(m) if m.contains("interrupted"))),
            "expected initial interruption Warning, got {events:?}"
        );
        assert!(
            events.iter().any(
                |e| matches!(e, HandsFreeEvent::Error(m) if m.contains("capture poll failed"))
            ),
            "expected explicit poll-failure Error, got {events:?}"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, HandsFreeEvent::State(HandsFreeLifecycleState::Idle))),
            "MUST NOT emit Idle while daemon status is unconfirmed: {events:?}"
        );

        // Daemon comes back online -> Retry Stop reconciles to Idle!
        backend.set_default_poll_err(None);
        backend.fail_status_queries.store(false, Ordering::SeqCst);
        let st = controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
        assert_eq!(st, HandsFreeLifecycleState::Idle);
    }

    /// Round 17 (user Stop during poll retries):
    /// When the user clicks Stop while the poll loop is retrying a transient outage,
    /// the worker stops promptly without emitting a spurious fatal poll-outage error.
    #[tokio::test]
    async fn user_stop_during_poll_retries_reconciles_cleanly_without_spurious_outage_error() {
        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());
        let (vad, _, _) = RecordingVad::new(false);

        // First poll fails fast (emits warning); second poll is slow (60 ms) so user Stop lands mid-retry
        backend.enqueue_poll_err("transient pipe disconnect", Duration::ZERO);
        backend.enqueue_poll_err("slow retry", Duration::from_millis(60));

        let mut cfg = fast_config(true, false);
        cfg.poll_max_consecutive_failures = 5;
        cfg.poll_max_outage_duration = Duration::from_secs(3);

        controller
            .start(
                cfg,
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        // Wait until first poll failure emits its warning and worker enters second retry
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(controller.current_state(), HandsFreeLifecycleState::Running);

        let st = controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
        assert_eq!(st, HandsFreeLifecycleState::Idle);

        let events = sink.snapshot();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, HandsFreeEvent::Warning(m) if m.contains("interrupted"))),
            "expected interruption Warning before user Stop, got {events:?}"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, HandsFreeEvent::Error(m) if m.contains("capture poll failed"))),
            "user Stop during retries must NOT emit a spurious fatal poll-outage Error: {events:?}"
        );
    }

    /// Round 17 (elapsed-time retry budget for slow IPC read timeouts):
    /// Even if `poll_max_consecutive_failures` is high (10), slow timeouts that exceed
    /// `poll_max_outage_duration` abort promptly based on elapsed time rather than waiting for 10x timeouts.
    #[tokio::test]
    async fn poll_elapsed_time_budget_aborts_after_slow_timeouts_before_count_limit() {
        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let converter = Arc::new(ControllableConverter::instant());
        let (vad, _, _) = RecordingVad::new(false);

        backend.set_default_poll_err(Some((
            "Daemon IPC timeout".into(),
            Duration::from_millis(35),
        )));

        let mut cfg = fast_config(true, false);
        cfg.poll_max_consecutive_failures = 10;
        cfg.poll_max_outage_duration = Duration::from_millis(60);

        controller
            .start(
                cfg,
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        tokio::time::sleep(Duration::from_millis(160)).await;

        assert_eq!(
            controller.current_state(),
            HandsFreeLifecycleState::Idle,
            "elapsed-time outage budget must abort slow IPC timeouts promptly"
        );
        let polls = backend.poll_calls.load(Ordering::SeqCst);
        assert!(
            polls <= 3,
            "expected elapsed-time budget to abort in <= 3 slow timeouts (well below count limit 10), got {polls}"
        );
    }

    /// Round 19 (capture outage while synthesis is blocked):
    /// Hold the first conversion at a barrier, fail only capture polls while output stays reachable.
    /// Before releasing synthesis, the controller MUST already enter `Stopping` and call `stop_tap`
    /// on the daemon; after release, ZERO late PCM chunks or local previews may be emitted and
    /// state transitions cleanly to `Idle`.
    #[tokio::test]
    async fn capture_outage_during_blocked_synthesis_stops_daemon_before_release_and_drops_late_chunks() {
        let controller = HandsFreeController::new();
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let (converter, first_started, first_release) = ControllableConverter::blocking_first();
        let converter = Arc::new(converter);
        let (vad, _, _) = RecordingVad::new(true);

        controller
            .start(
                fast_config(true, true),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        // Feed one speech burst so synthesis enters and blocks at the barrier
        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.5_f32; RNNOISE_FRAME_SIZE * 10],
            generation: 1,
            tap_active: true,
            dropped_blocks: 0,
        });
        first_started.notified().await;

        // Fail ONLY capture polls while stop_tap / push_converted_pcm remain reachable
        backend.set_default_poll_err(Some((
            "simulated capture poll failure".into(),
            Duration::ZERO,
        )));

        // Wait until the controller reports the fatal capture outage & stops the daemon BEFORE release
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            if backend.stop_calls.load(Ordering::SeqCst) >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        assert!(
            backend.stop_calls.load(Ordering::SeqCst) >= 1,
            "daemon Stop MUST be called BEFORE blocked synthesis is released"
        );
        assert!(
            !backend.tap_active.load(Ordering::Acquire),
            "daemon tap MUST be deactivated BEFORE blocked synthesis is released"
        );
        assert_eq!(
            controller.current_state(),
            HandsFreeLifecycleState::Stopping,
            "controller MUST stay in Stopping until blocked synthesis finishes teardown"
        );

        // Release blocked synthesis -> ZERO late PCM chunks and ZERO late local previews may emit!
        first_release.wait();

        let done_deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < done_deadline {
            if controller.current_state() == HandsFreeLifecycleState::Idle {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        assert_eq!(controller.current_state(), HandsFreeLifecycleState::Idle);
        assert!(
            backend.pushed_pcm.lock().unwrap().is_empty(),
            "ZERO late PCM chunks may be sent after capture outage aborted worker"
        );
        assert!(
            backend.local_previews.lock().unwrap().is_empty(),
            "ZERO late local previews may play after capture outage aborted worker"
        );
        let events = sink.snapshot();
        assert!(
            events.iter().any(|e| matches!(
                e,
                HandsFreeEvent::Error(m) if m.contains("Stopping Hands-Free streaming") && m.contains("capture poll failed")
            )),
            "expected 'Stopping Hands-Free streaming' fatal error notification, got {events:?}"
        );
        assert!(
            !events.iter().any(|e| matches!(e, HandsFreeEvent::Clause(_))),
            "aborted in-flight synthesis must NOT emit a stale Clause event: {events:?}"
        );
    }

    /// Round 19 (concurrent user Stop during fatal capture outage & blocked synthesis):
    /// When a user clicks Stop while self-exit is already in `Stopping` awaiting a blocked
    /// conversion, both paths coordinate without duplicate `Idle` publication or late audio chunks,
    /// and a subsequent deliberate `start()` works cleanly.
    #[tokio::test]
    async fn concurrent_user_stop_during_fatal_capture_outage_and_blocked_synthesis_reconciles_cleanly() {
        let controller = Arc::new(HandsFreeController::new());
        let backend = Arc::new(MockBackend::new(0));
        let sink = Arc::new(CollectingSink::default());
        let (converter, first_started, first_release) = ControllableConverter::blocking_first();
        let converter = Arc::new(converter);
        let (vad1, _, _) = RecordingVad::new(true);

        controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad1,
                default_downsampler_factory(),
            )
            .await
            .unwrap();

        backend.enqueue_poll(PollAudioResult {
            samples_48k: vec![0.5_f32; RNNOISE_FRAME_SIZE * 10],
            generation: 1,
            tap_active: true,
            dropped_blocks: 0,
        });
        first_started.notified().await;

        backend.set_default_poll_err(Some((
            "simulated capture poll failure".into(),
            Duration::ZERO,
        )));

        // Wait until self-exit enters `Stopping` and calls daemon Stop while synthesis is still blocked
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            if controller.current_state() == HandsFreeLifecycleState::Stopping
                && backend.stop_calls.load(Ordering::SeqCst) >= 1
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(controller.current_state(), HandsFreeLifecycleState::Stopping);

        // Concurrent user Stop arrives while self-exit is awaiting blocked synthesis!
        let ctrl_stop = Arc::clone(&controller);
        let be_stop = Arc::clone(&backend);
        let sk_stop = Arc::clone(&sink);
        let user_stop_task = tokio::spawn(async move { ctrl_stop.stop(be_stop, sk_stop).await });

        tokio::time::sleep(Duration::from_millis(20)).await;
        first_release.wait();

        let res = user_stop_task.await.unwrap().unwrap();
        assert_eq!(res, HandsFreeLifecycleState::Idle);
        assert_eq!(controller.current_state(), HandsFreeLifecycleState::Idle);
        assert!(
            backend.pushed_pcm.lock().unwrap().is_empty(),
            "ZERO late PCM chunks may be transmitted under concurrent Stop"
        );

        let idle_events = sink
            .snapshot()
            .iter()
            .filter(|e| matches!(e, HandsFreeEvent::State(HandsFreeLifecycleState::Idle)))
            .count();
        assert_eq!(
            idle_events, 1,
            "concurrent user Stop + fatal self-exit must publish exactly ONE final Idle transition"
        );

        // Next deliberate session starts cleanly
        backend.set_default_poll_err(None);
        let (vad2, _, _) = RecordingVad::new(true);
        let st = controller
            .start(
                fast_config(true, false),
                Arc::clone(&backend),
                Arc::clone(&sink),
                Arc::clone(&converter),
                vad2,
                default_downsampler_factory(),
            )
            .await
            .unwrap();
        assert_eq!(st, HandsFreeLifecycleState::Running);
        controller
            .stop(Arc::clone(&backend), Arc::clone(&sink))
            .await
            .unwrap();
    }
}
