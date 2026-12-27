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
    HandsFreeClauseEvent, HandsFreeLifecycleState, CANONICAL_SAMPLE_RATE,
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
    Warning(String),
    Error(String),
    Clause(HandsFreeClauseEvent),
}

/// Sink for forwarding Hands-Free events to Tauri UI or test collectors.
pub trait HandsFreeEventSink: Send + Sync + 'static {
    fn emit(&self, event: HandsFreeEvent);
}

/// Backend IPC abstraction (production Named Pipe daemon or in-process test harness).
pub trait HandsFreeBackend: Send + Sync + 'static {
    fn start_tap(&self, allow_when_muted: bool) -> BoxFuture<'_, Result<u64, String>>;
    fn stop_tap(&self) -> BoxFuture<'_, Result<(), String>>;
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
    ) -> Result<StreamingPhraseMetrics, String>;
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
            })),
        }
    }

    pub fn current_state(&self) -> HandsFreeLifecycleState {
        self.inner.lock().unwrap().state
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

        // If a previous worker self-exited without an explicit stop(), await its join handle cleanly.
        let leftover_join = {
            let mut guard = self.inner.lock().unwrap();
            if guard.state == HandsFreeLifecycleState::Running {
                return Ok(HandsFreeLifecycleState::Running);
            }
            guard.active_join.take()
        };
        if let Some(handle) = leftover_join {
            let _ = handle.await;
        }

        let session_id = {
            let mut guard = self.inner.lock().unwrap();
            let id = guard.next_session_id;
            guard.next_session_id += 1;
            guard.active_session_id = id;
            guard.state = HandsFreeLifecycleState::Starting;
            id
        };
        sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Starting));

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

        {
            let mut guard = self.inner.lock().unwrap();
            guard.active_stop_flag = Some(stop_flag);
            guard.active_join = Some(handle);
            guard.state = HandsFreeLifecycleState::Running;
        }
        sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Running));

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

        let (session_id, stop_flag, join_opt, was_idle) = {
            let mut guard = self.inner.lock().unwrap();
            let was_idle =
                guard.state == HandsFreeLifecycleState::Idle && guard.active_join.is_none();
            let sid = guard.active_session_id;
            let flag = guard.active_stop_flag.take();
            let join = guard.active_join.take();
            if !was_idle {
                guard.state = HandsFreeLifecycleState::Stopping;
            }
            (sid, flag, join, was_idle)
        };

        if was_idle {
            sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Idle));
            return Ok(HandsFreeLifecycleState::Idle);
        }

        sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Stopping));

        // Signal worker cancellation and immediately invalidate/flush the daemon tap so the
        // receiver goes silent without waiting for in-flight synthesis to finish.
        if let Some(flag) = stop_flag {
            flag.store(true, Ordering::SeqCst);
        }
        let daemon_stop_res = backend.stop_tap().await;

        // Wait for the worker (capture + inference tasks) to finish completely before declaring Idle.
        if let Some(handle) = join_opt {
            let _ = handle.await;
        }

        {
            let mut guard = self.inner.lock().unwrap();
            if guard.active_session_id == session_id {
                guard.state = HandsFreeLifecycleState::Idle;
            }
        }
        sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Idle));

        daemon_stop_res.map(|()| HandsFreeLifecycleState::Idle)
    }

    fn rollback_failed_start<S: HandsFreeEventSink>(&self, session_id: u64, sink: &S) {
        let mut guard = self.inner.lock().unwrap();
        if guard.active_session_id == session_id {
            guard.state = HandsFreeLifecycleState::Idle;
            guard.active_stop_flag = None;
            guard.active_join = None;
        }
        drop(guard);
        sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Idle));
    }
}

impl Default for HandsFreeController {
    fn default() -> Self {
        Self::new()
    }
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
    stop_flag: Arc<AtomicBool>,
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

    // Decoupled inference + streaming playback task: runs concurrently with capture polling so
    // slow clauses do not starve `PollLiveStreamAudio`.
    let inf_backend = Arc::clone(&backend);
    let inf_sink = Arc::clone(&sink);
    let inf_converter = Arc::clone(&converter);
    let inf_stop = Arc::clone(&stop_flag);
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
            if inf_stop.load(Ordering::Acquire) {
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
            let clause_gen = job.generation;
            let clause_in_sec = clause.samples_16k.len() as f32 / ASR_SAMPLE_RATE as f32;
            let samples_16k = clause.samples_16k;

            let (chunk_tx, mut chunk_rx) = mpsc::unbounded_channel::<(Vec<f32>, bool)>();
            let sender_backend = Arc::clone(&inf_backend);
            let sender_stop = Arc::clone(&inf_stop);
            let sender_latest_gen = Arc::clone(&inf_latest_gen);

            let sender_task = tokio::spawn(async move {
                let mut preview_acc: Vec<f32> = Vec::new();
                let mut first_err: Option<String> = None;
                while let Some((pcm_24k, is_final)) = chunk_rx.recv().await {
                    if sender_stop.load(Ordering::Acquire)
                        || sender_latest_gen.load(Ordering::Acquire) != clause_gen
                    {
                        preview_acc.clear();
                        break;
                    }
                    if inf_preview_s {
                        preview_acc.extend_from_slice(&pcm_24k);
                    }
                    if inf_route_v && first_err.is_none() {
                        if let Err(e) = sender_backend
                            .push_converted_pcm(
                                clause_gen,
                                POCKET_TTS_SAMPLE_RATE,
                                pcm_24k,
                                is_final,
                            )
                            .await
                        {
                            first_err = Some(e);
                        }
                    }
                }
                if inf_preview_s
                    && !preview_acc.is_empty()
                    && !sender_stop.load(Ordering::Acquire)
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
            let metrics_res = tokio::task::spawn_blocking(move || {
                let mut cb = |pcm_24k: &[f32]| {
                    let _ = chunk_tx.send((pcm_24k.to_vec(), false));
                };
                let res = conv.convert_clause_streaming(
                    &samples_16k,
                    &v_id,
                    &gl,
                    inf_mimi_batch,
                    &mut cb,
                );
                let _ = chunk_tx.send((Vec::new(), true));
                res
            })
            .await
            .map_err(|e| e.to_string());

            let playback_error = sender_task.await.unwrap_or(None);

            if inf_stop.load(Ordering::Acquire)
                || inf_latest_gen.load(Ordering::Acquire) != clause_gen
            {
                continue;
            }

            if let Ok(Ok(m)) = metrics_res {
                if !m.transcript.trim().is_empty() {
                    let now = Instant::now();
                    playback_drain_deadline = playback_drain_deadline.max(now)
                        + Duration::from_secs_f32(m.audio_duration_sec.max(0.0));
                    let queued_backlog_sec = playback_drain_deadline
                        .saturating_duration_since(now)
                        .as_secs_f32();
                    inf_sink.emit(HandsFreeEvent::Clause(HandsFreeClauseEvent {
                        clause_id: clause.clause_id,
                        transcript: m.transcript,
                        normalized_text: m.normalized_text,
                        voice_id: m.voice_id,
                        split_reason: format!("{:?}", clause.reason),
                        input_duration_sec: clause_in_sec,
                        output_duration_sec: m.audio_duration_sec,
                        asr_ms: m.asr_ms,
                        tts_first_chunk_ms: m.tts_first_chunk_ms,
                        tts_total_ms: m.tts_total_ms,
                        cumulative_backlog_sec: queued_backlog_sec,
                        backlog_warning: queued_backlog_sec > 3.5,
                        playback_error,
                    }));
                }
            }
        }
    });

    // Capture + downsampling + VAD polling loop
    let mut active_gen = initial_gen;
    let mut pcm_16k_buf = Vec::with_capacity(2048);

    while !stop_flag.load(Ordering::Acquire) {
        tokio::time::sleep(config.poll_interval).await;
        if stop_flag.load(Ordering::Acquire) {
            break;
        }

        let polled = match backend.poll_audio().await {
            Ok(p) => p,
            Err(_) => continue,
        };

        if !polled.tap_active {
            if !stop_flag.load(Ordering::Acquire) {
                sink.emit(HandsFreeEvent::Error(
                    "Live capture tap stopped by daemon.".into(),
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
                    sink.emit(HandsFreeEvent::Error(format!(
                        "Stopped Hands-Free streaming: failed to reset 48->16 kHz resampler ({e})."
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
            sink.emit(HandsFreeEvent::Error(format!(
                "Stopped Hands-Free streaming: resampler failed ({e})."
            )));
            break;
        }
        if pcm_16k_buf.is_empty() {
            continue;
        }

        let clauses = match vad.push_samples_16k(&pcm_16k_buf) {
            Ok(c) => c,
            Err(e) => {
                sink.emit(HandsFreeEvent::Error(format!(
                    "Stopped Hands-Free streaming: VAD error ({e})."
                )));
                break;
            }
        };

        for clause in clauses {
            if stop_flag.load(Ordering::Acquire) {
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

    // Close clause channel so inference_task drains/exits cleanly, and wait for it to finish!
    drop(clause_tx);
    let _ = inference_task.await;

    // Self-exit cleanup: ONLY runs if we were NOT stopped by an explicit `stop()` call AND this
    // session is still the active session (prevents stale cleanup from ever affecting a replacement).
    if !stop_flag.load(Ordering::Acquire) {
        let should_cleanup = {
            let guard = inner.lock().unwrap();
            guard.active_session_id == session_id
        };
        if should_cleanup {
            let _ = backend.stop_tap().await;
            let mut guard = inner.lock().unwrap();
            if guard.active_session_id == session_id {
                guard.state = HandsFreeLifecycleState::Idle;
                guard.active_stop_flag = None;
                drop(guard);
                sink.emit(HandsFreeEvent::State(HandsFreeLifecycleState::Idle));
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

    struct MockBackend {
        tap_active: AtomicBool,
        generation: AtomicU64,
        polls: Mutex<VecDeque<PollAudioResult>>,
        pushed_pcm: Mutex<Vec<(u64, Vec<f32>)>>,
        local_previews: Mutex<Vec<Vec<f32>>>,
        stop_calls: AtomicUsize,
        last_allow_when_muted: Mutex<Option<bool>>,
    }

    impl MockBackend {
        fn new(initial_gen: u64) -> Self {
            Self {
                tap_active: AtomicBool::new(false),
                generation: AtomicU64::new(initial_gen),
                polls: Mutex::new(VecDeque::new()),
                pushed_pcm: Mutex::new(Vec::new()),
                local_previews: Mutex::new(Vec::new()),
                stop_calls: AtomicUsize::new(0),
                last_allow_when_muted: Mutex::new(None),
            }
        }

        fn enqueue_poll(&self, res: PollAudioResult) {
            self.polls.lock().unwrap().push_back(res);
        }
    }

    impl HandsFreeBackend for MockBackend {
        fn start_tap(&self, allow_when_muted: bool) -> BoxFuture<'_, Result<u64, String>> {
            Box::pin(async move {
                *self.last_allow_when_muted.lock().unwrap() = Some(allow_when_muted);
                self.tap_active.store(true, Ordering::SeqCst);
                let g = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(g)
            })
        }

        fn stop_tap(&self) -> BoxFuture<'_, Result<(), String>> {
            Box::pin(async move {
                self.stop_calls.fetch_add(1, Ordering::SeqCst);
                self.tap_active.store(false, Ordering::SeqCst);
                self.generation.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        }

        fn poll_audio(&self) -> BoxFuture<'_, Result<PollAudioResult, String>> {
            Box::pin(async move {
                if let Some(p) = self.polls.lock().unwrap().pop_front() {
                    return Ok(p);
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
        ) -> Result<StreamingPhraseMetrics, String> {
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
                tts_first_chunk_ms: 15,
                tts_total_ms: 25,
                total_ms: 35,
                first_audio_from_start_ms: 25,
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
}
