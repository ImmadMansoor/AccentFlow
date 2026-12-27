mod handsfree;

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use accentflow_ai::live_vad::{LiveVadConfig, StreamingSileroVad};
use accentflow_ai::models::{
    default_models_dir, download_audioseal_addon, download_core_model_pack,
    download_htdemucs_addon, inspect_model_pack, silero_vad_path,
};
use accentflow_ai::pocket_tts::POCKET_TTS_SAMPLE_RATE;
use accentflow_ai::runtime::ensure_ort_initialized;
use accentflow_ai::text_norm::normalize_for_tts;
use accentflow_ai::{
    dub_studio_segments, export_segments_to_srt, transcribe_media_file, AiPipelineError,
    LivePhraseEngine, StreamingPhraseMetrics,
};
use accentflow_protocol::{
    DaemonCommand, DaemonResponse, DeviceList, DiagnosticsReport, DspConfig, DubExportFormat,
    HandsFreeLifecycleState, HandsFreeSessionSnapshot, LivePhraseResult, LiveTelemetry,
    ModelPackStatus, OutputMode, StudioDubResult, StudioTranscript, TranscriptSegment,
    VideoOverrunPolicy, VirtualCableLoopbackResult, DAEMON_PIPE_NAME,
};
use handsfree::{
    default_downsampler_factory, BoxFuture, ClauseConvertError, HandsFreeBackend,
    HandsFreeController, HandsFreeConverter, HandsFreeEvent, HandsFreeEventSink,
    HandsFreeStartConfig, PollAudioResult, TapStatus,
};
use tauri::{AppHandle, Emitter, State};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::windows::named_pipe::ClientOptions;

fn find_daemon_executable() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("audio-daemon.exe");
            if sibling.exists() {
                return Some(sibling);
            }
            // Dev-only fallback: NEVER search Cargo dev target directories in packaged release builds!
            #[cfg(debug_assertions)]
            if let Some(parent) = dir.parent() {
                for sub in ["debug", "release"] {
                    let cand = parent.join(sub).join("audio-daemon.exe");
                    if cand.exists() {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}

const WIN32_ERROR_FILE_NOT_FOUND: i32 = 2;
const WIN32_ERROR_PIPE_BUSY: i32 = 231;

#[derive(Debug, PartialEq, Eq)]
enum PipeIpcError {
    /// Named pipe does not exist yet (`ERROR_FILE_NOT_FOUND`) — safe to enter serialized spawn.
    DaemonAbsent(String),
    /// Named pipe exists but is momentarily busy (`ERROR_PIPE_BUSY`) — retry connect with backoff, NEVER spawn!
    PipeBusy(String),
    /// Error occurred while opening (other OS error) or AFTER sending the command (write/read/timeout).
    /// NEVER spawn a new daemon or blindly replay state-changing commands on `PostSend`!
    PostSend(String),
}

impl PipeIpcError {
    fn into_message(self) -> String {
        match self {
            PipeIpcError::DaemonAbsent(m)
            | PipeIpcError::PipeBusy(m)
            | PipeIpcError::PostSend(m) => m,
        }
    }
}

fn classify_pipe_open_error(err: &std::io::Error) -> PipeIpcError {
    match err.raw_os_error() {
        Some(WIN32_ERROR_FILE_NOT_FOUND) => {
            PipeIpcError::DaemonAbsent(format!("Daemon pipe unreachable: {err}"))
        }
        Some(WIN32_ERROR_PIPE_BUSY) => {
            PipeIpcError::PipeBusy(format!("Daemon pipe busy: {err}"))
        }
        _ => PipeIpcError::PostSend(format!("Daemon pipe open failed: {err}")),
    }
}

fn daemon_start_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

async fn open_daemon_pipe_with_busy_retry() -> Result<tokio::net::windows::named_pipe::NamedPipeClient, PipeIpcError> {
    // Retry ONLY transient `ERROR_PIPE_BUSY` with short bounded backoff before concluding failure.
    const BUSY_BACKOFF_MS: [u64; 8] = [10, 15, 25, 40, 50, 75, 100, 120];
    for (attempt, &delay_ms) in BUSY_BACKOFF_MS.iter().enumerate() {
        match ClientOptions::new().open(DAEMON_PIPE_NAME) {
            Ok(client) => return Ok(client),
            Err(e) => match classify_pipe_open_error(&e) {
                PipeIpcError::PipeBusy(msg) => {
                    if attempt + 1 == BUSY_BACKOFF_MS.len() {
                        return Err(PipeIpcError::PipeBusy(msg));
                    }
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                }
                other => return Err(other),
            },
        }
    }
    Err(PipeIpcError::PipeBusy("Daemon pipe busy".into()))
}

async fn send_raw_classified_with_timeout(
    cmd: &DaemonCommand,
    read_timeout: Duration,
) -> Result<DaemonResponse, PipeIpcError> {
    let client = open_daemon_pipe_with_busy_retry().await?;

    let (reader, mut writer) = tokio::io::split(client);
    let mut payload = serde_json::to_string(cmd)
        .map_err(|e| PipeIpcError::PostSend(e.to_string()))?;
    payload.push('\n');

    writer
        .write_all(payload.as_bytes())
        .await
        .map_err(|e| PipeIpcError::PostSend(format!("Pipe write failed: {e}")))?;
    writer
        .flush()
        .await
        .map_err(|e| PipeIpcError::PostSend(format!("Pipe flush failed: {e}")))?;

    let mut lines = BufReader::new(reader).lines();
    let line = tokio::time::timeout(read_timeout, lines.next_line())
        .await
        .map_err(|_| PipeIpcError::PostSend("Daemon IPC timeout".to_string()))?
        .map_err(|e| PipeIpcError::PostSend(format!("Pipe read failed: {e}")))?
        .ok_or_else(|| PipeIpcError::PostSend("Daemon closed IPC connection".to_string()))?;

    serde_json::from_str::<DaemonResponse>(&line)
        .map_err(|e| PipeIpcError::PostSend(format!("Bad IPC response: {e}")))
}

async fn send_raw_classified(cmd: &DaemonCommand) -> Result<DaemonResponse, PipeIpcError> {
    send_raw_classified_with_timeout(cmd, Duration::from_secs(3)).await
}

async fn send_raw_once(cmd: &DaemonCommand) -> Result<DaemonResponse, String> {
    send_raw_classified(cmd)
        .await
        .map_err(PipeIpcError::into_message)
}

/// Ensure exactly one `audio-daemon.exe` is running via a serialized startup mutex:
/// - Rechecks pipe readiness inside the lock using read-only `Ping` before spawning.
/// - Spawns at most one sibling `audio-daemon.exe` and waits for `Pong` inside the lock.
/// - Never replays the caller's state-changing command!
async fn ensure_daemon_running(first_err: String) -> Result<(), String> {
    let _guard = daemon_start_lock().lock().await;

    // Recheck inside lock: a concurrent caller may have already started the daemon!
    match send_raw_classified(&DaemonCommand::Ping).await {
        Ok(DaemonResponse::Pong { .. }) => return Ok(()),
        Ok(_) => return Ok(()),
        Err(PipeIpcError::DaemonAbsent(_)) => {}
        Err(other) => return Err(other.into_message()),
    }

    let Some(daemon_exe) = find_daemon_executable() else {
        return Err(format!(
            "audio-daemon.exe is missing beside accentflow.exe ({first_err})"
        ));
    };

    Command::new(daemon_exe)
        .spawn()
        .map_err(|e| format!("Failed to launch audio-daemon.exe: {e}"))?;

    for _ in 0..25 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if let Ok(DaemonResponse::Pong { .. }) = send_raw_classified(&DaemonCommand::Ping).await {
            return Ok(());
        }
    }

    Err("Launched audio-daemon.exe, but it did not answer Ping within 2.5s".into())
}

async fn send_to_daemon(cmd: DaemonCommand) -> Result<DaemonResponse, String> {
    match send_raw_classified(&cmd).await {
        Ok(resp) => Ok(resp),
        Err(PipeIpcError::DaemonAbsent(first_err)) => {
            // Only spawn when the pipe genuinely does not exist (`ERROR_FILE_NOT_FOUND`),
            // never on busy pipe or post-send timeout (which must not replay state-changing commands).
            ensure_daemon_running(first_err).await?;
            send_raw_once(&cmd).await
        }
        Err(other) => Err(other.into_message()),
    }
}

#[tauri::command]
async fn daemon_ping() -> Result<(u32, String), String> {
    match send_to_daemon(DaemonCommand::Ping).await? {
        DaemonResponse::Pong { pid, version } => Ok((pid, version)),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to Ping".into()),
    }
}

#[tauri::command]
async fn list_devices() -> Result<DeviceList, String> {
    match send_to_daemon(DaemonCommand::ListDevices).await? {
        DaemonResponse::Devices(list) => Ok(list),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to ListDevices".into()),
    }
}

#[tauri::command]
async fn get_diagnostics() -> Result<DiagnosticsReport, String> {
    match send_to_daemon(DaemonCommand::GetDiagnostics).await? {
        DaemonResponse::Diagnostics(diag) => Ok(diag),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to GetDiagnostics".into()),
    }
}

#[tauri::command]
async fn get_telemetry() -> Result<LiveTelemetry, String> {
    match send_to_daemon(DaemonCommand::GetTelemetry).await? {
        DaemonResponse::Telemetry(t) => Ok(t),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to GetTelemetry".into()),
    }
}

#[tauri::command]
async fn get_dsp_config() -> Result<DspConfig, String> {
    match send_to_daemon(DaemonCommand::GetDspConfig).await? {
        DaemonResponse::DspConfig(cfg) => Ok(cfg),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to GetDspConfig".into()),
    }
}

#[tauri::command]
async fn set_dsp_config(config: DspConfig) -> Result<DspConfig, String> {
    match send_to_daemon(DaemonCommand::SetDspConfig { config }).await? {
        DaemonResponse::DspConfig(cfg) => Ok(cfg),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to SetDspConfig".into()),
    }
}

#[tauri::command]
async fn start_engine(
    input_id: Option<String>,
    output_id: Option<String>,
    virtual_routing: bool,
) -> Result<LiveTelemetry, String> {
    match send_to_daemon(DaemonCommand::StartEngine {
        input_id,
        output_id,
        virtual_routing,
    })
    .await?
    {
        DaemonResponse::Telemetry(t) => Ok(t),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to StartEngine".into()),
    }
}

#[tauri::command]
async fn stop_engine() -> Result<LiveTelemetry, String> {
    match send_to_daemon(DaemonCommand::StopEngine).await? {
        DaemonResponse::Telemetry(t) => Ok(t),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to StopEngine".into()),
    }
}

const VBCABLE_OFFICIAL_URL: &str = "https://vb-audio.com/Cable/";

#[tauri::command]
fn open_vbcable_download_page() -> Result<(), String> {
    Command::new("cmd")
        .args(["/C", "start", "", VBCABLE_OFFICIAL_URL])
        .spawn()
        .map_err(|e| format!("Failed to open browser for VB-Cable download: {e}"))?;
    Ok(())
}

#[tauri::command]
async fn test_virtual_cable_loopback(
    output_id: Option<String>,
) -> Result<VirtualCableLoopbackResult, String> {
    let cmd = DaemonCommand::TestVirtualCableLoopback { output_id };
    let resp = match send_raw_classified_with_timeout(&cmd, Duration::from_secs(8)).await {
        Ok(r) => r,
        Err(PipeIpcError::DaemonAbsent(first_err)) => {
            ensure_daemon_running(first_err).await?;
            send_raw_classified_with_timeout(&cmd, Duration::from_secs(8))
                .await
                .map_err(PipeIpcError::into_message)?
        }
        Err(other) => return Err(other.into_message()),
    };
    match resp {
        DaemonResponse::VirtualCableLoopback(res) => Ok(res),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to TestVirtualCableLoopback".into()),
    }
}

#[tauri::command]
async fn set_output_mode(
    mode: OutputMode,
    output_id: Option<String>,
) -> Result<LiveTelemetry, String> {
    match send_to_daemon(DaemonCommand::SetOutputMode { mode, output_id }).await? {
        DaemonResponse::Telemetry(t) => Ok(t),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to SetOutputMode".into()),
    }
}

#[tauri::command]
async fn cancel_converted_playback() -> Result<LiveTelemetry, String> {
    match send_to_daemon(DaemonCommand::CancelConvertedPlayback).await? {
        DaemonResponse::Telemetry(t) => Ok(t),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to CancelConvertedPlayback".into()),
    }
}

#[tauri::command]
async fn start_studio_recording() -> Result<LiveTelemetry, String> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let rec_dir = std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("recordings");
    let _ = std::fs::create_dir_all(&rec_dir);
    let path = rec_dir
        .join(format!("accentflow-take-{ts}.wav"))
        .to_string_lossy()
        .to_string();

    match send_to_daemon(DaemonCommand::StartRecording { output_path: path }).await? {
        DaemonResponse::Telemetry(t) => Ok(t),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to StartRecording".into()),
    }
}

#[tauri::command]
async fn stop_studio_recording() -> Result<LiveTelemetry, String> {
    match send_to_daemon(DaemonCommand::StopRecording).await? {
        DaemonResponse::Telemetry(t) => Ok(t),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to StopRecording".into()),
    }
}

#[tauri::command]
async fn run_mic_test(
    duration_secs: f32,
    playback_device_id: Option<String>,
) -> Result<LiveTelemetry, String> {
    match send_to_daemon(DaemonCommand::RunMicTest {
        duration_secs,
        playback_device_id,
    })
    .await?
    {
        DaemonResponse::Telemetry(t) => Ok(t),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to RunMicTest".into()),
    }
}

#[tauri::command]
async fn replay_mic_test(playback_device_id: Option<String>) -> Result<LiveTelemetry, String> {
    match send_to_daemon(DaemonCommand::ReplayMicTest { playback_device_id }).await? {
        DaemonResponse::Telemetry(t) => Ok(t),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to ReplayMicTest".into()),
    }
}

/// Architecture v3.0 Two-Process Split:
/// Exiting the UI process unconditionally reaps 100% of `msedgewebview2.exe`
/// and frees 100% of GPU VRAM while `audio-daemon.exe` keeps running live in tray!
#[tauri::command]
fn minimize_to_zero_vram_tray(app: AppHandle) {
    app.exit(0);
}

#[tauri::command]
async fn quit_all(app: AppHandle) {
    let _ = send_raw_once(&DaemonCommand::Shutdown).await;
    app.exit(0);
}

// ============================================================================
// Phase 2: Studio Model Pack & Pure-Rust ONNX Transcription Commands
// ============================================================================

#[tauri::command]
fn get_model_status() -> ModelPackStatus {
    let dir = default_models_dir();
    inspect_model_pack(&dir)
}

#[tauri::command]
async fn download_core_models(app: AppHandle) -> Result<ModelPackStatus, String> {
    let dir = default_models_dir();
    download_core_model_pack(&dir, move |ev| {
        let _ = app.emit("model-download-progress", ev);
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn download_audioseal(app: AppHandle) -> Result<ModelPackStatus, String> {
    let dir = default_models_dir();
    download_audioseal_addon(&dir, false, move |ev| {
        let _ = app.emit("model-download-progress", ev);
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn download_htdemucs(app: AppHandle) -> Result<ModelPackStatus, String> {
    let dir = default_models_dir();
    download_htdemucs_addon(&dir, move |ev| {
        let _ = app.emit("model-download-progress", ev);
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn pick_media_file() -> Result<Option<String>, String> {
    let picked = tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("Select Audio or Video for AccentFlow Studio")
            .add_filter(
                "Audio / Video",
                &["wav", "mp3", "flac", "ogg", "m4a", "aac", "mp4", "mkv", "mov", "webm"],
            )
            .pick_file()
    })
    .await
    .map_err(|e| e.to_string())?;

    Ok(picked.map(|p| p.to_string_lossy().to_string()))
}

#[tauri::command]
async fn transcribe_studio_media(
    app: AppHandle,
    media_path: String,
    glossary_terms: Vec<String>,
) -> Result<StudioTranscript, String> {
    let models_dir = default_models_dir();
    let path = PathBuf::from(media_path);
    if !path.exists() {
        return Err(format!("Media file not found: {}", path.display()));
    }

    tokio::task::spawn_blocking(move || {
        transcribe_media_file(&models_dir, &path, &glossary_terms, |ev| {
            let _ = app.emit("transcription-progress", ev);
        })
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("Transcription worker panicked: {e}"))?
}

#[tauri::command]
async fn export_transcript_srt(
    segments: Vec<TranscriptSegment>,
) -> Result<Option<String>, String> {
    let srt_content = export_segments_to_srt(&segments);
    let save_path = tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("Export AccentFlow Transcript (.srt)")
            .set_file_name("accentflow-transcript.srt")
            .add_filter("SubRip Subtitles", &["srt"])
            .save_file()
    })
    .await
    .map_err(|e| e.to_string())?;

    if let Some(p) = save_path {
        std::fs::write(&p, srt_content).map_err(|e| e.to_string())?;
        Ok(Some(p.to_string_lossy().to_string()))
    } else {
        Ok(None)
    }
}

// ============================================================================
// Phase 3: Studio British/American Dubbing & Live Phrase 1-2s Accent Mode
// ============================================================================

struct LivePhraseState {
    engine: Arc<Mutex<Option<LivePhraseEngine>>>,
    /// Daemon output generation token captured when `live_phrase_ptt_start` began.
    /// Sent back on automatic PTT injection so takes paused across mute/mode-change/device-loss are rejected.
    active_take_generation: Mutex<Option<u64>>,
    /// Gate 2 Hands-Free Live Streaming serialized lifecycle controller.
    handsfree: Arc<HandsFreeController>,
}

struct ScopedTempFile {
    path: PathBuf,
}

impl ScopedTempFile {
    fn new(path: PathBuf) -> Self {
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedTempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Owns a private per-process Hands-Free preview directory with an OS session lock so
/// abandoned preview directories from crashed runs are cleaned up safely on startup without
/// touching saved user exports, replay WAVs, or another live AccentFlow session.
struct PreviewTempSession {
    dir: PathBuf,
    _lock: Option<File>,
    counter: AtomicU64,
}

impl PreviewTempSession {
    fn open_in(root: &Path) -> Self {
        let _ = cleanup_abandoned_preview_sessions(root);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let dir = root.join(format!("session-{}-{ts}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(dir.join(".session.lock"))
            .ok()
            .and_then(|f| f.try_lock().ok().map(|()| f));
        Self {
            dir,
            _lock: lock,
            counter: AtomicU64::new(1),
        }
    }

    fn next_preview_path(&self) -> PathBuf {
        let seq = self.counter.fetch_add(1, Ordering::Relaxed);
        self.dir.join(format!("hf-preview-{seq}.wav"))
    }
}

impl Drop for PreviewTempSession {
    fn drop(&mut self) {
        self._lock = None;
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn cleanup_abandoned_preview_sessions(root: &Path) -> std::io::Result<()> {
    if !root.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(root)? {
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("session-") {
            continue;
        }
        let lock_path = path.join(".session.lock");
        let is_abandoned = match File::options()
            .read(true)
            .write(true)
            .open(&lock_path)
        {
            Ok(f) => match f.try_lock() {
                Ok(()) => {
                    drop(f);
                    true
                }
                Err(_) => false,
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
            Err(_) => false,
        };
        if is_abandoned {
            let _ = fs::remove_dir_all(&path);
        }
    }
    Ok(())
}

fn global_preview_session() -> &'static PreviewTempSession {
    static SESSION: OnceLock<PreviewTempSession> = OnceLock::new();
    SESSION.get_or_init(|| {
        let root = std::env::temp_dir().join("accentflow-hf-sessions");
        PreviewTempSession::open_in(&root)
    })
}

async fn play_local_preview_with_sender<F, Fut>(
    preview_path: PathBuf,
    pcm_24k: Vec<f32>,
    send_fn: F,
) -> Result<(), String>
where
    F: FnOnce(String) -> Fut,
    Fut: std::future::Future<Output = Result<(), String>>,
{
    if let Some(parent) = preview_path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let guard = ScopedTempFile::new(preview_path);
    accentflow_ai::dubbing::write_wav_file(guard.path(), &pcm_24k, POCKET_TTS_SAMPLE_RATE)
        .map_err(|e| e.to_string())?;
    let wav_arg = guard.path().to_string_lossy().to_string();
    // `guard` drops on every exit path (Ok, Err, or async cancellation), removing the temp WAV
    // immediately after the daemon finishes decoding it during InjectAudioFile IPC.
    send_fn(wav_arg).await
}

struct DaemonHandsFreeBackend;

impl HandsFreeBackend for DaemonHandsFreeBackend {
    fn start_tap(&self, allow_when_muted: bool) -> BoxFuture<'_, Result<u64, String>> {
        Box::pin(async move {
            match send_to_daemon(DaemonCommand::StartLiveStreamTap { allow_when_muted }).await? {
                DaemonResponse::LiveTapStarted { generation } => Ok(generation),
                DaemonResponse::Error { message } => Err(message),
                _ => Err("Unexpected response to StartLiveStreamTap".into()),
            }
        })
    }

    fn stop_tap(&self) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async move {
            match send_to_daemon(DaemonCommand::StopLiveStreamTap).await? {
                DaemonResponse::Ok { .. } => Ok(()),
                DaemonResponse::Error { message } => Err(message),
                _ => Err("Unexpected response to StopLiveStreamTap".into()),
            }
        })
    }

    fn query_tap_status(&self) -> BoxFuture<'_, Result<TapStatus, String>> {
        Box::pin(async move {
            match send_raw_once(&DaemonCommand::GetLiveTapStatus).await? {
                DaemonResponse::LiveTapStatus {
                    tap_active,
                    generation,
                    flush_confirmed,
                } => Ok(TapStatus {
                    tap_active,
                    generation,
                    flush_confirmed,
                }),
                DaemonResponse::Error { message } => Err(message),
                _ => Err("Unexpected response to GetLiveTapStatus".into()),
            }
        })
    }

    fn poll_audio(&self) -> BoxFuture<'_, Result<PollAudioResult, String>> {
        Box::pin(async move {
            match send_raw_once(&DaemonCommand::PollLiveStreamAudio).await? {
                DaemonResponse::LiveAudioChunk {
                    samples_48k,
                    generation,
                    tap_active,
                    dropped_blocks,
                } => Ok(PollAudioResult {
                    samples_48k,
                    generation,
                    tap_active,
                    dropped_blocks,
                }),
                DaemonResponse::Error { message } => Err(message),
                _ => Err("Unexpected response to PollLiveStreamAudio".into()),
            }
        })
    }

    fn push_converted_pcm(
        &self,
        generation: u64,
        sample_rate: u32,
        samples: Vec<f32>,
        is_final: bool,
    ) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async move {
            match send_raw_once(&DaemonCommand::PushConvertedPcm {
                generation,
                sample_rate,
                samples,
                is_final,
            })
            .await?
            {
                DaemonResponse::Ok { .. } => Ok(()),
                DaemonResponse::Error { message } => Err(message),
                _ => Err("Unexpected response to PushConvertedPcm".into()),
            }
        })
    }

    fn play_local_preview(&self, pcm_24k: Vec<f32>) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async move {
            let prev_wav = global_preview_session().next_preview_path();
            play_local_preview_with_sender(prev_wav, pcm_24k, |wav_path| async move {
                match send_raw_once(&DaemonCommand::InjectAudioFile {
                    wav_path,
                    route_to_virtual: false,
                    preview_on_speakers: true,
                    expected_generation: None,
                })
                .await?
                {
                    DaemonResponse::Ok { .. } => Ok(()),
                    DaemonResponse::Error { message } => Err(message),
                    _ => Err("Unexpected response to local preview InjectAudioFile".into()),
                }
            })
            .await
        })
    }
}

struct TauriHandsFreeSink {
    app: AppHandle,
}

impl HandsFreeEventSink for TauriHandsFreeSink {
    fn emit(&self, event: HandsFreeEvent) {
        match event {
            HandsFreeEvent::State(st) => {
                let _ = self.app.emit("handsfree-live-state", st);
            }
            HandsFreeEvent::Snapshot(snap) => {
                let _ = self.app.emit("handsfree-live-snapshot", snap);
            }
            HandsFreeEvent::Warning(msg) => {
                let _ = self.app.emit("handsfree-live-warning", msg);
            }
            HandsFreeEvent::Error(msg) => {
                let _ = self.app.emit("handsfree-live-error", msg);
            }
            HandsFreeEvent::Clause(ev) => {
                let _ = self.app.emit("handsfree-live-event", ev);
            }
        }
    }
}

struct WarmEngineConverter {
    engine: Arc<Mutex<Option<LivePhraseEngine>>>,
}

impl HandsFreeConverter for WarmEngineConverter {
    fn convert_clause_streaming(
        &self,
        samples_16k: &[f32],
        voice_id: &str,
        glossary: &[(String, String)],
        mimi_batch_frames: usize,
        on_chunk: &mut (dyn FnMut(&[f32]) + Send),
    ) -> Result<StreamingPhraseMetrics, ClauseConvertError> {
        let mut guard = self.engine.lock().unwrap();
        let Some(ref mut eng) = *guard else {
            return Err(ClauseConvertError::EngineUnavailable(
                "Live engine unloaded".to_string(),
            ));
        };
        eng.convert_pcm_16k_streaming(samples_16k, voice_id, glossary, mimi_batch_frames, |pcm| {
            on_chunk(pcm);
        })
        .map_err(|e| match e {
            AiPipelineError::ModelsNotReady => ClauseConvertError::EngineUnavailable(e.to_string()),
            other => ClauseConvertError::ClauseFailed(other.to_string()),
        })
    }
}

#[tauri::command]
fn preview_normalized_segments(texts: Vec<String>, glossary: Vec<(String, String)>) -> Vec<String> {
    texts
        .iter()
        .map(|t| normalize_for_tts(t, &glossary))
        .collect()
}

#[tauri::command]
async fn dub_and_export_studio(
    app: AppHandle,
    segments: Vec<TranscriptSegment>,
    voice_id: String,
    glossary: Vec<(String, String)>,
    format: DubExportFormat,
    original_media_path: Option<String>,
    min_duration_sec: f32,
    keep_music: bool,
    watermark_enabled: bool,
    video_overrun_policy: Option<VideoOverrunPolicy>,
) -> Result<Option<StudioDubResult>, String> {
    let (default_name, filter_name, filter_ext) = match format {
        DubExportFormat::Wav => ("accentflow-dubbed.wav", "WAV Studio Audio", "wav"),
        DubExportFormat::Flac => ("accentflow-dubbed.flac", "FLAC Lossless Audio", "flac"),
        DubExportFormat::Mp3 => ("accentflow-dubbed.mp3", "MP3 Audio", "mp3"),
        DubExportFormat::VideoRemux => ("accentflow-dubbed.mp4", "MP4 Video", "mp4"),
    };

    let out_path = tokio::task::spawn_blocking(move || {
        rfd::FileDialog::new()
            .set_title("Save AccentFlow Dubbed Output")
            .set_file_name(default_name)
            .add_filter(filter_name, &[filter_ext])
            .save_file()
    })
    .await
    .map_err(|e| e.to_string())?;

    let Some(output_path) = out_path else {
        return Ok(None);
    };

    let models_dir = default_models_dir();
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let preview_wav = std::env::temp_dir().join(format!("accentflow-dub-preview-{ts}.wav"));
    let orig_vid = original_media_path.map(PathBuf::from);
    let overrun_policy = video_overrun_policy.unwrap_or(VideoOverrunPolicy::Reject);

    let res = tokio::task::spawn_blocking(move || {
        dub_studio_segments(
            &models_dir,
            &segments,
            &voice_id,
            &glossary,
            format,
            &output_path,
            &preview_wav,
            orig_vid.as_deref(),
            min_duration_sec,
            keep_music,
            watermark_enabled,
            overrun_policy,
            |ev| {
                let _ = app.emit("dub-progress", ev);
            },
        )
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("Dubbing worker panicked: {e}"))??;

    Ok(Some(res))
}

#[tauri::command]
async fn play_wav_preview(
    wav_path: String,
    route_to_virtual: bool,
    preview_on_speakers: bool,
) -> Result<(), String> {
    match send_to_daemon(DaemonCommand::InjectAudioFile {
        wav_path,
        route_to_virtual,
        preview_on_speakers,
        // Explicit user Replay is a fresh deliberate request (not bound to an older take generation)
        expected_generation: None,
    })
    .await?
    {
        DaemonResponse::Ok { .. } => Ok(()),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to InjectAudioFile".into()),
    }
}

#[tauri::command]
async fn warmup_live_phrase(state: State<'_, LivePhraseState>) -> Result<bool, String> {
    {
        if state.engine.lock().unwrap().is_some() {
            return Ok(true);
        }
    }
    let models_dir = default_models_dir();
    let loaded = tokio::task::spawn_blocking(move || {
        LivePhraseEngine::load(&models_dir).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())??;

    *state.engine.lock().unwrap() = Some(loaded);
    Ok(true)
}

#[tauri::command]
fn unload_live_phrase(state: State<'_, LivePhraseState>) -> Result<bool, String> {
    let hf_state = state.handsfree.current_state();
    if hf_state != HandsFreeLifecycleState::Idle {
        return Err(format!(
            "Cannot unload warm engine while Hands-Free Live Mode is {:?}. Stop and reconcile Hands-Free first.",
            hf_state
        ));
    }
    *state.engine.lock().unwrap() = None;
    Ok(true)
}

#[tauri::command]
fn is_live_phrase_warm(state: State<'_, LivePhraseState>) -> bool {
    state.engine.lock().unwrap().is_some()
}

#[tauri::command]
async fn live_phrase_ptt_start(
    route_to_virtual: bool,
    state: State<'_, LivePhraseState>,
) -> Result<(), String> {
    if state.handsfree.current_state() != HandsFreeLifecycleState::Idle {
        return Err(
            "Stop Hands-Free Live Streaming before using Push-to-Speak.".into(),
        );
    }
    match send_to_daemon(DaemonCommand::StartPhraseCapture { route_to_virtual }).await? {
        DaemonResponse::PhraseCaptureStarted { generation } => {
            *state.active_take_generation.lock().unwrap() = Some(generation);
            Ok(())
        }
        DaemonResponse::Ok { .. } => {
            *state.active_take_generation.lock().unwrap() = None;
            Err("Daemon returned generic Ok without generation token; update/restart audio-daemon.exe before virtual routing.".into())
        }
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to StartPhraseCapture".into()),
    }
}

#[tauri::command]
async fn live_phrase_ptt_cancel(state: State<'_, LivePhraseState>) -> Result<(), String> {
    *state.active_take_generation.lock().unwrap() = None;
    match send_to_daemon(DaemonCommand::CancelPhraseCapture).await? {
        DaemonResponse::Ok { .. } => Ok(()),
        DaemonResponse::Error { message } => Err(message),
        _ => Err("Unexpected response to CancelPhraseCapture".into()),
    }
}

#[tauri::command]
async fn live_phrase_ptt_stop(
    state: State<'_, LivePhraseState>,
    voice_id: String,
    glossary: Vec<(String, String)>,
    route_to_virtual: bool,
    preview_on_speakers: bool,
) -> Result<LivePhraseResult, String> {
    let take_generation = state.active_take_generation.lock().unwrap().take();

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let in_wav = std::env::temp_dir().join(format!("accentflow-ptt-in-{ts}.wav"));
    let out_wav = std::env::temp_dir().join(format!("accentflow-ptt-out-{ts}.wav"));

    match send_to_daemon(DaemonCommand::StopPhraseCapture {
        output_path: in_wav.to_string_lossy().to_string(),
    })
    .await?
    {
        DaemonResponse::Ok { .. } => {}
        DaemonResponse::Error { message } => return Err(message),
        _ => return Err("Unexpected response to StopPhraseCapture".into()),
    }

    // Ensure warm LivePhraseEngine is loaded
    let mut engine_opt = state.engine.lock().unwrap().take();
    if engine_opt.is_none() {
        let models_dir = default_models_dir();
        let loaded = tokio::task::spawn_blocking(move || {
            LivePhraseEngine::load(&models_dir).map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| e.to_string())??;
        engine_opt = Some(loaded);
    }

    let mut engine = engine_opt.unwrap();
    let out_wav_clone = out_wav.clone();
    let (engine, result) = tokio::task::spawn_blocking(move || {
        let res = engine
            .convert_phrase_wav(&in_wav, &out_wav_clone, &voice_id, &glossary)
            .map_err(|e| e.to_string());
        let _ = std::fs::remove_file(&in_wav);
        (engine, res)
    })
    .await
    .map_err(|e| e.to_string())?;

    // Return warm engine back to state
    *state.engine.lock().unwrap() = Some(engine);
    let mut phrase_res = result?;

    if !phrase_res.transcript.trim().is_empty() && (route_to_virtual || preview_on_speakers) {
        // Reserve token-free virtual admission strictly for explicit user Replay!
        if route_to_virtual && take_generation.is_none() {
            phrase_res.playback_error = Some(
                "Missing capture generation token — refused automatic virtual routing (saved for deliberate Replay).".into(),
            );
            if preview_on_speakers {
                let _ = send_to_daemon(DaemonCommand::InjectAudioFile {
                    wav_path: phrase_res.wav_path.clone(),
                    route_to_virtual: false,
                    preview_on_speakers: true,
                    expected_generation: None,
                })
                .await;
            }
        } else {
            match send_to_daemon(DaemonCommand::InjectAudioFile {
                wav_path: phrase_res.wav_path.clone(),
                route_to_virtual,
                preview_on_speakers,
                expected_generation: take_generation,
            })
            .await
            {
                Ok(DaemonResponse::Ok { .. }) => {}
                Ok(DaemonResponse::Error { message }) => {
                    // Keep converted WAV & transcript available for Replay while surfacing the routing error!
                    phrase_res.playback_error = Some(message);
                }
                Ok(_) => {
                    phrase_res.playback_error =
                        Some("Unexpected IPC response to InjectAudioFile".into());
                }
                Err(err) => {
                    phrase_res.playback_error = Some(err);
                }
            }
        }
    }

    Ok(phrase_res)
}

#[tauri::command]
fn is_handsfree_live_running(state: State<'_, LivePhraseState>) -> bool {
    state.handsfree.is_running_or_starting()
}

#[tauri::command]
fn get_handsfree_live_state(state: State<'_, LivePhraseState>) -> HandsFreeLifecycleState {
    state.handsfree.current_state()
}

#[tauri::command]
fn get_handsfree_session_snapshot(state: State<'_, LivePhraseState>) -> HandsFreeSessionSnapshot {
    state.handsfree.session_snapshot()
}

#[tauri::command]
async fn stop_handsfree_live_accent(
    app: AppHandle,
    state: State<'_, LivePhraseState>,
) -> Result<HandsFreeLifecycleState, String> {
    let backend = Arc::new(DaemonHandsFreeBackend);
    let sink = Arc::new(TauriHandsFreeSink { app });
    state.handsfree.stop(backend, sink).await
}

#[tauri::command]
async fn start_handsfree_live_accent(
    app: AppHandle,
    state: State<'_, LivePhraseState>,
    voice_id: String,
    glossary: Vec<(String, String)>,
    route_to_virtual: bool,
    preview_on_speakers: bool,
) -> Result<HandsFreeLifecycleState, String> {
    // Ensure warm LivePhraseEngine is loaded before starting worker
    if state.engine.lock().unwrap().is_none() {
        let models_dir = default_models_dir();
        let loaded = tokio::task::spawn_blocking(move || {
            LivePhraseEngine::load(&models_dir).map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| e.to_string())??;
        *state.engine.lock().unwrap() = Some(loaded);
    }

    let models_dir = default_models_dir();
    let vad = tokio::task::spawn_blocking(move || {
        let env = ensure_ort_initialized(&models_dir).map_err(|e| e.to_string())?;
        let vad_path = silero_vad_path(&models_dir);
        StreamingSileroVad::load(&env, &vad_path, LiveVadConfig::default())
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())??;

    let backend = Arc::new(DaemonHandsFreeBackend);
    let sink = Arc::new(TauriHandsFreeSink { app });
    let converter = Arc::new(WarmEngineConverter {
        engine: Arc::clone(&state.engine),
    });
    let cfg = HandsFreeStartConfig::production(
        voice_id,
        glossary,
        route_to_virtual,
        preview_on_speakers,
    );

    state
        .handsfree
        .start(cfg, backend, sink, converter, vad, default_downsampler_factory())
        .await
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // Initialize private per-session preview folder & clean up abandoned dead-session folders on launch.
    let _ = global_preview_session();

    tauri::Builder::default()
        .manage(LivePhraseState {
            engine: Arc::new(Mutex::new(None)),
            active_take_generation: Mutex::new(None),
            handsfree: Arc::new(HandsFreeController::new()),
        })
        .invoke_handler(tauri::generate_handler![
            daemon_ping,
            list_devices,
            get_diagnostics,
            get_telemetry,
            get_dsp_config,
            set_dsp_config,
            start_engine,
            stop_engine,
            set_output_mode,
            cancel_converted_playback,
            open_vbcable_download_page,
            test_virtual_cable_loopback,
            start_studio_recording,
            stop_studio_recording,
            run_mic_test,
            replay_mic_test,
            minimize_to_zero_vram_tray,
            quit_all,
            get_model_status,
            download_core_models,
            download_audioseal,
            download_htdemucs,
            pick_media_file,
            transcribe_studio_media,
            export_transcript_srt,
            preview_normalized_segments,
            dub_and_export_studio,
            play_wav_preview,
            warmup_live_phrase,
            unload_live_phrase,
            is_live_phrase_warm,
            live_phrase_ptt_start,
            live_phrase_ptt_cancel,
            live_phrase_ptt_stop,
            start_handsfree_live_accent,
            stop_handsfree_live_accent,
            is_handsfree_live_running,
            get_handsfree_live_state,
            get_handsfree_session_snapshot,
        ])
        .run(tauri::generate_context!())
        .expect("error while running AccentFlow Studio UI");
}

#[cfg(test)]
mod ipc_tests {
    use super::*;

    #[test]
    fn pipe_open_error_classification_separates_absent_busy_and_other() {
        let not_found = std::io::Error::from_raw_os_error(WIN32_ERROR_FILE_NOT_FOUND);
        assert!(matches!(
            classify_pipe_open_error(&not_found),
            PipeIpcError::DaemonAbsent(_)
        ));

        let busy = std::io::Error::from_raw_os_error(WIN32_ERROR_PIPE_BUSY);
        assert!(matches!(
            classify_pipe_open_error(&busy),
            PipeIpcError::PipeBusy(_)
        ));

        let denied = std::io::Error::from_raw_os_error(5);
        assert!(matches!(
            classify_pipe_open_error(&denied),
            PipeIpcError::PostSend(_)
        ));
    }

    #[tokio::test]
    async fn hf_preview_cleans_temp_file_on_success_and_ipc_error() {
        let dir = std::env::temp_dir().join(format!(
            "accentflow-hf-preview-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. Successful IPC handoff -> WAV exists during send, deleted immediately after
        let ok_wav = dir.join("preview-ok.wav");
        let saw_exists = Arc::new(Mutex::new(false));
        let saw_clone = Arc::clone(&saw_exists);
        play_local_preview_with_sender(ok_wav.clone(), vec![0.1_f32; 480], move |p| async move {
            *saw_clone.lock().unwrap() = Path::new(&p).exists();
            Ok(())
        })
        .await
        .unwrap();
        assert!(*saw_exists.lock().unwrap(), "temp WAV must exist during IPC decode");
        assert!(!ok_wav.exists(), "temp WAV must be removed after successful preview");

        // 2. Failed IPC handoff -> WAV still deleted immediately after error
        let err_wav = dir.join("preview-err.wav");
        let res =
            play_local_preview_with_sender(err_wav.clone(), vec![0.1_f32; 480], |_p| async move {
                Err("daemon unavailable".into())
            })
            .await;
        assert!(res.is_err());
        assert!(!err_wav.exists(), "temp WAV must be removed even on IPC failure");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hf_session_cleanup_removes_abandoned_sessions_and_preserves_active_session() {
        let root = std::env::temp_dir().join(format!(
            "accentflow-hf-sessions-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        // Create an abandoned session folder (unlocked .session.lock + leftover WAV)
        let abandoned = root.join("session-999999-12345");
        fs::create_dir_all(&abandoned).unwrap();
        fs::write(abandoned.join(".session.lock"), b"").unwrap();
        fs::write(abandoned.join("hf-preview-1.wav"), b"stale").unwrap();

        // Open an active locked session -> cleans abandoned while preserving active!
        let active = PreviewTempSession::open_in(&root);
        assert!(!abandoned.exists(), "abandoned session directory must be removed");
        assert!(active.dir.exists(), "active session directory must be preserved");

        // Running cleanup again while active holds lock must keep active untouched
        cleanup_abandoned_preview_sessions(&root).unwrap();
        assert!(active.dir.exists(), "locked active session must not be removed");

        let active_dir = active.dir.clone();
        drop(active);
        assert!(!active_dir.exists(), "dropping session removes its own directory");

        let _ = fs::remove_dir_all(&root);
    }
}
