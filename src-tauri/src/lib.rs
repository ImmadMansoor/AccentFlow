use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use accentflow_ai::models::{
    default_models_dir, download_audioseal_addon, download_core_model_pack,
    download_htdemucs_addon, inspect_model_pack,
};
use accentflow_ai::text_norm::normalize_for_tts;
use accentflow_ai::{
    dub_studio_segments, export_segments_to_srt, transcribe_media_file, LivePhraseEngine,
};
use accentflow_protocol::{
    DaemonCommand, DaemonResponse, DeviceList, DiagnosticsReport, DspConfig, DubExportFormat,
    LivePhraseResult, LiveTelemetry, ModelPackStatus, OutputMode, StudioDubResult,
    StudioTranscript, TranscriptSegment, VideoOverrunPolicy, DAEMON_PIPE_NAME,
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

async fn send_raw_once(cmd: &DaemonCommand) -> Result<DaemonResponse, String> {
    let client = ClientOptions::new()
        .open(DAEMON_PIPE_NAME)
        .map_err(|e| format!("Daemon pipe unreachable: {e}"))?;

    let (reader, mut writer) = tokio::io::split(client);
    let mut payload = serde_json::to_string(cmd).map_err(|e| e.to_string())?;
    payload.push('\n');

    writer
        .write_all(payload.as_bytes())
        .await
        .map_err(|e| format!("Pipe write failed: {e}"))?;
    writer
        .flush()
        .await
        .map_err(|e| format!("Pipe flush failed: {e}"))?;

    let mut lines = BufReader::new(reader).lines();
    let line = tokio::time::timeout(Duration::from_secs(3), lines.next_line())
        .await
        .map_err(|_| "Daemon IPC timeout".to_string())?
        .map_err(|e| format!("Pipe read failed: {e}"))?
        .ok_or_else(|| "Daemon closed IPC connection".to_string())?;

    serde_json::from_str::<DaemonResponse>(&line).map_err(|e| format!("Bad IPC response: {e}"))
}

async fn send_to_daemon(cmd: DaemonCommand) -> Result<DaemonResponse, String> {
    match send_raw_once(&cmd).await {
        Ok(resp) => Ok(resp),
        Err(first_err) => {
            // Auto-spawn pure-Rust zero-VRAM audio-daemon.exe if packaged beside accentflow.exe
            if let Some(daemon_exe) = find_daemon_executable() {
                let _ = Command::new(daemon_exe).spawn();
                for _ in 0..15 {
                    tokio::time::sleep(Duration::from_millis(120)).await;
                    if let Ok(resp) = send_raw_once(&cmd).await {
                        return Ok(resp);
                    }
                }
                send_raw_once(&cmd).await
            } else {
                Err(format!(
                    "audio-daemon.exe is missing beside accentflow.exe ({first_err})"
                ))
            }
        }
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
    engine: Mutex<Option<LivePhraseEngine>>,
    /// Daemon output generation token captured when `live_phrase_ptt_start` began.
    /// Sent back on automatic PTT injection so takes paused across mute/mode-change/device-loss are rejected.
    active_take_generation: Mutex<Option<u64>>,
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
fn unload_live_phrase(state: State<'_, LivePhraseState>) -> bool {
    *state.engine.lock().unwrap() = None;
    true
}

#[tauri::command]
fn is_live_phrase_warm(state: State<'_, LivePhraseState>) -> bool {
    state.engine.lock().unwrap().is_some()
}

#[tauri::command]
async fn live_phrase_ptt_start(state: State<'_, LivePhraseState>) -> Result<(), String> {
    match send_to_daemon(DaemonCommand::StartPhraseCapture).await? {
        DaemonResponse::PhraseCaptureStarted { generation } => {
            *state.active_take_generation.lock().unwrap() = Some(generation);
            Ok(())
        }
        DaemonResponse::Ok { .. } => {
            *state.active_take_generation.lock().unwrap() = None;
            Ok(())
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
                phrase_res.playback_error = Some("Unexpected IPC response to InjectAudioFile".into());
            }
            Err(err) => {
                phrase_res.playback_error = Some(err);
            }
        }
    }

    Ok(phrase_res)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(LivePhraseState {
            engine: Mutex::new(None),
            active_take_generation: Mutex::new(None),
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
        ])
        .run(tauri::generate_context!())
        .expect("error while running AccentFlow Studio UI");
}
