use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use accentflow_ai::models::{default_models_dir, download_phase2_models, inspect_model_pack};
use accentflow_ai::{export_segments_to_srt, transcribe_media_file};
use accentflow_protocol::{
    DaemonCommand, DaemonResponse, DeviceList, DiagnosticsReport, DspConfig, LiveTelemetry,
    ModelPackStatus, StudioTranscript, TranscriptSegment, DAEMON_PIPE_NAME,
};
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::windows::named_pipe::ClientOptions;

fn find_daemon_executable() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("audio-daemon.exe");
            if sibling.exists() {
                return Some(sibling);
            }
            // Dev mode fallback: workspace target/debug or target/release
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
        Err(_) => {
            // Auto-spawn pure-Rust zero-VRAM audio-daemon.exe if not already running
            if let Some(daemon_exe) = find_daemon_executable() {
                let _ = Command::new(daemon_exe).spawn();
                for _ in 0..15 {
                    tokio::time::sleep(Duration::from_millis(120)).await;
                    if let Ok(resp) = send_raw_once(&cmd).await {
                        return Ok(resp);
                    }
                }
            }
            send_raw_once(&cmd).await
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
    download_phase2_models(&dir, move |ev| {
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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            daemon_ping,
            list_devices,
            get_diagnostics,
            get_telemetry,
            get_dsp_config,
            set_dsp_config,
            start_engine,
            stop_engine,
            start_studio_recording,
            stop_studio_recording,
            run_mic_test,
            replay_mic_test,
            minimize_to_zero_vram_tray,
            quit_all,
            get_model_status,
            download_core_models,
            pick_media_file,
            transcribe_studio_media,
            export_transcript_srt,
        ])
        .run(tauri::generate_context!())
        .expect("error while running AccentFlow Studio UI");
}
