#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use accentflow_audio::{build_diagnostics, list_audio_devices, AudioEngine};
use accentflow_protocol::{DaemonCommand, DaemonResponse, DAEMON_PIPE_NAME};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::windows::named_pipe::ServerOptions;
use tray_icon::menu::{Menu, MenuEvent, MenuItem};
use tray_icon::{Icon, TrayIconBuilder};
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, LPARAM, WPARAM,
};
use windows::Win32::System::Threading::{CreateMutexW, GetCurrentThreadId};
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, GetMessageW, PostThreadMessageW, TranslateMessage, MSG, WM_QUIT,
};

const DAEMON_SINGLE_INSTANCE_MUTEX: PCWSTR = w!("Local\\AccentFlowAudioDaemonSingleInstanceV1");

/// Process-lifetime Win32 named kernel mutex guard guaranteeing at most one `audio-daemon.exe`
/// per desktop session can initialize an `AudioEngine`, tray icon, or Named Pipe server.
struct SingleInstanceGuard(HANDLE);

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

fn acquire_single_instance_mutex(name: PCWSTR) -> Result<Option<SingleInstanceGuard>, String> {
    unsafe {
        let handle = CreateMutexW(None, false, name)
            .map_err(|e| format!("CreateMutexW failed: {e}"))?;
        if GetLastError() == ERROR_ALREADY_EXISTS {
            let _ = CloseHandle(handle);
            return Ok(None);
        }
        Ok(Some(SingleInstanceGuard(handle)))
    }
}

fn build_tray_rgba_icon() -> Icon {
    // 32x32 crisp cyan-on-navy waveform badge (zero external asset needed)
    let w = 32usize;
    let h = 32usize;
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let dx = x as f32 - 15.5;
            let dy = y as f32 - 15.5;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist <= 14.5 {
                // Dark studio navy background
                rgba[idx] = 15;
                rgba[idx + 1] = 23;
                rgba[idx + 2] = 42;
                rgba[idx + 3] = 255;

                // Cyan ring border
                if dist >= 12.2 {
                    rgba[idx] = 34;
                    rgba[idx + 1] = 211;
                    rgba[idx + 2] = 238;
                    rgba[idx + 3] = 255;
                }

                // Three vertical audio bars inside the badge
                let in_bar = (x >= 9 && x <= 11 && y >= 12 && y <= 20)
                    || (x >= 15 && x <= 17 && y >= 7 && y <= 25)
                    || (x >= 21 && x <= 23 && y >= 11 && y <= 21);
                if in_bar {
                    rgba[idx] = 56;
                    rgba[idx + 1] = 189;
                    rgba[idx + 2] = 248;
                    rgba[idx + 3] = 255;
                }
            }
        }
    }
    Icon::from_rgba(rgba, w as u32, h as u32).expect("valid 32x32 RGBA tray icon")
}

fn spawn_studio_ui() {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let ui_exe = dir.join("accentflow.exe");
            if ui_exe.exists() {
                let _ = Command::new(ui_exe).spawn();
                return;
            }
        }
    }
    tracing::info!("Open Studio UI requested from tray");
}

fn handle_command(
    engine: &Arc<Mutex<AudioEngine>>,
    shutdown: &Arc<AtomicBool>,
    main_tid: u32,
    cmd: DaemonCommand,
) -> DaemonResponse {
    match cmd {
        DaemonCommand::Ping => DaemonResponse::Pong {
            pid: std::process::id(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        },
        DaemonCommand::ListDevices => DaemonResponse::Devices(list_audio_devices()),
        DaemonCommand::GetDiagnostics => {
            let t = engine.lock().unwrap().get_telemetry();
            DaemonResponse::Diagnostics(build_diagnostics(
                t.active_input_id.as_deref(),
                t.active_output_id.as_deref(),
            ))
        }
        DaemonCommand::GetTelemetry => {
            let t = engine.lock().unwrap().get_telemetry();
            DaemonResponse::Telemetry(t)
        }
        DaemonCommand::GetDspConfig => {
            let cfg = engine.lock().unwrap().get_dsp_config();
            DaemonResponse::DspConfig(cfg)
        }
        DaemonCommand::SetDspConfig { config } => {
            engine.lock().unwrap().set_dsp_config(config.clone());
            DaemonResponse::DspConfig(config)
        }
        DaemonCommand::StartEngine {
            input_id,
            output_id,
            virtual_routing,
        } => {
            let mut guard = engine.lock().unwrap();
            match guard.start(input_id, output_id, virtual_routing) {
                Ok(()) => DaemonResponse::Telemetry(guard.get_telemetry()),
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::StopEngine => {
            let mut guard = engine.lock().unwrap();
            guard.stop();
            DaemonResponse::Telemetry(guard.get_telemetry())
        }
        DaemonCommand::StartRecording { output_path } => {
            let guard = engine.lock().unwrap();
            match guard.start_recording(output_path) {
                Ok(()) => DaemonResponse::Telemetry(guard.get_telemetry()),
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::StopRecording => {
            let guard = engine.lock().unwrap();
            match guard.stop_recording() {
                Ok(_) => DaemonResponse::Telemetry(guard.get_telemetry()),
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::RunMicTest {
            duration_secs,
            playback_device_id,
        } => {
            let guard = engine.lock().unwrap();
            match guard.run_mic_test(duration_secs, playback_device_id) {
                Ok(()) => DaemonResponse::Telemetry(guard.get_telemetry()),
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::ReplayMicTest { playback_device_id } => {
            let guard = engine.lock().unwrap();
            match guard.replay_mic_test(playback_device_id) {
                Ok(()) => DaemonResponse::Telemetry(guard.get_telemetry()),
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::SetOutputMode { mode, output_id } => {
            let mut guard = engine.lock().unwrap();
            match guard.set_output_mode(mode, output_id) {
                Ok(()) => DaemonResponse::Telemetry(guard.get_telemetry()),
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::CancelConvertedPlayback => {
            let guard = engine.lock().unwrap();
            match guard.cancel_converted_playback() {
                Ok(()) => DaemonResponse::Telemetry(guard.get_telemetry()),
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::StartPhraseCapture { route_to_virtual } => {
            let guard = engine.lock().unwrap();
            match guard.start_phrase_capture(route_to_virtual) {
                Ok(generation) => DaemonResponse::PhraseCaptureStarted { generation },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::StopPhraseCapture { output_path } => {
            let guard = engine.lock().unwrap();
            match guard.stop_phrase_capture(&output_path) {
                Ok(n) => DaemonResponse::Ok {
                    message: format!("Saved {n} samples to {output_path}"),
                },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::CancelPhraseCapture => {
            let guard = engine.lock().unwrap();
            guard.cancel_phrase_capture();
            DaemonResponse::Ok {
                message: "Cancelled live phrase capture".into(),
            }
        }
        DaemonCommand::InjectAudioFile {
            wav_path,
            route_to_virtual,
            preview_on_speakers,
            expected_generation,
        } => {
            let guard = engine.lock().unwrap();
            match guard.inject_audio_file(
                &wav_path,
                route_to_virtual,
                preview_on_speakers,
                expected_generation,
            ) {
                Ok(()) => DaemonResponse::Ok {
                    message: "Injected audio playback".into(),
                },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::StartLiveStreamTap { allow_when_muted } => {
            let guard = engine.lock().unwrap();
            match guard.start_live_stream_tap(allow_when_muted) {
                Ok(generation) => DaemonResponse::LiveTapStarted { generation },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::PollLiveStreamAudio => {
            let guard = engine.lock().unwrap();
            let (samples_48k, generation, tap_active, dropped_blocks) =
                guard.poll_live_stream_audio();
            DaemonResponse::LiveAudioChunk {
                samples_48k,
                generation,
                tap_active,
                dropped_blocks,
            }
        }
        DaemonCommand::StopLiveStreamTap => {
            let guard = engine.lock().unwrap();
            match guard.stop_live_stream_tap() {
                Ok(()) => DaemonResponse::Ok {
                    message: "Stopped live stream tap and invalidated stream generation".into(),
                },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::GetLiveTapStatus => {
            let guard = engine.lock().unwrap();
            let (tap_active, generation, flush_confirmed) = guard.get_live_tap_status();
            DaemonResponse::LiveTapStatus {
                tap_active,
                generation,
                flush_confirmed,
            }
        }
        DaemonCommand::PushConvertedPcm {
            generation,
            sample_rate,
            samples,
            is_final,
        } => {
            let guard = engine.lock().unwrap();
            match guard.push_converted_pcm(generation, sample_rate, &samples, is_final) {
                Ok(()) => DaemonResponse::Ok {
                    message: "Queued streaming converted PCM".into(),
                },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::TestVirtualCableLoopback { output_id } => {
            let mut guard = engine.lock().unwrap();
            match guard.test_virtual_cable_loopback(output_id) {
                Ok(res) => DaemonResponse::VirtualCableLoopback(res),
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        DaemonCommand::Shutdown => {
            engine.lock().unwrap().stop();
            shutdown.store(true, Ordering::SeqCst);
            unsafe {
                let _ = PostThreadMessageW(main_tid, WM_QUIT, WPARAM(0), LPARAM(0));
            }
            DaemonResponse::Ok {
                message: "Shutting down audio-daemon".into(),
            }
        }
    }
}

async fn run_named_pipe_server(
    engine: Arc<Mutex<AudioEngine>>,
    shutdown: Arc<AtomicBool>,
    main_tid: u32,
) {
    // Preserve `first_pipe_instance(true)` strictly until initial pipe creation SUCCEEDS!
    // Never downgrade exclusivity and join an already-owned pipe.
    let mut first_created = false;
    while !shutdown.load(Ordering::Relaxed) {
        let mut opts = ServerOptions::new();
        opts.first_pipe_instance(!first_created);

        let server = match opts.create(DAEMON_PIPE_NAME) {
            Ok(s) => {
                first_created = true;
                s
            }
            Err(e) => {
                if !first_created {
                    tracing::error!(
                        "Exclusive first-instance pipe creation failed for {DAEMON_PIPE_NAME}: {e}; exiting."
                    );
                    shutdown.store(true, Ordering::SeqCst);
                    unsafe {
                        let _ = PostThreadMessageW(main_tid, WM_QUIT, WPARAM(0), LPARAM(0));
                    }
                    break;
                }
                tracing::error!(
                    "Failed to create subsequent named pipe instance {DAEMON_PIPE_NAME}: {e}"
                );
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                continue;
            }
        };

        if server.connect().await.is_err() {
            continue;
        }

        let eng = Arc::clone(&engine);
        let sd = Arc::clone(&shutdown);
        tokio::spawn(async move {
            let (reader, mut writer) = tokio::io::split(server);
            let mut lines = BufReader::new(reader).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if line.trim().is_empty() {
                    continue;
                }
                let resp = match serde_json::from_str::<DaemonCommand>(&line) {
                    Ok(cmd) => handle_command(&eng, &sd, main_tid, cmd),
                    Err(e) => DaemonResponse::Error {
                        message: format!("Invalid IPC command: {e}"),
                    },
                };
                if let Ok(mut json) = serde_json::to_string(&resp) {
                    json.push('\n');
                    if writer.write_all(json.as_bytes()).await.is_err() {
                        break;
                    }
                    let _ = writer.flush().await;
                }
                if sd.load(Ordering::Relaxed) {
                    break;
                }
            }
        });
    }
}

fn main() {
    // Enforce single daemon ownership per desktop session BEFORE creating engine, pipe, or tray!
    let _instance_guard = match acquire_single_instance_mutex(DAEMON_SINGLE_INSTANCE_MUTEX) {
        Ok(Some(guard)) => guard,
        Ok(None) => {
            // Another audio-daemon.exe already owns this session; exit cleanly without joining pipe.
            return;
        }
        Err(e) => {
            eprintln!("audio-daemon single-instance lock failed: {e}");
            std::process::exit(1);
        }
    };

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "audio_daemon=info,accentflow_audio=info".into()),
        )
        .init();

    let main_tid = unsafe { GetCurrentThreadId() };
    let engine = Arc::new(Mutex::new(AudioEngine::new()));
    let shutdown = Arc::new(AtomicBool::new(false));

    // Spawn Tokio Named Pipe IPC server on a background thread
    let ipc_engine = Arc::clone(&engine);
    let ipc_shutdown = Arc::clone(&shutdown);
    std::thread::Builder::new()
        .name("accentflow-ipc".into())
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .expect("tokio runtime");
            rt.block_on(run_named_pipe_server(ipc_engine, ipc_shutdown, main_tid));
        })
        .expect("spawn ipc thread");

    // Native Win32 system tray (ZERO WebView2, ZERO GPU VRAM)
    let tray_menu = Menu::new();
    let item_open = MenuItem::new("Open AccentFlow Studio", true, None);
    let item_stop = MenuItem::new("Stop Live Mic", true, None);
    let item_quit = MenuItem::new("Quit AccentFlow Daemon", true, None);
    let open_id = item_open.id().clone();
    let stop_id = item_stop.id().clone();
    let quit_id = item_quit.id().clone();
    let _ = tray_menu.append_items(&[&item_open, &item_stop, &item_quit]);

    let _tray = TrayIconBuilder::new()
        .with_menu(Box::new(tray_menu))
        .with_tooltip("AccentFlow — Zero-VRAM Audio Daemon")
        .with_icon(build_tray_rgba_icon())
        .build()
        .ok();

    let menu_engine = Arc::clone(&engine);
    let menu_shutdown = Arc::clone(&shutdown);
    std::thread::spawn(move || {
        let rx = MenuEvent::receiver();
        while let Ok(ev) = rx.recv() {
            if ev.id == open_id {
                spawn_studio_ui();
            } else if ev.id == stop_id {
                menu_engine.lock().unwrap().stop();
            } else if ev.id == quit_id {
                menu_engine.lock().unwrap().stop();
                menu_shutdown.store(true, Ordering::SeqCst);
                unsafe {
                    let _ = PostThreadMessageW(main_tid, WM_QUIT, WPARAM(0), LPARAM(0));
                }
                break;
            }
        }
    });

    // Lightweight Win32 message loop for the tray icon
    unsafe {
        let mut msg = MSG::default();
        while !shutdown.load(Ordering::Relaxed) && GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    engine.lock().unwrap().stop();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_instance_mutex_allows_one_owner_and_releases_on_drop() {
        let test_name = w!("Local\\AccentFlowAudioDaemonUnitTestMutexV1");
        let first = acquire_single_instance_mutex(test_name)
            .expect("first acquire must succeed")
            .expect("first owner must obtain mutex");
        let second = acquire_single_instance_mutex(test_name)
            .expect("second acquire must not error");
        assert!(
            second.is_none(),
            "second simultaneous daemon must see ERROR_ALREADY_EXISTS and exit without ownership"
        );
        drop(first);
        let third = acquire_single_instance_mutex(test_name)
            .expect("acquire after drop must succeed");
        assert!(
            third.is_some(),
            "new daemon must acquire ownership cleanly after previous owner exits"
        );
    }
}
