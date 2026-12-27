use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use accentflow_protocol::{DownloadProgressEvent, ModelAssetStatus, ModelPackStatus};
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const ORT_VERSION: &str = "1.32.0";
pub const ORT_ZIP_URL: &str =
    "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-win-x64-1.32.0.zip";

pub const SILERO_VAD_URL: &str =
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx";

const ENCODER_FILE: &str = "encoder-model.int8.onnx";
const ENCODER_BYTES: u64 = 636_386_400;
const ENCODER_SHA256: &str = "4aa078000b297e76b2620d1d07becfb1fd612971845fd3e27fcca35e9114d89d";

pub const PARAKEET_BASE_URL: &str =
    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main";

pub const POCKET_TTS_ONNX_BASE_URL: &str =
    "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04";

pub const POCKET_TTS_VOICES_BASE_URL: &str =
    "https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/main/languages/english_2026-04/embeddings";

pub const AUDIOSEAL_BASE_URL: &str =
    "https://huggingface.co/eigami/audioseal-onnx/resolve/main";
pub const AUDIOSEAL_GENERATOR_SHA256: &str =
    "6fbc281825a1177c3f251c5be0f7711ad47ece3524d32375f710a2bf6b0d9c09";
pub const AUDIOSEAL_DETECTOR_SHA256: &str =
    "c7de6655cd6d9c540afaf802ce02f8449eedc09f1cf95cfe95669b7790f5b552";

pub const HTDEMUCS_VOCALS_URL: &str =
    "https://huggingface.co/StemSplitio/htdemucs-ft-vocals-onnx/resolve/main/htdemucs_ft_vocals_fp16weights.onnx";

/// Hardcoded Commercial-Safe Voice Allowlist (CC0 & CC-BY-4.0 ONLY).
/// All CC-BY-NC voices (e.g., `cosette` / Expresso, `jean` / EARS) are strictly excluded.
#[derive(Debug, Clone, Copy)]
pub struct AuditedVoiceEntry {
    pub id: &'static str,
    pub accent: &'static str,
    pub license: &'static str,
    pub provenance: &'static str,
}

pub const PERMITTED_COMMERCIAL_LICENSES: &[&str] = &["CC0", "CC-BY-4.0"];

pub const AUDITED_VOICE_ALLOWLIST: &[AuditedVoiceEntry] = &[
    AuditedVoiceEntry {
        id: "stuart_bell",
        accent: "en-GB",
        license: "CC0",
        provenance: "kyutai/pocket-tts-without-voice-cloning (LibriVox public domain)",
    },
    AuditedVoiceEntry {
        id: "peter_yearsley",
        accent: "en-GB",
        license: "CC0",
        provenance: "kyutai/pocket-tts-without-voice-cloning (LibriVox public domain)",
    },
    AuditedVoiceEntry {
        id: "alba",
        accent: "en-GB",
        license: "CC-BY-4.0",
        provenance: "kyutai/pocket-tts-without-voice-cloning (VCTK CC-BY-4.0)",
    },
    AuditedVoiceEntry {
        id: "eve",
        accent: "en-GB",
        license: "CC-BY-4.0",
        provenance: "kyutai/pocket-tts-without-voice-cloning (VCTK CC-BY-4.0)",
    },
    AuditedVoiceEntry {
        id: "bill_boerst",
        accent: "en-US",
        license: "CC0",
        provenance: "kyutai/pocket-tts-without-voice-cloning (LibriVox public domain)",
    },
    AuditedVoiceEntry {
        id: "marius",
        accent: "en-US",
        license: "CC0",
        provenance: "kyutai/pocket-tts-without-voice-cloning (LibriVox public domain)",
    },
    AuditedVoiceEntry {
        id: "jane",
        accent: "en-US",
        license: "CC-BY-4.0",
        provenance: "kyutai/pocket-tts-without-voice-cloning (VCTK CC-BY-4.0)",
    },
    AuditedVoiceEntry {
        id: "caro_davy",
        accent: "en-US",
        license: "CC0",
        provenance: "kyutai/pocket-tts-without-voice-cloning (LibriVox public domain)",
    },
];

/// Exhaustively validates an allowlist slice against commercial-safe license values,
/// duplicate IDs, and non-empty provenance metadata.
pub fn validate_voice_allowlist(entries: &[AuditedVoiceEntry]) -> Result<(), String> {
    let mut seen = std::collections::HashSet::new();
    for entry in entries {
        if entry.id.trim().is_empty() {
            return Err("Empty voice ID in allowlist".into());
        }
        if !seen.insert(entry.id) {
            return Err(format!("Duplicate voice ID in allowlist: {}", entry.id));
        }
        if !PERMITTED_COMMERCIAL_LICENSES.contains(&entry.license) {
            return Err(format!(
                "Disallowed license '{}' for voice '{}' (permitted: {:?})",
                entry.license, entry.id, PERMITTED_COMMERCIAL_LICENSES
            ));
        }
        if entry.provenance.trim().is_empty() {
            return Err(format!("Missing provenance metadata for voice '{}'", entry.id));
        }
        if !matches!(entry.accent, "en-GB" | "en-US") {
            return Err(format!(
                "Unsupported accent '{}' for voice '{}'",
                entry.accent, entry.id
            ));
        }
    }
    Ok(())
}

pub fn lookup_audited_voice(voice_id: &str) -> Option<&'static AuditedVoiceEntry> {
    AUDITED_VOICE_ALLOWLIST.iter().find(|v| v.id == voice_id)
}

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("Another model download is running. Wait for it to finish, then retry.")]
    Busy,
    #[error("Parakeet encoder verification failed. Retry the download.")]
    InvalidEncoder,
    #[error("Incomplete download for '{asset}' ({downloaded} of {expected} bytes received). Retry the download.")]
    IncompleteDownload {
        asset: String,
        downloaded: u64,
        expected: u64,
    },
    #[error("Checksum mismatch for '{asset}' (expected {expected}, got {actual}). Retry the download.")]
    ChecksumMismatch {
        asset: String,
        expected: String,
        actual: String,
    },
    #[error("HTTP download error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("Filesystem error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ZIP extraction error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("Asset missing: {0}")]
    Missing(String),
}

pub fn default_models_dir() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("Cargo.toml").exists() || cwd.join("package.json").exists() {
            return cwd.join("models");
        }
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local_app_data)
            .join("AccentFlow")
            .join("models");
    }
    PathBuf::from("models")
}

pub fn ort_dll_path(models_dir: &Path) -> PathBuf {
    models_dir.join("runtime").join("onnxruntime.dll")
}

pub fn ort_providers_dll_path(models_dir: &Path) -> PathBuf {
    models_dir
        .join("runtime")
        .join("onnxruntime_providers_shared.dll")
}

pub fn ort_repair_marker_path(models_dir: &Path) -> PathBuf {
    models_dir
        .join("runtime")
        .join(".runtime-repair-in-progress")
}

fn runtime_repair_in_progress(models_dir: &Path) -> bool {
    match ort_repair_marker_path(models_dir).try_exists() {
        Ok(false) => false,
        Ok(true) | Err(_) => true,
    }
}

fn runtime_pair_status(models_dir: &Path) -> (bool, u64) {
    let ort_path = ort_dll_path(models_dir);
    let (ort_main_ok, ort_main_bytes) = file_size_if_exists(&ort_path);
    let ort_prov_path = ort_providers_dll_path(models_dir);
    let (ort_prov_ok, ort_prov_bytes) = file_size_if_exists(&ort_prov_path);
    let rt_ok = !runtime_repair_in_progress(models_dir) && ort_main_ok && ort_prov_ok;
    (rt_ok, ort_main_bytes + ort_prov_bytes)
}

pub fn silero_vad_path(models_dir: &Path) -> PathBuf {
    models_dir.join("silero-vad").join("silero_vad.onnx")
}

pub fn parakeet_dir(models_dir: &Path) -> PathBuf {
    models_dir.join("parakeet-tdt-0.6b-v2-int8")
}

pub fn pocket_tts_dir(models_dir: &Path) -> PathBuf {
    models_dir.join("pocket-tts-english-int8")
}

pub fn pocket_voices_dir(models_dir: &Path) -> PathBuf {
    pocket_tts_dir(models_dir).join("voices")
}

pub fn audioseal_dir(models_dir: &Path) -> PathBuf {
    models_dir.join("audioseal-onnx")
}

pub fn htdemucs_model_path(models_dir: &Path) -> PathBuf {
    models_dir
        .join("htdemucs-vocals")
        .join("htdemucs_ft_vocals_fp16weights.onnx")
}

// All download commands share staging paths. Hold the OS lock through publication,
// even if the originating webview reloads or another portable instance starts.
fn lock_download(dir: &Path) -> Result<File, ModelError> {
    fs::create_dir_all(dir)?;
    let lock = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(".download.lock"))?;
    lock.try_lock().map_err(|err| match err {
        std::fs::TryLockError::WouldBlock => ModelError::Busy,
        std::fs::TryLockError::Error(e) => ModelError::Io(e),
    })?;
    Ok(lock)
}

fn is_encoder(path: &Path) -> bool {
    path.file_name().is_some_and(|name| name == ENCODER_FILE)
}

fn file_size_if_exists(path: &Path) -> (bool, u64) {
    match fs::metadata(path) {
        Ok(m) if m.is_file() && m.len() > 0 && (!is_encoder(path) || m.len() == ENCODER_BYTES) => {
            (true, m.len())
        }
        _ => (false, 0),
    }
}

pub fn inspect_model_pack(models_dir: &Path) -> ModelPackStatus {
    let (rt_ok, rt_bytes) = runtime_pair_status(models_dir);

    let vad_path = silero_vad_path(models_dir);
    let (vad_ok, vad_bytes) = file_size_if_exists(&vad_path);

    let pk_dir = parakeet_dir(models_dir);
    let pk_files = [
        "config.json",
        "vocab.txt",
        "nemo128.onnx",
        "encoder-model.int8.onnx",
        "decoder_joint-model.int8.onnx",
    ];
    let mut pk_ok = true;
    let mut pk_bytes = 0u64;
    for f in pk_files {
        let (exists, sz) = file_size_if_exists(&pk_dir.join(f));
        if !exists {
            pk_ok = false;
        }
        pk_bytes += sz;
    }

    let tts_dir = pocket_tts_dir(models_dir);
    let tts_files = [
        "bundle.json",
        "tokenizer.model",
        "text_conditioner.onnx",
        "flow_lm_main_int8.onnx",
        "flow_lm_flow_int8.onnx",
        "mimi_decoder_int8.onnx",
    ];
    let mut tts_ok = true;
    let mut tts_bytes = 0u64;
    for f in tts_files {
        let (exists, sz) = file_size_if_exists(&tts_dir.join(f));
        if !exists {
            tts_ok = false;
        }
        tts_bytes += sz;
    }
    let v_dir = pocket_voices_dir(models_dir);
    for v in AUDITED_VOICE_ALLOWLIST {
        let (exists, sz) = file_size_if_exists(&v_dir.join(format!("{}.safetensors", v.id)));
        if !exists {
            tts_ok = false;
        }
        tts_bytes += sz;
    }

    let (as_gen_ok, as_gen_bytes) = file_size_if_exists(&audioseal_dir(models_dir).join("generator.onnx"));
    let (_, as_det_bytes) = file_size_if_exists(&audioseal_dir(models_dir).join("detector.onnx"));
    let audioseal_ready = as_gen_ok;

    let (ht_ok, ht_bytes) = file_size_if_exists(&htdemucs_model_path(models_dir));

    let assets = vec![
        ModelAssetStatus {
            id: "onnxruntime_cpu".into(),
            label: format!("ONNX Runtime v{ORT_VERSION} CPU (Single App-Local DLL)"),
            license: "MIT".into(),
            installed: rt_ok,
            size_bytes: rt_bytes,
            expected_mb: 22.0,
        },
        ModelAssetStatus {
            id: "silero_vad".into(),
            label: "Silero VAD v5 (<=20s Natural-Pause Chunker)".into(),
            license: "MIT".into(),
            installed: vad_ok,
            size_bytes: vad_bytes,
            expected_mb: 2.3,
        },
        ModelAssetStatus {
            id: "parakeet_tdt_v2_int8".into(),
            label: "NVIDIA Parakeet-TDT 0.6B v2 INT8 (Indian English ASR)".into(),
            license: "CC-BY-4.0".into(),
            installed: pk_ok,
            size_bytes: pk_bytes,
            expected_mb: 655.0,
        },
        ModelAssetStatus {
            id: "pocket_tts_int8".into(),
            label: "Kyutai Pocket TTS Ungated INT8 + 8 Audited US/UK Voices".into(),
            license: "MIT / CC-BY-4.0 / CC0".into(),
            installed: tts_ok,
            size_bytes: tts_bytes,
            expected_mb: 165.0,
        },
        ModelAssetStatus {
            id: "audioseal_onnx".into(),
            label: "Meta AudioSeal Watermarker (Optional Provenance Add-On)".into(),
            license: "MIT".into(),
            installed: audioseal_ready,
            size_bytes: as_gen_bytes + as_det_bytes,
            expected_mb: 57.0,
        },
        ModelAssetStatus {
            id: "htdemucs_vocals".into(),
            label: "HTDemucs v4 Vocals Specialist (Optional Music Preservation)".into(),
            license: "MIT".into(),
            installed: ht_ok,
            size_bytes: ht_bytes,
            expected_mb: 166.0,
        },
    ];

    let total_installed_bytes: u64 = assets.iter().map(|a| a.size_bytes).sum();
    let all_phase2_ready = rt_ok && vad_ok && pk_ok;
    ModelPackStatus {
        models_dir: models_dir.to_string_lossy().to_string(),
        runtime_ready: rt_ok,
        vad_ready: vad_ok,
        asr_ready: pk_ok,
        tts_ready: tts_ok,
        audioseal_ready,
        htdemucs_ready: ht_ok,
        all_phase2_ready,
        all_phase3_ready: all_phase2_ready && tts_ok,
        total_installed_mb: total_installed_bytes as f32 / (1024.0 * 1024.0),
        assets,
    }
}

fn finalize_staged_download(
    tmp_path: &Path,
    dest: &Path,
    asset_label: &str,
    downloaded: u64,
    expected_bytes: u64,
    hash_hex: &str,
    expected_sha256: Option<&str>,
) -> Result<(), ModelError> {
    if downloaded == 0 || (expected_bytes > 0 && downloaded != expected_bytes) {
        let _ = fs::remove_file(tmp_path);
        return Err(ModelError::IncompleteDownload {
            asset: asset_label.into(),
            downloaded,
            expected: expected_bytes,
        });
    }
    if is_encoder(dest) && (downloaded != ENCODER_BYTES || hash_hex != ENCODER_SHA256) {
        let _ = fs::remove_file(tmp_path);
        return Err(ModelError::InvalidEncoder);
    }
    if let Some(expected_hash) = expected_sha256 {
        if !hash_hex.eq_ignore_ascii_case(expected_hash) {
            let _ = fs::remove_file(tmp_path);
            return Err(ModelError::ChecksumMismatch {
                asset: asset_label.into(),
                expected: expected_hash.into(),
                actual: hash_hex.into(),
            });
        }
    }
    fs::rename(tmp_path, dest)?;
    Ok(())
}

fn finalize_and_emit_verified<F>(
    tmp_path: &Path,
    dest: &Path,
    asset_id: &str,
    asset_label: &str,
    downloaded: u64,
    total_bytes: u64,
    hash_hex: &str,
    expected_sha256: Option<&str>,
    step_idx: usize,
    total_steps: usize,
    on_progress: &mut F,
) -> Result<(), ModelError>
where
    F: FnMut(DownloadProgressEvent),
{
    finalize_staged_download(
        tmp_path,
        dest,
        asset_label,
        downloaded,
        total_bytes,
        hash_hex,
        expected_sha256,
    )?;
    on_progress(DownloadProgressEvent {
        asset_id: asset_id.into(),
        asset_label: asset_label.into(),
        bytes_downloaded: downloaded,
        total_bytes: total_bytes.max(downloaded),
        overall_percent: ((step_idx as f32 + 1.0) / total_steps as f32) * 100.0,
        stage: "verified".into(),
        step_index: step_idx + 1,
        total_steps,
    });
    Ok(())
}

fn extract_ort_dlls_with_renamer<R>(
    zip_path: &Path,
    runtime_dir: &Path,
    mut rename_fn: R,
) -> Result<(), ModelError>
where
    R: FnMut(&Path, &Path) -> std::io::Result<()>,
{
    let zip_file = File::open(zip_path)?;
    let mut archive = zip::ZipArchive::new(zip_file)?;
    fs::create_dir_all(runtime_dir)?;

    let main_dest = runtime_dir.join("onnxruntime.dll");
    let prov_dest = runtime_dir.join("onnxruntime_providers_shared.dll");
    let main_part = runtime_dir.join("onnxruntime.dll.part");
    let prov_part = runtime_dir.join("onnxruntime_providers_shared.dll.part");
    let marker_path = runtime_dir.join(".runtime-repair-in-progress");

    let mut staged_main = false;
    let mut staged_prov = false;

    let stage_res: Result<(), ModelError> = (|| {
        for i in 0..archive.len() {
            let mut entry = archive.by_index(i)?;
            let name = entry.name().replace('\\', "/");
            let (part_path, is_main) = if name.ends_with("/lib/onnxruntime.dll") {
                (&main_part, true)
            } else if name.ends_with("/lib/onnxruntime_providers_shared.dll") {
                (&prov_part, false)
            } else {
                continue;
            };

            let mut out = File::create(part_path)?;
            let mut buf = Vec::new();
            entry.read_to_end(&mut buf)?;
            if buf.is_empty() {
                return Err(ModelError::IncompleteDownload {
                    asset: if is_main {
                        "onnxruntime.dll".into()
                    } else {
                        "onnxruntime_providers_shared.dll".into()
                    },
                    downloaded: 0,
                    expected: 0,
                });
            }
            out.write_all(&buf)?;
            out.flush()?;
            out.sync_all()?;
            if is_main {
                staged_main = true;
            } else {
                staged_prov = true;
            }
        }

        if !staged_main || !staged_prov {
            return Err(ModelError::Missing(
                "ONNX Runtime ZIP missing required DLLs (onnxruntime.dll / onnxruntime_providers_shared.dll)".into(),
            ));
        }
        Ok(())
    })();

    if let Err(err) = stage_res {
        let _ = fs::remove_file(&main_part);
        let _ = fs::remove_file(&prov_part);
        return Err(err);
    }

    // Both staged files are validated and non-empty. Mark repair in progress on disk before
    // replacing either destination so any interruption between renames forces full repair on retry.
    let marker_res: Result<(), ModelError> = (|| {
        let mut marker = File::options()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&marker_path)?;
        marker.write_all(b"ort-repair-in-progress\n")?;
        marker.flush()?;
        marker.sync_all()?;
        Ok(())
    })();
    if let Err(err) = marker_res {
        let _ = fs::remove_file(&main_part);
        let _ = fs::remove_file(&prov_part);
        return Err(err);
    }

    if let Err(err) = rename_fn(&main_part, &main_dest) {
        let _ = fs::remove_file(&main_part);
        let _ = fs::remove_file(&prov_part);
        return Err(ModelError::Io(err));
    }

    if let Err(err) = rename_fn(&prov_part, &prov_dest) {
        let _ = fs::remove_file(&prov_part);
        return Err(ModelError::Io(err));
    }

    // Only clear the repair marker once BOTH DLL replacements have succeeded.
    fs::remove_file(&marker_path)?;
    Ok(())
}

fn extract_ort_dlls_atomic(zip_path: &Path, runtime_dir: &Path) -> Result<(), ModelError> {
    extract_ort_dlls_with_renamer(zip_path, runtime_dir, |from, to| fs::rename(from, to))
}

async fn download_file_atomic<F>(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    asset_id: &str,
    asset_label: &str,
    expected_sha256: Option<&str>,
    step_idx: usize,
    total_steps: usize,
    on_progress: &mut F,
) -> Result<String, ModelError>
where
    F: FnMut(DownloadProgressEvent),
{
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = dest.with_extension("part");
    on_progress(DownloadProgressEvent {
        asset_id: asset_id.into(),
        asset_label: asset_label.into(),
        bytes_downloaded: 0,
        total_bytes: 0,
        overall_percent: step_idx as f32 / total_steps as f32 * 100.0,
        stage: "connecting".into(),
        step_index: step_idx + 1,
        total_steps,
    });
    let resp = client.get(url).send().await?.error_for_status()?;
    let total_bytes = resp.content_length().unwrap_or(0);

    let mut file = File::create(&tmp_path)?;
    let mut hasher = Sha256::new();
    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = 0;
    let mut last_emit = std::time::Instant::now();

    let transfer_res: Result<(), ModelError> = async {
        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res?;
            file.write_all(&chunk)?;
            hasher.update(&chunk);
            downloaded += chunk.len() as u64;

            if last_emit.elapsed() >= std::time::Duration::from_millis(120) {
                last_emit = std::time::Instant::now();
                let step_frac = if total_bytes > 0 {
                    (downloaded as f32 / total_bytes as f32).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let overall = ((step_idx as f32 + step_frac) / total_steps as f32) * 100.0;
                on_progress(DownloadProgressEvent {
                    asset_id: asset_id.into(),
                    asset_label: asset_label.into(),
                    bytes_downloaded: downloaded,
                    total_bytes,
                    overall_percent: overall,
                    stage: "downloading".into(),
                    step_index: step_idx + 1,
                    total_steps,
                });
            }
        }
        file.flush()?;
        Ok(())
    }
    .await;

    drop(file);
    if let Err(err) = transfer_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    let hash_hex = format!("{:x}", hasher.finalize());
    finalize_and_emit_verified(
        &tmp_path,
        dest,
        asset_id,
        asset_label,
        downloaded,
        total_bytes,
        &hash_hex,
        expected_sha256,
        step_idx,
        total_steps,
        on_progress,
    )?;
    Ok(hash_hex)
}

/// Downloads the complete Core Studio Accent Pack:
/// ONNX Runtime v1.32.0 CPU + Silero VAD v5 + Parakeet-TDT 0.6B v2 INT8 +
/// Kyutai Pocket TTS Ungated INT8 + 8 Audited CC0/CC-BY-4.0 British & American Voices.
pub async fn download_core_model_pack<F>(
    models_dir: &Path,
    mut on_progress: F,
) -> Result<ModelPackStatus, ModelError>
where
    F: FnMut(DownloadProgressEvent),
{
    let _lock = lock_download(models_dir)?;
    let client = reqwest::Client::builder()
        .user_agent("AccentFlow/0.1 (MIT/Apache-2.0)")
        .build()?;

    let total_steps = 7 + 6 + AUDITED_VOICE_ALLOWLIST.len();
    let mut step = 0usize;

    // 1. ONNX Runtime v1.32.0 CPU DLLs (checks both DLLs AND absence of repair-in-progress marker)
    if !runtime_pair_status(models_dir).0 {
        let zip_path = models_dir.join("runtime").join("ort-win-x64.zip");
        download_file_atomic(
            &client,
            ORT_ZIP_URL,
            &zip_path,
            "onnxruntime_cpu",
            "ONNX Runtime v1.32.0 CPU",
            None,
            step,
            total_steps,
            &mut on_progress,
        )
        .await?;

        on_progress(DownloadProgressEvent {
            asset_id: "onnxruntime_cpu".into(),
            asset_label: "Extracting onnxruntime.dll...".into(),
            bytes_downloaded: 0,
            total_bytes: 0,
            overall_percent: ((step as f32 + 0.9) / total_steps as f32) * 100.0,
            stage: "extracting".into(),
            step_index: step + 1,
            total_steps,
        });

        let runtime_dir = models_dir.join("runtime");
        let extract_res = extract_ort_dlls_atomic(&zip_path, &runtime_dir);
        let _ = fs::remove_file(&zip_path);
        extract_res?;
    }
    step += 1;

    // 2. Silero VAD v5
    let vad_dest = silero_vad_path(models_dir);
    if !file_size_if_exists(&vad_dest).0 {
        download_file_atomic(
            &client,
            SILERO_VAD_URL,
            &vad_dest,
            "silero_vad",
            "Silero VAD v5 ONNX",
            None,
            step,
            total_steps,
            &mut on_progress,
        )
        .await?;
    }
    step += 1;

    // 3-7. Parakeet-TDT 0.6B v2 INT8
    let pk_dir = parakeet_dir(models_dir);
    let pk_downloads = [
        ("config.json", "Parakeet Config"),
        ("vocab.txt", "Parakeet Vocabulary"),
        ("nemo128.onnx", "NeMo 128-Mel Preprocessor"),
        ("decoder_joint-model.int8.onnx", "Parakeet TDT Decoder INT8"),
        ("encoder-model.int8.onnx", "Parakeet FastConformer Encoder INT8"),
    ];
    for (filename, label) in pk_downloads {
        let dest = pk_dir.join(filename);
        if !file_size_if_exists(&dest).0 {
            let url = format!("{PARAKEET_BASE_URL}/{filename}");
            download_file_atomic(
                &client,
                &url,
                &dest,
                "parakeet_tdt_v2_int8",
                label,
                if filename == ENCODER_FILE {
                    Some(ENCODER_SHA256)
                } else {
                    None
                },
                step,
                total_steps,
                &mut on_progress,
            )
            .await?;
        }
        step += 1;
    }

    // 8-13. Kyutai Pocket TTS Ungated INT8 (ZERO mimi_encoder cloning weights!)
    let tts_dir = pocket_tts_dir(models_dir);
    let tts_downloads = [
        ("bundle.json", "Pocket TTS Manifest"),
        ("tokenizer.model", "Pocket TTS SentencePiece Tokenizer"),
        ("text_conditioner.onnx", "Pocket TTS Text Conditioner"),
        ("flow_lm_flow_int8.onnx", "Pocket TTS Flow Head INT8"),
        ("mimi_decoder_int8.onnx", "Pocket TTS Mimi Decoder INT8"),
        ("flow_lm_main_int8.onnx", "Pocket TTS Flow LM Main INT8"),
    ];
    for (filename, label) in tts_downloads {
        let dest = tts_dir.join(filename);
        if !file_size_if_exists(&dest).0 {
            let url = format!("{POCKET_TTS_ONNX_BASE_URL}/{filename}");
            download_file_atomic(
                &client,
                &url,
                &dest,
                "pocket_tts_int8",
                label,
                None,
                step,
                total_steps,
                &mut on_progress,
            )
            .await?;
        }
        step += 1;
    }

    // 14-21. Audited Commercial-Safe Voice Embeddings ONLY (CC0 & CC-BY-4.0)
    let v_dir = pocket_voices_dir(models_dir);
    for v in AUDITED_VOICE_ALLOWLIST {
        let filename = format!("{}.safetensors", v.id);
        let dest = v_dir.join(&filename);
        if !file_size_if_exists(&dest).0 {
            let url = format!("{POCKET_TTS_VOICES_BASE_URL}/{filename}");
            download_file_atomic(
                &client,
                &url,
                &dest,
                "pocket_tts_int8",
                &format!("Audited Voice: {} ({}, {})", v.id, v.accent, v.license),
                None,
                step,
                total_steps,
                &mut on_progress,
            )
            .await?;
        }
        step += 1;
    }

    on_progress(DownloadProgressEvent {
        asset_id: "complete".into(),
        asset_label: "All Studio ASR & British/American TTS Models Ready".into(),
        bytes_downloaded: 1,
        total_bytes: 1,
        overall_percent: 100.0,
        stage: "done".into(),
        step_index: total_steps,
        total_steps,
    });

    Ok(inspect_model_pack(models_dir))
}

/// Backward-compatible alias for Phase 2 callers.
pub async fn download_phase2_models<F>(
    models_dir: &Path,
    on_progress: F,
) -> Result<ModelPackStatus, ModelError>
where
    F: FnMut(DownloadProgressEvent),
{
    download_core_model_pack(models_dir, on_progress).await
}

/// Phase 4 Optional Add-On: Download MIT Meta AudioSeal ONNX (generator + optional detector) with SHA-256 verification.
pub async fn download_audioseal_addon<F>(
    models_dir: &Path,
    include_detector: bool,
    mut on_progress: F,
) -> Result<ModelPackStatus, ModelError>
where
    F: FnMut(DownloadProgressEvent),
{
    let _lock = lock_download(models_dir)?;
    let client = reqwest::Client::builder()
        .user_agent("AccentFlow/0.1 (MIT/Apache-2.0)")
        .build()?;
    let dir = audioseal_dir(models_dir);
    let total_steps = if include_detector { 2 } else { 1 };

    let gen_dest = dir.join("generator.onnx");
    if !file_size_if_exists(&gen_dest).0 {
        download_file_atomic(
            &client,
            &format!("{AUDIOSEAL_BASE_URL}/generator.onnx"),
            &gen_dest,
            "audioseal_onnx",
            "Meta AudioSeal Generator ONNX (~57 MiB)",
            Some(AUDIOSEAL_GENERATOR_SHA256),
            0,
            total_steps,
            &mut on_progress,
        )
        .await?;
    }

    if include_detector {
        let det_dest = dir.join("detector.onnx");
        if !file_size_if_exists(&det_dest).0 {
            download_file_atomic(
                &client,
                &format!("{AUDIOSEAL_BASE_URL}/detector.onnx"),
                &det_dest,
                "audioseal_onnx",
                "Meta AudioSeal Detector ONNX (~34 MiB)",
                Some(AUDIOSEAL_DETECTOR_SHA256),
                1,
                total_steps,
                &mut on_progress,
            )
            .await?;
        }
    }

    Ok(inspect_model_pack(models_dir))
}

/// Phase 4 Optional Add-On: Download MIT HTDemucs v4 Vocals Specialist ONNX (~166 MiB).
pub async fn download_htdemucs_addon<F>(
    models_dir: &Path,
    mut on_progress: F,
) -> Result<ModelPackStatus, ModelError>
where
    F: FnMut(DownloadProgressEvent),
{
    let _lock = lock_download(models_dir)?;
    let client = reqwest::Client::builder()
        .user_agent("AccentFlow/0.1 (MIT/Apache-2.0)")
        .build()?;
    let dest = htdemucs_model_path(models_dir);
    if !file_size_if_exists(&dest).0 {
        download_file_atomic(
            &client,
            HTDEMUCS_VOCALS_URL,
            &dest,
            "htdemucs_vocals",
            "HTDemucs v4 Vocals Specialist ONNX (~166 MiB)",
            None,
            0,
            1,
            &mut on_progress,
        )
        .await?;
    }
    Ok(inspect_model_pack(models_dir))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_allowlist_hard_bans_cc_by_nc_and_validates_all_entries() {
        // Explicit regression checks for historically disallowed CC-BY-NC voices
        assert!(lookup_audited_voice("cosette").is_none());
        assert!(lookup_audited_voice("jean").is_none());

        // Exhaustive allowlist check (license allowlist, no duplicates, non-empty provenance)
        validate_voice_allowlist(AUDITED_VOICE_ALLOWLIST).expect("allowlist must be valid");

        // Fictitious third disallowed entry MUST fail even if absent from any name regex
        let bad = [AuditedVoiceEntry {
            id: "unknown_nc_voice",
            accent: "en-GB",
            license: "CC-BY-NC-4.0",
            provenance: "some dataset",
        }];
        assert!(validate_voice_allowlist(&bad).is_err());

        // Duplicate ID MUST fail
        let dup = [AUDITED_VOICE_ALLOWLIST[0], AUDITED_VOICE_ALLOWLIST[0]];
        assert!(validate_voice_allowlist(&dup).is_err());

        // Missing provenance MUST fail
        let no_prov = [AuditedVoiceEntry {
            id: "clean_id",
            accent: "en-US",
            license: "CC0",
            provenance: "",
        }];
        assert!(validate_voice_allowlist(&no_prov).is_err());
    }

    #[test]
    fn concurrent_downloads_are_excluded_and_truncated_encoder_is_retryable() {
        let dir = std::env::temp_dir().join(format!("accentflow-download-{}", std::process::id()));
        let lock = lock_download(&dir).unwrap();
        assert!(matches!(lock_download(&dir), Err(ModelError::Busy)));
        drop(lock);
        drop(lock_download(&dir).unwrap());
        let encoder = dir.join(ENCODER_FILE);
        fs::write(&encoder, b"incomplete").unwrap();
        assert!(!file_size_if_exists(&encoder).0);
        fs::remove_file(encoder).unwrap();
        fs::remove_file(dir.join(".download.lock")).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn finalize_staged_download_rejects_empty_and_truncated_non_encoder_files_and_cleans_part() {
        let dir = std::env::temp_dir().join(format!(
            "accentflow-staged-dl-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let dest = dir.join("flow_lm_main_int8.onnx");
        let tmp = dest.with_extension("part");

        // Empty file must be rejected and cleaned up
        fs::write(&tmp, b"").unwrap();
        let err =
            finalize_staged_download(&tmp, &dest, "Pocket TTS Flow LM", 0, 1024, "deadbeef", None);
        assert!(matches!(
            err,
            Err(ModelError::IncompleteDownload {
                downloaded: 0,
                expected: 1024,
                ..
            })
        ));
        assert!(!tmp.exists());
        assert!(!dest.exists());

        // Truncated non-encoder file when Content-Length is known must be rejected and cleaned up
        fs::write(&tmp, b"partial-bytes").unwrap();
        let err = finalize_staged_download(
            &tmp,
            &dest,
            "Pocket TTS Flow LM",
            13,
            1024,
            "deadbeef",
            None,
        );
        assert!(matches!(
            err,
            Err(ModelError::IncompleteDownload {
                downloaded: 13,
                expected: 1024,
                ..
            })
        ));
        assert!(!tmp.exists());
        assert!(!dest.exists());

        // Exact expected size publishes atomically
        fs::write(&tmp, b"complete-data").unwrap();
        finalize_staged_download(&tmp, &dest, "Pocket TTS Flow LM", 13, 13, "deadbeef", None)
            .unwrap();
        assert!(!tmp.exists());
        assert_eq!(fs::read(&dest).unwrap(), b"complete-data");

        // Unknown Content-Length (0) with non-empty body also publishes cleanly
        fs::write(&tmp, b"chunked-body").unwrap();
        finalize_staged_download(&tmp, &dest, "Pocket TTS Flow LM", 12, 0, "deadbeef", None)
            .unwrap();
        assert!(!tmp.exists());
        assert_eq!(fs::read(&dest).unwrap(), b"chunked-body");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn audioseal_checksum_mismatch_rejects_before_rename_and_emits_no_verified_event() {
        let dir = std::env::temp_dir().join(format!(
            "accentflow-audioseal-sha-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let as_dir = audioseal_dir(&dir);
        fs::create_dir_all(&as_dir).unwrap();

        let gen_dest = as_dir.join("generator.onnx");
        let gen_tmp = gen_dest.with_extension("part");
        let mut events: Vec<DownloadProgressEvent> = Vec::new();

        // 1. Mismatch with NO existing destination -> fails, no verified event, no .part, audioseal_ready == false
        fs::write(&gen_tmp, b"bad!").unwrap();
        let err = finalize_and_emit_verified(
            &gen_tmp,
            &gen_dest,
            "audioseal_onnx",
            "Meta AudioSeal Generator ONNX",
            4,
            4,
            "0000000000000000000000000000000000000000000000000000000000000000",
            Some(AUDIOSEAL_GENERATOR_SHA256),
            0,
            1,
            &mut |ev| events.push(ev),
        );
        assert!(matches!(err, Err(ModelError::ChecksumMismatch { .. })));
        assert!(events.is_empty(), "must not emit verified event on mismatch");
        assert!(!gen_tmp.exists(), "must remove .part on mismatch");
        assert!(!gen_dest.exists(), "must not publish mismatched file");
        assert!(!inspect_model_pack(&dir).audioseal_ready);

        // 2. Mismatch WITH an existing good destination -> fails, preserves prior destination untouched
        fs::write(&gen_dest, b"existing-good-generator").unwrap();
        fs::write(&gen_tmp, b"corrupt-new").unwrap();
        let err = finalize_and_emit_verified(
            &gen_tmp,
            &gen_dest,
            "audioseal_onnx",
            "Meta AudioSeal Generator ONNX",
            11,
            11,
            "1111111111111111111111111111111111111111111111111111111111111111",
            Some(AUDIOSEAL_GENERATOR_SHA256),
            0,
            1,
            &mut |ev| events.push(ev),
        );
        assert!(matches!(err, Err(ModelError::ChecksumMismatch { .. })));
        assert!(events.is_empty());
        assert!(!gen_tmp.exists());
        assert_eq!(fs::read(&gen_dest).unwrap(), b"existing-good-generator");

        // 3. Matching digest publishes and emits exactly one verified event
        fs::write(&gen_tmp, b"valid-generator").unwrap();
        finalize_and_emit_verified(
            &gen_tmp,
            &gen_dest,
            "audioseal_onnx",
            "Meta AudioSeal Generator ONNX",
            15,
            15,
            AUDIOSEAL_GENERATOR_SHA256,
            Some(AUDIOSEAL_GENERATOR_SHA256),
            0,
            1,
            &mut |ev| events.push(ev),
        )
        .unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].stage, "verified");
        assert!(!gen_tmp.exists());
        assert_eq!(fs::read(&gen_dest).unwrap(), b"valid-generator");
        assert!(inspect_model_pack(&dir).audioseal_ready);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_ort_dlls_atomic_handles_legacy_upgrade_onesided_zips_and_interrupted_rename() {
        let dir = std::env::temp_dir().join(format!(
            "accentflow-ort-extract-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let runtime_dir = dir.join("runtime");

        let make_zip = |path: &Path, include_main: bool, include_prov: bool, main_b: &[u8], prov_b: &[u8]| {
            let file = File::create(path).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default();
            if include_main {
                writer
                    .start_file("onnxruntime-win-x64-1.32.0/lib/onnxruntime.dll", opts)
                    .unwrap();
                writer.write_all(main_b).unwrap();
            }
            if include_prov {
                writer
                    .start_file(
                        "onnxruntime-win-x64-1.32.0/lib/onnxruntime_providers_shared.dll",
                        opts,
                    )
                    .unwrap();
                writer.write_all(prov_b).unwrap();
            }
            writer.finish().unwrap();
        };

        // 1. Offline upgrade: existing valid unmarked pair stays runtime_ready == true
        fs::create_dir_all(&runtime_dir).unwrap();
        fs::write(ort_dll_path(&dir), b"legacy-main").unwrap();
        fs::write(ort_providers_dll_path(&dir), b"legacy-prov").unwrap();
        assert!(inspect_model_pack(&dir).runtime_ready);
        assert!(runtime_pair_status(&dir).0);

        // 2. One-sided ZIP (main only) against pre-existing providers DLL must NOT publish main or flip ready!
        fs::remove_file(ort_dll_path(&dir)).unwrap();
        assert!(!inspect_model_pack(&dir).runtime_ready);
        let main_only_zip = dir.join("ort-main-only.zip");
        make_zip(&main_only_zip, true, false, b"new-main-only", b"");
        assert!(matches!(
            extract_ort_dlls_atomic(&main_only_zip, &runtime_dir),
            Err(ModelError::Missing(_))
        ));
        assert!(!ort_dll_path(&dir).exists(), "must not publish partial main DLL");
        assert!(!inspect_model_pack(&dir).runtime_ready);
        assert!(!ort_repair_marker_path(&dir).exists());

        // 3. One-sided ZIP (providers only) against pre-existing main DLL must NOT publish providers or flip ready!
        fs::remove_file(ort_providers_dll_path(&dir)).unwrap();
        fs::write(ort_dll_path(&dir), b"old-main-only").unwrap();
        assert!(!inspect_model_pack(&dir).runtime_ready);
        let prov_only_zip = dir.join("ort-prov-only.zip");
        make_zip(&prov_only_zip, false, true, b"", b"new-prov-only");
        assert!(matches!(
            extract_ort_dlls_atomic(&prov_only_zip, &runtime_dir),
            Err(ModelError::Missing(_))
        ));
        assert!(!ort_providers_dll_path(&dir).exists(), "must not publish partial providers DLL");
        assert!(!inspect_model_pack(&dir).runtime_ready);
        assert!(!ort_repair_marker_path(&dir).exists());

        // 4. Simulated interrupted second rename (even when two non-empty final files exist!)
        // leaves .runtime-repair-in-progress so runtime_ready stays false and retry repairs the pair.
        fs::write(ort_providers_dll_path(&dir), b"old-prov").unwrap();
        let good_zip = dir.join("ort-good.zip");
        make_zip(&good_zip, true, true, b"MZ-main-v2", b"MZ-prov-v2");

        let mut rename_calls = 0usize;
        let interrupted = extract_ort_dlls_with_renamer(&good_zip, &runtime_dir, |from, to| {
            rename_calls += 1;
            if rename_calls == 2 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "simulated crash on second rename",
                ));
            }
            fs::rename(from, to)
        });
        assert!(matches!(interrupted, Err(ModelError::Io(_))));
        assert!(ort_repair_marker_path(&dir).exists(), "marker must persist after failed second rename");
        // Both final files are non-empty, yet marker forces runtime_ready == false and prevents skip!
        assert!(ort_dll_path(&dir).exists() && ort_providers_dll_path(&dir).exists());
        assert!(!inspect_model_pack(&dir).runtime_ready);
        assert!(!runtime_pair_status(&dir).0);

        // 5. Retry with good ZIP repairs both DLLs, clears marker, and restores runtime_ready == true
        extract_ort_dlls_atomic(&good_zip, &runtime_dir).unwrap();
        assert_eq!(fs::read(ort_dll_path(&dir)).unwrap(), b"MZ-main-v2");
        assert_eq!(fs::read(ort_providers_dll_path(&dir)).unwrap(), b"MZ-prov-v2");
        assert!(!ort_repair_marker_path(&dir).exists());
        assert!(!runtime_dir.join("onnxruntime.dll.part").exists());
        assert!(!runtime_dir.join("onnxruntime_providers_shared.dll.part").exists());
        assert!(inspect_model_pack(&dir).runtime_ready);
        assert!(runtime_pair_status(&dir).0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn voice_allowlist_matches_frontend_typescript_manifest() {
        let ts_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("src")
            .join("types.ts");
        let ts = fs::read_to_string(&ts_path).expect("read src/types.ts");
        for v in AUDITED_VOICE_ALLOWLIST {
            let id_pat = format!("id: \"{}\"", v.id);
            assert!(
                ts.contains(&id_pat),
                "Rust allowlist voice '{}' missing from src/types.ts",
                v.id
            );
        }
        assert!(!ts.contains("id: \"cosette\""));
        assert!(!ts.contains("id: \"jean\""));
    }
}
