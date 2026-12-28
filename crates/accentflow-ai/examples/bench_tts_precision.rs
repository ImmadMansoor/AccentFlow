use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use accentflow_ai::dubbing::write_wav_file;
use accentflow_ai::models::{default_models_dir, ort_dll_path, pocket_tts_dir};
use accentflow_ai::pocket_tts::{PocketTtsEngine, POCKET_TTS_SAMPLE_RATE};
use accentflow_ai::runtime::ensure_ort_initialized;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Profile {
    Fast,
    MimiFp32,
    FlowFp32,
    BothFp32,
}

impl Profile {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "fast" => Some(Self::Fast),
            "mimi_fp32" => Some(Self::MimiFp32),
            "flow_fp32" => Some(Self::FlowFp32),
            "both_fp32" => Some(Self::BothFp32),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::MimiFp32 => "mimi_fp32",
            Self::FlowFp32 => "flow_fp32",
            Self::BothFp32 => "both_fp32",
        }
    }
}

#[derive(Debug, Clone)]
struct Case {
    id: &'static str,
    voice: &'static str,
    text: &'static str,
    seed: u64,
    batch: usize,
}

fn benchmark_cases() -> Vec<Case> {
    vec![
        Case {
            id: "uk_short",
            voice: "stuart_bell",
            text: "Got it, I will join in two minutes.",
            seed: 4101,
            batch: 4,
        },
        Case {
            id: "uk_names_nums",
            voice: "stuart_bell",
            text: "Ananya paid 2,450 rupees on UPI for invoice 7094.",
            seed: 4102,
            batch: 4,
        },
        Case {
            id: "uk_acronyms",
            voice: "alba",
            text: "Check the API gateway on Kubernetes and confirm SQL latency.",
            seed: 4103,
            batch: 4,
        },
        Case {
            id: "us_long",
            voice: "bill_boerst",
            text: "Please hold on while I pull up the release checklist and verify every audio route before we start the call.",
            seed: 4104,
            batch: 4,
        },
        Case {
            id: "us_ptt_batch12",
            voice: "jane",
            text: "Sure, we can ship the patch tonight after the final smoke test passes.",
            seed: 4105,
            batch: 12,
        },
        Case {
            id: "uk_multi_chunk",
            voice: "stuart_bell",
            text: "First, confirm your headphones are selected so you never hear an echo during the meeting. Next, run the private Discord microphone test and check that the meter moves only while you speak. Finally, switch back to Practice mode whenever you want to rehearse privately on your speakers without transmitting anything to a live call.",
            seed: 4106,
            batch: 4,
        },
    ]
}

const MIMI_SAMPLES_PER_FRAME: usize = 1920;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SavedLatentCase {
    id: String,
    voice: String,
    text: String,
    seed: u64,
    batch: usize,
    chunks: Vec<Vec<Vec<f32>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BaselineManifestCase {
    id: String,
    voice: String,
    text: String,
    seed: u64,
    batch: usize,
    chunk_frame_counts: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BaselineManifest {
    latents_sha256: String,
    producing_profile: String,
    latent_dim: usize,
    cases: Vec<BaselineManifestCase>,
}

fn manifest_path_for(latents_path: &Path) -> PathBuf {
    let mut name = latents_path.file_name().unwrap_or_default().to_os_string();
    name.push(".manifest.json");
    latents_path.with_file_name(name)
}

fn build_baseline_manifest(
    saved: &[SavedLatentCase],
    latents_sha256: String,
    producing_profile: String,
) -> Result<BaselineManifest, String> {
    let mut latent_dim: Option<usize> = None;
    let mut cases = Vec::with_capacity(saved.len());
    for s in saved {
        if s.chunks.is_empty() || s.chunks.iter().any(|c| c.is_empty()) {
            return Err(format!("Empty latent chunk in case '{}'", s.id));
        }
        let mut counts = Vec::with_capacity(s.chunks.len());
        for ch in &s.chunks {
            for frame in ch {
                if frame.is_empty() {
                    return Err(format!("Empty latent frame in case '{}'", s.id));
                }
                if frame.iter().any(|v| !v.is_finite()) {
                    return Err(format!("Non-finite latent value in case '{}'", s.id));
                }
                match latent_dim {
                    None => latent_dim = Some(frame.len()),
                    Some(d) if d != frame.len() => {
                        return Err(format!(
                            "Inconsistent latent feature width in case '{}': expected {d}, got {}",
                            s.id,
                            frame.len()
                        ));
                    }
                    Some(_) => {}
                }
            }
            counts.push(ch.len());
        }
        cases.push(BaselineManifestCase {
            id: s.id.clone(),
            voice: s.voice.clone(),
            text: s.text.clone(),
            seed: s.seed,
            batch: s.batch,
            chunk_frame_counts: counts,
        });
    }
    Ok(BaselineManifest {
        latents_sha256,
        producing_profile,
        latent_dim: latent_dim.ok_or_else(|| "No latent frames in baseline".to_string())?,
        cases,
    })
}

/// Validates a loaded replay bundle strictly against the expected benchmark cases AND the frozen
/// independent baseline manifest (file SHA-256, feature width, exact per-chunk frame boundaries,
/// exact 1:1 ID set with no missing/duplicate/unknown cases, and finite values).
fn validate_replay_bundle(
    expected_cases: &[Case],
    loaded: &[SavedLatentCase],
    manifest: &BaselineManifest,
    actual_latents_sha256: &str,
) -> Result<(), String> {
    use std::collections::{HashMap, HashSet};

    if manifest.latents_sha256 != actual_latents_sha256 {
        return Err(format!(
            "Baseline manifest SHA-256 mismatch (manifest={}, actual={actual_latents_sha256})",
            manifest.latents_sha256
        ));
    }
    if manifest.producing_profile != "fast" {
        return Err(format!(
            "Baseline manifest producing_profile must be 'fast', got '{}'",
            manifest.producing_profile
        ));
    }

    let expected_map: HashMap<&str, &Case> = expected_cases.iter().map(|c| (c.id, c)).collect();
    let manifest_map: HashMap<&str, &BaselineManifestCase> =
        manifest.cases.iter().map(|m| (m.id.as_str(), m)).collect();

    if manifest_map.len() != manifest.cases.len() {
        return Err("Baseline manifest contains duplicate case IDs".into());
    }
    if manifest_map.len() != expected_map.len() {
        return Err(format!(
            "Baseline manifest ID set mismatch (manifest={}, expected={})",
            manifest_map.len(),
            expected_map.len()
        ));
    }
    for id in manifest_map.keys() {
        if !expected_map.contains_key(id) {
            return Err(format!("Unknown manifest-only case ID '{id}'"));
        }
    }

    let mut seen = HashSet::new();
    for s in loaded {
        if !seen.insert(s.id.as_str()) {
            return Err(format!("Duplicate replay case ID '{}'", s.id));
        }
        let exp = expected_map
            .get(s.id.as_str())
            .ok_or_else(|| format!("Unknown replay case ID '{}'", s.id))?;
        let man = manifest_map
            .get(s.id.as_str())
            .ok_or_else(|| format!("Replay case '{}' missing from baseline manifest", s.id))?;

        if s.voice != exp.voice
            || s.text != exp.text
            || s.seed != exp.seed
            || s.batch != exp.batch
            || man.voice != exp.voice
            || man.text != exp.text
            || man.seed != exp.seed
            || man.batch != exp.batch
        {
            return Err(format!(
                "Replay metadata mismatch for case '{}' (voice/text/seed/batch)",
                s.id
            ));
        }
        if s.chunks.is_empty() || s.chunks.iter().any(|c| c.is_empty()) {
            return Err(format!("Empty latent chunk in replay case '{}'", s.id));
        }
        let actual_counts: Vec<usize> = s.chunks.iter().map(|c| c.len()).collect();
        if actual_counts != man.chunk_frame_counts {
            return Err(format!(
                "Chunk boundary mismatch for case '{}': manifest={:?}, actual={:?}",
                s.id, man.chunk_frame_counts, actual_counts
            ));
        }
        for ch in &s.chunks {
            for frame in ch {
                if frame.len() != manifest.latent_dim {
                    return Err(format!(
                        "Latent width mismatch for case '{}': expected {}, got {}",
                        s.id,
                        manifest.latent_dim,
                        frame.len()
                    ));
                }
                if frame.iter().any(|v| !v.is_finite()) {
                    return Err(format!("Non-finite latent value in replay case '{}'", s.id));
                }
            }
        }
    }

    for c in expected_cases {
        if !seen.contains(c.id) {
            return Err(format!("Missing required replay case ID '{}'", c.id));
        }
        if !manifest_map.contains_key(c.id) {
            return Err(format!("Baseline manifest missing required case ID '{}'", c.id));
        }
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct CaseMetrics {
    id: String,
    voice: String,
    seed: u64,
    batch: usize,
    generated_latent_frames: usize,
    generated_samples_exact_frame_multiple: bool,
    synth_incl_norm_tok_and_voice_cache_first_pcm_ms: f64,
    synth_incl_norm_tok_and_voice_cache_total_ms: f64,
    audio_sec: f64,
    rtf: f64,
    samples: usize,
    peak: f32,
    rms: f32,
    clipped_samples: usize,
    raw_wav: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_chunk_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_latent_frames: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_chunk_frame_counts: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_mimi_first_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_mimi_total_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_raw_wav: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_peak: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_rms: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_clipped_samples: Option<usize>,
}

#[derive(Debug, Serialize)]
struct ProfileReport {
    profile: String,
    run_index: usize,
    run_order_note: String,
    timing_scope_note: String,
    ort_dll_path: String,
    ort_dll_size: u64,
    ort_dll_sha256: String,
    flow_path: String,
    flow_sha256: String,
    mimi_path: String,
    mimi_sha256: String,
    post_hash_session_load_ms: f64,
    cold_first_synth_first_pcm_ms: f64,
    cold_first_synth_total_ms: f64,
    parity_max_abs_diff: f32,
    parity_samples_matched: bool,
    isolated_tts_peak_working_set_mib: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_baseline_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_baseline_profile: Option<String>,
    cases: Vec<CaseMetrics>,
}

fn sha256_file(path: &Path) -> Result<(u64, String), Box<dyn std::error::Error>> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        hasher.update(&buf[..n]);
    }
    Ok((total, format!("{:x}", hasher.finalize())))
}

fn pcm_stats(pcm: &[f32]) -> (f32, f32, usize) {
    if pcm.is_empty() {
        return (0.0, 0.0, 0);
    }
    let mut peak = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    let mut clipped = 0usize;
    for &s in pcm {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        if a >= 0.999 {
            clipped += 1;
        }
        sum_sq += (s as f64) * (s as f64);
    }
    let rms = (sum_sq / pcm.len() as f64).sqrt() as f32;
    (peak, rms, clipped)
}

#[cfg(windows)]
fn peak_working_set_mib() -> f64 {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct ProcessMemoryCounters {
        cb: u32,
        PageFaultCount: u32,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
    }
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(
            process: isize,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    unsafe {
        let mut pmc = std::mem::zeroed::<ProcessMemoryCounters>();
        pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            pmc.PeakWorkingSetSize as f64 / (1024.0 * 1024.0)
        } else {
            0.0
        }
    }
}

#[cfg(not(windows))]
fn peak_working_set_mib() -> f64 {
    0.0
}

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let profile_str = parse_arg(&args, "--profile").unwrap_or_else(|| "fast".into());
    let profile = Profile::from_str(&profile_str)
        .ok_or_else(|| format!("Invalid --profile '{profile_str}' (use fast|mimi_fp32|flow_fp32|both_fp32)"))?;
    let out_dir = PathBuf::from(
        parse_arg(&args, "--out-dir").unwrap_or_else(|| "target/tts-precision-bench".into()),
    );
    let fp32_dir = parse_arg(&args, "--fp32-dir").map(PathBuf::from);
    let latents_path = parse_arg(&args, "--latents-file").map(PathBuf::from);
    let save_latents = args.iter().any(|a| a == "--save-latents");
    let run_index: usize = parse_arg(&args, "--run-index")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let run_order_note = parse_arg(&args, "--run-order")
        .unwrap_or_else(|| "single_sweep_not_balanced".into());
    let allow_overwrite = args.iter().any(|a| a == "--allow-overwrite");

    let cases = benchmark_cases();
    fs::create_dir_all(&out_dir)?;

    // Fail fast on output collisions so repeat sweeps never silently overwrite prior runs.
    let report_suffix = if run_index > 0 {
        format!("{}__run{:02}", profile.as_str(), run_index)
    } else {
        profile.as_str().to_string()
    };
    let report_path = out_dir.join(format!("report__{report_suffix}.json"));
    if !allow_overwrite && report_path.exists() {
        return Err(format!(
            "Output report already exists at {} (use a fresh --out-dir, a distinct --run-index, or --allow-overwrite)",
            report_path.display()
        )
        .into());
    }

    // Restrict baseline latent export to the canonical `fast` profile so arms cannot silently mix baselines.
    if save_latents && profile != Profile::Fast {
        return Err("--save-latents is only permitted with --profile fast".into());
    }

    // Validate replay file + frozen baseline manifest BEFORE synthesis (fail fast on missing/corrupt input).
    let (loaded_latents, mut replay_baseline_sha256, mut replay_baseline_profile): (
        Option<Vec<SavedLatentCase>>,
        Option<String>,
        Option<String>,
    ) = if !save_latents {
        if let Some(lp) = &latents_path {
            if !lp.exists() {
                return Err(format!("Supplied --latents-file does not exist: {}", lp.display()).into());
            }
            let mp = manifest_path_for(lp);
            if !mp.exists() {
                return Err(format!(
                    "Missing baseline manifest required for replay validation: {}",
                    mp.display()
                )
                .into());
            }
            let (_, actual_sha) = sha256_file(lp)?;
            let loaded: Vec<SavedLatentCase> = serde_json::from_str(&fs::read_to_string(lp)?)?;
            let manifest: BaselineManifest = serde_json::from_str(&fs::read_to_string(&mp)?)?;
            validate_replay_bundle(&cases, &loaded, &manifest, &actual_sha)?;
            (
                Some(loaded),
                Some(actual_sha),
                Some(manifest.producing_profile),
            )
        } else {
            (None, None, None)
        }
    } else {
        (None, None, None)
    };

    let models_dir = default_models_dir();
    let bundle_dir = pocket_tts_dir(&models_dir);
    let dll_path = ort_dll_path(&models_dir);
    let (ort_size, ort_sha) = sha256_file(&dll_path)?;

    let (flow_override, mimi_override): (Option<PathBuf>, Option<PathBuf>) = match profile {
        Profile::Fast => (None, None),
        Profile::MimiFp32 => {
            let d = fp32_dir.as_ref().ok_or("--fp32-dir required for mimi_fp32")?;
            (None, Some(d.join("mimi_decoder.onnx")))
        }
        Profile::FlowFp32 => {
            let d = fp32_dir.as_ref().ok_or("--fp32-dir required for flow_fp32")?;
            (Some(d.join("flow_lm_flow.onnx")), None)
        }
        Profile::BothFp32 => {
            let d = fp32_dir.as_ref().ok_or("--fp32-dir required for both_fp32")?;
            (
                Some(d.join("flow_lm_flow.onnx")),
                Some(d.join("mimi_decoder.onnx")),
            )
        }
    };

    let flow_actual = flow_override
        .clone()
        .unwrap_or_else(|| bundle_dir.join("flow_lm_flow_int8.onnx"));
    let mimi_actual = mimi_override
        .clone()
        .unwrap_or_else(|| bundle_dir.join("mimi_decoder_int8.onnx"));
    let (_, flow_sha) = sha256_file(&flow_actual)?;
    let (_, mimi_sha) = sha256_file(&mimi_actual)?;

    let env = ensure_ort_initialized(&models_dir)?;
    let t_load = Instant::now();
    let mut engine = PocketTtsEngine::load_with_overrides(
        &env,
        &models_dir,
        flow_override.as_deref(),
        mimi_override.as_deref(),
    )?;
    let cold_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let glossary = vec![
        ("UPI".into(), "U P I".into()),
        ("API".into(), "A P I".into()),
        ("SQL".into(), "S Q L".into()),
        ("K8s".into(), "Kubernetes".into()),
    ];

    // Cold first synthesis (before any warm-up)
    let mut cold_first_ms = None;
    let mut cold_pcm = Vec::new();
    let t_cold = Instant::now();
    engine.synthesize_streaming_with_seed(
        "Hello, ready.",
        "stuart_bell",
        &glossary,
        4,
        9001,
        |chunk| {
            if cold_first_ms.is_none() {
                cold_first_ms = Some(t_cold.elapsed().as_secs_f64() * 1000.0);
            }
            cold_pcm.extend_from_slice(chunk);
        },
    )?;
    let cold_total_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    // Parity verification: streaming seeded path vs chunked latent generation + streaming decode
    let parity_text = "Ready to verify audio parity now.";
    let parity_seed = 7777u64;
    let mut prod_pcm = Vec::new();
    engine.synthesize_streaming_with_seed(
        parity_text,
        "stuart_bell",
        &glossary,
        4,
        parity_seed,
        |c| prod_pcm.extend_from_slice(c),
    )?;
    let (parity_chunks, _) =
        engine.generate_latents_chunked_with_seed(parity_text, "stuart_bell", &glossary, parity_seed)?;
    let mut replay_pcm = Vec::new();
    for ch in &parity_chunks {
        engine.decode_latents_streaming(ch, 4, |c| replay_pcm.extend_from_slice(c))?;
    }
    let parity_samples_matched = prod_pcm.len() == replay_pcm.len();
    let parity_max_abs_diff = prod_pcm
        .iter()
        .zip(replay_pcm.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    // Pre-warm every distinct voice state cache before timing so disk reads stay outside warm timers.
    let mut warmed_voices = std::collections::HashSet::new();
    for case in &cases {
        if warmed_voices.insert(case.voice) {
            let _ = engine.synthesize_streaming_with_seed(
                "Ready.",
                case.voice,
                &glossary,
                case.batch,
                9100,
                |_| {},
            )?;
        }
    }

    let mut saved_latents = Vec::new();
    let mut results = Vec::new();

    for case in &cases {
        // Warm production-equivalent seeded streaming inference.
        // Note: includes normalization, tokenization, and RAM voice-state cache lookup;
        // excludes WAV writing, post-render level matching, PTT WAV-write wait, and VAD/queue wait.
        let mut pcm = Vec::new();
        let mut first_pcm_ms = None;
        let t0 = Instant::now();
        engine.synthesize_streaming_with_seed(
            case.text,
            case.voice,
            &glossary,
            case.batch,
            case.seed,
            |chunk| {
                if first_pcm_ms.is_none() {
                    first_pcm_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                }
                pcm.extend_from_slice(chunk);
            },
        )?;
        let total_tts_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let generated_latent_frames = pcm.len() / MIMI_SAMPLES_PER_FRAME;
        let generated_samples_exact_frame_multiple = pcm.len() % MIMI_SAMPLES_PER_FRAME == 0;
        let audio_sec = pcm.len() as f64 / POCKET_TTS_SAMPLE_RATE as f64;
        let rtf = if audio_sec > 0.0 {
            (total_tts_ms / 1000.0) / audio_sec
        } else {
            0.0
        };
        let (peak, rms, clipped) = pcm_stats(&pcm);
        let raw_wav_path = out_dir.join(format!("{report_suffix}__{}__seed.wav", case.id));
        if !allow_overwrite && raw_wav_path.exists() {
            return Err(format!("WAV already exists: {}", raw_wav_path.display()).into());
        }
        write_wav_file(&raw_wav_path, &pcm, POCKET_TTS_SAMPLE_RATE)?;

        if save_latents {
            let (chunks, _) = engine.generate_latents_chunked_with_seed(
                case.text,
                case.voice,
                &glossary,
                case.seed,
            )?;
            if chunks.is_empty() || chunks.iter().any(|c| c.is_empty()) {
                return Err(format!("Generated empty latent chunk for case '{}'", case.id).into());
            }
            saved_latents.push(SavedLatentCase {
                id: case.id.into(),
                voice: case.voice.into(),
                text: case.text.into(),
                seed: case.seed,
                batch: case.batch,
                chunks,
            });
        }

        // Matched-latent decoder replay (isolates Mimi decoder precision from Flow-LM)
        let (mut replay_first_ms, mut replay_total_ms, mut replay_wav_str) = (None, None, None);
        let (mut replay_peak, mut replay_rms, mut replay_clipped) = (None, None, None);
        let (mut replay_chunk_count, mut replay_latent_frames, mut replay_chunk_frame_counts) =
            (None, None, None);
        let replay_source: Option<&SavedLatentCase> = if save_latents {
            saved_latents.last()
        } else {
            loaded_latents
                .as_ref()
                .and_then(|v| v.iter().find(|s| s.id == case.id))
        };
        if let Some(saved) = replay_source {
            // Strictly validate saved latent metadata & chunk boundaries before replaying
            if saved.voice != case.voice
                || saved.text != case.text
                || saved.seed != case.seed
                || saved.batch != case.batch
                || saved.chunks.is_empty()
                || saved.chunks.iter().any(|c| c.is_empty())
            {
                return Err(format!(
                    "Replay latent metadata mismatch for case '{}' (voice/text/seed/batch/chunks)",
                    case.id
                )
                .into());
            }
            let frame_counts: Vec<usize> = saved.chunks.iter().map(|c| c.len()).collect();
            let total_replay_frames: usize = frame_counts.iter().sum();
            let mut rpcm = Vec::new();
            let mut rf_ms = None;
            let tr = Instant::now();
            for ch in &saved.chunks {
                engine.decode_latents_streaming(ch, case.batch, |chunk| {
                    if rf_ms.is_none() {
                        rf_ms = Some(tr.elapsed().as_secs_f64() * 1000.0);
                    }
                    rpcm.extend_from_slice(chunk);
                })?;
            }
            let rt_ms = tr.elapsed().as_secs_f64() * 1000.0;
            let (pk, rm, cl) = pcm_stats(&rpcm);
            let rw_path = out_dir.join(format!("{report_suffix}__{}__replay.wav", case.id));
            if !allow_overwrite && rw_path.exists() {
                return Err(format!("Replay WAV already exists: {}", rw_path.display()).into());
            }
            write_wav_file(&rw_path, &rpcm, POCKET_TTS_SAMPLE_RATE)?;
            replay_chunk_count = Some(saved.chunks.len());
            replay_latent_frames = Some(total_replay_frames);
            replay_chunk_frame_counts = Some(frame_counts);
            replay_first_ms = Some(rf_ms.unwrap_or(rt_ms));
            replay_total_ms = Some(rt_ms);
            replay_wav_str = Some(rw_path.to_string_lossy().to_string());
            replay_peak = Some(pk);
            replay_rms = Some(rm);
            replay_clipped = Some(cl);
        }

        results.push(CaseMetrics {
            id: case.id.into(),
            voice: case.voice.into(),
            seed: case.seed,
            batch: case.batch,
            generated_latent_frames,
            generated_samples_exact_frame_multiple,
            synth_incl_norm_tok_and_voice_cache_first_pcm_ms: first_pcm_ms.unwrap_or(total_tts_ms),
            synth_incl_norm_tok_and_voice_cache_total_ms: total_tts_ms,
            audio_sec,
            rtf,
            samples: pcm.len(),
            peak,
            rms,
            clipped_samples: clipped,
            raw_wav: raw_wav_path.to_string_lossy().to_string(),
            replay_chunk_count,
            replay_latent_frames,
            replay_chunk_frame_counts,
            replay_mimi_first_ms: replay_first_ms,
            replay_mimi_total_ms: replay_total_ms,
            replay_raw_wav: replay_wav_str,
            replay_peak,
            replay_rms,
            replay_clipped_samples: replay_clipped,
        });
    }

    if save_latents {
        if let Some(lp) = &latents_path {
            let mp = manifest_path_for(lp);
            if !allow_overwrite && (lp.exists() || mp.exists()) {
                return Err(format!(
                    "Latents or manifest already exists ({}, {}); use a fresh path or --allow-overwrite",
                    lp.display(),
                    mp.display()
                )
                .into());
            }
            fs::write(lp, serde_json::to_string(&saved_latents)?)?;
            let (_, actual_sha) = sha256_file(lp)?;
            let manifest = build_baseline_manifest(
                &saved_latents,
                actual_sha.clone(),
                profile.as_str().to_string(),
            )?;
            fs::write(&mp, serde_json::to_string_pretty(&manifest)?)?;
            replay_baseline_sha256 = Some(actual_sha);
            replay_baseline_profile = Some(manifest.producing_profile);
        }
    }

    let report = ProfileReport {
        profile: profile.as_str().into(),
        run_index,
        run_order_note,
        timing_scope_note: "Isolated TTS engine only (excludes ASR, WebView2, audio-daemon, WAV write, PTT file-write wait, and Hands-Free VAD/queue). post_hash_session_load_ms runs after SHA-256 file reads (OS page cache may be warm). Each distinct voice is pre-warmed once before warm timers.".into(),
        ort_dll_path: dll_path.to_string_lossy().to_string(),
        ort_dll_size: ort_size,
        ort_dll_sha256: ort_sha,
        flow_path: flow_actual.to_string_lossy().to_string(),
        flow_sha256: flow_sha,
        mimi_path: mimi_actual.to_string_lossy().to_string(),
        mimi_sha256: mimi_sha,
        post_hash_session_load_ms: cold_load_ms,
        cold_first_synth_first_pcm_ms: cold_first_ms.unwrap_or(cold_total_ms),
        cold_first_synth_total_ms: cold_total_ms,
        parity_max_abs_diff,
        parity_samples_matched,
        isolated_tts_peak_working_set_mib: peak_working_set_mib(),
        replay_baseline_sha256,
        replay_baseline_profile,
        cases: results,
    };

    fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_fixture() -> (Vec<Case>, Vec<SavedLatentCase>, BaselineManifest) {
        let cases = vec![
            Case {
                id: "a",
                voice: "stuart_bell",
                text: "Hello.",
                seed: 1,
                batch: 4,
            },
            Case {
                id: "b",
                voice: "alba",
                text: "World.",
                seed: 2,
                batch: 4,
            },
        ];
        let saved = vec![
            SavedLatentCase {
                id: "a".into(),
                voice: "stuart_bell".into(),
                text: "Hello.".into(),
                seed: 1,
                batch: 4,
                chunks: vec![vec![vec![0.1, 0.2], vec![0.3, 0.4]]],
            },
            SavedLatentCase {
                id: "b".into(),
                voice: "alba".into(),
                text: "World.".into(),
                seed: 2,
                batch: 4,
                chunks: vec![vec![vec![0.5, 0.6]], vec![vec![0.7, 0.8], vec![0.9, 1.0]]],
            },
        ];
        let manifest = build_baseline_manifest(&saved, "sha_ok".into(), "fast".into()).unwrap();
        (cases, saved, manifest)
    }

    #[test]
    fn valid_replay_bundle_passes() {
        let (cases, saved, manifest) = valid_fixture();
        assert!(validate_replay_bundle(&cases, &saved, &manifest, "sha_ok").is_ok());
    }

    #[test]
    fn rejects_missing_case_id() {
        let (cases, mut saved, manifest) = valid_fixture();
        saved.remove(0);
        let err = validate_replay_bundle(&cases, &saved, &manifest, "sha_ok").unwrap_err();
        assert!(err.contains("Missing required"), "{err}");
    }

    #[test]
    fn rejects_duplicate_case_id() {
        let (cases, mut saved, manifest) = valid_fixture();
        let dup = saved[0].clone();
        saved.push(dup);
        let err = validate_replay_bundle(&cases, &saved, &manifest, "sha_ok").unwrap_err();
        assert!(err.contains("Duplicate"), "{err}");
    }

    #[test]
    fn rejects_unknown_case_id() {
        let (cases, mut saved, manifest) = valid_fixture();
        let mut extra = saved[0].clone();
        extra.id = "ghost".into();
        saved.push(extra);
        let err = validate_replay_bundle(&cases, &saved, &manifest, "sha_ok").unwrap_err();
        assert!(err.contains("Unknown"), "{err}");
    }

    #[test]
    fn rejects_shifted_chunk_boundary_even_with_same_total_frames() {
        let (cases, mut saved, manifest) = valid_fixture();
        // Move first frame of chunk 2 to end of chunk 1: [1, 2] -> [2, 1] (same total = 3!)
        let moved = saved[1].chunks[1].remove(0);
        saved[1].chunks[0].push(moved);
        let err = validate_replay_bundle(&cases, &saved, &manifest, "sha_ok").unwrap_err();
        assert!(err.contains("Chunk boundary mismatch"), "{err}");
    }

    #[test]
    fn rejects_manifest_sha_mismatch_and_non_finite_or_wrong_width() {
        let (cases, mut saved, manifest) = valid_fixture();
        assert!(validate_replay_bundle(&cases, &saved, &manifest, "sha_bad")
            .unwrap_err()
            .contains("SHA-256"));

        saved[0].chunks[0][0].push(1.0);
        assert!(validate_replay_bundle(&cases, &saved, &manifest, "sha_ok")
            .unwrap_err()
            .contains("width"));

        let (cases2, mut saved2, manifest2) = valid_fixture();
        saved2[0].chunks[0][0][0] = f32::NAN;
        assert!(validate_replay_bundle(&cases2, &saved2, &manifest2, "sha_ok")
            .unwrap_err()
            .contains("Non-finite"));
    }

    #[test]
    fn rejects_extra_manifest_only_case_id_and_non_fast_baseline_profile() {
        let (cases, saved, mut manifest) = valid_fixture();
        manifest.cases.push(BaselineManifestCase {
            id: "extra_manifest_only".into(),
            voice: "stuart_bell".into(),
            text: "Extra.".into(),
            seed: 99,
            batch: 4,
            chunk_frame_counts: vec![1],
        });
        let err = validate_replay_bundle(&cases, &saved, &manifest, "sha_ok").unwrap_err();
        assert!(err.contains("ID set mismatch") || err.contains("manifest-only"), "{err}");

        let (cases2, saved2, mut manifest2) = valid_fixture();
        manifest2.producing_profile = "mimi_fp32".into();
        let err2 = validate_replay_bundle(&cases2, &saved2, &manifest2, "sha_ok").unwrap_err();
        assert!(err2.contains("producing_profile"), "{err2}");
    }
}
