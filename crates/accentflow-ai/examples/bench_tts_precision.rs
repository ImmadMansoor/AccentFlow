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

#[derive(Debug, Serialize, Deserialize)]
struct SavedLatentCase {
    id: String,
    voice: String,
    text: String,
    seed: u64,
    batch: usize,
    chunks: Vec<Vec<Vec<f32>>>,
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

    fs::create_dir_all(&out_dir)?;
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

    let loaded_latents: Option<Vec<SavedLatentCase>> = if !save_latents {
        if let Some(lp) = &latents_path {
            if lp.exists() {
                Some(serde_json::from_str(&fs::read_to_string(lp)?)?)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let cases = benchmark_cases();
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
        let raw_wav_path = out_dir.join(format!("{}__{}__seed.wav", profile.as_str(), case.id));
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
            let rw_path = out_dir.join(format!("{}__{}__replay.wav", profile.as_str(), case.id));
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
            fs::write(lp, serde_json::to_string(&saved_latents)?)?;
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
        cases: results,
    };

    let report_path = out_dir.join(format!("report__{}.json", profile.as_str()));
    fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
