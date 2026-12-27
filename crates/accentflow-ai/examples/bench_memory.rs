//! Studio Peak Working Set Memory & Duration Envelope Benchmark (Windows x64 CPU, 0 MiB VRAM)
//!
//! Measures single-process `accentflow-ai` OS Working Set and Peak Working Set (`GetProcessMemoryInfo`,
//! reported in MiB = 1,048,576 bytes) without combining WebView2 UI or `audio-daemon.exe`.
//!
//! Supports independent per-stage / per-duration processes so peak counters never contaminate each other:
//!   cargo run --release -p accentflow-ai --example bench_memory -- --mode asr [--fixture path.wav]
//!   cargo run --release -p accentflow-ai --example bench_memory -- --mode 1m
//!   cargo run --release -p accentflow-ai --example bench_memory -- --mode 10m
//!   cargo run --release -p accentflow-ai --example bench_memory -- --mode 20m
//!   cargo run --release -p accentflow-ai --example bench_memory -- --mode all
//!
//! If `--fixture` is omitted and `recordings/smoke-test.wav` does not exist (e.g. a fresh checkout),
//! the ASR mode automatically generates a self-contained synthetic speech fixture via Pocket TTS.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use accentflow_ai::dubbing::{
    assemble_aligned_timeline_48k, export_dubbed_output, RawSynthesizedSegment,
};
use accentflow_ai::models::{default_models_dir, inspect_model_pack, pocket_tts_dir};
use accentflow_ai::pocket_tts::{PocketTtsEngine, POCKET_TTS_SAMPLE_RATE};
use accentflow_ai::resample::resample_mono_exact;
use accentflow_ai::runtime::ensure_ort_initialized;
use accentflow_ai::{audioseal, media::ASR_SAMPLE_RATE, parakeet::ParakeetTdtEngine, vad};
use accentflow_protocol::{DubExportFormat, VideoOverrunPolicy};

#[cfg(windows)]
fn process_memory_mib() -> (f64, f64) {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct PROCESS_MEMORY_COUNTERS {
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

    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(
            process: isize,
            ppsmem_counters: *mut PROCESS_MEMORY_COUNTERS,
            cb: u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
    }

    unsafe {
        let mut pmc: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        let ok = GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb);
        if ok != 0 {
            let cur = pmc.WorkingSetSize as f64 / (1024.0 * 1024.0);
            let peak = pmc.PeakWorkingSetSize as f64 / (1024.0 * 1024.0);
            return (cur, peak);
        }
    }
    (0.0, 0.0)
}

#[cfg(not(windows))]
fn process_memory_mib() -> (f64, f64) {
    (0.0, 0.0)
}

fn load_wav_mono_f32(path: &Path) -> (Vec<f32>, u32) {
    let mut reader = hound::WavReader::open(path).expect("open fixture wav");
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.unwrap_or(0.0))
            .collect(),
        hound::SampleFormat::Int => {
            let denom = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.unwrap_or(0) as f32 / denom)
                .collect()
        }
    };
    if spec.channels <= 1 {
        (samples, spec.sample_rate)
    } else {
        let ch = spec.channels as usize;
        let mono = samples
            .chunks_exact(ch)
            .map(|frame| frame.iter().sum::<f32>() / ch as f32)
            .collect();
        (mono, spec.sample_rate)
    }
}

fn parse_args() -> (String, Option<PathBuf>) {
    let mut args = std::env::args().skip(1);
    let mut mode = "all".to_string();
    let mut fixture: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => {
                if let Some(m) = args.next() {
                    mode = m;
                }
            }
            "--fixture" => {
                if let Some(p) = args.next() {
                    fixture = Some(PathBuf::from(p));
                }
            }
            _ => {}
        }
    }
    (mode, fixture)
}

fn make_owned_temp_dir() -> PathBuf {
    let pid = std::process::id();
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let dir = std::env::temp_dir().join(format!("accentflow-bench-mem-{pid}-{ts}"));
    std::fs::create_dir_all(&dir).expect("create owned temp dir");
    dir
}

fn run_asr_stage(
    env: &ort::environment::Environment,
    models_dir: &Path,
    fixture_opt: Option<&Path>,
) {
    let (clip_16k, fixture_desc) = if let Some(path) = fixture_opt {
        let (raw, sr) = load_wav_mono_f32(path);
        let pcm16 = if sr == ASR_SAMPLE_RATE {
            raw
        } else {
            resample_mono_exact(&raw, sr, ASR_SAMPLE_RATE, None).expect("resample 16k")
        };
        (pcm16, format!("file {}", path.display()))
    } else if Path::new("recordings/smoke-test.wav").exists() {
        let path = Path::new("recordings/smoke-test.wav");
        let (raw, sr) = load_wav_mono_f32(path);
        let pcm16 = if sr == ASR_SAMPLE_RATE {
            raw
        } else {
            resample_mono_exact(&raw, sr, ASR_SAMPLE_RATE, None).expect("resample 16k")
        };
        (pcm16, format!("local fixture {}", path.display()))
    } else {
        // Fresh-checkout fallback: generate a deterministic speech clip with Pocket TTS
        let mut tts = PocketTtsEngine::load(env, models_dir).expect("load pocket tts for fixture");
        let (pcm_24k, _) = tts
            .synthesize(
                "Hello from Bengaluru. We are benchmarking AccentFlow Studio transcription memory.",
                "stuart_bell",
                &[],
            )
            .expect("synthesize fallback fixture");
        drop(tts);
        let pcm16 = resample_mono_exact(&pcm_24k, POCKET_TTS_SAMPLE_RATE, ASR_SAMPLE_RATE, None)
            .expect("resample synthetic fixture 16k");
        (pcm16, "synthetic Pocket TTS fallback".to_string())
    };

    println!("ASR fixture: {fixture_desc}");
    let one_min_16k: Vec<f32> = clip_16k
        .iter()
        .copied()
        .cycle()
        .take(ASR_SAMPLE_RATE as usize * 60)
        .collect();

    let t_vad = Instant::now();
    let chunks = vad::segment_speech_chunks(
        env,
        &models_dir.join("silero-vad").join("silero_vad.onnx"),
        &one_min_16k,
    )
    .expect("vad 1 min");
    let (ws_vad, pk_vad) = process_memory_mib();
    println!(
        "After 1-min Silero VAD ({} chunks in {:.2}s): current={ws_vad:.1} MiB, peak={pk_vad:.1} MiB",
        chunks.len(),
        t_vad.elapsed().as_secs_f32()
    );

    let t_asr = Instant::now();
    {
        let mut asr = ParakeetTdtEngine::load(
            env,
            &models_dir.join("parakeet-tdt-0.6b-v2-int8"),
        )
        .expect("load parakeet");
        let empty_watchwords: HashSet<String> = HashSet::new();
        let mut total_words = 0usize;
        for (i, ch) in chunks.iter().enumerate() {
            if let Some(seg) = asr
                .transcribe_chunk(i + 1, ch, &one_min_16k, &empty_watchwords)
                .expect("transcribe chunk")
            {
                total_words += seg.words.len();
            }
        }
        let (ws_asr, pk_asr) = process_memory_mib();
        let dur = t_asr.elapsed().as_secs_f32();
        println!(
            "After 1-min Parakeet-TDT ASR ({total_words} words in {dur:.2}s, {:.2}x RT): current={ws_asr:.1} MiB, peak={pk_asr:.1} MiB",
            60.0 / dur.max(0.001)
        );
    }
    let (ws_after_drop_asr, pk_after_drop_asr) = process_memory_mib();
    println!(
        "After dropping Parakeet session: current={ws_after_drop_asr:.1} MiB, peak={pk_after_drop_asr:.1} MiB"
    );
}

fn run_timeline_durations(
    env: &ort::environment::Environment,
    models_dir: &Path,
    audioseal_ready: bool,
    durations_min: &[usize],
) {
    assert!(pocket_tts_dir(models_dir).exists());
    let mut tts = PocketTtsEngine::load(env, models_dir).expect("load pocket tts");
    let (pcm_24k, norm) = tts
        .synthesize(
            "Hello from Bengaluru. We are benchmarking AccentFlow Studio memory scaling at 48 kilohertz.",
            "stuart_bell",
            &[],
        )
        .expect("synthesize benchmark line");
    let seg_dur = pcm_24k.len() as f32 / POCKET_TTS_SAMPLE_RATE as f32;
    let (ws_tts, pk_tts) = process_memory_mib();
    println!(
        "After Pocket TTS load + single-line synth ({seg_dur:.2}s line): current={ws_tts:.1} MiB, peak={pk_tts:.1} MiB"
    );

    let tmp_dir = make_owned_temp_dir();

    for &mins in durations_min {
        let total_sec = (mins * 60) as f32;
        let stride = (seg_dur + 0.5).max(5.0);
        let count = (total_sec / stride).floor() as usize;
        let mut inputs = Vec::with_capacity(count);
        for i in 0..count {
            let start = i as f32 * stride;
            let end = (start + seg_dur).min(total_sec);
            inputs.push(RawSynthesizedSegment {
                id: i + 1,
                target_start_sec: start,
                target_end_sec: end,
                normalized_text: norm.clone(),
                pcm_24k: pcm_24k.clone(),
            });
        }
        let t0 = Instant::now();
        let (mut timeline, reports) =
            assemble_aligned_timeline_48k(&inputs, total_sec).expect("align timeline");
        let (ws_align, _pk_align) = process_memory_mib();

        let mut watermarked = false;
        if mins == 1 && audioseal_ready {
            timeline = audioseal::apply_residual_watermark_48k(env, models_dir, &timeline)
                .expect("audioseal 1 min");
            watermarked = true;
        }
        let (ws_wm, _pk_wm) = process_memory_mib();

        let out_flac = tmp_dir.join(format!("bench-{mins}m.flac"));
        let prev_wav = tmp_dir.join(format!("bench-{mins}m-preview.wav"));
        export_dubbed_output(
            DubExportFormat::Flac,
            &timeline,
            &out_flac,
            &prev_wav,
            None,
            &reports,
            VideoOverrunPolicy::Reject,
        )
        .expect("export flac");
        let (ws_exp, pk_exp) = process_memory_mib();
        let elapsed = t0.elapsed().as_secs_f32();
        let timeline_mib = (timeline.len() * std::mem::size_of::<f32>()) as f64 / (1024.0 * 1024.0);
        println!(
            "Studio Fast {mins:2}m repeated-phrase align+export ({count:3} copies, timeline={timeline_mib:.1} MiB, wm={watermarked}, {elapsed:.2}s post-synth) | align={ws_align:.1} MiB | post-wm={ws_wm:.1} MiB | post-export={ws_exp:.1} MiB | process-peak={pk_exp:.1} MiB"
        );
        drop(timeline);
        let _ = std::fs::remove_file(&out_flac);
        let _ = std::fs::remove_file(&prev_wav);
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

fn main() {
    let (mode, fixture) = parse_args();
    let models_dir = default_models_dir();
    let status = inspect_model_pack(&models_dir);
    println!("=== AccentFlow Studio Memory Benchmark (mode={mode}, units=MiB, single-process CPU) ===");
    println!("Models dir: {}", models_dir.display());
    println!(
        "Installed packs: core={} | audioseal={} | htdemucs={}",
        status.all_phase3_ready, status.audioseal_ready, status.htdemucs_ready
    );
    if !status.all_phase3_ready {
        eprintln!("Core Phase 3 models not installed; run model download first.");
        std::process::exit(1);
    }

    let (ws0, pk0) = process_memory_mib();
    println!("Baseline process memory: current={ws0:.1} MiB, peak={pk0:.1} MiB");
    let env = ensure_ort_initialized(&models_dir).expect("init ort");

    match mode.as_str() {
        "asr" => run_asr_stage(&env, &models_dir, fixture.as_deref()),
        "1m" => run_timeline_durations(&env, &models_dir, status.audioseal_ready, &[1]),
        "10m" => run_timeline_durations(&env, &models_dir, false, &[10]),
        "20m" => run_timeline_durations(&env, &models_dir, false, &[20]),
        "all" => {
            run_asr_stage(&env, &models_dir, fixture.as_deref());
            run_timeline_durations(&env, &models_dir, status.audioseal_ready, &[1, 10, 20]);
        }
        other => {
            eprintln!("Unknown --mode '{other}'. Expected one of: asr | 1m | 10m | 20m | all");
            std::process::exit(2);
        }
    }

    let (ws_final, pk_final) = process_memory_mib();
    println!("Final process memory: current={ws_final:.1} MiB, peak={pk_final:.1} MiB");
}
