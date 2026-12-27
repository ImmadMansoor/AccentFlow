use std::path::PathBuf;

use accentflow_ai::models::{default_models_dir, download_core_model_pack, inspect_model_pack};
use accentflow_ai::{dub_studio_segments, transcribe_media_file, LivePhraseEngine};
use accentflow_protocol::{DubExportFormat, VideoOverrunPolicy};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let in_wav = args
        .get(1)
        .map(PathBuf::from)
        .expect("Usage: smoke_dub <input-wav>");

    let models_dir = default_models_dir();
    let status = inspect_model_pack(&models_dir);
    if !status.all_phase3_ready {
        println!("Downloading Phase 3 Pocket TTS INT8 + 8 Audited Commercial-Safe Voices...");
        download_core_model_pack(&models_dir, |ev| {
            if ev.stage == "verified" || ev.stage == "done" {
                println!(
                    "  [{:5.1}%] {} ({})",
                    ev.overall_percent, ev.asset_label, ev.stage
                );
            }
        })
        .await?;
    }

    // 1. Transcribe via Parakeet-TDT 0.6B v2 INT8
    println!("\n=== 1. STUDIO TRANSCRIBE ===");
    let tx = transcribe_media_file(&models_dir, &in_wav, &["UPI".into(), "Kubernetes".into()], |_| {})?;
    println!(
        "Transcribed {} segments ({:.2}s audio) in {:.2}s",
        tx.segments.len(),
        tx.duration_sec,
        tx.processing_time_sec
    );

    // 2. Dub into British RP (stuart_bell, CC0) -> pure-Rust FLAC + WAV preview
    println!("\n=== 2. STUDIO BRITISH DUBBING (stuart_bell, CC0) ===");
    let out_flac = PathBuf::from("recordings/smoke-dubbed-british.flac");
    let preview_wav = PathBuf::from("recordings/smoke-dubbed-british.wav");
    let glossary = vec![
        ("UPI".into(), "U P I".into()),
        ("Kubernetes".into(), "Kubernetes".into()),
    ];
    let dub = dub_studio_segments(
        &models_dir,
        &tx.segments,
        "stuart_bell",
        &glossary,
        DubExportFormat::Flac,
        &out_flac,
        &preview_wav,
        None,
        tx.duration_sec,
        false,
        false,
        VideoOverrunPolicy::Reject,
        |ev| println!("  [{:5.1}%] [{}] {}", ev.percent, ev.stage, ev.detail),
    )?;
    println!(
        "Studio Dubbed: {:.2}s British audio in {:.2}s | overflows={} | FLAC={} bytes | WAV={} bytes",
        dub.total_duration_sec,
        dub.processing_time_sec,
        dub.overflow_count,
        std::fs::metadata(&out_flac)?.len(),
        std::fs::metadata(&preview_wav)?.len(),
    );

    // 3. Benchmark Warm Live Phrase Mode (Consistent 1-2s target!)
    println!("\n=== 3. WARM LIVE PHRASE MODE BENCHMARK (en-GB stuart_bell) ===");
    let mut live = LivePhraseEngine::load(&models_dir)?;
    // Warm up voice state once (just like user clicking "Warm Up Engine")
    let warmup_out = std::env::temp_dir().join("accentflow-live-warmup.wav");
    let r1 = live.convert_phrase_wav(&in_wav, &warmup_out, "stuart_bell", &glossary)?;
    println!(
        "Pass 1 (Cold voice cache): ASR={}ms + TTS={}ms = {}ms ({:.2}s speech)",
        r1.asr_ms, r1.tts_ms, r1.total_ms, r1.audio_duration_sec
    );
    let r2 = live.convert_phrase_wav(&in_wav, &warmup_out, "stuart_bell", &glossary)?;
    println!(
        "Pass 2 (Warm voice cache): ASR={}ms + TTS={}ms = {}ms ({:.2}s speech)",
        r2.asr_ms, r2.tts_ms, r2.total_ms, r2.audio_duration_sec
    );
    let _ = std::fs::remove_file(&warmup_out);

    Ok(())
}
