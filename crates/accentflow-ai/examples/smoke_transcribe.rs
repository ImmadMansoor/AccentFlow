use std::path::PathBuf;

use accentflow_ai::models::{default_models_dir, download_phase2_models, inspect_model_pack};
use accentflow_ai::transcribe_media_file;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let wav_path = args
        .get(1)
        .map(PathBuf::from)
        .expect("Usage: smoke_transcribe <path-to-wav>");

    let models_dir = default_models_dir();
    println!("Models dir: {}", models_dir.display());

    let status = inspect_model_pack(&models_dir);
    if !status.all_phase2_ready {
        println!("Downloading Phase 2 models (ORT v1.32.0 + Silero VAD v5 + Parakeet-TDT 0.6B v2 INT8)...");
        download_phase2_models(&models_dir, |ev| {
            if ev.stage == "verified" || ev.stage == "extracting" || ev.stage == "done" {
                println!(
                    "  [{:5.1}%] {} ({})",
                    ev.overall_percent, ev.asset_label, ev.stage
                );
            }
        })
        .await?;
    } else {
        println!(
            "All Phase 2 models already present ({:.1} MB)",
            status.total_installed_mb
        );
    }

    let glossary = vec![
        "UPI".into(),
        "Kubernetes".into(),
        "Bengaluru".into(),
        "AccentFlow".into(),
    ];

    let result = transcribe_media_file(&models_dir, &wav_path, &glossary, |ev| {
        println!("  [{:5.1}%] [{}] {}", ev.percent, ev.stage, ev.detail);
    })?;

    println!("\n=== TRANSCRIPTION RESULT ===");
    println!(
        "Duration: {:.2}s | Processed in: {:.2}s | Speed: {:.2}x RT | VAD chunks: {}",
        result.duration_sec,
        result.processing_time_sec,
        if result.rtf > 0.0 {
            1.0 / result.rtf
        } else {
            0.0
        },
        result.vad_chunk_count
    );
    for seg in &result.segments {
        println!(
            "[#{id} {s:.2}s -> {e:.2}s | conf={c:.0}% | flagged={f}] {t}",
            id = seg.id,
            s = seg.start_sec,
            e = seg.end_sec,
            c = seg.avg_confidence * 100.0,
            f = seg.flagged_count,
            t = seg.text
        );
        for w in &seg.words {
            if w.flagged {
                println!(
                    "   ! flagged word '{}' ({:.2}s-{:.2}s): {}",
                    w.text,
                    w.start_sec,
                    w.end_sec,
                    w.flag_reason.as_deref().unwrap_or("")
                );
            }
        }
    }

    Ok(())
}
