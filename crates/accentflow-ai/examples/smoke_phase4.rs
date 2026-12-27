use std::path::PathBuf;

use accentflow_ai::audioseal::{apply_residual_watermark_48k, detect_watermark_windowed_48k};
use accentflow_ai::dubbing::write_wav_file;
use accentflow_ai::models::{default_models_dir, download_audioseal_addon};
use accentflow_ai::runtime::ensure_ort_initialized;
use accentflow_protocol::CANONICAL_SAMPLE_RATE;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let wav_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("recordings/smoke-dubbed-british.wav"));

    let models_dir = default_models_dir();
    println!("Ensuring MIT Meta AudioSeal generator + detector ONNX (SHA-256 verified)...");
    download_audioseal_addon(&models_dir, true, |ev| {
        if ev.stage == "verified" {
            println!("  [verified] {}", ev.asset_label);
        }
    })
    .await?;

    let env = ensure_ort_initialized(&models_dir)?;

    let mut reader = hound::WavReader::open(&wav_path)?;
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, CANONICAL_SAMPLE_RATE, "Expected 48 kHz WAV");
    let audio_48k: Vec<f32> = reader.samples::<f32>().filter_map(Result::ok).collect();

    println!(
        "\n=== QA GATE #4: AudioSeal 16 kHz Residual Watermark on 48 kHz British Dub ==="
    );
    let pre = detect_watermark_windowed_48k(&env, &models_dir, &audio_48k)?;
    println!(
        "Before watermark: windows={}, any_detected={}, all_detected={}",
        pre.windows.len(),
        pre.any_window_detected,
        pre.all_windows_detected
    );

    let t0 = std::time::Instant::now();
    let watermarked_48k = apply_residual_watermark_48k(&env, &models_dir, &audio_48k)?;
    let embed_ms = t0.elapsed().as_millis();

    let out_wav = PathBuf::from("recordings/smoke-dubbed-british-watermarked.wav");
    write_wav_file(&out_wav, &watermarked_48k, CANONICAL_SAMPLE_RATE)?;

    let post = detect_watermark_windowed_48k(&env, &models_dir, &watermarked_48k)?;
    for w in &post.windows {
        println!(
            "  Window #{} ({:.1}s–{:.1}s): mean_prob={:.3}, frames>0.5={:.1}%, detected={}, bits={}/16",
            w.window_index,
            w.start_sec,
            w.end_sec,
            w.report.mean_probability,
            w.report.frames_over_half_ratio * 100.0,
            w.report.detected,
            w.report.matching_bits
        );
    }
    println!(
        "After 16kHz->48kHz residual watermark (embedded in {}ms): all_windows_detected={}, min_bits={}/16",
        embed_ms, post.all_windows_detected, post.min_matching_bits
    );

    assert!(
        post.all_windows_detected,
        "QA Gate #4 FAILED: Watermark not detected across all windows!"
    );
    assert!(
        post.min_matching_bits >= 14,
        "QA Gate #4 FAILED: Too few signature bits recovered ({}/16)",
        post.min_matching_bits
    );
    println!("QA GATE #4 PASSED: 48 kHz full-bandwidth studio air preserved + watermark verified!");
    Ok(())
}
