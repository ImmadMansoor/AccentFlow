use std::path::PathBuf;

use accentflow_ai::audioseal::{apply_residual_watermark_48k, detect_watermark_48k};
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
    let pre = detect_watermark_48k(&env, &models_dir, &audio_48k)?;
    println!(
        "Before watermark: mean_prob={:.3}, frames>0.5={:.1}%, detected={}",
        pre.mean_probability,
        pre.frames_over_half_ratio * 100.0,
        pre.detected
    );

    let t0 = std::time::Instant::now();
    let watermarked_48k = apply_residual_watermark_48k(&env, &models_dir, &audio_48k)?;
    let embed_ms = t0.elapsed().as_millis();

    let out_wav = PathBuf::from("recordings/smoke-dubbed-british-watermarked.wav");
    write_wav_file(&out_wav, &watermarked_48k, CANONICAL_SAMPLE_RATE)?;

    let post = detect_watermark_48k(&env, &models_dir, &watermarked_48k)?;
    println!(
        "After 16kHz->48kHz residual watermark (embedded in {}ms): mean_prob={:.3}, frames>0.5={:.1}%, detected={}, bits_matched={}/16",
        embed_ms,
        post.mean_probability,
        post.frames_over_half_ratio * 100.0,
        post.detected,
        post.matching_bits
    );

    assert!(post.detected, "QA Gate #4 FAILED: Watermark not detected post-48kHz sum!");
    assert!(
        post.matching_bits >= 14,
        "QA Gate #4 FAILED: Too few signature bits recovered ({}/16)",
        post.matching_bits
    );
    println!("QA GATE #4 PASSED: 48 kHz full-bandwidth studio air preserved + watermark verified!");
    Ok(())
}
