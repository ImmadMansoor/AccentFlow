use std::path::Path;

use accentflow_protocol::CANONICAL_SAMPLE_RATE;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use thiserror::Error;

use crate::media::ASR_SAMPLE_RATE;
use crate::models::audioseal_dir;
use crate::resample::resample_mono_exact;

/// AccentFlow's public 16-bit provenance watermark signature (`0xACC5` = 1010_1100_1100_0101).
pub const ACCENTFLOW_WATERMARK_BITS: [i64; 16] = [
    1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1,
];

/// Max chunk size fed into AudioSeal generator/detector at 16 kHz (30 s = 480,000 samples, stride 320).
pub const AUDIOSEAL_CHUNK_16K: usize = 480_000;

#[derive(Debug, Error)]
pub enum AudioSealError {
    #[error("AudioSeal ONNX model not installed at {0}")]
    ModelMissing(String),
    #[error("Resampling error: {0}")]
    Resample(String),
    #[error("AudioSeal ONNX error: {0}")]
    Ort(String),
}

#[derive(Debug, Clone)]
pub struct WatermarkDetectionReport {
    pub mean_probability: f32,
    pub frames_over_half_ratio: f32,
    pub detected: bool,
    pub recovered_bits: [i64; 16],
    pub matching_bits: usize,
}

#[derive(Debug, Clone)]
pub struct WatermarkWindowReport {
    pub window_index: usize,
    pub start_sec: f32,
    pub end_sec: f32,
    pub report: WatermarkDetectionReport,
}

#[derive(Debug, Clone)]
pub struct WindowedWatermarkReport {
    pub windows: Vec<WatermarkWindowReport>,
    pub all_windows_detected: bool,
    pub any_window_detected: bool,
    pub min_matching_bits: usize,
    pub mean_matching_bits: f32,
}

/// Architecture v3.0 16 kHz Residual Watermarking:
/// 1. Flushed band-limited downsample 48 kHz -> 16 kHz
/// 2. Run MIT Meta AudioSeal `generator.onnx` across successive 30 s windows
/// 3. Flushed upsample 16 kHz -> 48 kHz trimmed to the exact authoritative `audio_48k.len()`
///    (preserves 8–24 kHz studio air/sibilance AND final tail samples across mod-3 lengths!)
/// 4. Explicitly `drop()`s the ONNX session before returning.
pub fn apply_residual_watermark_48k(
    env: &Environment,
    models_dir: &Path,
    audio_48k: &[f32],
) -> Result<Vec<f32>, AudioSealError> {
    if audio_48k.is_empty() {
        return Ok(Vec::new());
    }
    let gen_path = audioseal_dir(models_dir).join("generator.onnx");
    if !gen_path.exists() {
        return Err(AudioSealError::ModelMissing(
            gen_path.to_string_lossy().to_string(),
        ));
    }

    let audio_16k = resample_mono_exact(audio_48k, CANONICAL_SAMPLE_RATE, ASR_SAMPLE_RATE, None)
        .map_err(AudioSealError::Resample)?;
    let mut session = Session::builder(env)
        .map_err(|e| AudioSealError::Ort(e.to_string()))?
        .with_intra_threads(4)
        .map_err(|e| AudioSealError::Ort(e.to_string()))?
        .commit_from_file(&gen_path)
        .map_err(|e| AudioSealError::Ort(e.to_string()))?;

    let mut watermark_16k = Vec::with_capacity(audio_16k.len());

    for chunk in audio_16k.chunks(AUDIOSEAL_CHUNK_16K) {
        let n = chunk.len();
        let audio_t = Tensor::from_array((vec![1_i64, 1, n as i64], chunk.to_vec()))
            .map_err(|e| AudioSealError::Ort(e.to_string()))?;
        let msg_t = Tensor::from_array((vec![1_i64, 16], ACCENTFLOW_WATERMARK_BITS.to_vec()))
            .map_err(|e| AudioSealError::Ort(e.to_string()))?;

        let outputs = session
            .run(ort::inputs![
                "audio" => audio_t,
                "message" => msg_t,
            ])
            .map_err(|e| AudioSealError::Ort(e.to_string()))?;

        let (_, wm_data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| AudioSealError::Ort(e.to_string()))?;
        let take = n.min(wm_data.len());
        watermark_16k.extend_from_slice(&wm_data[..take]);
    }

    drop(session);

    // Pass authoritative host length `Some(audio_48k.len())` so mod-3 rounding cannot drop/add samples
    let watermark_48k = resample_mono_exact(
        &watermark_16k,
        ASR_SAMPLE_RATE,
        CANONICAL_SAMPLE_RATE,
        Some(audio_48k.len()),
    )
    .map_err(AudioSealError::Resample)?;

    let mut out = Vec::with_capacity(audio_48k.len());
    for (i, &s) in audio_48k.iter().enumerate() {
        let delta = watermark_48k.get(i).copied().unwrap_or(0.0);
        let sum = s + if delta.is_finite() { delta } else { 0.0 };
        out.push(sum.clamp(-0.99, 0.99));
    }

    Ok(out)
}

/// Runs MIT Meta AudioSeal `detector.onnx` across EVERY successive 30 s window of 48 kHz audio
/// so long files (> 30 s) and partially-watermarked files are accurately audited throughout.
pub fn detect_watermark_windowed_48k(
    env: &Environment,
    models_dir: &Path,
    audio_48k: &[f32],
) -> Result<WindowedWatermarkReport, AudioSealError> {
    if audio_48k.is_empty() {
        return Ok(WindowedWatermarkReport {
            windows: Vec::new(),
            all_windows_detected: false,
            any_window_detected: false,
            min_matching_bits: 0,
            mean_matching_bits: 0.0,
        });
    }
    let det_path = audioseal_dir(models_dir).join("detector.onnx");
    if !det_path.exists() {
        return Err(AudioSealError::ModelMissing(
            det_path.to_string_lossy().to_string(),
        ));
    }

    let audio_16k = resample_mono_exact(audio_48k, CANONICAL_SAMPLE_RATE, ASR_SAMPLE_RATE, None)
        .map_err(AudioSealError::Resample)?;
    let mut session = Session::builder(env)
        .map_err(|e| AudioSealError::Ort(e.to_string()))?
        .with_intra_threads(4)
        .map_err(|e| AudioSealError::Ort(e.to_string()))?
        .commit_from_file(&det_path)
        .map_err(|e| AudioSealError::Ort(e.to_string()))?;

    let mut windows = Vec::new();
    let mut offset = 0usize;
    let mut idx = 0usize;
    while offset < audio_16k.len() {
        let end = (offset + AUDIOSEAL_CHUNK_16K).min(audio_16k.len());
        let slice = &audio_16k[offset..end];
        let rep = detect_slice_16k(&mut session, slice)?;
        windows.push(WatermarkWindowReport {
            window_index: idx,
            start_sec: offset as f32 / ASR_SAMPLE_RATE as f32,
            end_sec: end as f32 / ASR_SAMPLE_RATE as f32,
            report: rep,
        });
        offset = end;
        idx += 1;
    }

    drop(session);

    let summary = summarize_window_reports(windows);
    Ok(summary)
}

/// Convenience wrapper that returns the aggregate/first-window report while ensuring full-file
/// `all_windows_detected` semantics (`detected` is true ONLY if every window detects the mark).
pub fn detect_watermark_48k(
    env: &Environment,
    models_dir: &Path,
    audio_48k: &[f32],
) -> Result<WatermarkDetectionReport, AudioSealError> {
    let windowed = detect_watermark_windowed_48k(env, models_dir, audio_48k)?;
    if windowed.windows.is_empty() {
        return Ok(WatermarkDetectionReport {
            mean_probability: 0.0,
            frames_over_half_ratio: 0.0,
            detected: false,
            recovered_bits: [0; 16],
            matching_bits: 0,
        });
    }
    let count = windowed.windows.len() as f32;
    let mean_probability = windowed
        .windows
        .iter()
        .map(|w| w.report.mean_probability)
        .sum::<f32>()
        / count;
    let frames_over_half_ratio = windowed
        .windows
        .iter()
        .map(|w| w.report.frames_over_half_ratio)
        .sum::<f32>()
        / count;
    let worst = windowed
        .windows
        .iter()
        .min_by_key(|w| w.report.matching_bits)
        .unwrap();

    Ok(WatermarkDetectionReport {
        mean_probability,
        frames_over_half_ratio,
        detected: windowed.all_windows_detected,
        recovered_bits: worst.report.recovered_bits,
        matching_bits: windowed.min_matching_bits,
    })
}

fn detect_slice_16k(
    session: &mut Session,
    slice_16k: &[f32],
) -> Result<WatermarkDetectionReport, AudioSealError> {
    let n = slice_16k.len();
    let audio_t = Tensor::from_array((vec![1_i64, 1, n as i64], slice_16k.to_vec()))
        .map_err(|e| AudioSealError::Ort(e.to_string()))?;

    let outputs = session
        .run(ort::inputs!["audio" => audio_t])
        .map_err(|e| AudioSealError::Ort(e.to_string()))?;

    let (_, prob_data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| AudioSealError::Ort(e.to_string()))?;
    let (_, bits_data) = outputs[1]
        .try_extract_tensor::<f32>()
        .map_err(|e| AudioSealError::Ort(e.to_string()))?;

    let total_frames = prob_data.len().max(1);
    let mean_probability = prob_data.iter().copied().sum::<f32>() / total_frames as f32;
    let over_half = prob_data.iter().filter(|&&p| p > 0.5).count();
    let frames_over_half_ratio = over_half as f32 / total_frames as f32;

    let mut recovered_bits = [0_i64; 16];
    let mut matching_bits = 0usize;
    for i in 0..16 {
        let bit = if bits_data.get(i).copied().unwrap_or(0.0) > 0.5 {
            1
        } else {
            0
        };
        recovered_bits[i] = bit;
        if bit == ACCENTFLOW_WATERMARK_BITS[i] {
            matching_bits += 1;
        }
    }

    Ok(WatermarkDetectionReport {
        mean_probability,
        frames_over_half_ratio,
        detected: frames_over_half_ratio > 0.5,
        recovered_bits,
        matching_bits,
    })
}

pub fn summarize_window_reports(windows: Vec<WatermarkWindowReport>) -> WindowedWatermarkReport {
    if windows.is_empty() {
        return WindowedWatermarkReport {
            windows,
            all_windows_detected: false,
            any_window_detected: false,
            min_matching_bits: 0,
            mean_matching_bits: 0.0,
        };
    }
    let all_windows_detected = windows.iter().all(|w| w.report.detected);
    let any_window_detected = windows.iter().any(|w| w.report.detected);
    let min_matching_bits = windows
        .iter()
        .map(|w| w.report.matching_bits)
        .min()
        .unwrap_or(0);
    let mean_matching_bits = windows
        .iter()
        .map(|w| w.report.matching_bits as f32)
        .sum::<f32>()
        / windows.len() as f32;
    WindowedWatermarkReport {
        windows,
        all_windows_detected,
        any_window_detected,
        min_matching_bits,
        mean_matching_bits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partially_watermarked_file_is_not_reported_as_verified_throughout() {
        let w0 = WatermarkWindowReport {
            window_index: 0,
            start_sec: 0.0,
            end_sec: 30.0,
            report: WatermarkDetectionReport {
                mean_probability: 0.99,
                frames_over_half_ratio: 1.0,
                detected: true,
                recovered_bits: ACCENTFLOW_WATERMARK_BITS,
                matching_bits: 16,
            },
        };
        let w1 = WatermarkWindowReport {
            window_index: 1,
            start_sec: 30.0,
            end_sec: 60.0,
            report: WatermarkDetectionReport {
                mean_probability: 0.02,
                frames_over_half_ratio: 0.0,
                detected: false,
                recovered_bits: [0; 16],
                matching_bits: 7,
            },
        };
        let summary = summarize_window_reports(vec![w0, w1]);
        assert!(summary.any_window_detected);
        assert!(
            !summary.all_windows_detected,
            "Marked first window followed by unmarked window must NOT verify as watermarked throughout!"
        );
        assert_eq!(summary.min_matching_bits, 7);
    }
}
