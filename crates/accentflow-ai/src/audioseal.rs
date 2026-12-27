use std::path::Path;

use accentflow_protocol::CANONICAL_SAMPLE_RATE;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use thiserror::Error;

use crate::media::ASR_SAMPLE_RATE;
use crate::models::audioseal_dir;

/// AccentFlow's public 16-bit provenance watermark signature (`0xACC5` = 1010_1100_1100_0101).
pub const ACCENTFLOW_WATERMARK_BITS: [i64; 16] = [
    1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1,
];

/// Max chunk size fed into AudioSeal generator at 16 kHz (30 s = 480,000 samples, stride 320).
const AUDIOSEAL_CHUNK_16K: usize = 480_000;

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

/// Architecture v3.0 16 kHz Residual Watermarking:
/// 1. Band-limited downsample 48 kHz -> 16 kHz (exact 3:1)
/// 2. Run MIT Meta AudioSeal `generator.onnx` (outputs ONLY the imperceptible residual watermark!)
/// 3. Exact 3x integer upsample 16 kHz -> 48 kHz and sum onto full-bandwidth 48 kHz audio
///    -> preserves 8–24 kHz studio air/sibilance 100% untouched!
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

    let audio_16k = resample_mono(audio_48k, CANONICAL_SAMPLE_RATE, ASR_SAMPLE_RATE)?;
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
        // Generator pads to stride 320; keep first `n` samples matching chunk length
        let take = n.min(wm_data.len());
        watermark_16k.extend_from_slice(&wm_data[..take]);
    }

    // Strict sequential lifecycle: drop AudioSeal session immediately
    drop(session);

    let watermark_48k = resample_mono(&watermark_16k, ASR_SAMPLE_RATE, CANONICAL_SAMPLE_RATE)?;
    let mut out = Vec::with_capacity(audio_48k.len());
    for (i, &s) in audio_48k.iter().enumerate() {
        let delta = watermark_48k.get(i).copied().unwrap_or(0.0);
        let sum = s + if delta.is_finite() { delta } else { 0.0 };
        out.push(sum.clamp(-0.99, 0.99));
    }

    Ok(out)
}

/// Runs MIT Meta AudioSeal `detector.onnx` on 48 kHz audio (downsampled to 16 kHz)
/// to verify QA Gate #4: high detector recall & 16-bit signature recovery post-residual summation.
pub fn detect_watermark_48k(
    env: &Environment,
    models_dir: &Path,
    audio_48k: &[f32],
) -> Result<WatermarkDetectionReport, AudioSealError> {
    let det_path = audioseal_dir(models_dir).join("detector.onnx");
    if !det_path.exists() {
        return Err(AudioSealError::ModelMissing(
            det_path.to_string_lossy().to_string(),
        ));
    }

    let audio_16k = resample_mono(audio_48k, CANONICAL_SAMPLE_RATE, ASR_SAMPLE_RATE)?;
    let mut session = Session::builder(env)
        .map_err(|e| AudioSealError::Ort(e.to_string()))?
        .with_intra_threads(4)
        .map_err(|e| AudioSealError::Ort(e.to_string()))?
        .commit_from_file(&det_path)
        .map_err(|e| AudioSealError::Ort(e.to_string()))?;

    let n = audio_16k.len().min(AUDIOSEAL_CHUNK_16K);
    let audio_t = Tensor::from_array((vec![1_i64, 1, n as i64], audio_16k[..n].to_vec()))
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

    drop(outputs);
    drop(session);

    Ok(WatermarkDetectionReport {
        mean_probability,
        frames_over_half_ratio,
        detected: frames_over_half_ratio > 0.5,
        recovered_bits,
        matching_bits,
    })
}

fn resample_mono(input: &[f32], from_sr: u32, to_sr: u32) -> Result<Vec<f32>, AudioSealError> {
    if from_sr == to_sr || input.is_empty() {
        return Ok(input.to_vec());
    }
    let chunk_size = 1024usize;
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.94,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };
    let ratio = to_sr as f64 / from_sr as f64;
    let mut resampler = SincFixedIn::<f32>::new(ratio, 1.05, params, chunk_size, 1)
        .map_err(|e| AudioSealError::Resample(e.to_string()))?;

    let mut out = Vec::with_capacity(((input.len() as f64 * ratio) as usize) + 1024);
    let mut buf = vec![vec![0.0_f32; chunk_size]];
    let mut pos = 0usize;
    while pos < input.len() {
        let end = (pos + chunk_size).min(input.len());
        let len = end - pos;
        buf[0][..len].copy_from_slice(&input[pos..end]);
        if len < chunk_size {
            buf[0][len..].fill(0.0);
        }
        let res = resampler
            .process(&buf, None)
            .map_err(|e| AudioSealError::Resample(e.to_string()))?;
        if let Some(ch0) = res.first() {
            out.extend_from_slice(ch0);
        }
        pos += chunk_size;
    }
    let expected = ((input.len() as f64 * ratio).round() as usize).min(out.len());
    out.truncate(expected);
    Ok(out)
}
