use std::path::Path;

use accentflow_protocol::CANONICAL_SAMPLE_RATE;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use thiserror::Error;

use crate::media::load_media_as_44k_stereo;
use crate::models::htdemucs_model_path;

/// StemSplitio/htdemucs-ft-vocals-onnx fixed segment contract (7.8 s @ 44.1 kHz = 343,980 samples).
const DEMUCS_SR: u32 = 44_100;
const DEMUCS_SEGMENT_SAMPLES: usize = 343_980;
const VOCALS_SOURCE_INDEX: usize = 3; // ["drums", "bass", "other", "vocals"]

#[derive(Debug, Error)]
pub enum HtDemucsError {
    #[error("HTDemucs vocals ONNX not installed at {0}")]
    ModelMissing(String),
    #[error("Media decode error: {0}")]
    Media(#[from] crate::media::MediaError),
    #[error("Resampling error: {0}")]
    Resample(String),
    #[error("HTDemucs ONNX error: {0}")]
    Ort(String),
}

/// Opt-in MIT HTDemucs v4 Vocals Specialist separator (`StemSplitio/htdemucs-ft-vocals-onnx`).
/// Runs 7.8 s overlap-add (25% linear fade) on CPU, computes `accompaniment = mix - vocals`,
/// resamples accompaniment cleanly to 48 kHz mono, and **strictly `drop()`s** the session
/// before returning so peak RAM is reclaimed before Parakeet/Pocket TTS load!
pub fn extract_accompaniment_48k<F>(
    env: &Environment,
    models_dir: &Path,
    media_path: &Path,
    mut on_chunk: F,
) -> Result<Vec<f32>, HtDemucsError>
where
    F: FnMut(usize, usize),
{
    let model_path = htdemucs_model_path(models_dir);
    if !model_path.exists() {
        return Err(HtDemucsError::ModelMissing(
            model_path.to_string_lossy().to_string(),
        ));
    }

    let [mix_l, mix_r] = load_media_as_44k_stereo(media_path)?;
    let total_len = mix_l.len();
    if total_len == 0 {
        return Ok(Vec::new());
    }

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 6))
        .unwrap_or(4);

    let mut session = Session::builder(env)
        .map_err(|e| HtDemucsError::Ort(e.to_string()))?
        .with_intra_threads(threads)
        .map_err(|e| HtDemucsError::Ort(e.to_string()))?
        .commit_from_file(&model_path)
        .map_err(|e| HtDemucsError::Ort(e.to_string()))?;

    let overlap = DEMUCS_SEGMENT_SAMPLES / 4;
    let stride = DEMUCS_SEGMENT_SAMPLES - overlap;
    let n_chunks = ((total_len + stride - 1) / stride).max(1);
    let window = make_transition_window(DEMUCS_SEGMENT_SAMPLES, overlap);

    let mut voc_l = vec![0.0_f32; total_len];
    let mut voc_r = vec![0.0_f32; total_len];
    let mut weight = vec![0.0_f32; total_len];

    for chunk_idx in 0..n_chunks {
        on_chunk(chunk_idx + 1, n_chunks);
        let start = chunk_idx * stride;
        let end = (start + DEMUCS_SEGMENT_SAMPLES).min(total_len);
        let chunk_len = end - start;

        let mut input_flat = vec![0.0_f32; 2 * DEMUCS_SEGMENT_SAMPLES];
        input_flat[..chunk_len].copy_from_slice(&mix_l[start..end]);
        input_flat[DEMUCS_SEGMENT_SAMPLES..DEMUCS_SEGMENT_SAMPLES + chunk_len]
            .copy_from_slice(&mix_r[start..end]);

        let mix_t = Tensor::from_array((
            vec![1_i64, 2, DEMUCS_SEGMENT_SAMPLES as i64],
            input_flat,
        ))
        .map_err(|e| HtDemucsError::Ort(e.to_string()))?;

        let outputs = session
            .run(ort::inputs!["mix" => mix_t])
            .map_err(|e| HtDemucsError::Ort(e.to_string()))?;

        // Output shape: [1, 4, 2, 343980]
        let (_, stems) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| HtDemucsError::Ort(e.to_string()))?;

        let voc_base = VOCALS_SOURCE_INDEX * 2 * DEMUCS_SEGMENT_SAMPLES;
        let voc_l_slice = &stems[voc_base..voc_base + chunk_len];
        let voc_r_slice =
            &stems[voc_base + DEMUCS_SEGMENT_SAMPLES..voc_base + DEMUCS_SEGMENT_SAMPLES + chunk_len];

        for i in 0..chunk_len {
            let w = window[i];
            voc_l[start + i] += voc_l_slice[i] * w;
            voc_r[start + i] += voc_r_slice[i] * w;
            weight[start + i] += w;
        }
    }

    // Strict sequential lifecycle: drop HTDemucs session (~3.5-5 GB peak) immediately!
    drop(session);

    // Accompaniment = original_mix - vocals (downmixed cleanly to mono 44.1 kHz)
    let mut accomp_44k = Vec::with_capacity(total_len);
    for i in 0..total_len {
        let w = weight[i].max(1e-8);
        let acc_l = mix_l[i] - (voc_l[i] / w);
        let acc_r = mix_r[i] - (voc_r[i] / w);
        accomp_44k.push(((acc_l + acc_r) * 0.5).clamp(-1.0, 1.0));
    }

    resample_44k_to_48k(&accomp_44k)
}

fn make_transition_window(len: usize, transition: usize) -> Vec<f32> {
    let mut w = vec![1.0_f32; len];
    let t = transition.min(len / 2).max(1);
    for i in 0..t {
        let ramp = i as f32 / t as f32;
        w[i] = ramp;
        w[len - 1 - i] = ramp;
    }
    w
}

fn resample_44k_to_48k(input: &[f32]) -> Result<Vec<f32>, HtDemucsError> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let chunk_size = 1024usize;
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.94,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };
    let ratio = CANONICAL_SAMPLE_RATE as f64 / DEMUCS_SR as f64;
    let mut resampler = SincFixedIn::<f32>::new(ratio, 1.05, params, chunk_size, 1)
        .map_err(|e| HtDemucsError::Resample(e.to_string()))?;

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
            .map_err(|e| HtDemucsError::Resample(e.to_string()))?;
        if let Some(ch0) = res.first() {
            out.extend_from_slice(ch0);
        }
        pos += chunk_size;
    }
    let expected = ((input.len() as f64 * ratio).round() as usize).min(out.len());
    out.truncate(expected);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transition_window_fades_cleanly_at_edges() {
        let w = make_transition_window(100, 25);
        assert_eq!(w[0], 0.0);
        assert_eq!(w[50], 1.0);
        assert_eq!(w[99], 0.0);
    }
}
