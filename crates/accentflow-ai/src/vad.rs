use std::path::Path;

use ndarray::{Array1, Array2, Array3};
use ort::session::Session;
use ort::value::TensorRef;
use ort::environment::Environment;
use thiserror::Error;

use crate::media::ASR_SAMPLE_RATE;

/// Silero VAD v5 requires 512 new samples + 64 rolling context samples = 576 @ 16 kHz.
const VAD_WINDOW_SAMPLES: usize = 512;
const VAD_CONTEXT_SAMPLES: usize = 64;
const VAD_TOTAL_INPUT: usize = VAD_WINDOW_SAMPLES + VAD_CONTEXT_SAMPLES;

/// Architecture v3.0 mandatory cap: <= 20 s per chunk prevents FastConformer O(N^2) OOM
/// and multi-minute Parakeet INT8 alignment drift.
pub const MAX_CHUNK_SECS: f32 = 20.0;
const SPEECH_THRESHOLD: f32 = 0.45;
const MIN_SPEECH_MS: f32 = 220.0;
const MIN_SILENCE_MS: f32 = 320.0;
const SPEECH_PAD_MS: f32 = 120.0;

#[derive(Debug, Error)]
pub enum VadError {
    #[error("Silero VAD ONNX error: {0}")]
    Ort(String),
}

#[derive(Debug, Clone)]
pub struct SpeechChunk {
    pub start_sample: usize,
    pub end_sample: usize,
    pub start_sec: f32,
    pub end_sec: f32,
}

/// Runs Silero VAD v5 over 16 kHz mono audio and segments it into natural-pause chunks
/// strictly capped at `<= 20.0 s` before dropping the VAD session from RAM.
pub fn segment_speech_chunks(
    env: &Environment,
    vad_model_path: &Path,
    samples_16k: &[f32],
) -> Result<Vec<SpeechChunk>, VadError> {
    if samples_16k.is_empty() {
        return Ok(Vec::new());
    }

    let mut session = Session::builder(env)
        .map_err(|e| VadError::Ort(e.to_string()))?
        .with_intra_threads(2)
        .map_err(|e| VadError::Ort(e.to_string()))?
        .commit_from_file(vad_model_path)
        .map_err(|e| VadError::Ort(e.to_string()))?;

    let num_frames = (samples_16k.len() + VAD_WINDOW_SAMPLES - 1) / VAD_WINDOW_SAMPLES;
    let mut probs = Vec::with_capacity(num_frames);

    let mut context = [0.0_f32; VAD_CONTEXT_SAMPLES];
    let mut state = Array3::<f32>::zeros((2, 1, 128));
    let sr_arr = Array1::<i64>::from_vec(vec![ASR_SAMPLE_RATE as i64]);
    let mut input_buf = Array2::<f32>::zeros((1, VAD_TOTAL_INPUT));

    for frame_idx in 0..num_frames {
        let start = frame_idx * VAD_WINDOW_SAMPLES;
        let end = (start + VAD_WINDOW_SAMPLES).min(samples_16k.len());

        // Populate [64 context | 512 new samples]
        for i in 0..VAD_CONTEXT_SAMPLES {
            input_buf[[0, i]] = context[i];
        }
        for i in 0..VAD_WINDOW_SAMPLES {
            let s = if start + i < end {
                samples_16k[start + i]
            } else {
                0.0
            };
            input_buf[[0, VAD_CONTEXT_SAMPLES + i]] = s;
        }
        // Save last 64 samples of this frame as next frame's rolling context
        for i in 0..VAD_CONTEXT_SAMPLES {
            context[i] = input_buf[[0, VAD_TOTAL_INPUT - VAD_CONTEXT_SAMPLES + i]];
        }

        let in_tensor = TensorRef::from_array_view(input_buf.view())
            .map_err(|e| VadError::Ort(e.to_string()))?;
        let state_tensor = TensorRef::from_array_view(state.view())
            .map_err(|e| VadError::Ort(e.to_string()))?;
        let sr_tensor = TensorRef::from_array_view(sr_arr.view())
            .map_err(|e| VadError::Ort(e.to_string()))?;

        let outputs = session
            .run(ort::inputs![
                "input" => in_tensor,
                "state" => state_tensor,
                "sr" => sr_tensor
            ])
            .map_err(|e| VadError::Ort(e.to_string()))?;

        let (_out_shape, out_data) = outputs["output"]
            .try_extract_tensor::<f32>()
            .map_err(|e| VadError::Ort(e.to_string()))?;
        let prob = out_data.first().copied().unwrap_or(0.0);
        probs.push(prob);

        let (_st_shape, st_data) = outputs["stateN"]
            .try_extract_tensor::<f32>()
            .map_err(|e| VadError::Ort(e.to_string()))?;
        if st_data.len() == 2 * 128 {
            state.as_slice_mut().unwrap().copy_from_slice(st_data);
        }
    }

    // Explicitly drop Silero VAD session before Parakeet loads (strict sequential memory budget)
    drop(session);

    Ok(build_chunks_from_probs(&probs, samples_16k.len()))
}

pub fn build_chunks_from_probs(probs: &[f32], total_samples: usize) -> Vec<SpeechChunk> {
    if probs.is_empty() || total_samples == 0 {
        return Vec::new();
    }

    let frame_ms = (VAD_WINDOW_SAMPLES as f32 / ASR_SAMPLE_RATE as f32) * 1000.0; // 32 ms
    let min_speech_frames = (MIN_SPEECH_MS / frame_ms).ceil() as usize;
    let min_silence_frames = (MIN_SILENCE_MS / frame_ms).ceil() as usize;
    let pad_samples = ((SPEECH_PAD_MS / 1000.0) * ASR_SAMPLE_RATE as f32) as usize;
    let max_chunk_samples = (MAX_CHUNK_SECS * ASR_SAMPLE_RATE as f32).round() as usize;
    let max_chunk_frames = ((MAX_CHUNK_SECS * 1000.0) / frame_ms).floor() as usize;
    // Reserve space for both leading and trailing speech pads so post-padding chunks NEVER exceed MAX_CHUNK_SECS!
    let pad_frames = (pad_samples + VAD_WINDOW_SAMPLES - 1) / VAD_WINDOW_SAMPLES;
    let max_raw_frames = max_chunk_frames.saturating_sub(pad_frames * 2).max(1);

    // 1. Collect raw speech intervals
    let mut raw_ranges: Vec<(usize, usize)> = Vec::new();
    let mut in_speech = false;
    let mut start_frame = 0usize;
    let mut silence_run = 0usize;

    for (i, &p) in probs.iter().enumerate() {
        if p >= SPEECH_THRESHOLD {
            if !in_speech {
                in_speech = true;
                start_frame = i;
            }
            silence_run = 0;
        } else if in_speech {
            silence_run += 1;
            if silence_run >= min_silence_frames {
                let end_frame = i + 1 - silence_run;
                if end_frame > start_frame && (end_frame - start_frame) >= min_speech_frames {
                    raw_ranges.push((start_frame, end_frame));
                }
                in_speech = false;
                silence_run = 0;
            }
        }
    }
    if in_speech {
        let end_frame = probs.len().saturating_sub(silence_run);
        if end_frame > start_frame && (end_frame - start_frame) >= min_speech_frames {
            raw_ranges.push((start_frame, end_frame));
        }
    }

    // If VAD found zero segments (e.g., quiet mic or synthetic audio), fall back to fixed <=20s slices
    if raw_ranges.is_empty() {
        let mut fallback = Vec::new();
        let max_samps = (MAX_CHUNK_SECS * ASR_SAMPLE_RATE as f32) as usize;
        let mut s = 0;
        while s < total_samples {
            let e = (s + max_samps).min(total_samples);
            fallback.push(SpeechChunk {
                start_sample: s,
                end_sample: e,
                start_sec: s as f32 / ASR_SAMPLE_RATE as f32,
                end_sec: e as f32 / ASR_SAMPLE_RATE as f32,
            });
            s = e;
        }
        return fallback;
    }

    // 2. Enforce strict <= 20.000 s post-padding cap by splitting long nonstop speech at lowest-VAD valley
    let mut bounded_ranges: Vec<(usize, usize)> = Vec::new();
    for (mut s, e) in raw_ranges {
        while e - s > max_raw_frames {
            let search_start = s + (max_raw_frames * 2 / 3);
            let search_end = (s + max_raw_frames).min(e);
            let mut best_split = search_end;
            let mut best_prob = f32::MAX;
            for idx in search_start..search_end {
                if probs[idx] < best_prob {
                    best_prob = probs[idx];
                    best_split = idx;
                }
            }
            if best_split <= s {
                best_split = (s + max_raw_frames).min(e);
            }
            bounded_ranges.push((s, best_split));
            s = best_split;
        }
        if e > s {
            bounded_ranges.push((s, e));
        }
    }

    // 3. Convert frame ranges to padded sample ranges without overlapping neighbors or exceeding max_chunk_samples
    let mut chunks = Vec::with_capacity(bounded_ranges.len());
    for (idx, (sf, ef)) in bounded_ranges.iter().enumerate() {
        let raw_s = sf * VAD_WINDOW_SAMPLES;
        let raw_e = (ef * VAD_WINDOW_SAMPLES).min(total_samples);

        let prev_end = if idx > 0 {
            chunks.last().map(|c: &SpeechChunk| c.end_sample).unwrap_or(0)
        } else {
            0
        };
        let next_start = if idx + 1 < bounded_ranges.len() {
            bounded_ranges[idx + 1].0 * VAD_WINDOW_SAMPLES
        } else {
            total_samples
        };

        let padded_s = raw_s.saturating_sub(pad_samples).max(prev_end);
        let padded_e = (raw_e + pad_samples)
            .min(total_samples)
            .min(next_start)
            .min(padded_s.saturating_add(max_chunk_samples));
        if padded_e > padded_s {
            chunks.push(SpeechChunk {
                start_sample: padded_s,
                end_sample: padded_e,
                start_sec: padded_s as f32 / ASR_SAMPLE_RATE as f32,
                end_sec: padded_e as f32 / ASR_SAMPLE_RATE as f32,
            });
        }
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_nonstop_speech_strictly_under_20s_cap_including_padding() {
        // 45 seconds of continuous speech @ 32 ms/frame = 1,406 frames
        let mut probs = vec![0.95_f32; 1406];
        probs[500] = 0.25;
        probs[1030] = 0.20;
        let total_samples = 1406 * VAD_WINDOW_SAMPLES;
        let chunks = build_chunks_from_probs(&probs, total_samples);
        assert!(chunks.len() >= 3);
        let max_samples = (MAX_CHUNK_SECS * ASR_SAMPLE_RATE as f32).round() as usize;
        for c in &chunks {
            assert!(
                c.end_sample - c.start_sample <= max_samples,
                "chunk exceeded strict 20.000s cap: {} samples ({}s)",
                c.end_sample - c.start_sample,
                c.end_sec - c.start_sec
            );
        }

        // Exact 625-frame speech span with padding (Codex Round 3 Probe B) must also stay <= 20.000s
        let mut cap_probs = vec![0.0_f32; 650];
        cap_probs[12..637].fill(0.95);
        let cap_chunks = build_chunks_from_probs(&cap_probs, 650 * VAD_WINDOW_SAMPLES);
        assert!(!cap_chunks.is_empty());
        for c in &cap_chunks {
            assert!(
                c.end_sample - c.start_sample <= max_samples,
                "625-frame padded span exceeded 20.000s cap: {}s",
                c.end_sec - c.start_sec
            );
        }
    }
}
