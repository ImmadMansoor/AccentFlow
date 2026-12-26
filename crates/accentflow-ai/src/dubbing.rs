use std::path::Path;
use std::process::Command;

use accentflow_protocol::{
    DubExportFormat, DubbedSegmentReport, CANONICAL_SAMPLE_RATE,
};
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use thiserror::Error;
use timestretch::{render, Backend, Parameters, SessionConfig, TempoRate};

use crate::pocket_tts::POCKET_TTS_SAMPLE_RATE;

/// Architecture v3.0 hard ceiling for bounded speech time-stretching (avoids chipmunk speedup).
pub const MAX_BOUNDED_STRETCH: f64 = 1.25;

#[derive(Debug, Error)]
pub enum DubbingError {
    #[error("Resampling error: {0}")]
    Resample(String),
    #[error("Time-stretch error: {0}")]
    Stretch(String),
    #[error("Export I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("WAV encode error: {0}")]
    Wav(#[from] hound::Error),
    #[error("FLAC encode error: {0}")]
    Flac(String),
    #[error("External FFmpeg error: {0}")]
    Ffmpeg(String),
}

pub struct RawSynthesizedSegment {
    pub id: usize,
    pub target_start_sec: f32,
    pub target_end_sec: f32,
    pub normalized_text: String,
    pub pcm_24k: Vec<f32>,
}

/// Exact 2x integer upsample from Pocket TTS 24 kHz -> canonical Studio 48 kHz via band-limited Sinc.
pub fn upsample_24k_to_48k(input_24k: &[f32]) -> Result<Vec<f32>, DubbingError> {
    if input_24k.is_empty() {
        return Ok(Vec::new());
    }
    let chunk_size = 512usize;
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.94,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };
    let ratio = CANONICAL_SAMPLE_RATE as f64 / POCKET_TTS_SAMPLE_RATE as f64; // exact 2.0
    let mut resampler = SincFixedIn::<f32>::new(ratio, 1.05, params, chunk_size, 1)
        .map_err(|e| DubbingError::Resample(e.to_string()))?;

    let mut out = Vec::with_capacity(input_24k.len() * 2 + 1024);
    let mut buf = vec![vec![0.0_f32; chunk_size]];
    let mut pos = 0usize;

    while pos < input_24k.len() {
        let end = (pos + chunk_size).min(input_24k.len());
        let len = end - pos;
        buf[0][..len].copy_from_slice(&input_24k[pos..end]);
        if len < chunk_size {
            buf[0][len..].fill(0.0);
        }
        let res = resampler
            .process(&buf, None)
            .map_err(|e| DubbingError::Resample(e.to_string()))?;
        if let Some(ch0) = res.first() {
            out.extend_from_slice(ch0);
        }
        pos += chunk_size;
    }

    out.truncate((input_24k.len() * 2).min(out.len()));
    Ok(out)
}

/// Pitch-preserving speedup via pure-Rust `timestretch` (MIT), strictly bounded to `<= 1.25x`.
pub fn time_fit_segment_48k(samples_48k: &[f32], tempo_rate: f64) -> Result<Vec<f32>, DubbingError> {
    if samples_48k.is_empty() || (tempo_rate - 1.0).abs() < 0.02 {
        return Ok(samples_48k.to_vec());
    }
    let clamped = tempo_rate.clamp(0.85, MAX_BOUNDED_STRETCH);
    let rate = TempoRate::new(clamped).map_err(|e| DubbingError::Stretch(e.to_string()))?;
    let config = SessionConfig {
        channels: 1,
        backend: Backend::Portable,
        parameters: Parameters::keylock(rate),
        ..SessionConfig::default()
    };
    let rendered = render(samples_48k, config).map_err(|e| DubbingError::Stretch(e.to_string()))?;
    Ok(rendered.samples)
}

/// Architecture v3.0 3-Stage Deterministic Isochronous Timeline Aligner:
/// - Stage 1: Anchor at `target_start_sec` and absorb overflow into adjacent inter-segment silence first.
/// - Stage 2: If audio still overflows the slot before the next segment, apply bounded `<= 1.25x` pitch-preserving stretch.
/// - Stage 3: If even `1.25x` overflows, place sequentially without collision (zero overlap!) and flag `overflow_conflict = true`.
pub fn assemble_aligned_timeline_48k(
    segments: &[RawSynthesizedSegment],
    min_total_duration_sec: f32,
) -> Result<(Vec<f32>, Vec<DubbedSegmentReport>), DubbingError> {
    let sr = CANONICAL_SAMPLE_RATE as f32;
    let mut reports = Vec::with_capacity(segments.len());
    let mut placed: Vec<(usize, Vec<f32>)> = Vec::with_capacity(segments.len());

    let mut cursor_sample: usize = 0;

    for (idx, seg) in segments.iter().enumerate() {
        let mut pcm_48k = upsample_24k_to_48k(&seg.pcm_24k)?;
        let raw_tts_sec = pcm_48k.len() as f32 / sr;

        // Desired start is the original Parakeet segment timestamp, never colliding with previous segment
        let target_start_sample = (seg.target_start_sec.max(0.0) * sr).round() as usize;
        let actual_start_sample = target_start_sample.max(cursor_sample);
        let actual_start_sec = actual_start_sample as f32 / sr;

        // Stage 1: Available slot includes inter-segment silence up to next segment's start (minus 40 ms breath guard)
        let available_sec = if idx + 1 < segments.len() {
            let next_start = segments[idx + 1].target_start_sec;
            (next_start - actual_start_sec - 0.04).max(0.25)
        } else {
            f32::INFINITY
        };

        let mut stretch_ratio = 1.0_f32;
        let mut overflow_conflict = false;

        // Stage 2: Bounded <= 1.25x stretch only if TTS exceeds available slot (including absorbed silence)
        if raw_tts_sec > available_sec && available_sec.is_finite() {
            let needed = (raw_tts_sec / available_sec) as f64;
            if needed <= MAX_BOUNDED_STRETCH {
                pcm_48k = time_fit_segment_48k(&pcm_48k, needed)?;
                stretch_ratio = needed as f32;
            } else {
                // Stage 3: Cap stretch at 1.25x, prevent overlap, and flag conflict for user review
                pcm_48k = time_fit_segment_48k(&pcm_48k, MAX_BOUNDED_STRETCH)?;
                stretch_ratio = MAX_BOUNDED_STRETCH as f32;
                overflow_conflict = true;
            }
        }

        let end_sample = actual_start_sample + pcm_48k.len();
        cursor_sample = end_sample + ((0.03 * sr) as usize); // 30 ms clean separation

        reports.push(DubbedSegmentReport {
            id: seg.id,
            target_start_sec: seg.target_start_sec,
            target_end_sec: seg.target_end_sec,
            actual_start_sec,
            actual_end_sec: end_sample as f32 / sr,
            raw_tts_sec,
            stretch_ratio,
            overflow_conflict,
            normalized_text: seg.normalized_text.clone(),
        });

        placed.push((actual_start_sample, pcm_48k));
    }

    let min_samples = (min_total_duration_sec.max(0.0) * sr).ceil() as usize;
    let max_end = placed
        .iter()
        .map(|(s, buf)| s + buf.len())
        .max()
        .unwrap_or(0)
        .max(min_samples);

    let mut timeline = vec![0.0_f32; max_end];
    for (start, buf) in placed {
        for (i, &sample) in buf.iter().enumerate() {
            if start + i < timeline.len() {
                timeline[start + i] = (timeline[start + i] + sample).clamp(-0.99, 0.99);
            }
        }
    }

    Ok((timeline, reports))
}

/// Pure-Rust zero-FFmpeg 48 kHz float32 WAV writer (`hound`, Apache-2.0).
pub fn write_wav_file(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), DubbingError> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        writer.write_sample(if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 })?;
    }
    writer.finalize()?;
    Ok(())
}

/// Pure-Rust zero-FFmpeg 48 kHz 16-bit lossless FLAC writer (`flacenc`, Apache-2.0).
pub fn write_flac_file(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), DubbingError> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let pcm_i32: Vec<i32> = samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i32)
        .collect();

    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, e)| DubbingError::Flac(format!("{e:?}")))?;
    let source = flacenc::source::MemSource::from_samples(
        &pcm_i32,
        1,
        16,
        sample_rate as usize,
    );
    let flac_stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| DubbingError::Flac(format!("{e:?}")))?;

    let mut sink = flacenc::bitsink::ByteSink::new();
    flac_stream
        .write(&mut sink)
        .map_err(|e| DubbingError::Flac(format!("{e:?}")))?;
    std::fs::write(path, sink.as_slice())?;
    Ok(())
}

/// Exports the aligned 48 kHz dubbed timeline in WAV/FLAC (pure Rust) or MP3/Video Remux (external LGPL FFmpeg).
pub fn export_dubbed_output(
    format: DubExportFormat,
    timeline_48k: &[f32],
    output_path: &Path,
    preview_wav_path: &Path,
    original_video_path: Option<&Path>,
) -> Result<(), DubbingError> {
    // Always write the clean 48 kHz WAV preview file
    write_wav_file(preview_wav_path, timeline_48k, CANONICAL_SAMPLE_RATE)?;

    match format {
        DubExportFormat::Wav => {
            if output_path != preview_wav_path {
                std::fs::copy(preview_wav_path, output_path)?;
            }
        }
        DubExportFormat::Flac => {
            write_flac_file(output_path, timeline_48k, CANONICAL_SAMPLE_RATE)?;
        }
        DubExportFormat::Mp3 => {
            let status = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    &preview_wav_path.to_string_lossy(),
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "192k",
                    &output_path.to_string_lossy(),
                ])
                .status()
                .map_err(|e| DubbingError::Ffmpeg(e.to_string()))?;
            if !status.success() {
                return Err(DubbingError::Ffmpeg("FFmpeg MP3 encoding failed".into()));
            }
        }
        DubExportFormat::VideoRemux => {
            let video = original_video_path.ok_or_else(|| {
                DubbingError::Ffmpeg("Original video source path required for Video Remux".into())
            })?;
            // Zero video re-encoding (-c:v copy) + AAC 192k studio audio replacement
            let status = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    &video.to_string_lossy(),
                    "-i",
                    &preview_wav_path.to_string_lossy(),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    &output_path.to_string_lossy(),
                ])
                .status()
                .map_err(|e| DubbingError::Ffmpeg(e.to_string()))?;
            if !status.success() {
                return Err(DubbingError::Ffmpeg(
                    "FFmpeg video remux failed (ensure source file has a video track)".into(),
                ));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeline_aligner_absorbs_silence_and_caps_stretch_without_overlap() {
        let segs = vec![
            RawSynthesizedSegment {
                id: 1,
                target_start_sec: 0.0,
                target_end_sec: 1.0,
                normalized_text: "Hello.".into(),
                // 1.5s of 24kHz audio -> should absorb into gap before 2.0s with 1.0x stretch!
                pcm_24k: vec![0.1_f32; 36_000],
            },
            RawSynthesizedSegment {
                id: 2,
                target_start_sec: 2.0,
                target_end_sec: 3.0,
                normalized_text: "World.".into(),
                pcm_24k: vec![0.1_f32; 24_000],
            },
        ];
        let (timeline, reports) = assemble_aligned_timeline_48k(&segs, 3.0).unwrap();
        assert_eq!(reports.len(), 2);
        assert!((reports[0].stretch_ratio - 1.0).abs() < 0.01);
        assert!(!reports[0].overflow_conflict);
        assert!(reports[1].actual_start_sec >= reports[0].actual_end_sec);
        assert!(timeline.len() >= 144_000);
    }

    #[test]
    fn pure_rust_flac_writer_produces_valid_flac_magic_header() {
        let tmp = std::env::temp_dir().join("accentflow-unit-test.flac");
        let pcm = vec![0.0_f32; 4800];
        write_flac_file(&tmp, &pcm, CANONICAL_SAMPLE_RATE).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        assert_eq!(&bytes[0..4], b"fLaC");
        let _ = std::fs::remove_file(&tmp);
    }
}
