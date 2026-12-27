use std::path::Path;
use std::process::Command;

use accentflow_protocol::{
    DubExportFormat, DubbedSegmentReport, VideoOverrunPolicy, CANONICAL_SAMPLE_RATE,
};
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use thiserror::Error;
use timestretch::{render, Backend, Parameters, SessionConfig, TempoRate};

use crate::media::probe_video_stream_timing;
use crate::pocket_tts::POCKET_TTS_SAMPLE_RATE;
use crate::resample::resample_mono_exact;

/// Architecture v3.0 hard ceiling for bounded speech time-stretching (avoids chipmunk speedup).
pub const MAX_BOUNDED_STRETCH: f64 = 1.25;
/// Soft inter-segment slip warning threshold in milliseconds (hard video end uses zero tolerance).
pub const SOFT_SLIP_CONFLICT_MS: f32 = 50.0;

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
    #[error("Video speech overrun: rendered audio exceeds video stream end by {overrun_samples} samples ({overrun_ms:.2} ms) on segment(s) {offending_segment_ids:?}. Shorten the line, export audio-only, or choose Freeze-Frame Video Extension.")]
    VideoOverrun {
        offending_segment_ids: Vec<usize>,
        overrun_samples: usize,
        overrun_ms: f64,
    },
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

/// Exact 2x integer upsample from Pocket TTS 24 kHz -> canonical Studio 48 kHz via flushed Sinc.
pub fn upsample_24k_to_48k(input_24k: &[f32]) -> Result<Vec<f32>, DubbingError> {
    if input_24k.is_empty() {
        return Ok(Vec::new());
    }
    resample_mono_exact(
        input_24k,
        POCKET_TTS_SAMPLE_RATE,
        CANONICAL_SAMPLE_RATE,
        Some(input_24k.len() * 2),
    )
    .map_err(DubbingError::Resample)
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

/// Peak-safe float mixer for narration + isolated background music bed.
/// Accumulates in f32 without flat-topped hard clipping; if peak exceeds `0.98`, applies a single
/// uniform attenuation factor across the entire timeline to preserve relative dynamics.
pub fn mix_narration_and_bed_peak_safe(timeline_48k: &mut Vec<f32>, bed_48k: &[f32], bed_gain: f32) {
    if bed_48k.len() > timeline_48k.len() {
        timeline_48k.resize(bed_48k.len(), 0.0);
    }
    let mut max_peak = 0.0_f32;
    for (i, sample) in timeline_48k.iter_mut().enumerate() {
        let b = bed_48k.get(i).copied().unwrap_or(0.0);
        let sum = *sample + b * bed_gain;
        *sample = sum;
        let abs = sum.abs();
        if abs.is_finite() && abs > max_peak {
            max_peak = abs;
        }
    }
    const CEILING: f32 = 0.98;
    if max_peak > CEILING {
        let scale = CEILING / max_peak;
        for sample in timeline_48k.iter_mut() {
            *sample *= scale;
        }
    }
}

/// Architecture v3.0 3-Stage Deterministic Isochronous Timeline Aligner with exact post-placement
/// start-slip and end-overrun accounting (including optional zero-tolerance hard video end).
pub fn assemble_aligned_timeline_48k(
    segments: &[RawSynthesizedSegment],
    min_total_duration_sec: f32,
) -> Result<(Vec<f32>, Vec<DubbedSegmentReport>), DubbingError> {
    assemble_aligned_timeline_48k_with_video_end(segments, min_total_duration_sec, None)
}

pub fn assemble_aligned_timeline_48k_with_video_end(
    segments: &[RawSynthesizedSegment],
    min_total_duration_sec: f32,
    hard_video_end_samples: Option<usize>,
) -> Result<(Vec<f32>, Vec<DubbedSegmentReport>), DubbingError> {
    let sr = CANONICAL_SAMPLE_RATE as f32;
    let sep_samples = (0.03 * sr).round() as usize; // 30 ms clean separation
    let mut reports = Vec::with_capacity(segments.len());
    let mut placed: Vec<(usize, Vec<f32>)> = Vec::with_capacity(segments.len());

    let mut cursor_sample: usize = 0;

    for (idx, seg) in segments.iter().enumerate() {
        let mut pcm_48k = upsample_24k_to_48k(&seg.pcm_24k)?;
        let raw_tts_sec = pcm_48k.len() as f32 / sr;

        let target_start_sample = (seg.target_start_sec.max(0.0) * sr).round() as usize;
        let actual_start_sample = target_start_sample.max(cursor_sample);
        let actual_start_sec = actual_start_sample as f32 / sr;

        // True available window without artificial 250 ms floor (keeps stretch-library minimum separate)
        let is_last = idx + 1 >= segments.len();
        let next_target_start_sample = if !is_last {
            Some((segments[idx + 1].target_start_sec.max(0.0) * sr).round() as usize)
        } else {
            None
        };

        let true_available_sec = if let Some(next_start_s) = next_target_start_sample {
            let slot_samples = next_start_s.saturating_sub(actual_start_sample + sep_samples);
            slot_samples as f32 / sr
        } else if let Some(hard_end) = hard_video_end_samples {
            hard_end.saturating_sub(actual_start_sample) as f32 / sr
        } else {
            f32::INFINITY
        };

        let mut stretch_ratio = 1.0_f32;
        let mut hit_stretch_cap = false;

        if raw_tts_sec > true_available_sec && true_available_sec.is_finite() {
            let needed = if true_available_sec > 0.05 {
                (raw_tts_sec / true_available_sec) as f64
            } else {
                MAX_BOUNDED_STRETCH + 1.0
            };
            if needed <= MAX_BOUNDED_STRETCH {
                pcm_48k = time_fit_segment_48k(&pcm_48k, needed)?;
                stretch_ratio = needed as f32;
            } else {
                pcm_48k = time_fit_segment_48k(&pcm_48k, MAX_BOUNDED_STRETCH)?;
                stretch_ratio = MAX_BOUNDED_STRETCH as f32;
                hit_stretch_cap = true;
            }
        }

        let end_sample = actual_start_sample + pcm_48k.len();
        let actual_end_sec = end_sample as f32 / sr;
        cursor_sample = end_sample + sep_samples;

        // Compute true post-placement start slip and end overrun directly from rendered sample positions
        let start_slip_samples = actual_start_sample.saturating_sub(target_start_sample);
        let start_slip_ms = (start_slip_samples as f32 / sr) * 1000.0;

        let end_overrun_samples = if let Some(next_start_s) = next_target_start_sample {
            (end_sample + sep_samples).saturating_sub(next_start_s)
        } else if let Some(hard_end) = hard_video_end_samples {
            end_sample.saturating_sub(hard_end)
        } else {
            0
        };
        let end_overrun_ms = (end_overrun_samples as f32 / sr) * 1000.0;

        // Zero-tolerance check against a known hard video end (even 1 sample = ~0.021 ms flags conflict!)
        let exceeds_hard_video_end = hard_video_end_samples
            .map(|he| end_sample > he)
            .unwrap_or(false);

        let overflow_conflict = hit_stretch_cap
            || start_slip_ms > SOFT_SLIP_CONFLICT_MS
            || end_overrun_ms > SOFT_SLIP_CONFLICT_MS
            || exceeds_hard_video_end;

        reports.push(DubbedSegmentReport {
            id: seg.id,
            target_start_sec: seg.target_start_sec,
            target_end_sec: seg.target_end_sec,
            actual_start_sec,
            actual_end_sec,
            actual_start_sample,
            actual_end_sample: end_sample,
            raw_tts_sec,
            stretch_ratio,
            start_slip_ms,
            end_overrun_ms,
            overflow_conflict,
            normalized_text: seg.normalized_text.clone(),
        });

        placed.push((actual_start_sample, pcm_48k));
    }

    let min_samples = (min_total_duration_sec.max(0.0) * sr).ceil() as usize;
    let max_speech_end = placed.iter().map(|(s, buf)| s + buf.len()).max().unwrap_or(0);
    // Preserve audio-only min_samples, but for VideoRemux pad strictly to hard_video_end_samples
    // (never let decoded AAC input padding exceed the video stream end and trigger a false overrun!).
    let target_len = max_speech_end.max(hard_video_end_samples.unwrap_or(min_samples));

    let mut timeline = vec![0.0_f32; target_len];
    for (start, buf) in placed {
        for (i, &sample) in buf.iter().enumerate() {
            if start + i < timeline.len() {
                timeline[start + i] = (timeline[start + i] + sample).clamp(-0.99, 0.99);
            }
        }
    }

    Ok((timeline, reports))
}

/// Checks rendered speech end against an exact video stream end (in 48 kHz integer samples) BEFORE
/// millisecond rounding. Uses integer `actual_end_sample` directly (never f32 second round-tripping).
/// Returns `Err(DubbingError::VideoOverrun)` if speech exceeds by even 1 sample.
pub fn validate_video_end_boundary(
    rendered_speech_end_samples: usize,
    video_end_samples_48k: usize,
    reports: &[DubbedSegmentReport],
) -> Result<(), DubbingError> {
    if rendered_speech_end_samples > video_end_samples_48k {
        let overrun_samples = rendered_speech_end_samples - video_end_samples_48k;
        let overrun_ms = (overrun_samples as f64 / CANONICAL_SAMPLE_RATE as f64) * 1000.0;
        let mut offending: Vec<usize> = reports
            .iter()
            .filter(|r| r.actual_end_sample > video_end_samples_48k)
            .map(|r| r.id)
            .collect();
        if offending.is_empty() {
            if let Some(last) = reports.last() {
                offending.push(last.id);
            }
        }
        return Err(DubbingError::VideoOverrun {
            offending_segment_ids: offending,
            overrun_samples,
            overrun_ms,
        });
    }
    Ok(())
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
    let source = flacenc::source::MemSource::from_samples(&pcm_i32, 1, 16, sample_rate as usize);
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
/// Never silently truncates speech on video export: validates exact sample end against probed video
/// stream duration before remuxing and writes atomically via a temporary destination file.
#[allow(clippy::too_many_arguments)]
pub fn export_dubbed_output(
    format: DubExportFormat,
    timeline_48k: &[f32],
    output_path: &Path,
    preview_wav_path: &Path,
    original_video_path: Option<&Path>,
    reports: &[DubbedSegmentReport],
    overrun_policy: VideoOverrunPolicy,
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
            let tmp_out = output_path.with_extension("tmp.mp3");
            let out = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    &preview_wav_path.to_string_lossy(),
                    "-af",
                    "channelmap=map=0:channel_layout=mono",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "192k",
                    &tmp_out.to_string_lossy(),
                ])
                .output()
                .map_err(|e| DubbingError::Ffmpeg(e.to_string()))?;
            if !out.status.success() {
                let _ = std::fs::remove_file(&tmp_out);
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                return Err(DubbingError::Ffmpeg(format!(
                    "FFmpeg MP3 encoding failed: {stderr}"
                )));
            }
            std::fs::rename(&tmp_out, output_path)?;
        }
        DubExportFormat::VideoRemux => {
            let video = original_video_path.ok_or_else(|| {
                DubbingError::Ffmpeg("Original video source path required for Video Remux".into())
            })?;
            let timing = probe_video_stream_timing(video)
                .map_err(|e| DubbingError::Ffmpeg(e.to_string()))?;

            // Use exact integer sample positions (NEVER f32 second round-tripping!) so 57,600 samples
            // at 48 kHz stays exact 57,600 and never falsely rounds up to 57,601.
            let speech_end_samples = reports
                .iter()
                .map(|r| r.actual_end_sample)
                .max()
                .unwrap_or(0)
                .max(timeline_48k.len());

            let overrun_check =
                validate_video_end_boundary(speech_end_samples, timing.end_samples_48k, reports);

            let tmp_out = output_path.with_extension("tmp.mp4");
            match (overrun_check, overrun_policy) {
                (Err(e), VideoOverrunPolicy::Reject) => return Err(e),
                (Err(DubbingError::VideoOverrun { overrun_ms, .. }), VideoOverrunPolicy::ExtendFreezeFrame) => {
                    let pad_secs = (overrun_ms / 1000.0) + 0.05;
                    let vf = format!("tpad=stop_mode=clone:stop_duration={pad_secs:.4}");
                    let out = Command::new("ffmpeg")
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
                            "-vf",
                            &vf,
                            "-af",
                            "channelmap=map=0:channel_layout=mono",
                            "-c:v",
                            "libx264",
                            "-preset",
                            "veryfast",
                            "-crf",
                            "18",
                            "-c:a",
                            "aac",
                            "-b:a",
                            "192k",
                            &tmp_out.to_string_lossy(),
                        ])
                        .output()
                        .map_err(|e| DubbingError::Ffmpeg(e.to_string()))?;
                    if !out.status.success() {
                        let _ = std::fs::remove_file(&tmp_out);
                        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                        return Err(DubbingError::Ffmpeg(format!(
                            "FFmpeg freeze-frame video extension failed: {stderr}"
                        )));
                    }
                }
                (Ok(()), _) => {
                    // Pad silence cleanly to exact video end if audio is shorter; NEVER use `-shortest` to chop speech!
                    let remux_wav = if timeline_48k.len() < timing.end_samples_48k {
                        let mut padded = timeline_48k.to_vec();
                        padded.resize(timing.end_samples_48k, 0.0);
                        write_wav_file(preview_wav_path, &padded, CANONICAL_SAMPLE_RATE)?;
                        preview_wav_path
                    } else {
                        preview_wav_path
                    };
                    // Explicit mono channelmap required because hound writes 1-ch float WAV as "1 channels (FL)"
                    // which FFmpeg 9+ native AAC encoder rejects without explicit mono layout mapping.
                    let out = Command::new("ffmpeg")
                        .args([
                            "-y",
                            "-v",
                            "error",
                            "-i",
                            &video.to_string_lossy(),
                            "-i",
                            &remux_wav.to_string_lossy(),
                            "-map",
                            "0:v:0",
                            "-map",
                            "1:a:0",
                            "-af",
                            "channelmap=map=0:channel_layout=mono",
                            "-c:v",
                            "copy",
                            "-c:a",
                            "aac",
                            "-b:a",
                            "192k",
                            &tmp_out.to_string_lossy(),
                        ])
                        .output()
                        .map_err(|e| DubbingError::Ffmpeg(e.to_string()))?;
                    if !out.status.success() {
                        let _ = std::fs::remove_file(&tmp_out);
                        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                        return Err(DubbingError::Ffmpeg(format!(
                            "FFmpeg video remux failed: {stderr}"
                        )));
                    }
                }
                (Err(e), _) => return Err(e),
            }

            std::fs::rename(&tmp_out, output_path)?;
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
    fn aligner_reports_start_slip_even_for_short_240ms_slot_conflict() {
        // Codex Round 3 Probe C: 240 ms segment followed by segment targeted at 100 ms
        let segs = vec![
            RawSynthesizedSegment {
                id: 1,
                target_start_sec: 0.0,
                target_end_sec: 0.24,
                normalized_text: "Short.".into(),
                pcm_24k: vec![0.1_f32; (0.24 * 24_000.0) as usize],
            },
            RawSynthesizedSegment {
                id: 2,
                target_start_sec: 0.10,
                target_end_sec: 0.60,
                normalized_text: "Next.".into(),
                pcm_24k: vec![0.1_f32; (0.50 * 24_000.0) as usize],
            },
        ];
        let (_, reports) = assemble_aligned_timeline_48k(&segs, 0.60).unwrap();
        assert!(
            reports[1].start_slip_ms > 100.0,
            "expected substantial start slip, got {} ms",
            reports[1].start_slip_ms
        );
        assert!(
            reports[0].overflow_conflict && reports[1].overflow_conflict,
            "both segments must flag conflict rather than silently reporting clean"
        );
    }

    #[test]
    fn video_boundary_check_enforces_exact_fit_and_rejects_one_sample_overrun() {
        let video_end_samples = 5 * CANONICAL_SAMPLE_RATE as usize; // exact 5.000s = 240,000 samples
        let seg_report = vec![DubbedSegmentReport {
            id: 7,
            target_start_sec: 4.0,
            target_end_sec: 5.0,
            actual_start_sec: 4.0,
            actual_end_sec: 5.000021,
            actual_start_sample: 4 * CANONICAL_SAMPLE_RATE as usize,
            actual_end_sample: video_end_samples + 1,
            raw_tts_sec: 1.000021,
            stretch_ratio: 1.0,
            start_slip_ms: 0.0,
            end_overrun_ms: 0.021,
            overflow_conflict: true,
            normalized_text: "Final word.".into(),
        }];

        // Exact fit -> passes
        assert!(validate_video_end_boundary(video_end_samples, video_end_samples, &seg_report).is_ok());

        // Single-sample overrun (~0.021 ms, which would round to 0 ms in integer ms!) -> MUST reject!
        let err = validate_video_end_boundary(
            video_end_samples + 1,
            video_end_samples,
            &seg_report,
        )
        .unwrap_err();
        match err {
            DubbingError::VideoOverrun {
                offending_segment_ids,
                overrun_samples,
                overrun_ms,
            } => {
                assert_eq!(overrun_samples, 1);
                assert!(overrun_ms > 0.02 && overrun_ms < 0.03);
                assert_eq!(offending_segment_ids, vec![7]);
            }
            other => panic!("expected VideoOverrun, got {other:?}"),
        }
    }

    #[test]
    fn peak_safe_mix_prevents_flat_topped_clipping_and_preserves_relative_levels() {
        let mut narration = vec![0.8_f32, 0.4, 0.0];
        let bed = vec![0.8_f32, 0.4, 0.2];
        // Unmanaged sum at index 0: 0.8 + 0.8 * 0.84 = 1.472 (> 1.0 -> would flat-clip!)
        // Unmanaged sum at index 1: 0.4 + 0.4 * 0.84 = 0.736 (exact 2:1 ratio with index 0!)
        mix_narration_and_bed_peak_safe(&mut narration, &bed, 0.84);
        assert!(narration[0] <= 0.9801 && narration[0] >= 0.979);
        let ratio = narration[0] / narration[1];
        assert!(
            (ratio - 2.0).abs() < 1e-4,
            "uniform attenuation must preserve 2:1 relative levels without flat-topping, got {ratio}"
        );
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

    #[test]
    fn real_ffmpeg_video_remux_handles_exact_48000_57600_and_rejects_one_sample_overrun() {
        // Skip only if ffmpeg/ffprobe are not installed in this environment
        if Command::new("ffmpeg").arg("-version").output().is_err()
            || Command::new("ffprobe").arg("-version").output().is_err()
        {
            return;
        }
        let dir = std::env::temp_dir().join(format!("accentflow-remux-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for frames in [25usize, 30usize] {
            let dur_sec = frames as f64 / 25.0; // 1.000s (48,000) and 1.200s (57,600)
            let video = dir.join(format!("v{frames}.mp4"));
            let gen = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("color=c=black:s=160x90:r=25:d={dur_sec:.3}"),
                    "-c:v",
                    "mpeg4",
                    &video.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert!(gen.status.success(), "ffmpeg test video generation failed");

            let end = probe_video_stream_timing(&video).unwrap().end_samples_48k;
            assert_eq!(end, frames * 1920);

            for extra in [0usize, 1usize] {
                let seg = RawSynthesizedSegment {
                    id: 1,
                    target_start_sec: 0.0,
                    target_end_sec: dur_sec as f32,
                    normalized_text: "tone".into(),
                    pcm_24k: vec![0.1_f32; frames * 960],
                };
                let (mut pcm, reports) =
                    assemble_aligned_timeline_48k_with_video_end(&[seg], 0.0, Some(end)).unwrap();
                assert_eq!(reports[0].actual_end_sample, end);
                pcm.resize(pcm.len() + extra, 0.0);

                let out_mp4 = dir.join(format!("out-{frames}-{extra}.mp4"));
                let preview = dir.join(format!("preview-{frames}-{extra}.wav"));
                let res = export_dubbed_output(
                    DubExportFormat::VideoRemux,
                    &pcm,
                    &out_mp4,
                    &preview,
                    Some(&video),
                    &reports,
                    VideoOverrunPolicy::Reject,
                );

                if extra == 0 {
                    assert!(
                        res.is_ok(),
                        "exact-fit frames={frames} ({end} samples) MUST export cleanly, got {res:?}"
                    );
                    assert!(out_mp4.exists(), "output mp4 missing for frames={frames}");
                } else {
                    assert!(
                        matches!(
                            res,
                            Err(DubbingError::VideoOverrun {
                                overrun_samples: 1,
                                ..
                            })
                        ),
                        "1-sample overrun for frames={frames} MUST be rejected, got {res:?}"
                    );
                }
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_ffmpeg_aac_source_mp4_exports_cleanly_with_decoded_duration_and_rejects_real_overrun() {
        if Command::new("ffmpeg").arg("-version").output().is_err()
            || Command::new("ffprobe").arg("-version").output().is_err()
        {
            return;
        }
        let dir = std::env::temp_dir().join(format!("accentflow-aac-remux-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for ms in [1000usize, 1200, 2000, 5000] {
            let dur_sec = ms as f64 / 1000.0;
            let video = dir.join(format!("v{ms}.mp4"));
            let gen = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("color=c=black:s=160x90:r=25:d={dur_sec:.3}"),
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("sine=frequency=440:sample_rate=48000:duration={dur_sec:.3}"),
                    "-c:v",
                    "mpeg4",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    &video.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert!(gen.status.success(), "ffmpeg AAC test video gen failed for {ms}ms");

            let timing = probe_video_stream_timing(&video).unwrap();
            let decoded_audio_dur = crate::media::load_media_as_16k_mono(&video)
                .unwrap()
                .duration_sec;

            // 1. Studio case: 0.5s speech with decoded AAC duration (> video duration due to AAC priming)
            let seg = RawSynthesizedSegment {
                id: 1,
                target_start_sec: 0.0,
                target_end_sec: 0.5,
                normalized_text: "tone".into(),
                pcm_24k: vec![0.1_f32; 12_000],
            };
            let (pcm, reports) = assemble_aligned_timeline_48k_with_video_end(
                &[seg],
                decoded_audio_dur,
                Some(timing.end_samples_48k),
            )
            .unwrap();
            assert_eq!(pcm.len(), timing.end_samples_48k);
            let out_ok = dir.join(format!("out-{ms}-studio.mp4"));
            let prev = dir.join(format!("prev-{ms}.wav"));
            export_dubbed_output(
                DubExportFormat::VideoRemux,
                &pcm,
                &out_ok,
                &prev,
                Some(&video),
                &reports,
                VideoOverrunPolicy::Reject,
            )
            .unwrap_or_else(|e| panic!("AAC Studio case {ms}ms MUST export cleanly: {e}"));

            // 2. Genuine 2-sample speech overrun MUST still be rejected strictly!
            let over_len_24k = timing.end_samples_48k / 2 + 1; // +2 samples at 48 kHz
            let over_seg = RawSynthesizedSegment {
                id: 1,
                target_start_sec: 0.0,
                target_end_sec: over_len_24k as f32 / 24_000.0,
                normalized_text: "long".into(),
                pcm_24k: vec![0.1_f32; over_len_24k],
            };
            let (over_pcm, over_reports) = assemble_aligned_timeline_48k_with_video_end(
                &[over_seg],
                decoded_audio_dur,
                Some(timing.end_samples_48k),
            )
            .unwrap();
            let over_res = export_dubbed_output(
                DubExportFormat::VideoRemux,
                &over_pcm,
                &dir.join(format!("out-{ms}-over.mp4")),
                &prev,
                Some(&video),
                &over_reports,
                VideoOverrunPolicy::Reject,
            );
            assert!(
                matches!(over_res, Err(DubbingError::VideoOverrun { .. })),
                "Genuine speech overrun on AAC {ms}ms MUST be rejected, got {over_res:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
