pub mod media;
pub mod models;
pub mod parakeet;
pub mod runtime;
pub mod vad;

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use accentflow_protocol::{StudioTranscript, TranscriptSegment, TranscriptionProgressEvent};
use thiserror::Error;

use crate::media::load_media_as_16k_mono;
use crate::models::{inspect_model_pack, parakeet_dir, silero_vad_path};
use crate::parakeet::{default_watchwords, ParakeetTdtEngine};
use crate::runtime::ensure_ort_initialized;
use crate::vad::segment_speech_chunks;

#[derive(Debug, Error)]
pub enum AiPipelineError {
    #[error("Phase 2 models not downloaded yet. Click 'Download Phase 2 Pack' first.")]
    ModelsNotReady,
    #[error(transparent)]
    Runtime(#[from] runtime::RuntimeError),
    #[error(transparent)]
    Media(#[from] media::MediaError),
    #[error(transparent)]
    Vad(#[from] vad::VadError),
    #[error(transparent)]
    Parakeet(#[from] parakeet::ParakeetError),
}

/// Runs the Architecture v3.0 strict sequential `drop()` Studio Transcription Pipeline:
/// 1. Decode media via pure-Rust `symphonia` (or FFmpeg video fallback) -> 16 kHz mono
/// 2. Load Silero VAD v5 -> produce <= 20 s natural-pause chunks -> `drop()` VAD
/// 3. Load Parakeet-TDT 0.6B v2 INT8 -> transcribe each chunk with global word timestamps -> `drop()` ASR
pub fn transcribe_media_file<F>(
    models_dir: &Path,
    media_path: &Path,
    extra_glossary_terms: &[String],
    mut on_progress: F,
) -> Result<StudioTranscript, AiPipelineError>
where
    F: FnMut(TranscriptionProgressEvent),
{
    let status = inspect_model_pack(models_dir);
    if !status.all_phase2_ready {
        return Err(AiPipelineError::ModelsNotReady);
    }

    let t0 = Instant::now();
    let env = ensure_ort_initialized(models_dir)?;

    on_progress(TranscriptionProgressEvent {
        stage: "decoding".into(),
        detail: "Decoding audio & resampling to 16 kHz mono...".into(),
        percent: 8.0,
    });
    let decoded = load_media_as_16k_mono(media_path)?;

    on_progress(TranscriptionProgressEvent {
        stage: "vad".into(),
        detail: "Running Silero VAD v5 (<=20s natural-pause chunking)...".into(),
        percent: 22.0,
    });
    let chunks = segment_speech_chunks(&env, &silero_vad_path(models_dir), &decoded.samples_16k)?;

    on_progress(TranscriptionProgressEvent {
        stage: "transcribing".into(),
        detail: format!(
            "Loading Parakeet-TDT 0.6B v2 INT8 ({} speech chunks)...",
            chunks.len()
        ),
        percent: 32.0,
    });

    let mut watchwords: HashSet<String> = default_watchwords();
    for term in extra_glossary_terms {
        let clean = term
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect::<String>()
            .to_lowercase();
        if !clean.is_empty() {
            watchwords.insert(clean);
        }
    }

    let mut asr = ParakeetTdtEngine::load(&env, &parakeet_dir(models_dir))?;
    let mut segments = Vec::new();
    let total_chunks = chunks.len().max(1);

    for (idx, chunk) in chunks.iter().enumerate() {
        let pct = 35.0 + ((idx as f32 / total_chunks as f32) * 60.0);
        on_progress(TranscriptionProgressEvent {
            stage: "transcribing".into(),
            detail: format!(
                "Transcribing chunk {}/{} ({:.1}s – {:.1}s)...",
                idx + 1,
                total_chunks,
                chunk.start_sec,
                chunk.end_sec
            ),
            percent: pct,
        });

        if let Some(seg) =
            asr.transcribe_chunk(segments.len() + 1, chunk, &decoded.samples_16k, &watchwords)?
        {
            segments.push(seg);
        }
    }

    // Strict sequential lifecycle: drop Parakeet sessions immediately after transcription
    drop(asr);

    let elapsed = t0.elapsed().as_secs_f32();
    let rtf = if decoded.duration_sec > 0.01 {
        elapsed / decoded.duration_sec
    } else {
        0.0
    };

    on_progress(TranscriptionProgressEvent {
        stage: "done".into(),
        detail: format!(
            "Done in {:.1}s ({:.2}x RT) — {} segments ready for review",
            elapsed,
            if rtf > 0.0 { 1.0 / rtf } else { 0.0 },
            segments.len()
        ),
        percent: 100.0,
    });

    Ok(StudioTranscript {
        source_path: media_path.to_string_lossy().to_string(),
        duration_sec: decoded.duration_sec,
        sample_rate_original: decoded.original_sample_rate,
        vad_chunk_count: chunks.len(),
        processing_time_sec: elapsed,
        rtf,
        segments,
    })
}

/// Formats edited Studio transcript segments into a standard SubRip (`.srt`) string.
pub fn export_segments_to_srt(segments: &[TranscriptSegment]) -> String {
    let mut out = String::new();
    for (idx, seg) in segments.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            idx + 1,
            format_srt_ts(seg.start_sec),
            format_srt_ts(seg.end_sec),
            seg.text.trim()
        ));
    }
    out
}

fn format_srt_ts(secs: f32) -> String {
    let total_ms = (secs.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let m = (total_s / 60) % 60;
    let h = total_s / 3600;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_srt_timestamps_accurately() {
        assert_eq!(format_srt_ts(0.0), "00:00:00,000");
        assert_eq!(format_srt_ts(65.432), "00:01:05,432");
        assert_eq!(format_srt_ts(3661.005), "01:01:01,005");
    }
}
