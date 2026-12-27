pub mod audioseal;
pub mod dubbing;
pub mod htdemucs;
pub mod media;
pub mod models;
pub mod parakeet;
pub mod pocket_tts;
pub mod runtime;
pub mod text_norm;
pub mod vad;

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use accentflow_protocol::{
    DubExportFormat, DubProgressEvent, LivePhraseResult, StudioDubResult, StudioTranscript,
    TranscriptSegment, TranscriptionProgressEvent, CANONICAL_SAMPLE_RATE,
};
use thiserror::Error;

use crate::dubbing::{
    assemble_aligned_timeline_48k, export_dubbed_output, write_wav_file, RawSynthesizedSegment,
};
use crate::media::load_media_as_16k_mono;
use crate::models::{inspect_model_pack, lookup_audited_voice, parakeet_dir, silero_vad_path};
use crate::parakeet::{default_watchwords, ParakeetTdtEngine};
use crate::pocket_tts::{PocketTtsEngine, POCKET_TTS_SAMPLE_RATE};
use crate::runtime::ensure_ort_initialized;
use crate::vad::segment_speech_chunks;

#[derive(Debug, Error)]
pub enum AiPipelineError {
    #[error("Required models not downloaded yet. Click '1-Click Download Core Pack' first.")]
    ModelsNotReady,
    #[error(transparent)]
    Runtime(#[from] runtime::RuntimeError),
    #[error(transparent)]
    Media(#[from] media::MediaError),
    #[error(transparent)]
    Vad(#[from] vad::VadError),
    #[error(transparent)]
    Parakeet(#[from] parakeet::ParakeetError),
    #[error(transparent)]
    PocketTts(#[from] pocket_tts::PocketTtsError),
    #[error(transparent)]
    Dubbing(#[from] dubbing::DubbingError),
    #[error(transparent)]
    AudioSeal(#[from] audioseal::AudioSealError),
    #[error(transparent)]
    HtDemucs(#[from] htdemucs::HtDemucsError),
}

/// Phase 2: Strict sequential `drop()` Studio Transcription Pipeline.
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

/// Phase 3 + 4: Studio Mode British / American Accent Dubbing Pipeline.
/// Strict sequential `drop()` lifecycle:
/// `[Optional HTDemucs -> drop]` -> `Pocket TTS -> drop` -> `3-Stage Timeline Aligner` ->
/// `[Mix Music Bed]` -> `[Optional AudioSeal 16 kHz Residual Watermark -> drop]` -> `Export`.
#[allow(clippy::too_many_arguments)]
pub fn dub_studio_segments<F>(
    models_dir: &Path,
    segments: &[TranscriptSegment],
    voice_id: &str,
    glossary: &[(String, String)],
    format: DubExportFormat,
    output_path: &Path,
    preview_wav_path: &Path,
    original_media_path: Option<&Path>,
    min_duration_sec: f32,
    keep_music: bool,
    watermark_enabled: bool,
    mut on_progress: F,
) -> Result<StudioDubResult, AiPipelineError>
where
    F: FnMut(DubProgressEvent),
{
    let status = inspect_model_pack(models_dir);
    if !status.tts_ready || !status.runtime_ready {
        return Err(AiPipelineError::ModelsNotReady);
    }
    let voice_meta = lookup_audited_voice(voice_id)
        .ok_or_else(|| pocket_tts::PocketTtsError::VoiceNotAllowed(voice_id.to_string()))?;

    let t0 = Instant::now();
    let env = ensure_ort_initialized(models_dir)?;

    // Stage 0 (Opt-In): HTDemucs v4 Background Music Preservation -> strict drop() before TTS!
    let mut accompaniment_48k: Option<Vec<f32>> = None;
    let mut music_preserved = false;
    if keep_music && status.htdemucs_ready {
        if let Some(src_media) = original_media_path {
            on_progress(DubProgressEvent {
                stage: "separating_music".into(),
                detail: "Isolating background music via HTDemucs v4 (MIT)...".into(),
                percent: 5.0,
            });
            let bed = htdemucs::extract_accompaniment_48k(&env, models_dir, src_media, |c, n| {
                let pct = 5.0 + ((c as f32 / n.max(1) as f32) * 18.0);
                on_progress(DubProgressEvent {
                    stage: "separating_music".into(),
                    detail: format!("HTDemucs v4 vocal isolation chunk {c}/{n}..."),
                    percent: pct,
                });
            })?;
            accompaniment_48k = Some(bed);
            music_preserved = true;
        }
    }

    on_progress(DubProgressEvent {
        stage: "loading_tts".into(),
        detail: format!(
            "Loading Kyutai Pocket TTS INT8 ({} — {}, {})...",
            voice_meta.id, voice_meta.accent, voice_meta.license
        ),
        percent: if music_preserved { 25.0 } else { 8.0 },
    });

    let mut tts = PocketTtsEngine::load(&env, models_dir)?;
    let mut raw_segs = Vec::with_capacity(segments.len());
    let total = segments.len().max(1);
    let synth_start_pct = if music_preserved { 28.0 } else { 12.0 };
    let synth_span = if music_preserved { 50.0 } else { 66.0 };

    for (idx, seg) in segments.iter().enumerate() {
        let pct = synth_start_pct + ((idx as f32 / total as f32) * synth_span);
        on_progress(DubProgressEvent {
            stage: "synthesizing".into(),
            detail: format!("Synthesizing segment {}/{} in {}...", idx + 1, total, voice_meta.accent),
            percent: pct,
        });

        let (pcm_24k, normalized_text) = tts.synthesize(&seg.text, voice_id, glossary)?;
        raw_segs.push(RawSynthesizedSegment {
            id: seg.id,
            target_start_sec: seg.start_sec,
            target_end_sec: seg.end_sec,
            normalized_text,
            pcm_24k,
        });
    }

    // Strict sequential lifecycle: drop Pocket TTS sessions immediately
    drop(tts);

    on_progress(DubProgressEvent {
        stage: "aligning".into(),
        detail: "Running 3-stage isochronous timeline aligner (<=1.25x bounded stretch)...".into(),
        percent: 82.0,
    });
    let (mut timeline_48k, reports) = assemble_aligned_timeline_48k(&raw_segs, min_duration_sec)?;

    // Mix isolated background music bed cleanly under narration (-1.5 dB bed headroom)
    if let Some(bed) = accompaniment_48k {
        let bed_gain = 0.84_f32;
        if bed.len() > timeline_48k.len() {
            timeline_48k.resize(bed.len(), 0.0);
        }
        for (i, &b) in bed.iter().enumerate() {
            timeline_48k[i] = (timeline_48k[i] + b * bed_gain).clamp(-0.99, 0.99);
        }
    }

    // Stage 4 (Optional): MIT Meta AudioSeal 16 kHz Residual Watermarking (preserves 8-24 kHz studio air!)
    let mut watermark_applied = false;
    if watermark_enabled && status.audioseal_ready {
        on_progress(DubProgressEvent {
            stage: "watermarking".into(),
            detail: "Applying Meta AudioSeal 16 kHz residual watermark (preserving 48 kHz studio air)...".into(),
            percent: 88.0,
        });
        timeline_48k = audioseal::apply_residual_watermark_48k(&env, models_dir, &timeline_48k)?;
        watermark_applied = true;
    }

    on_progress(DubProgressEvent {
        stage: "exporting".into(),
        detail: format!("Exporting dubbed output to {}...", output_path.display()),
        percent: 94.0,
    });
    export_dubbed_output(
        format,
        &timeline_48k,
        output_path,
        preview_wav_path,
        original_media_path,
    )?;

    let total_duration_sec = timeline_48k.len() as f32 / CANONICAL_SAMPLE_RATE as f32;
    let processing_time_sec = t0.elapsed().as_secs_f32();
    let overflow_count = reports.iter().filter(|r| r.overflow_conflict).count();

    on_progress(DubProgressEvent {
        stage: "done".into(),
        detail: format!(
            "Dubbed {:.1}s audio in {:.1}s ({} overflows{}{})",
            total_duration_sec,
            processing_time_sec,
            overflow_count,
            if music_preserved { " • Music Preserved" } else { "" },
            if watermark_applied { " • AudioSeal" } else { "" }
        ),
        percent: 100.0,
    });

    Ok(StudioDubResult {
        output_path: output_path.to_string_lossy().to_string(),
        preview_wav_path: preview_wav_path.to_string_lossy().to_string(),
        voice_id: voice_meta.id.to_string(),
        voice_license: voice_meta.license.to_string(),
        total_duration_sec,
        processing_time_sec,
        overflow_count,
        music_preserved,
        watermark_applied,
        segments: reports,
    })
}

/// Persistent warm-session runner for **Live Phrase Mode (Consistent 1–2s Accent)**.
/// Keeps Parakeet-TDT INT8 + Pocket TTS INT8 warm in RAM (~1.5 GB total, 0 MB VRAM)
/// so each Push-to-Talk phrase converts in ~0.7–1.5 s without cold session reload!
pub struct LivePhraseEngine {
    asr: ParakeetTdtEngine,
    tts: PocketTtsEngine,
}

impl LivePhraseEngine {
    pub fn load(models_dir: &Path) -> Result<Self, AiPipelineError> {
        let status = inspect_model_pack(models_dir);
        if !status.all_phase3_ready {
            return Err(AiPipelineError::ModelsNotReady);
        }
        let env = ensure_ort_initialized(models_dir)?;
        let asr = ParakeetTdtEngine::load(&env, &parakeet_dir(models_dir))?;
        let tts = PocketTtsEngine::load(&env, models_dir)?;
        Ok(Self { asr, tts })
    }

    pub fn convert_phrase_wav(
        &mut self,
        captured_wav_path: &Path,
        out_wav_path: &Path,
        voice_id: &str,
        glossary: &[(String, String)],
    ) -> Result<LivePhraseResult, AiPipelineError> {
        let t_total = Instant::now();
        let decoded = load_media_as_16k_mono(captured_wav_path)?;
        let chunk = vad::SpeechChunk {
            start_sample: 0,
            end_sample: decoded.samples_16k.len(),
            start_sec: 0.0,
            end_sec: decoded.duration_sec,
        };

        let t_asr = Instant::now();
        let seg = self.asr.transcribe_chunk(
            1,
            &chunk,
            &decoded.samples_16k,
            &default_watchwords(),
        )?;
        let asr_ms = t_asr.elapsed().as_millis() as u64;

        let transcript = seg.map(|s| s.text).unwrap_or_default();
        if transcript.trim().is_empty() {
            return Ok(LivePhraseResult {
                transcript: String::new(),
                normalized_text: String::new(),
                voice_id: voice_id.to_string(),
                asr_ms,
                tts_ms: 0,
                total_ms: t_total.elapsed().as_millis() as u64,
                audio_duration_sec: 0.0,
                wav_path: out_wav_path.to_string_lossy().to_string(),
            });
        }

        let t_tts = Instant::now();
        let (pcm_24k, normalized_text) = self.tts.synthesize(&transcript, voice_id, glossary)?;
        let tts_ms = t_tts.elapsed().as_millis() as u64;

        write_wav_file(out_wav_path, &pcm_24k, POCKET_TTS_SAMPLE_RATE)?;
        let audio_duration_sec = pcm_24k.len() as f32 / POCKET_TTS_SAMPLE_RATE as f32;

        Ok(LivePhraseResult {
            transcript,
            normalized_text,
            voice_id: voice_id.to_string(),
            asr_ms,
            tts_ms,
            total_ms: t_total.elapsed().as_millis() as u64,
            audio_duration_sec,
            wav_path: out_wav_path.to_string_lossy().to_string(),
        })
    }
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
