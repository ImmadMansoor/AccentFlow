pub mod audioseal;
pub mod dubbing;
pub mod htdemucs;
pub mod live_vad;
pub mod media;
pub mod models;
pub mod parakeet;
pub mod pocket_tts;
pub mod resample;
pub mod runtime;
pub mod text_norm;
pub mod vad;

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use accentflow_protocol::{
    DubExportFormat, DubProgressEvent, LivePhraseResult, StudioDubResult, StudioTranscript,
    TranscriptSegment, TranscriptionProgressEvent, VideoOverrunPolicy, CANONICAL_SAMPLE_RATE,
};
use thiserror::Error;

use crate::dubbing::{
    assemble_aligned_timeline_48k_with_video_end, export_dubbed_output,
    mix_narration_and_bed_peak_safe, write_wav_file, RawSynthesizedSegment,
};
use crate::media::{load_media_as_16k_mono, probe_video_stream_timing};
use crate::models::{inspect_model_pack, lookup_audited_voice, parakeet_dir, silero_vad_path};
use crate::parakeet::{default_watchwords, ParakeetTdtEngine};
use crate::pocket_tts::{PocketTtsEngine, POCKET_TTS_SAMPLE_RATE};
use crate::runtime::ensure_ort_initialized;
use crate::vad::segment_speech_chunks;

#[derive(Debug, Error)]
pub enum AiPipelineError {
    #[error("Required models not downloaded yet. Click '1-Click Download Core Pack' first.")]
    ModelsNotReady,
    #[error("Optional feature '{feature}' was selected, but its model pack ({pack_hint}) is not installed. Download the pack or uncheck '{feature}' before exporting.")]
    OptionalPackMissing { feature: String, pack_hint: String },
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
/// Validates requested Studio optional packs before synthesis so checked features
/// NEVER silently skip when their add-on models are absent.
pub fn validate_requested_packs(
    models_dir: &Path,
    keep_music: bool,
    watermark_enabled: bool,
) -> Result<accentflow_protocol::ModelPackStatus, AiPipelineError> {
    let status = inspect_model_pack(models_dir);
    if !status.tts_ready || !status.runtime_ready {
        return Err(AiPipelineError::ModelsNotReady);
    }
    if keep_music && !status.htdemucs_ready {
        return Err(AiPipelineError::OptionalPackMissing {
            feature: "Keep Background Music".into(),
            pack_hint: "HTDemucs v4 Add-On (~166 MB)".into(),
        });
    }
    if watermark_enabled && !status.audioseal_ready {
        return Err(AiPipelineError::OptionalPackMissing {
            feature: "AudioSeal Watermark".into(),
            pack_hint: "Meta AudioSeal Add-On (~57 MB)".into(),
        });
    }
    Ok(status)
}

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
    video_overrun_policy: VideoOverrunPolicy,
    mut on_progress: F,
) -> Result<StudioDubResult, AiPipelineError>
where
    F: FnMut(DubProgressEvent),
{
    let _status = validate_requested_packs(models_dir, keep_music, watermark_enabled)?;
    let voice_meta = lookup_audited_voice(voice_id)
        .ok_or_else(|| pocket_tts::PocketTtsError::VoiceNotAllowed(voice_id.to_string()))?;

    // For video remux, probe exact video stream end BEFORE running expensive TTS synthesis
    let hard_video_end_samples = if format == DubExportFormat::VideoRemux {
        let video = original_media_path.ok_or_else(|| {
            dubbing::DubbingError::Ffmpeg(
                "Original video source path required for Video Remux".into(),
            )
        })?;
        let timing = probe_video_stream_timing(video)?;
        Some(timing.end_samples_48k)
    } else {
        None
    };

    let t0 = Instant::now();
    let env = ensure_ort_initialized(models_dir)?;

    // Stage 0 (Opt-In): HTDemucs v4 Background Music Preservation -> strict drop() before TTS!
    let mut accompaniment_48k: Option<Vec<f32>> = None;
    let mut music_preserved = false;
    if keep_music {
        let src_media = original_media_path.ok_or_else(|| {
            AiPipelineError::OptionalPackMissing {
                feature: "Keep Background Music".into(),
                pack_hint: "Original source audio/video file required".into(),
            }
        })?;
        on_progress(DubProgressEvent {
            stage: "separating_music".into(),
            detail: "Isolating background music via HTDemucs v4 (MIT, mono bed)...".into(),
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
    let (mut timeline_48k, reports) = assemble_aligned_timeline_48k_with_video_end(
        &raw_segs,
        min_duration_sec,
        hard_video_end_samples,
    )?;

    // Mix isolated background music bed cleanly in float without flat-topped clipping (-1.5 dB bed headroom).
    // For VideoRemux, cap music bed length at max(hard_video_end, speech_end) so a slightly longer
    // background bed never triggers a false speech overrun!
    if let Some(mut bed) = accompaniment_48k {
        if let Some(hard_end) = hard_video_end_samples {
            let speech_end = reports.iter().map(|r| r.actual_end_sample).max().unwrap_or(0);
            let allowed_bed_len = hard_end.max(speech_end);
            if bed.len() > allowed_bed_len {
                bed.truncate(allowed_bed_len);
            }
        }
        mix_narration_and_bed_peak_safe(&mut timeline_48k, &bed, 0.84_f32);
    }

    // Stage 4 (Optional): MIT Meta AudioSeal 16 kHz Residual Watermarking (preserves 8-24 kHz studio air!)
    let mut watermark_applied = false;
    if watermark_enabled {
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
        &reports,
        video_overrun_policy,
    )?;

    let total_duration_sec = timeline_48k.len() as f32 / CANONICAL_SAMPLE_RATE as f32;
    let processing_time_sec = t0.elapsed().as_secs_f32();
    let overflow_count = reports.iter().filter(|r| r.overflow_conflict).count();

    on_progress(DubProgressEvent {
        stage: "done".into(),
        detail: format!(
            "Dubbed {:.1}s mono audio in {:.1}s ({} conflicts{}{})",
            total_duration_sec,
            processing_time_sec,
            overflow_count,
            if music_preserved { " • Music Preserved (Mono)" } else { "" },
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
        output_channels: 1,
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

    /// Zero-WAV in-memory streaming conversion entry point (Fix C Experiment 1 & 3):
    /// Shares the exact same Parakeet-TDT recognition, `normalize_for_tts`, and audited voice
    /// selection as `convert_phrase_wav`, while streaming decoded 24 kHz Mimi PCM batches
    /// incrementally via `on_pcm_chunk` as Flow-LM generates them!
    pub fn convert_pcm_16k_streaming<F>(
        &mut self,
        samples_16k: &[f32],
        voice_id: &str,
        glossary: &[(String, String)],
        mimi_batch_frames: usize,
        mut on_pcm_chunk: F,
    ) -> Result<StreamingPhraseMetrics, AiPipelineError>
    where
        F: FnMut(&[f32]),
    {
        let t_total = Instant::now();
        let duration_sec = samples_16k.len() as f32 / media::ASR_SAMPLE_RATE as f32;
        let chunk = vad::SpeechChunk {
            start_sample: 0,
            end_sample: samples_16k.len(),
            start_sec: 0.0,
            end_sec: duration_sec,
        };

        let t_asr = Instant::now();
        let seg = self
            .asr
            .transcribe_chunk(1, &chunk, samples_16k, &default_watchwords())?;
        let asr_ms = t_asr.elapsed().as_millis() as u64;

        let transcript = seg.map(|s| s.text).unwrap_or_default();
        if transcript.trim().is_empty() {
            return Ok(StreamingPhraseMetrics {
                transcript: String::new(),
                normalized_text: String::new(),
                voice_id: voice_id.to_string(),
                asr_ms,
                tts_first_chunk_ms: None,
                tts_total_ms: 0,
                total_ms: t_total.elapsed().as_millis() as u64,
                first_audio_from_start_ms: None,
                audio_samples_24k: 0,
                audio_duration_sec: 0.0,
            });
        }

        let t_tts = Instant::now();
        let mut tts_first_chunk_ms: Option<u64> = None;
        let mut first_audio_from_start_ms: Option<u64> = None;
        let mut total_samples_24k = 0usize;

        let normalized_text = self.tts.synthesize_streaming(
            &transcript,
            voice_id,
            glossary,
            mimi_batch_frames,
            |pcm_24k| {
                if !pcm_24k.is_empty() && tts_first_chunk_ms.is_none() {
                    tts_first_chunk_ms = Some(t_tts.elapsed().as_millis() as u64);
                    first_audio_from_start_ms = Some(t_total.elapsed().as_millis() as u64);
                }
                total_samples_24k += pcm_24k.len();
                on_pcm_chunk(pcm_24k);
            },
        )?;

        let tts_total_ms = t_tts.elapsed().as_millis() as u64;
        let audio_duration_sec = total_samples_24k as f32 / POCKET_TTS_SAMPLE_RATE as f32;

        Ok(StreamingPhraseMetrics {
            transcript,
            normalized_text,
            voice_id: voice_id.to_string(),
            asr_ms,
            tts_first_chunk_ms: if total_samples_24k > 0 {
                tts_first_chunk_ms
            } else {
                None
            },
            tts_total_ms,
            total_ms: t_total.elapsed().as_millis() as u64,
            first_audio_from_start_ms: if total_samples_24k > 0 {
                first_audio_from_start_ms
            } else {
                None
            },
            audio_samples_24k: total_samples_24k,
            audio_duration_sec,
        })
    }

    pub fn tts_mut(&mut self) -> &mut PocketTtsEngine {
        &mut self.tts
    }

    pub fn convert_phrase_wav(
        &mut self,
        captured_wav_path: &Path,
        out_wav_path: &Path,
        voice_id: &str,
        glossary: &[(String, String)],
    ) -> Result<LivePhraseResult, AiPipelineError> {
        let decoded = load_media_as_16k_mono(captured_wav_path)?;
        let mut full_pcm_24k = Vec::new();
        let m = self.convert_pcm_16k_streaming(
            &decoded.samples_16k,
            voice_id,
            glossary,
            12,
            |chunk| full_pcm_24k.extend_from_slice(chunk),
        )?;

        if !m.transcript.trim().is_empty() {
            write_wav_file(out_wav_path, &full_pcm_24k, POCKET_TTS_SAMPLE_RATE)?;
        }

        Ok(LivePhraseResult {
            transcript: m.transcript,
            normalized_text: m.normalized_text,
            voice_id: m.voice_id,
            asr_ms: m.asr_ms,
            tts_ms: m.tts_total_ms,
            total_ms: m.total_ms,
            audio_duration_sec: m.audio_duration_sec,
            wav_path: out_wav_path.to_string_lossy().to_string(),
            playback_error: None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct StreamingPhraseMetrics {
    pub transcript: String,
    pub normalized_text: String,
    pub voice_id: String,
    pub asr_ms: u64,
    pub tts_first_chunk_ms: Option<u64>,
    pub tts_total_ms: u64,
    pub total_ms: u64,
    pub first_audio_from_start_ms: Option<u64>,
    pub audio_samples_24k: usize,
    pub audio_duration_sec: f32,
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

    #[test]
    fn missing_optional_watermark_or_music_pack_fails_fast_instead_of_silent_skip() {
        let tmp = std::env::temp_dir().join(format!("accentflow-empty-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        // Populate minimal fake core runtime + TTS files so tts_ready & runtime_ready are true,
        // while leaving audioseal and htdemucs absent!
        std::fs::create_dir_all(models::ort_dll_path(&tmp).parent().unwrap()).unwrap();
        std::fs::write(models::ort_dll_path(&tmp), b"stub").unwrap();
        std::fs::write(models::ort_providers_dll_path(&tmp), b"stub").unwrap();
        let tts_dir = models::pocket_tts_dir(&tmp);
        std::fs::create_dir_all(models::pocket_voices_dir(&tmp)).unwrap();
        for f in [
            "bundle.json",
            "tokenizer.model",
            "text_conditioner.onnx",
            "flow_lm_main_int8.onnx",
            "flow_lm_flow_int8.onnx",
            "mimi_decoder_int8.onnx",
        ] {
            std::fs::write(tts_dir.join(f), b"stub").unwrap();
        }
        for v in models::AUDITED_VOICE_ALLOWLIST {
            std::fs::write(
                models::pocket_voices_dir(&tmp).join(format!("{}.safetensors", v.id)),
                b"stub",
            )
            .unwrap();
        }

        // Core only (both opt-in flags off) -> Ok
        assert!(validate_requested_packs(&tmp, false, false).is_ok());

        // Watermark checked without AudioSeal pack -> MUST fail fast!
        let err_wm = validate_requested_packs(&tmp, false, true).unwrap_err();
        assert!(
            matches!(err_wm, AiPipelineError::OptionalPackMissing { .. }),
            "expected OptionalPackMissing for watermark, got {err_wm:?}"
        );

        // Keep Music checked without HTDemucs pack -> MUST fail fast!
        let err_music = validate_requested_packs(&tmp, true, false).unwrap_err();
        assert!(
            matches!(err_music, AiPipelineError::OptionalPackMissing { .. }),
            "expected OptionalPackMissing for music, got {err_music:?}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
