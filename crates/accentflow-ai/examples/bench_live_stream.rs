use std::path::PathBuf;
use std::time::Instant;

use accentflow_ai::dubbing::write_wav_file;
use accentflow_ai::live_vad::{LiveVadConfig, StreamingSileroVad, LIVE_VAD_FRAME_SAMPLES};
use accentflow_ai::media::{load_media_as_16k_mono, ASR_SAMPLE_RATE};
use accentflow_ai::models::{default_models_dir, silero_vad_path};
use accentflow_ai::pocket_tts::POCKET_TTS_SAMPLE_RATE;
use accentflow_ai::runtime::ensure_ort_initialized;
use accentflow_ai::LivePhraseEngine;

/// Gate 2 Benchmark Harness (Fix C Experiments 1 & 3 + Path A vs Path B-lite):
/// 1. Validates stateful Mimi streaming at batch=12 vs batch=4 & batch=6 on the EXACT same latent sequence
///    (checking first-audio latency, total compute, sample count, and max boundary difference).
/// 2. Compares Path A (Push-to-Talk full utterance) vs Path B (Hands-Free Silero VAD clause-endpointing
///    + stateful Mimi streaming at batch=4) on identical recorded speech, logging exact timestamps,
///    first-audible-output delay from speech onset, clause transcripts, and playback duration vs input duration.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let in_wav = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("recordings/smoke-test.wav"));
    let voice_id = args.get(2).map(String::as_str).unwrap_or("stuart_bell");

    let models_dir = default_models_dir();
    let env = ensure_ort_initialized(&models_dir)?;
    let decoded = load_media_as_16k_mono(&in_wav)?;
    let glossary = vec![
        ("UPI".into(), "U P I".into()),
        ("K8s".into(), "Kubernetes".into()),
    ];

    println!("=== ACCENTFLOW GATE 2 BENCHMARK ===");
    println!(
        "Input: {} ({:.2}s @ {} Hz -> 16 kHz) | Voice: {}",
        in_wav.display(),
        decoded.duration_sec,
        decoded.original_sample_rate,
        voice_id
    );

    let mut engine = LivePhraseEngine::load(&models_dir)?;
    // Warm up voice state once (just like user clicking Warm Up)
    let _ = engine.convert_pcm_16k_streaming(&decoded.samples_16k[..decoded.samples_16k.len().min(16_000)], voice_id, &glossary, 12, |_| {})?;

    // =========================================================================
    // EXPERIMENT 3: Stateful Mimi Decoder Parity & Batch Size Latency Sweep
    // =========================================================================
    println!("\n--- Experiment 3: Stateful Mimi Decoder (Same Saved Latent Sequence) ---");
    let test_sentence = "Do not deploy version 2.15 before we verify the live British accent pipeline.";
    let (latents, norm_text) = engine
        .tts_mut()
        .generate_chunk_latents(test_sentence, voice_id, &glossary)?;
    println!("Prompt: {norm_text} ({} latent frames)", latents.len());

    let mut ref_pcm_12 = Vec::new();
    let t12 = Instant::now();
    let mut first_12 = None;
    engine
        .tts_mut()
        .decode_latents_streaming(&latents, 12, |chunk| {
            if first_12.is_none() {
                first_12 = Some(t12.elapsed().as_millis());
            }
            ref_pcm_12.extend_from_slice(chunk);
        })?;
    let total_12 = t12.elapsed().as_millis();
    println!(
        "  batch=12: first_chunk={} ms | total={} ms | samples={} ({:.2}s)",
        first_12.unwrap_or(total_12),
        total_12,
        ref_pcm_12.len(),
        ref_pcm_12.len() as f32 / POCKET_TTS_SAMPLE_RATE as f32
    );

    for batch_sz in [6usize, 4usize, 2usize] {
        let mut pcm = Vec::new();
        let t0 = Instant::now();
        let mut first_ms = None;
        let mut chunk_count = 0usize;
        engine
            .tts_mut()
            .decode_latents_streaming(&latents, batch_sz, |chunk| {
                if first_ms.is_none() {
                    first_ms = Some(t0.elapsed().as_millis());
                }
                chunk_count += 1;
                pcm.extend_from_slice(chunk);
            })?;
        let total_ms = t0.elapsed().as_millis();
        let max_diff = ref_pcm_12
            .iter()
            .zip(pcm.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "  batch={batch_sz:2}: first_chunk={:4} ms | total={:4} ms | chunks={:2} | samples={} | max_diff_vs_12={:.6}",
            first_ms.unwrap_or(total_ms),
            total_ms,
            chunk_count,
            pcm.len(),
            max_diff
        );
    }

    // =========================================================================
    // PATH A: Push-to-Talk Full Utterance (Batch=12 vs Streaming Batch=4)
    // =========================================================================
    println!("\n--- Path A: Push-to-Talk (Full Utterance, Release at End) ---");
    for batch_sz in [12usize, 4usize] {
        let mut pcm_out = Vec::new();
        let m = engine.convert_pcm_16k_streaming(
            &decoded.samples_16k,
            voice_id,
            &glossary,
            batch_sz,
            |c| pcm_out.extend_from_slice(c),
        )?;
        let onset_to_first_ms =
            (decoded.duration_sec * 1000.0) as u64 + m.first_audio_from_start_ms.unwrap_or(0);
        println!(
            "  PTT (mimi_batch={batch_sz:2}): ASR={}ms | TTS_first={:?}ms | TTS_total={}ms | release->first={:?}ms | onset->first={}ms | out_audio={:.2}s",
            m.asr_ms,
            m.tts_first_chunk_ms,
            m.tts_total_ms,
            m.first_audio_from_start_ms,
            onset_to_first_ms,
            m.audio_duration_sec
        );
        println!("    Transcript: \"{}\"", m.transcript);
        if batch_sz == 4 {
            write_wav_file(
                &PathBuf::from("recordings/bench-path-a-ptt.wav"),
                &pcm_out,
                POCKET_TTS_SAMPLE_RATE,
            )?;
        }
    }

    // =========================================================================
    // PATH B: Hands-Free Silero VAD Clause-Endpointing + Mimi Streaming (batch=4)
    // =========================================================================
    println!("\n--- Path B: Hands-Free Silero VAD Clauses + Stateful Mimi Streaming (batch=4) ---");
    let mut live_vad =
        StreamingSileroVad::load(&env, &silero_vad_path(&models_dir), LiveVadConfig::default())?;
    let mut clauses = Vec::new();
    for frame in decoded.samples_16k.chunks(LIVE_VAD_FRAME_SAMPLES) {
        clauses.extend(live_vad.push_samples_16k(frame)?);
    }
    if let Some(c) = live_vad.flush()? {
        clauses.push(c);
    }

    println!(
        "  Silero LiveVadPolicy emitted {} clause(s) (rejected {} short transients):",
        clauses.len(),
        live_vad.stats().rejected_short_transients
    );

    let mut path_b_audio = Vec::new();
    let mut total_in_speech_sec = 0.0_f32;
    let mut total_out_speech_sec = 0.0_f32;
    let mut first_clause_onset_to_audio_ms: Option<u64> = None;

    for c in &clauses {
        let clause_in_sec = c.samples_16k.len() as f32 / ASR_SAMPLE_RATE as f32;
        total_in_speech_sec += clause_in_sec;
        let mut chunk_pcm = Vec::new();
        let m = engine.convert_pcm_16k_streaming(&c.samples_16k, voice_id, &glossary, 4, |ch| {
            chunk_pcm.extend_from_slice(ch);
        })?;
        total_out_speech_sec += m.audio_duration_sec;
        let trigger_sec = match c.reason {
            accentflow_ai::live_vad::ClauseEndReason::Pause => c.end_sec + 0.32,
            accentflow_ai::live_vad::ClauseEndReason::ValleyCap
            | accentflow_ai::live_vad::ClauseEndReason::Flush => c.end_sec,
        };
        let est_onset_to_first_pcm_ms =
            ((trigger_sec - c.start_sec) * 1000.0) as u64 + m.first_audio_from_start_ms.unwrap_or(0);
        if first_clause_onset_to_audio_ms.is_none() && !m.transcript.trim().is_empty() {
            first_clause_onset_to_audio_ms = Some(est_onset_to_first_pcm_ms);
        }
        println!(
            "  Clause #{} ({:.2}s–{:.2}s, {:?}): ASR={}ms | TTS_first={:?}ms | TTS_total={}ms | est_onset->first_pcm={}ms | in={:.2}s -> out={:.2}s",
            c.clause_id,
            c.start_sec,
            c.end_sec,
            c.reason,
            m.asr_ms,
            m.tts_first_chunk_ms,
            m.tts_total_ms,
            est_onset_to_first_pcm_ms,
            clause_in_sec,
            m.audio_duration_sec
        );
        println!("    Transcript: \"{}\"", m.transcript);
        path_b_audio.extend_from_slice(&chunk_pcm);
    }

    if !path_b_audio.is_empty() {
        write_wav_file(
            &PathBuf::from("recordings/bench-path-b-handsfree.wav"),
            &path_b_audio,
            POCKET_TTS_SAMPLE_RATE,
        )?;
    }

    let duration_ratio = if total_in_speech_sec > 0.01 {
        total_out_speech_sec / total_in_speech_sec
    } else {
        0.0
    };
    println!(
        "\nSummary: Path B first_clause_onset->first_audio={} ms | total_in={:.2}s -> total_out={:.2}s (duration ratio {:.2}x)",
        first_clause_onset_to_audio_ms.unwrap_or(0),
        total_in_speech_sec,
        total_out_speech_sec,
        duration_ratio
    );
    Ok(())
}
