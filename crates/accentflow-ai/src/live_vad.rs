use std::collections::VecDeque;
use std::path::Path;

use ndarray::{Array1, Array2, Array3};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;

use crate::media::ASR_SAMPLE_RATE;
use crate::vad::VadError;

/// Silero VAD v5 contract: 512 new samples (32 ms @ 16 kHz) + 64 rolling context samples = 576.
pub const LIVE_VAD_FRAME_SAMPLES: usize = 512;
const LIVE_VAD_CONTEXT_SAMPLES: usize = 64;
const LIVE_VAD_TOTAL_INPUT: usize = LIVE_VAD_FRAME_SAMPLES + LIVE_VAD_CONTEXT_SAMPLES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClauseEndReason {
    /// Natural conversational pause (`min_silence_frames` reached).
    Pause,
    /// Continuous speech hit `hard_max_frames` (~4 s) and split at the lowest-VAD valley.
    ValleyCap,
    /// Explicit end-of-stream / manual flush.
    Flush,
}

#[derive(Debug, Clone)]
pub struct LiveClause {
    pub clause_id: usize,
    pub start_sample: usize,
    pub end_sample: usize,
    pub start_sec: f32,
    pub end_sec: f32,
    pub peak_prob: f32,
    pub reason: ClauseEndReason,
    pub samples_16k: Vec<f32>,
}

/// Starting tuning parameters for `LiveVadPolicy` (strictly separate from Studio's quiet-file fallback).
/// Must be validated against real spoken short replies ("no", "yes", "stop") and real clicks/breaths
/// before finalizing defaults for live calls.
#[derive(Debug, Clone, Copy)]
pub struct LiveVadConfig {
    /// Frame-level probability threshold to enter/continue speech.
    pub speech_threshold: f32,
    /// Required peak probability for short utterances (< 7 frames / 224 ms) to survive click/breath filtering.
    pub short_reply_peak_prob: f32,
    /// Minimum speech frames (3 frames = 96 ms @ 32 ms/frame). Rejects 1–2 frame clicks/pops.
    pub min_speech_frames: usize,
    /// Consecutive non-speech frames required to emit a paused clause (10 frames = 320 ms).
    pub min_silence_frames: usize,
    /// Leading pre-roll frames kept before speech onset (4 frames = 128 ms) to preserve plosive onsets.
    pub pre_roll_frames: usize,
    /// Trailing post-roll frames retained after last speech frame (2 frames = 64 ms).
    pub post_roll_frames: usize,
    /// Start of valley search window for nonstop speech (84 frames ≈ 2.69 s).
    pub soft_max_frames: usize,
    /// Hard ceiling before forcing a valley split on nonstop speech (125 frames = 4.00 s).
    pub hard_max_frames: usize,
    /// Minimum frame RMS energy (~ -48 dBFS) required for a candidate utterance.
    pub min_rms_floor: f32,
}

impl Default for LiveVadConfig {
    fn default() -> Self {
        Self {
            speech_threshold: 0.45,
            short_reply_peak_prob: 0.70,
            min_speech_frames: 3,
            min_silence_frames: 10,
            pre_roll_frames: 4,
            post_roll_frames: 2,
            soft_max_frames: 84,
            hard_max_frames: 125,
            min_rms_floor: 0.004,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LiveVadStats {
    pub frames_processed: usize,
    pub clauses_emitted: usize,
    pub rejected_short_transients: usize,
}

/// Stateful, zero-fallback Live VAD policy designed for hands-free calls:
/// - Pure silence NEVER emits a recognition job.
/// - Short high-confidence replies ("no", "yes", "stop" >= 96 ms, peak >= 0.70) survive even when
///   followed by a pause and a longer utterance ("no... send it").
/// - Brief clicks/pops (< 96 ms) or low-energy noise bursts are rejected.
/// - Sustained uninterrupted speech splits cleanly at lowest-VAD valleys <= 4.0 s.
pub struct LiveVadPolicy {
    cfg: LiveVadConfig,
    pre_roll: VecDeque<(usize, Vec<f32>)>,
    in_speech: bool,
    active_frames: Vec<Vec<f32>>,
    active_probs: Vec<f32>,
    active_start_sample: usize,
    speech_frame_count: usize,
    silence_run: usize,
    peak_prob: f32,
    peak_rms: f32,
    total_samples_seen: usize,
    next_clause_id: usize,
    stats: LiveVadStats,
}

impl LiveVadPolicy {
    pub fn new(cfg: LiveVadConfig) -> Self {
        Self {
            cfg,
            pre_roll: VecDeque::with_capacity(cfg.pre_roll_frames + 1),
            in_speech: false,
            active_frames: Vec::new(),
            active_probs: Vec::new(),
            active_start_sample: 0,
            speech_frame_count: 0,
            silence_run: 0,
            peak_prob: 0.0,
            peak_rms: 0.0,
            total_samples_seen: 0,
            next_clause_id: 1,
            stats: LiveVadStats::default(),
        }
    }

    pub fn stats(&self) -> &LiveVadStats {
        &self.stats
    }

    pub fn reset(&mut self) {
        self.pre_roll.clear();
        self.in_speech = false;
        self.active_frames.clear();
        self.active_probs.clear();
        self.active_start_sample = self.total_samples_seen;
        self.speech_frame_count = 0;
        self.silence_run = 0;
        self.peak_prob = 0.0;
        self.peak_rms = 0.0;
    }

    /// Feeds one 512-sample (32 ms) 16 kHz frame and its Silero speech probability.
    /// Returns `Some(LiveClause)` whenever a clause finalizes via pause or valley cap.
    pub fn push_frame(&mut self, frame_samples: &[f32], prob: f32) -> Option<LiveClause> {
        let frame_start = self.total_samples_seen;
        let frame_len = frame_samples.len();
        self.total_samples_seen += frame_len;
        self.stats.frames_processed += 1;

        let rms = frame_rms(frame_samples);
        let is_speech = prob >= self.cfg.speech_threshold && rms >= self.cfg.min_rms_floor;

        if !self.in_speech {
            if is_speech {
                // Seed active buffer with pre-roll frames so onset consonants are preserved
                self.in_speech = true;
                self.active_frames.clear();
                self.active_probs.clear();
                if let Some((first_start, _)) = self.pre_roll.front() {
                    self.active_start_sample = *first_start;
                } else {
                    self.active_start_sample = frame_start;
                }
                while let Some((_, pre_f)) = self.pre_roll.pop_front() {
                    self.active_frames.push(pre_f);
                    self.active_probs.push(0.0);
                }
                self.active_frames.push(frame_samples.to_vec());
                self.active_probs.push(prob);
                self.speech_frame_count = 1;
                self.silence_run = 0;
                self.peak_prob = prob;
                self.peak_rms = rms;
            } else {
                if self.cfg.pre_roll_frames > 0 {
                    if self.pre_roll.len() >= self.cfg.pre_roll_frames {
                        self.pre_roll.pop_front();
                    }
                    self.pre_roll.push_back((frame_start, frame_samples.to_vec()));
                }
            }
            return None;
        }

        // Currently in speech
        self.active_frames.push(frame_samples.to_vec());
        self.active_probs.push(prob);
        if is_speech {
            self.speech_frame_count += 1;
            self.silence_run = 0;
            if prob > self.peak_prob {
                self.peak_prob = prob;
            }
            if rms > self.peak_rms {
                self.peak_rms = rms;
            }
        } else {
            self.silence_run += 1;
        }

        // Case 1: Pause reached -> emit finalized clause (or reject transient click/breath)
        if self.silence_run >= self.cfg.min_silence_frames {
            let trim_tail = self.silence_run.saturating_sub(self.cfg.post_roll_frames);
            let keep_frames = self.active_frames.len().saturating_sub(trim_tail);
            return self.finalize_active(keep_frames, ClauseEndReason::Pause);
        }

        // Case 2: Continuous speech hit hard ceiling (~4.0 s) -> split cleanly at lowest-VAD valley
        if self.active_frames.len() >= self.cfg.hard_max_frames {
            let search_lo = self
                .cfg
                .soft_max_frames
                .min(self.active_frames.len().saturating_sub(1));
            let search_hi = self.active_frames.len();
            let mut best_split = search_hi;
            let mut best_prob = f32::MAX;
            for idx in search_lo..search_hi {
                if self.active_probs[idx] < best_prob {
                    best_prob = self.active_probs[idx];
                    best_split = idx + 1;
                }
            }
            let split_idx = best_split.clamp(1, self.active_frames.len());
            return self.emit_prefix_and_keep_tail(split_idx);
        }

        None
    }

    /// Flushes any active valid speech at end-of-stream (returns `None` on silence or rejected click).
    pub fn flush(&mut self) -> Option<LiveClause> {
        if !self.in_speech {
            return None;
        }
        let trim_tail = self.silence_run.saturating_sub(self.cfg.post_roll_frames);
        let keep_frames = self.active_frames.len().saturating_sub(trim_tail);
        self.finalize_active(keep_frames, ClauseEndReason::Flush)
    }

    fn qualifies(&self) -> bool {
        if self.speech_frame_count < self.cfg.min_speech_frames {
            return false;
        }
        if self.peak_rms < self.cfg.min_rms_floor {
            return false;
        }
        // Short replies (3..6 frames = 96..192 ms) require strong peak confidence to reject clicks/breaths
        if self.speech_frame_count < 7 && self.peak_prob < self.cfg.short_reply_peak_prob {
            return false;
        }
        true
    }

    fn finalize_active(&mut self, keep_frames: usize, reason: ClauseEndReason) -> Option<LiveClause> {
        let qualified = self.qualifies() && keep_frames > 0;
        let out = if qualified {
            let mut pcm = Vec::with_capacity(keep_frames * LIVE_VAD_FRAME_SAMPLES);
            for f in self.active_frames.iter().take(keep_frames) {
                pcm.extend_from_slice(f);
            }
            let start_sample = self.active_start_sample;
            let end_sample = start_sample + pcm.len();
            let clause = LiveClause {
                clause_id: self.next_clause_id,
                start_sample,
                end_sample,
                start_sec: start_sample as f32 / ASR_SAMPLE_RATE as f32,
                end_sec: end_sample as f32 / ASR_SAMPLE_RATE as f32,
                peak_prob: self.peak_prob,
                reason,
                samples_16k: pcm,
            };
            self.next_clause_id += 1;
            self.stats.clauses_emitted += 1;
            Some(clause)
        } else {
            self.stats.rejected_short_transients += 1;
            None
        };

        self.in_speech = false;
        self.active_frames.clear();
        self.active_probs.clear();
        self.speech_frame_count = 0;
        self.silence_run = 0;
        self.peak_prob = 0.0;
        self.peak_rms = 0.0;
        out
    }

    fn emit_prefix_and_keep_tail(&mut self, split_idx: usize) -> Option<LiveClause> {
        let mut pcm = Vec::with_capacity(split_idx * LIVE_VAD_FRAME_SAMPLES);
        for f in self.active_frames.drain(..split_idx) {
            pcm.extend_from_slice(&f);
        }
        let emitted_probs: Vec<f32> = self.active_probs.drain(..split_idx).collect();
        let emitted_peak = emitted_probs.into_iter().fold(0.0_f32, f32::max);

        let start_sample = self.active_start_sample;
        let end_sample = start_sample + pcm.len();
        self.active_start_sample = end_sample;

        // Recompute remaining tail stats cleanly
        self.speech_frame_count = self
            .active_probs
            .iter()
            .filter(|&&p| p >= self.cfg.speech_threshold)
            .count();
        self.peak_prob = self.active_probs.iter().copied().fold(0.0_f32, f32::max);
        self.peak_rms = self
            .active_frames
            .iter()
            .map(|f| frame_rms(f))
            .fold(0.0_f32, f32::max);
        self.silence_run = self
            .active_probs
            .iter()
            .rev()
            .take_while(|&&p| p < self.cfg.speech_threshold)
            .count();
        if self.active_frames.is_empty() {
            self.in_speech = false;
        }

        let clause = LiveClause {
            clause_id: self.next_clause_id,
            start_sample,
            end_sample,
            start_sec: start_sample as f32 / ASR_SAMPLE_RATE as f32,
            end_sec: end_sample as f32 / ASR_SAMPLE_RATE as f32,
            peak_prob: emitted_peak,
            reason: ClauseEndReason::ValleyCap,
            samples_16k: pcm,
        };
        self.next_clause_id += 1;
        self.stats.clauses_emitted += 1;
        Some(clause)
    }
}

fn frame_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

/// Persistent warm Silero VAD v5 runner for live frame-by-frame hands-free clause endpointing.
pub struct StreamingSileroVad {
    session: Session,
    context: [f32; LIVE_VAD_CONTEXT_SAMPLES],
    state: Array3<f32>,
    sr_arr: Array1<i64>,
    input_buf: Array2<f32>,
    pending_16k: Vec<f32>,
    policy: LiveVadPolicy,
}

impl StreamingSileroVad {
    pub fn load(
        env: &Environment,
        vad_model_path: &Path,
        cfg: LiveVadConfig,
    ) -> Result<Self, VadError> {
        let session = Session::builder(env)
            .map_err(|e| VadError::Ort(e.to_string()))?
            .with_intra_threads(2)
            .map_err(|e| VadError::Ort(e.to_string()))?
            .commit_from_file(vad_model_path)
            .map_err(|e| VadError::Ort(e.to_string()))?;

        Ok(Self {
            session,
            context: [0.0; LIVE_VAD_CONTEXT_SAMPLES],
            state: Array3::<f32>::zeros((2, 1, 128)),
            sr_arr: Array1::<i64>::from_vec(vec![ASR_SAMPLE_RATE as i64]),
            input_buf: Array2::<f32>::zeros((1, LIVE_VAD_TOTAL_INPUT)),
            pending_16k: Vec::with_capacity(LIVE_VAD_FRAME_SAMPLES * 4),
            policy: LiveVadPolicy::new(cfg),
        })
    }

    pub fn reset(&mut self) {
        self.context.fill(0.0);
        self.state.fill(0.0);
        self.pending_16k.clear();
        self.policy.reset();
    }

    pub fn stats(&self) -> &LiveVadStats {
        self.policy.stats()
    }

    /// Feeds arbitrary-length 16 kHz mono PCM chunks and returns any finalized `LiveClause`s.
    pub fn push_samples_16k(&mut self, samples_16k: &[f32]) -> Result<Vec<LiveClause>, VadError> {
        self.pending_16k.extend_from_slice(samples_16k);
        let mut emitted = Vec::new();

        while self.pending_16k.len() >= LIVE_VAD_FRAME_SAMPLES {
            let frame: Vec<f32> = self.pending_16k.drain(..LIVE_VAD_FRAME_SAMPLES).collect();
            let prob = self.infer_frame(&frame)?;
            if let Some(clause) = self.policy.push_frame(&frame, prob) {
                emitted.push(clause);
            }
        }
        Ok(emitted)
    }

    /// Flushes any trailing buffered speech at end-of-call / stop.
    pub fn flush(&mut self) -> Result<Option<LiveClause>, VadError> {
        if !self.pending_16k.is_empty() {
            let mut pad = std::mem::take(&mut self.pending_16k);
            pad.resize(LIVE_VAD_FRAME_SAMPLES, 0.0);
            let prob = self.infer_frame(&pad)?;
            if let Some(clause) = self.policy.push_frame(&pad, prob) {
                return Ok(Some(clause));
            }
        }
        Ok(self.policy.flush())
    }

    fn infer_frame(&mut self, frame_512: &[f32]) -> Result<f32, VadError> {
        for i in 0..LIVE_VAD_CONTEXT_SAMPLES {
            self.input_buf[[0, i]] = self.context[i];
        }
        for i in 0..LIVE_VAD_FRAME_SAMPLES {
            self.input_buf[[0, LIVE_VAD_CONTEXT_SAMPLES + i]] = frame_512[i];
        }
        for i in 0..LIVE_VAD_CONTEXT_SAMPLES {
            self.context[i] = self.input_buf[[0, LIVE_VAD_TOTAL_INPUT - LIVE_VAD_CONTEXT_SAMPLES + i]];
        }

        let in_tensor = TensorRef::from_array_view(self.input_buf.view())
            .map_err(|e| VadError::Ort(e.to_string()))?;
        let state_tensor = TensorRef::from_array_view(self.state.view())
            .map_err(|e| VadError::Ort(e.to_string()))?;
        let sr_tensor = TensorRef::from_array_view(self.sr_arr.view())
            .map_err(|e| VadError::Ort(e.to_string()))?;

        let outputs = self
            .session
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

        let (_st_shape, st_data) = outputs["stateN"]
            .try_extract_tensor::<f32>()
            .map_err(|e| VadError::Ort(e.to_string()))?;
        if st_data.len() == 2 * 128 {
            self.state.as_slice_mut().unwrap().copy_from_slice(st_data);
        }

        Ok(prob)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speech_frame() -> Vec<f32> {
        (0..LIVE_VAD_FRAME_SAMPLES)
            .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect()
    }

    fn silent_frame() -> Vec<f32> {
        vec![0.0_f32; LIVE_VAD_FRAME_SAMPLES]
    }

    #[test]
    fn silence_never_emits_live_recognition_jobs() {
        let mut vad = LiveVadPolicy::new(LiveVadConfig::default());
        let sil = silent_frame();
        let mut emitted = Vec::new();
        for _ in 0..312 {
            // ~10 seconds of pure silence
            if let Some(c) = vad.push_frame(&sil, 0.01) {
                emitted.push(c);
            }
        }
        if let Some(c) = vad.flush() {
            emitted.push(c);
        }
        assert!(
            emitted.is_empty(),
            "Live VAD must NEVER emit chunks on pure silence (unlike Studio fallback)"
        );
    }

    #[test]
    fn short_high_confidence_no_survives_both_alone_and_before_longer_utterance() {
        let sp = speech_frame();
        let sil = silent_frame();

        // Case 1: Isolated 128 ms (4 frames) "no" at peak 0.92
        let mut vad1 = LiveVadPolicy::new(LiveVadConfig::default());
        let mut out1 = Vec::new();
        for i in 0..60 {
            let (f, p) = if (10..14).contains(&i) {
                (&sp, 0.92)
            } else {
                (&sil, 0.01)
            };
            if let Some(c) = vad1.push_frame(f, p) {
                out1.push(c);
            }
        }
        assert_eq!(out1.len(), 1, "Isolated short 'no' (128 ms) must be preserved");
        assert_eq!(out1[0].reason, ClauseEndReason::Pause);

        // Case 2: Short "no" (128 ms) + 600 ms pause + "send it" (960 ms) -> BOTH survive!
        let mut vad2 = LiveVadPolicy::new(LiveVadConfig::default());
        let mut out2 = Vec::new();
        for i in 0..125 {
            let (f, p) = if (10..14).contains(&i) {
                (&sp, 0.92)
            } else if (35..65).contains(&i) {
                (&sp, 0.95)
            } else {
                (&sil, 0.01)
            };
            if let Some(c) = vad2.push_frame(f, p) {
                out2.push(c);
            }
        }
        assert_eq!(
            out2.len(),
            2,
            "Both short 'no' AND following 'send it' MUST survive (never drop negation!)"
        );
    }

    #[test]
    fn short_click_or_low_confidence_breath_is_rejected() {
        let sp = speech_frame();
        let sil = silent_frame();

        let mut vad = LiveVadPolicy::new(LiveVadConfig::default());
        let mut out = Vec::new();
        // 1. 2-frame (64 ms) sharp click at prob 0.95 -> rejected (< 3 frames)
        for i in 0..30 {
            let (f, p) = if (5..7).contains(&i) {
                (&sp, 0.95)
            } else {
                (&sil, 0.01)
            };
            if let Some(c) = vad.push_frame(f, p) {
                out.push(c);
            }
        }
        // 2. 4-frame (128 ms) low-confidence breath at prob 0.52 (< 0.70 short_reply_peak_prob) -> rejected
        for i in 0..30 {
            let (f, p) = if (5..9).contains(&i) {
                (&sp, 0.52)
            } else {
                (&sil, 0.01)
            };
            if let Some(c) = vad.push_frame(f, p) {
                out.push(c);
            }
        }
        assert!(out.is_empty(), "Clicks and weak breaths must be rejected");
        assert_eq!(vad.stats().rejected_short_transients, 2);
    }

    #[test]
    fn sustained_nonstop_speech_splits_at_valleys_under_4s_cap() {
        let sp = speech_frame();
        let mut vad = LiveVadPolicy::new(LiveVadConfig::default());
        let mut out = Vec::new();

        // 10 seconds (312 frames) of continuous speech with slight breathing dips every ~100 frames
        for i in 0..312 {
            let p = if i == 100 || i == 205 { 0.50 } else { 0.95 };
            if let Some(c) = vad.push_frame(&sp, p) {
                out.push(c);
            }
        }
        if let Some(c) = vad.flush() {
            out.push(c);
        }

        assert!(
            out.len() >= 3,
            "10 s uninterrupted speech must emit >= 3 streaming clauses, got {}",
            out.len()
        );
        for c in &out {
            assert!(
                c.end_sec - c.start_sec <= 4.01,
                "live clause exceeded 4.0 s ceiling: {:.2} s",
                c.end_sec - c.start_sec
            );
        }
        assert_eq!(out[0].reason, ClauseEndReason::ValleyCap);
    }
}
