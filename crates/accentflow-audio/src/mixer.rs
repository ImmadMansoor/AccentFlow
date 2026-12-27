use std::collections::VecDeque;

use accentflow_protocol::{OutputMode, CANONICAL_SAMPLE_RATE};
use ringbuf::traits::{Consumer, Observer};
use rubato::{
    FastFixedOut, PolynomialDegree, Resampler, SincFixedIn, SincInterpolationParameters,
    SincInterpolationType, WindowFunction,
};

/// Target fill level of the dual-clock Enhanced SPSC ring buffer (15 ms @ 48 kHz = 720 samples).
pub const TARGET_FILL_SAMPLES: usize = 720;
/// Total capacity of the dual-clock Enhanced SPSC ring buffer (30 ms @ 48 kHz = 1,440 samples).
pub const RINGBUF_CAPACITY_SAMPLES: usize = 1_440;
/// Capacity of the Converted SPSC ring buffer fed by the off-render backpressured worker (80 ms @ 48 kHz).
pub const CONVERTED_RINGBUF_CAPACITY_SAMPLES: usize = 3_840;
/// Maximum allowed relative ASRC ratio swing (+/- 2,000 ppm = +/- 0.002).
const MAX_ASRC_RATIO_DELTA: f64 = 0.002;
/// Maximum slew rate per 10 ms frame (<10 ppm/s -> 0.1 ppm per 10 ms).
const MAX_ASRC_SLEW_PER_FRAME: f64 = 1e-7;
/// 5 ms raised-cosine xrun smoothing ramp @ 48 kHz.
const XRUN_FADE_SAMPLES: usize = 240;

#[derive(Debug, Clone, Copy, Default)]
pub struct RenderStepMetrics {
    pub ringbuf_fill_ms: f32,
    pub asrc_ppm_offset: f32,
    pub xruns_added: u64,
    pub converted_active: bool,
}

/// Pure-Rust, hardware-independent exclusive output mixer owned by the render thread.
///
/// Guarantees:
/// - Exactly ONE source (`Muted`, `Enhanced`, or `Converted`) drives the virtual cable at any sample.
/// - Advancing `generation` synchronously flushes BOTH rings, `out_mono_fifo`, and resampler state
///   so stale audio from a previous mode or muted turn can never leak after unmuting.
/// - PI DLL clock drift correction runs ONLY in `Enhanced` mode; `Converted` mode pins the
///   render resampler to the exact nominal `render_sr / 48000` ratio and counts starvation only
///   when converted playback is actively expected.
pub struct ExclusiveOutputMixer {
    render_sr: u32,
    asrc: FastFixedOut<f32>,
    in_scratch: Vec<Vec<f32>>,
    out_mono_fifo: VecDeque<f32>,
    ewma_fill: f64,
    integral_err: f64,
    current_rel_ratio: f64,
    fade_in_remaining: usize,
    last_mode: OutputMode,
    applied_generation: u64,
}

impl ExclusiveOutputMixer {
    pub fn new(render_sr: u32) -> Result<Self, String> {
        let nominal_ratio = render_sr as f64 / CANONICAL_SAMPLE_RATE as f64;
        let out_chunk = ((render_sr as f64 * 0.010).round() as usize).max(64);
        let asrc = FastFixedOut::<f32>::new(
            nominal_ratio,
            1.01,
            PolynomialDegree::Cubic,
            out_chunk,
            1,
        )
        .map_err(|e| e.to_string())?;
        let max_in = asrc.input_frames_max();
        Ok(Self {
            render_sr,
            asrc,
            in_scratch: vec![vec![0.0_f32; max_in]],
            out_mono_fifo: VecDeque::with_capacity(4096),
            ewma_fill: TARGET_FILL_SAMPLES as f64,
            integral_err: 0.0,
            current_rel_ratio: 1.0,
            fade_in_remaining: 0,
            last_mode: OutputMode::Muted,
            applied_generation: 0,
        })
    }

    pub fn applied_generation(&self) -> u64 {
        self.applied_generation
    }

    pub fn render_sample_rate(&self) -> u32 {
        self.render_sr
    }

    /// Synchronously clears output FIFO, both rings, and resampler history.
    pub fn flush_all<CE, CC>(
        &mut self,
        enhanced_cons: &mut CE,
        converted_cons: &mut CC,
        new_mode: OutputMode,
        new_generation: u64,
    ) where
        CE: Consumer<Item = f32> + Observer,
        CC: Consumer<Item = f32> + Observer,
    {
        self.out_mono_fifo.clear();
        self.asrc.reset();
        self.ewma_fill = TARGET_FILL_SAMPLES as f64;
        self.integral_err = 0.0;
        self.current_rel_ratio = 1.0;
        let _ = self.asrc.set_resample_ratio_relative(1.0, true);
        self.fade_in_remaining = 0;

        // Drain any stale samples from both SPSC rings so nothing from the prior turn leaks
        let mut discard = [0.0_f32; 512];
        while enhanced_cons.pop_slice(&mut discard) > 0 {}
        while converted_cons.pop_slice(&mut discard) > 0 {}

        self.last_mode = new_mode;
        self.applied_generation = new_generation;
    }

    /// Renders exactly `frames_needed` mono f32 samples for the virtual output endpoint.
    ///
    /// `converted_expected` indicates whether the off-render converted playback worker currently
    /// has an active job for `generation`. When false in `Converted` mode, silence is emitted
    /// without incrementing xrun counters.
    pub fn render_frames<CE, CC>(
        &mut self,
        mode: OutputMode,
        generation: u64,
        converted_expected: bool,
        enhanced_cons: &mut CE,
        converted_cons: &mut CC,
        frames_needed: usize,
        out_samples: &mut Vec<f32>,
    ) -> RenderStepMetrics
    where
        CE: Consumer<Item = f32> + Observer,
        CC: Consumer<Item = f32> + Observer,
    {
        out_samples.clear();
        if frames_needed == 0 {
            return RenderStepMetrics::default();
        }

        if generation != self.applied_generation || mode != self.last_mode {
            self.flush_all(enhanced_cons, converted_cons, mode, generation);
        }

        let mut metrics = RenderStepMetrics::default();
        let mut discard = [0.0_f32; 512];

        match mode {
            OutputMode::Muted => {
                // Keep both rings drained so stale audio never accumulates while muted
                while enhanced_cons.pop_slice(&mut discard) > 0 {}
                while converted_cons.pop_slice(&mut discard) > 0 {}
                out_samples.resize(frames_needed, 0.0);
                metrics.ringbuf_fill_ms = 0.0;
                metrics.asrc_ppm_offset = 0.0;
                metrics.converted_active = false;
                return metrics;
            }
            OutputMode::Enhanced => {
                // Ensure Converted ring stays empty while Enhanced owns the output
                while converted_cons.pop_slice(&mut discard) > 0 {}

                while self.out_mono_fifo.len() < frames_needed {
                    let fill = enhanced_cons.occupied_len();
                    self.ewma_fill = 0.96 * self.ewma_fill + 0.04 * (fill as f64);
                    let err_norm =
                        (self.ewma_fill - TARGET_FILL_SAMPLES as f64) / TARGET_FILL_SAMPLES as f64;
                    self.integral_err = (self.integral_err + err_norm * 1e-5)
                        .clamp(-MAX_ASRC_RATIO_DELTA, MAX_ASRC_RATIO_DELTA);
                    let desired_delta = (-err_norm * 0.0008 - self.integral_err)
                        .clamp(-MAX_ASRC_RATIO_DELTA, MAX_ASRC_RATIO_DELTA);
                    let desired_rel = 1.0 + desired_delta;
                    let step = (desired_rel - self.current_rel_ratio)
                        .clamp(-MAX_ASRC_SLEW_PER_FRAME, MAX_ASRC_SLEW_PER_FRAME);
                    self.current_rel_ratio += step;
                    let _ = self
                        .asrc
                        .set_resample_ratio_relative(self.current_rel_ratio, true);

                    let needed_in = self.asrc.input_frames_next();
                    if self.in_scratch[0].len() < needed_in {
                        self.in_scratch[0].resize(needed_in, 0.0);
                    }
                    let popped = enhanced_cons.pop_slice(&mut self.in_scratch[0][..needed_in]);
                    if popped < needed_in {
                        self.in_scratch[0][popped..needed_in].fill(0.0);
                        self.fade_in_remaining = XRUN_FADE_SAMPLES;
                        metrics.xruns_added += 1;
                    }

                    let in_slice = [&self.in_scratch[0][..needed_in]];
                    if let Ok(out) = self.asrc.process(&in_slice, None) {
                        if let Some(ch0) = out.first() {
                            for &raw in ch0 {
                                let sample = if self.fade_in_remaining > 0 {
                                    let idx = XRUN_FADE_SAMPLES - self.fade_in_remaining;
                                    self.fade_in_remaining -= 1;
                                    let w = 0.5
                                        * (1.0
                                            - (std::f32::consts::PI * idx as f32
                                                / XRUN_FADE_SAMPLES as f32)
                                                .cos());
                                    raw * w
                                } else {
                                    raw
                                };
                                self.out_mono_fifo.push_back(sample);
                            }
                        }
                    }

                    metrics.ringbuf_fill_ms =
                        fill as f32 / (CANONICAL_SAMPLE_RATE as f32 / 1000.0);
                    metrics.asrc_ppm_offset = ((self.current_rel_ratio - 1.0) * 1_000_000.0) as f32;
                }
            }
            OutputMode::Converted => {
                // Strictly discard any Enhanced mic samples so original speech can NEVER leak
                while enhanced_cons.pop_slice(&mut discard) > 0 {}

                // Pin relative ratio to exact 1.0 (fixed nominal render_sr / 48000, NO PI DLL!)
                if (self.current_rel_ratio - 1.0).abs() > f64::EPSILON {
                    self.current_rel_ratio = 1.0;
                    let _ = self.asrc.set_resample_ratio_relative(1.0, true);
                }

                let avail_converted = converted_cons.occupied_len();
                let has_audio = avail_converted > 0 || !self.out_mono_fifo.is_empty();
                metrics.converted_active = has_audio || converted_expected;

                if !has_audio && !converted_expected {
                    // Idle between converted phrases: emit pure silence without counting xruns
                    out_samples.resize(frames_needed, 0.0);
                    metrics.ringbuf_fill_ms = 0.0;
                    metrics.asrc_ppm_offset = 0.0;
                    return metrics;
                }

                while self.out_mono_fifo.len() < frames_needed {
                    let fill = converted_cons.occupied_len();
                    let needed_in = self.asrc.input_frames_next();
                    if self.in_scratch[0].len() < needed_in {
                        self.in_scratch[0].resize(needed_in, 0.0);
                    }
                    let popped = converted_cons.pop_slice(&mut self.in_scratch[0][..needed_in]);
                    if popped < needed_in {
                        self.in_scratch[0][popped..needed_in].fill(0.0);
                        // Count starvation ONLY when converted playback is actively expected
                        if converted_expected && popped == 0 {
                            metrics.xruns_added += 1;
                        }
                    }

                    let in_slice = [&self.in_scratch[0][..needed_in]];
                    if let Ok(out) = self.asrc.process(&in_slice, None) {
                        if let Some(ch0) = out.first() {
                            for &raw in ch0 {
                                self.out_mono_fifo.push_back(raw);
                            }
                        }
                    }
                    metrics.ringbuf_fill_ms =
                        fill as f32 / (CANONICAL_SAMPLE_RATE as f32 / 1000.0);
                    metrics.asrc_ppm_offset = 0.0;
                }
            }
        }

        out_samples.reserve(frames_needed);
        for _ in 0..frames_needed {
            out_samples.push(
                self.out_mono_fifo
                    .pop_front()
                    .unwrap_or(0.0)
                    .clamp(-1.0, 1.0),
            );
        }
        metrics
    }
}

/// Persistent streaming Sinc resampler to convert synthesized audio (e.g. 24 kHz Pocket TTS)
/// to canonical 48 kHz mono without inter-packet boundary discontinuities or tail loss.
pub struct StreamingToCanonicalResampler {
    from_sr: u32,
    resampler: Option<SincFixedIn<f32>>,
    chunk_size: usize,
    in_buf: Vec<f32>,
    in_used: usize,
    total_in_samples: usize,
    emitted_out_samples: usize,
    /// Measured 1-sample half-band alignment trim specific to exact 2x Rubato 0.16.2 SincFixedIn
    /// (`sinc_len=128, chunk=512`), validated by unit impulse regression tests.
    leading_trim_remaining: usize,
}

impl StreamingToCanonicalResampler {
    pub fn new(from_sr: u32) -> Result<Self, String> {
        if from_sr == CANONICAL_SAMPLE_RATE {
            return Ok(Self {
                from_sr,
                resampler: None,
                chunk_size: 512,
                in_buf: Vec::new(),
                in_used: 0,
                total_in_samples: 0,
                emitted_out_samples: 0,
                leading_trim_remaining: 0,
            });
        }
        let chunk_size = 512usize;
        let params = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: 0.94,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };
        let ratio = CANONICAL_SAMPLE_RATE as f64 / from_sr as f64;
        let resampler = SincFixedIn::<f32>::new(ratio, 1.05, params, chunk_size, 1)
            .map_err(|e| e.to_string())?;
        // For exact 2x (24k -> 48k) in Rubato 0.16.2 with sinc_len=128, chunk=512,
        // measured impulse peak aligns at 2*i after trimming 1 leading sample.
        let leading_trim = if from_sr * 2 == CANONICAL_SAMPLE_RATE { 1 } else { 0 };
        Ok(Self {
            from_sr,
            resampler: Some(resampler),
            chunk_size,
            in_buf: vec![0.0_f32; chunk_size],
            in_used: 0,
            total_in_samples: 0,
            emitted_out_samples: 0,
            leading_trim_remaining: leading_trim,
        })
    }

    /// Push a packet of audio samples at `from_sr` and emit complete resampled 48 kHz samples into `out`.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), String> {
        self.total_in_samples += samples.len();
        let Some(ref mut r) = self.resampler else {
            out.extend_from_slice(samples);
            self.emitted_out_samples += samples.len();
            return Ok(());
        };

        for &s in samples {
            self.in_buf[self.in_used] = s;
            self.in_used += 1;
            if self.in_used == self.chunk_size {
                let res = r
                    .process(&[&self.in_buf[..]], None)
                    .map_err(|e| e.to_string())?;
                emit_trimmed(
                    &mut self.leading_trim_remaining,
                    &mut self.emitted_out_samples,
                    &res[0],
                    out,
                );
                self.in_used = 0;
            }
        }
        Ok(())
    }

    /// Drain the filter tail at end-of-stream and emit up to the exact expected 48 kHz sample count.
    pub fn finish(mut self, out: &mut Vec<f32>) -> Result<(), String> {
        let Some(ref mut r) = self.resampler else {
            return Ok(());
        };
        let expected_total = ((self.total_in_samples as f64 * CANONICAL_SAMPLE_RATE as f64)
            / self.from_sr as f64)
            .round() as usize;

        if self.in_used > 0 {
            self.in_buf[self.in_used..].fill(0.0);
            let res = r
                .process(&[&self.in_buf[..]], None)
                .map_err(|e| e.to_string())?;
            emit_trimmed(
                &mut self.leading_trim_remaining,
                &mut self.emitted_out_samples,
                &res[0],
                out,
            );
            self.in_used = 0;
        }

        let zeros = vec![0.0_f32; self.chunk_size];
        while self.emitted_out_samples < expected_total {
            let res = r.process(&[&zeros[..]], None).map_err(|e| e.to_string())?;
            emit_trimmed(
                &mut self.leading_trim_remaining,
                &mut self.emitted_out_samples,
                &res[0],
                out,
            );
        }

        if self.emitted_out_samples > expected_total {
            let excess = self.emitted_out_samples - expected_total;
            let new_len = out.len().saturating_sub(excess);
            out.truncate(new_len);
            self.emitted_out_samples = expected_total;
        }
        Ok(())
    }
}

fn emit_trimmed(
    leading_trim_remaining: &mut usize,
    emitted_out_samples: &mut usize,
    block: &[f32],
    out: &mut Vec<f32>,
) {
    if *leading_trim_remaining >= block.len() {
        *leading_trim_remaining -= block.len();
        return;
    }
    let slice = &block[*leading_trim_remaining..];
    *leading_trim_remaining = 0;
    out.extend_from_slice(slice);
    *emitted_out_samples += slice.len();
}

#[cfg(test)]
mod tests {
    use super::*;
    use ringbuf::traits::{Producer, Split};
    use ringbuf::HeapRb;

    fn sine_wave(freq_hz: f32, sr: u32, count: usize, start_idx: usize) -> Vec<f32> {
        (0..count)
            .map(|i| {
                let t = (start_idx + i) as f32 / sr as f32;
                0.5 * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
            })
            .collect()
    }

    /// Goertzel DFT magnitude at a specific target frequency (normalized by N/2).
    fn tone_amplitude(samples: &[f32], sr: u32, target_hz: f32) -> f32 {
        let n = samples.len() as f32;
        if n < 1.0 {
            return 0.0;
        }
        let mut re = 0.0_f32;
        let mut im = 0.0_f32;
        for (i, &s) in samples.iter().enumerate() {
            let angle = 2.0 * std::f32::consts::PI * target_hz * (i as f32) / (sr as f32);
            re += s * angle.cos();
            im -= s * angle.sin();
        }
        (re * re + im * im).sqrt() * (2.0 / n)
    }

    #[test]
    fn converted_mode_enforces_strict_exclusivity_440hz_vs_880hz_and_mute_flush() {
        let enh_rb = HeapRb::<f32>::new(RINGBUF_CAPACITY_SAMPLES * 4);
        let conv_rb = HeapRb::<f32>::new(CONVERTED_RINGBUF_CAPACITY_SAMPLES * 4);
        let (mut enh_prod, mut enh_cons) = enh_rb.split();
        let (mut conv_prod, mut conv_cons) = conv_rb.split();

        let mut mixer = ExclusiveOutputMixer::new(CANONICAL_SAMPLE_RATE).unwrap();
        let mut out = Vec::new();

        // Phase 1: Enhanced mode -> 440 Hz on Enhanced, 880 Hz on Converted -> ONLY 440 Hz passes
        let mut enh_captured = Vec::new();
        for step in 0..10 {
            let e_chunk = sine_wave(440.0, CANONICAL_SAMPLE_RATE, 480, step * 480);
            let c_chunk = sine_wave(880.0, CANONICAL_SAMPLE_RATE, 480, step * 480);
            enh_prod.push_slice(&e_chunk);
            conv_prod.push_slice(&c_chunk);
            mixer.render_frames(
                OutputMode::Enhanced,
                1,
                false,
                &mut enh_cons,
                &mut conv_cons,
                480,
                &mut out,
            );
            enh_captured.extend_from_slice(&out);
        }
        // Skip first 480 startup samples for resampler settle
        let enh_steady = &enh_captured[480..];
        assert!(
            tone_amplitude(enh_steady, CANONICAL_SAMPLE_RATE, 440.0) > 0.35,
            "Enhanced mode must pass 440 Hz"
        );
        assert!(
            tone_amplitude(enh_steady, CANONICAL_SAMPLE_RATE, 880.0) < 0.02,
            "Enhanced mode must block 880 Hz"
        );

        // Phase 2: Switch mid-stream to Converted (generation 2) -> ONLY 880 Hz passes, ZERO 440 Hz leak!
        let mut conv_captured = Vec::new();
        for step in 10..22 {
            let e_chunk = sine_wave(440.0, CANONICAL_SAMPLE_RATE, 480, step * 480);
            let c_chunk = sine_wave(880.0, CANONICAL_SAMPLE_RATE, 480, step * 480);
            enh_prod.push_slice(&e_chunk);
            conv_prod.push_slice(&c_chunk);
            mixer.render_frames(
                OutputMode::Converted,
                2,
                true,
                &mut enh_cons,
                &mut conv_cons,
                480,
                &mut out,
            );
            conv_captured.extend_from_slice(&out);
        }
        let conv_steady = &conv_captured[480..];
        assert!(
            tone_amplitude(conv_steady, CANONICAL_SAMPLE_RATE, 880.0) > 0.35,
            "Converted mode must pass 880 Hz"
        );
        assert!(
            tone_amplitude(conv_steady, CANONICAL_SAMPLE_RATE, 440.0) < 0.02,
            "Converted mode must leak ZERO 440 Hz original voice!"
        );

        // Phase 3: Mute (generation 3) -> immediate silence & flush
        mixer.render_frames(
            OutputMode::Muted,
            3,
            false,
            &mut enh_cons,
            &mut conv_cons,
            480,
            &mut out,
        );
        assert!(
            out.iter().all(|&s| s == 0.0),
            "Mute must output exact silence immediately"
        );

        // Simulate a stale job from generation 2 attempting to enqueue while muted,
        // then unmute into Converted (generation 4) with no new job -> MUST remain pure silence!
        let stale = sine_wave(880.0, CANONICAL_SAMPLE_RATE, 960, 0);
        conv_prod.push_slice(&stale);
        mixer.render_frames(
            OutputMode::Converted,
            4,
            false,
            &mut enh_cons,
            &mut conv_cons,
            480,
            &mut out,
        );
        assert!(
            out.iter().all(|&s| s == 0.0),
            "Unmuting after generation advance must discard stale audio and output silence"
        );
    }

    #[test]
    fn streaming_24k_to_48k_preserves_end_impulse_and_packet_invariance() {
        for n in [1, 511, 512, 513, 960, 1920, 24_000, 24_576] {
            let mut x = vec![0.0_f32; n];
            x[n - 1] = 1.0;
            let mut r = StreamingToCanonicalResampler::new(24_000).unwrap();
            let mut y = Vec::new();
            for chunk in x.chunks(1920) {
                r.push(chunk, &mut y).unwrap();
            }
            r.finish(&mut y).unwrap();
            assert_eq!(y.len(), n * 2, "length mismatch for n={n}");
            let (idx, peak) = y
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            assert!(*peak > 0.85, "lost end impulse for n={n}, peak={peak}");
            assert_eq!(idx, 2 * (n - 1), "peak shifted for n={n}");
        }

        let src: Vec<f32> = (0..19_200).map(|i| (i as f32 * 0.1).sin()).collect();
        let mut r_ref = StreamingToCanonicalResampler::new(24_000).unwrap();
        let mut reference = Vec::new();
        r_ref.push(&src, &mut reference).unwrap();
        r_ref.finish(&mut reference).unwrap();

        for pkt in [1, 128, 480, 512, 960, 1920, 3840, 5760] {
            let mut r = StreamingToCanonicalResampler::new(24_000).unwrap();
            let mut out = Vec::new();
            for chunk in src.chunks(pkt) {
                r.push(chunk, &mut out).unwrap();
            }
            r.finish(&mut out).unwrap();
            assert_eq!(reference, out, "packet size {pkt} diverged from continuous");
        }
    }
}
