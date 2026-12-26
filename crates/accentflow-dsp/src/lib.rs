use std::f32::consts::PI;
use std::path::Path;

use accentflow_protocol::{DspConfig, CANONICAL_SAMPLE_RATE, RNNOISE_FRAME_SIZE};
use nnnoiseless::DenoiseState;
use thiserror::Error;

/// RNNoise internal scale factor (16-bit PCM range expected by nnnoiseless).
const RNNOISE_SCALE: f32 = 32768.0;
const INV_RNNOISE_SCALE: f32 = 1.0 / 32768.0;

#[derive(Debug, Error)]
pub enum DspError {
    #[error("WAV I/O error: {0}")]
    Wav(#[from] hound::Error),
}

/// Standard Direct Form II Transposed Biquad filter (zero RT allocations, 0 ms latency).
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn bypass() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn set_highpass(&mut self, sr: f32, freq_hz: f32, q: f32) {
        let freq = freq_hz.clamp(20.0, sr * 0.45);
        let w0 = 2.0 * PI * freq / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        self.b0 = ((1.0 + cos_w0) * 0.5) / a0;
        self.b1 = (-(1.0 + cos_w0)) / a0;
        self.b2 = ((1.0 + cos_w0) * 0.5) / a0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    fn set_low_shelf(&mut self, sr: f32, freq_hz: f32, gain_db: f32) {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz.clamp(20.0, sr * 0.45) / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let sqrt_a = a.sqrt();
        let alpha = sin_w0 * 0.5 * 2.0_f32.sqrt(); // S = 1.0 shelf slope

        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha;
        self.b0 = (a * ((a + 1.0) - (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha)) / a0;
        self.b1 = (2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)) / a0;
        self.b2 = (a * ((a + 1.0) - (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha)) / a0;
        self.a1 = (-2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)) / a0;
        self.a2 = ((a + 1.0) + (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha) / a0;
    }

    fn set_high_shelf(&mut self, sr: f32, freq_hz: f32, gain_db: f32) {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz.clamp(20.0, sr * 0.45) / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let sqrt_a = a.sqrt();
        let alpha = sin_w0 * 0.5 * 2.0_f32.sqrt();

        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha;
        self.b0 = (a * ((a + 1.0) + (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha)) / a0;
        self.b1 = (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) / a0;
        self.b2 = (a * ((a + 1.0) + (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha)) / a0;
        self.a1 = (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) / a0;
        self.a2 = ((a + 1.0) - (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha) / a0;
    }

    fn set_peaking(&mut self, sr: f32, freq_hz: f32, q: f32, gain_db: f32) {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz.clamp(20.0, sr * 0.45) / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));

        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = (-2.0 * cos_w0) / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha / a) / a0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        // Flush denormals to zero
        if self.z1.abs() < 1e-24 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-24 {
            self.z2 = 0.0;
        }
        y
    }
}

/// Metrics returned for each processed 480-sample (10 ms) frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameMetrics {
    pub input_rms_db: f32,
    pub output_rms_db: f32,
    pub output_peak_db: f32,
    pub vad_probability: f32,
    pub gate_open: bool,
    pub gain_reduction_db: f32,
}

/// Zero-allocation (post-init) 48 kHz Broadcast Mic DSP Chain.
///
/// Signal order:
/// 1. Input trim gain
/// 2. 80 Hz 2nd-order Butterworth High-Pass Filter (kills rumble/plosive DC)
/// 3. RNNoise (`nnnoiseless`, 480-sample / 10 ms hop, 960-sample overlap-add)
/// 4. Smooth Noise Gate with hysteresis & hold time
/// 5. 3-Band Studio Broadcast EQ (140 Hz warmth, 2.8 kHz presence, 8 kHz air)
/// 6. Soft-Knee Vocal Compressor + Makeup Gain
/// 7. Brickwall Safety Limiter (-1.0 dBFS ceiling)
pub struct BroadcastDspChain {
    config: DspConfig,
    sample_rate: f32,
    denoiser: Box<DenoiseState<'static>>,
    rn_in: [f32; RNNOISE_FRAME_SIZE],
    rn_out: [f32; RNNOISE_FRAME_SIZE],
    hpf: Biquad,
    eq_low: Biquad,
    eq_mid: Biquad,
    eq_high: Biquad,
    gate_env: f32,
    gate_gain: f32,
    gate_hold_samples: usize,
    comp_env_db: f32,
    limiter_gain: f32,
    waveform_ring: [f32; 64],
    waveform_cursor: usize,
}

impl BroadcastDspChain {
    pub fn new(config: DspConfig) -> Self {
        let mut chain = Self {
            config: config.clone(),
            sample_rate: CANONICAL_SAMPLE_RATE as f32,
            denoiser: DenoiseState::new(),
            rn_in: [0.0; RNNOISE_FRAME_SIZE],
            rn_out: [0.0; RNNOISE_FRAME_SIZE],
            hpf: Biquad::bypass(),
            eq_low: Biquad::bypass(),
            eq_mid: Biquad::bypass(),
            eq_high: Biquad::bypass(),
            gate_env: 0.0,
            gate_gain: 1.0,
            gate_hold_samples: 0,
            comp_env_db: -96.0,
            limiter_gain: 1.0,
            waveform_ring: [0.0; 64],
            waveform_cursor: 0,
        };
        chain.recompute_filters();
        chain
    }

    pub fn update_config(&mut self, config: DspConfig) {
        if self.config != config {
            self.config = config;
            self.recompute_filters();
        }
    }

    pub fn config(&self) -> &DspConfig {
        &self.config
    }

    pub fn waveform_snapshot(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(64);
        for i in 0..64 {
            out.push(self.waveform_ring[(self.waveform_cursor + i) % 64]);
        }
        out
    }

    fn recompute_filters(&mut self) {
        let sr = self.sample_rate;
        self.hpf.set_highpass(sr, self.config.highpass_hz, 0.7071);
        self.eq_low.set_low_shelf(sr, 140.0, self.config.eq_low_db);
        self.eq_mid
            .set_peaking(sr, 2800.0, 1.1, self.config.eq_mid_db);
        self.eq_high
            .set_high_shelf(sr, 8000.0, self.config.eq_high_db);
    }

    /// Process exactly one 480-sample (10 ms @ 48 kHz) mono frame in-place.
    /// Performs zero heap allocations.
    pub fn process_frame_480(&mut self, frame: &mut [f32; RNNOISE_FRAME_SIZE]) -> FrameMetrics {
        let input_gain = db_to_lin(self.config.input_gain_db);
        let mut in_sq_sum = 0.0_f32;

        // 1. Input gain + input RMS + optional HPF
        for s in frame.iter_mut() {
            let x = sanitize(*s) * input_gain;
            in_sq_sum += x * x;
            *s = if self.config.highpass_enabled {
                self.hpf.process(x)
            } else {
                x
            };
        }

        // 2. Neural noise suppression (RNNoise via pure-Rust nnnoiseless)
        let vad_prob = if self.config.rnnoise_enabled {
            for i in 0..RNNOISE_FRAME_SIZE {
                self.rn_in[i] = (frame[i] * RNNOISE_SCALE).clamp(-32768.0, 32767.0);
            }
            let vad = self.denoiser.process_frame(&mut self.rn_out, &self.rn_in);
            for i in 0..RNNOISE_FRAME_SIZE {
                frame[i] = sanitize(self.rn_out[i] * INV_RNNOISE_SCALE);
            }
            vad.clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Precompute dynamics coefficients
        let sr = self.sample_rate;
        let gate_open_lin = db_to_lin(self.config.gate_threshold_db);
        let gate_close_lin = db_to_lin(self.config.gate_threshold_db - 4.0); // 4 dB hysteresis
        let gate_attack_coeff = (-1.0 / (0.004 * sr)).exp(); // 4 ms attack
        let gate_release_coeff = (-1.0 / (0.090 * sr)).exp(); // 90 ms smooth release
        let gate_hold_max = (0.140 * sr) as usize; // 140 ms hold prevents word-tail chopping
        let gate_floor = db_to_lin(-36.0); // Natural room floor instead of dead digital zero

        let comp_attack = (-1.0 / (0.008 * sr)).exp();
        let comp_release = (-1.0 / (0.120 * sr)).exp();
        let comp_ratio = self.config.compressor_ratio.max(1.0);
        let comp_thresh = self.config.compressor_threshold_db;
        let comp_knee = 6.0_f32; // 6 dB soft knee
        let makeup_lin = db_to_lin(self.config.makeup_gain_db);

        let lim_ceiling = db_to_lin(-1.0); // -1.0 dBFS safety ceiling
        let lim_release = (-1.0 / (0.045 * sr)).exp();

        let mut out_sq_sum = 0.0_f32;
        let mut out_peak = 0.0_f32;
        let mut max_gr_db = 0.0_f32;
        let mut gate_open_flag = true;

        for s in frame.iter_mut() {
            let mut x = *s;

            // 3. Smooth Noise Gate
            if self.config.gate_enabled {
                let abs_x = x.abs();
                let env_coeff = if abs_x > self.gate_env {
                    0.85
                } else {
                    0.996
                };
                self.gate_env = env_coeff * self.gate_env + (1.0 - env_coeff) * abs_x;

                let speech_present =
                    self.gate_env >= gate_open_lin || (self.config.rnnoise_enabled && vad_prob > 0.45);
                if speech_present {
                    self.gate_hold_samples = gate_hold_max;
                } else if self.gate_env < gate_close_lin && self.gate_hold_samples > 0 {
                    self.gate_hold_samples -= 1;
                }

                let target_gain = if self.gate_hold_samples > 0 {
                    1.0
                } else {
                    gate_floor
                };
                let coeff = if target_gain > self.gate_gain {
                    gate_attack_coeff
                } else {
                    gate_release_coeff
                };
                self.gate_gain = coeff * self.gate_gain + (1.0 - coeff) * target_gain;
                gate_open_flag = self.gate_gain > 0.35;
                x *= self.gate_gain;
            }

            // 4. 3-Band Studio Broadcast EQ
            if self.config.eq_enabled {
                x = self.eq_low.process(x);
                x = self.eq_mid.process(x);
                x = self.eq_high.process(x);
            }

            // 5. Soft-Knee Vocal Compressor
            if self.config.compressor_enabled {
                let level_db = lin_to_db(x.abs());
                let coeff = if level_db > self.comp_env_db {
                    comp_attack
                } else {
                    comp_release
                };
                self.comp_env_db = coeff * self.comp_env_db + (1.0 - coeff) * level_db;

                let over = self.comp_env_db - comp_thresh;
                let gr_db = if over <= -comp_knee * 0.5 {
                    0.0
                } else if over < comp_knee * 0.5 {
                    let k = over + comp_knee * 0.5;
                    (1.0 - 1.0 / comp_ratio) * (k * k) / (2.0 * comp_knee)
                } else {
                    over * (1.0 - 1.0 / comp_ratio)
                };

                if gr_db > max_gr_db {
                    max_gr_db = gr_db;
                }
                x *= db_to_lin(-gr_db) * makeup_lin;
            }

            // 6. Brickwall Safety Limiter (-1.0 dBFS)
            let abs_post = x.abs();
            let desired_lim = if abs_post > lim_ceiling {
                lim_ceiling / abs_post
            } else {
                1.0
            };
            if desired_lim < self.limiter_gain {
                self.limiter_gain = desired_lim; // instant attack
            } else {
                self.limiter_gain =
                    lim_release * self.limiter_gain + (1.0 - lim_release) * desired_lim;
            }
            x = (x * self.limiter_gain).clamp(-0.99, 0.99);

            *s = sanitize(x);
            out_sq_sum += (*s) * (*s);
            let p = s.abs();
            if p > out_peak {
                out_peak = p;
            }
        }

        let in_rms = (in_sq_sum / RNNOISE_FRAME_SIZE as f32).sqrt();
        let out_rms = (out_sq_sum / RNNOISE_FRAME_SIZE as f32).sqrt();

        // Push frame RMS into 64-slot waveform history (640 ms visible window)
        self.waveform_ring[self.waveform_cursor] = out_rms.clamp(0.0, 1.0);
        self.waveform_cursor = (self.waveform_cursor + 1) % 64;

        FrameMetrics {
            input_rms_db: lin_to_db(in_rms),
            output_rms_db: lin_to_db(out_rms),
            output_peak_db: lin_to_db(out_peak),
            vad_probability: vad_prob,
            gate_open: gate_open_flag,
            gain_reduction_db: max_gr_db,
        }
    }
}

/// Simple pure-Rust 48 kHz mono 24-bit WAV recorder powered by `hound`.
pub struct StudioWavRecorder {
    writer: hound::WavWriter<std::io::BufWriter<std::fs::File>>,
    samples_written: u64,
    sample_rate: u32,
}

impl StudioWavRecorder {
    pub fn create<P: AsRef<Path>>(path: P, sample_rate: u32) -> Result<Self, DspError> {
        if let Some(parent) = path.as_ref().parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let writer = hound::WavWriter::create(path, spec)?;
        Ok(Self {
            writer,
            samples_written: 0,
            sample_rate,
        })
    }

    pub fn write_samples(&mut self, samples: &[f32]) -> Result<(), DspError> {
        for &s in samples {
            self.writer.write_sample(sanitize(s).clamp(-1.0, 1.0))?;
        }
        self.samples_written += samples.len() as u64;
        Ok(())
    }

    pub fn duration_secs(&self) -> f32 {
        self.samples_written as f32 / self.sample_rate as f32
    }

    pub fn finalize(self) -> Result<(), DspError> {
        self.writer.finalize()?;
        Ok(())
    }
}

#[inline]
pub fn db_to_lin(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

#[inline]
pub fn lin_to_db(lin: f32) -> f32 {
    if lin <= 1e-5 {
        -96.0
    } else {
        (20.0 * lin.log10()).max(-96.0)
    }
}

#[inline]
fn sanitize(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use accentflow_protocol::DspPreset;

    #[test]
    fn broadcast_chain_produces_finite_bounded_audio() {
        let mut chain = BroadcastDspChain::new(DspConfig::from_preset(DspPreset::StudioBroadcast));
        let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
        for i in 0..RNNOISE_FRAME_SIZE {
            // 220 Hz vocal-like sine test wave at loud amplitude
            frame[i] = 0.8 * (2.0 * PI * 220.0 * i as f32 / CANONICAL_SAMPLE_RATE as f32).sin();
        }
        let metrics = chain.process_frame_480(&mut frame);
        assert!(metrics.output_rms_db.is_finite());
        assert!(metrics.output_peak_db <= 0.1);
        for &s in &frame {
            assert!(s.is_finite());
            assert!(s.abs() <= 1.0);
        }
    }

    #[test]
    fn raw_bypass_passes_clean_signal_without_rnnoise() {
        let mut chain = BroadcastDspChain::new(DspConfig::from_preset(DspPreset::RawBypass));
        let mut frame = [0.25_f32; RNNOISE_FRAME_SIZE];
        let metrics = chain.process_frame_480(&mut frame);
        assert_eq!(metrics.vad_probability, 0.0);
        assert!((frame[100] - 0.25).abs() < 0.02);
    }

    #[test]
    fn noise_gate_attenuates_quiet_floor() {
        let mut chain = BroadcastDspChain::new(DspConfig::from_preset(DspPreset::CleanCall));
        let mut frame = [0.0002_f32; RNNOISE_FRAME_SIZE];
        // Run enough frames for 140 ms hold to expire
        for _ in 0..30 {
            frame.fill(0.0002);
            chain.process_frame_480(&mut frame);
        }
        let metrics = chain.process_frame_480(&mut frame);
        assert!(!metrics.gate_open);
        assert!(metrics.output_rms_db < -60.0);
    }
}
