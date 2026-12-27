use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

/// Persistent stateful Rubato `SincFixedIn` mono resampler that drains its filter tail at
/// end-of-stream and trims to an exact authoritative target length.
///
/// Delay alignment notes (verified by unit impulse tests in this module):
/// - Rubato 0.16.2 `SincFixedIn` internally strips its leading filter transient on block 0.
/// - For exact 2× upsampling (`from_sr * 2 == to_sr`, `sinc_len = 128`, `chunk_size = 512`),
///   measured impulse peaks align at exact `2 * i` after trimming 1 leading sample.
/// - For all other rate pairs (including 48k→16k→48k round trips), 0 leading trim preserves
///   0-sample interior peak shift; do NOT apply a blanket offset across arbitrary ratios.
pub struct StreamingSincResampler {
    from_sr: u32,
    to_sr: u32,
    resampler: Option<SincFixedIn<f32>>,
    chunk_size: usize,
    in_buf: Vec<f32>,
    in_used: usize,
    total_in_samples: usize,
    emitted_out_samples: usize,
    leading_trim_remaining: usize,
}

impl StreamingSincResampler {
    pub fn new(from_sr: u32, to_sr: u32, chunk_size: usize) -> Result<Self, String> {
        let chunk_size = chunk_size.max(64);
        if from_sr == to_sr {
            return Ok(Self {
                from_sr,
                to_sr,
                resampler: None,
                chunk_size,
                in_buf: Vec::new(),
                in_used: 0,
                total_in_samples: 0,
                emitted_out_samples: 0,
                leading_trim_remaining: 0,
            });
        }
        let params = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: 0.94,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };
        let ratio = to_sr as f64 / from_sr as f64;
        let resampler = SincFixedIn::<f32>::new(ratio, 1.1, params, chunk_size, 1)
            .map_err(|e| e.to_string())?;
        // Measured 1-sample alignment specific to exact 2x Rubato 0.16.2 (`sinc_len=128, chunk=512`).
        let leading_trim = if from_sr * 2 == to_sr && chunk_size == 512 {
            1
        } else {
            0
        };
        Ok(Self {
            from_sr,
            to_sr,
            resampler: Some(resampler),
            chunk_size,
            in_buf: vec![0.0_f32; chunk_size],
            in_used: 0,
            total_in_samples: 0,
            emitted_out_samples: 0,
            leading_trim_remaining: leading_trim,
        })
    }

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

    /// Flushes any partial input block and drains the filter tail with zero padding until
    /// `target_len` (or the exact rounded ratio length) samples have been emitted.
    pub fn finish(mut self, target_len: Option<usize>, out: &mut Vec<f32>) -> Result<(), String> {
        let target = target_len.unwrap_or_else(|| {
            ((self.total_in_samples as f64 * self.to_sr as f64) / self.from_sr as f64).round()
                as usize
        });

        let Some(ref mut r) = self.resampler else {
            if out.len() > target {
                out.truncate(target);
            } else if out.len() < target {
                out.resize(target, 0.0);
            }
            return Ok(());
        };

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
        while self.emitted_out_samples < target {
            let res = r.process(&[&zeros[..]], None).map_err(|e| e.to_string())?;
            emit_trimmed(
                &mut self.leading_trim_remaining,
                &mut self.emitted_out_samples,
                &res[0],
                out,
            );
        }

        if self.emitted_out_samples > target {
            let excess = self.emitted_out_samples - target;
            let keep = out.len().saturating_sub(excess);
            out.truncate(keep);
            self.emitted_out_samples = target;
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

/// Convenience one-shot mono resampler with full end-of-stream filter drain and exact target length.
pub fn resample_mono_exact(
    input: &[f32],
    from_sr: u32,
    to_sr: u32,
    target_len: Option<usize>,
) -> Result<Vec<f32>, String> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    if from_sr == to_sr {
        let mut out = input.to_vec();
        if let Some(t) = target_len {
            out.resize(t, 0.0);
        }
        return Ok(out);
    }
    let chunk_size = if from_sr * 2 == to_sr { 512 } else { 1024 };
    let expected = target_len.unwrap_or_else(|| {
        ((input.len() as f64 * to_sr as f64) / from_sr as f64).round() as usize
    });
    let mut out = Vec::with_capacity(expected + chunk_size * 2);
    let mut r = StreamingSincResampler::new(from_sr, to_sr, chunk_size)?;
    r.push(input, &mut out)?;
    r.finish(Some(expected), &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsample_24k_to_48k_preserves_end_impulse_and_8_packet_sizes() {
        for n in [1, 511, 512, 513, 960, 1920, 24_000, 24_576] {
            let mut x = vec![0.0_f32; n];
            x[n - 1] = 1.0;
            let y = resample_mono_exact(&x, 24_000, 48_000, Some(n * 2)).unwrap();
            assert_eq!(y.len(), n * 2, "length mismatch for n={n}");
            let (idx, peak) = y
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            assert!(*peak > 0.85, "end impulse lost for n={n}: peak={peak}");
            assert_eq!(idx, 2 * (n - 1), "end impulse index shifted for n={n}");
        }

        let src: Vec<f32> = (0..19_200).map(|i| (i as f32 * 0.1).sin()).collect();
        let reference = resample_mono_exact(&src, 24_000, 48_000, Some(src.len() * 2)).unwrap();
        for pkt in [1, 128, 480, 512, 960, 1920, 3840, 5760] {
            let mut r = StreamingSincResampler::new(24_000, 48_000, 512).unwrap();
            let mut out = Vec::new();
            for c in src.chunks(pkt) {
                r.push(c, &mut out).unwrap();
            }
            r.finish(Some(src.len() * 2), &mut out).unwrap();
            assert_eq!(reference, out, "streaming split pkt={pkt} diverged");
        }
    }

    #[test]
    fn roundtrip_48k_16k_48k_keeps_exact_length_zero_interior_shift_and_end_pulse() {
        // Covers len % 3 in {0, 1, 2} and block boundaries (including exact 3,073!)
        for n in [3_072, 3_073, 3_074, 48_000, 48_128, 49_152] {
            // 1. Interior impulses at 1500, 1501, 1502 must have 0-sample shift
            for pos in [1500usize, 1501, 1502] {
                let mut x = vec![0.0_f32; n];
                x[pos] = 1.0;
                let down = resample_mono_exact(&x, 48_000, 16_000, None).unwrap();
                let up = resample_mono_exact(&down, 16_000, 48_000, Some(n)).unwrap();
                assert_eq!(up.len(), n, "authoritative length must stay {n}");
                let (idx, peak) = up
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap();
                assert!(*peak > 0.2, "interior impulse lost at n={n}, pos={pos}");
                assert_eq!(idx, pos, "interior impulse shifted at n={n}, pos={pos}");
            }

            // 2. End impulse 3 samples from end must survive with exact length n
            let end_pos = n - 3;
            let mut x_end = vec![0.0_f32; n];
            x_end[end_pos] = 1.0;
            let down = resample_mono_exact(&x_end, 48_000, 16_000, None).unwrap();
            let up = resample_mono_exact(&down, 16_000, 48_000, Some(n)).unwrap();
            assert_eq!(up.len(), n, "exact length {n} must survive mod-3 roundtrip");
            let (idx, peak) = up
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            assert!(*peak > 0.2, "end impulse lost at n={n}: peak={peak}");
            assert!(
                idx.abs_diff(end_pos) <= 1,
                "end impulse misplaced at n={n}: got {idx}, expected {end_pos}"
            );
        }
    }

    #[test]
    fn htdemucs_44k_to_48k_and_asr_48k_to_16k_preserve_end_impulse() {
        let n_44k = 44_100usize;
        let mut x = vec![0.0_f32; n_44k];
        x[n_44k - 1] = 1.0;
        let y = resample_mono_exact(&x, 44_100, 48_000, Some(48_000)).unwrap();
        assert_eq!(y.len(), 48_000);
        let peak = y[47_990..].iter().copied().map(f32::abs).fold(0.0, f32::max);
        assert!(peak > 0.5, "44.1k->48k lost end impulse: peak={peak}");

        let n_48k = 48_000usize;
        let mut x2 = vec![0.0_f32; n_48k];
        x2[n_48k - 3] = 1.0;
        let y2 = resample_mono_exact(&x2, 48_000, 16_000, Some(16_000)).unwrap();
        assert_eq!(y2.len(), 16_000);
        let peak2 = y2[15_990..].iter().copied().map(f32::abs).fold(0.0, f32::max);
        assert!(peak2 > 0.2, "48k->16k lost end impulse: peak={peak2}");
    }
}
