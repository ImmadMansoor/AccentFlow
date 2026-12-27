use std::fs::File;
use std::path::Path;
use std::process::Command;

use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use thiserror::Error;

pub const ASR_SAMPLE_RATE: u32 = 16_000;

#[derive(Debug, Error)]
pub enum MediaError {
    #[error("Failed to open media file: {0}")]
    Io(#[from] std::io::Error),
    #[error("Audio decode failed: {0}")]
    Decode(String),
    #[error("Resampling failed: {0}")]
    Resample(String),
    #[error("Video extraction requires FFmpeg on PATH: {0}")]
    Ffmpeg(String),
}

pub struct DecodedAudio16k {
    pub samples_16k: Vec<f32>,
    pub original_sample_rate: u32,
    pub duration_sec: f32,
}

/// Decodes `.wav`/`.mp3`/`.flac`/`.ogg`/`.aac`/`.m4a` purely in Rust via `symphonia`
/// (with external `ffmpeg` fallback for `.mp4`/`.mkv`/`.mov`/`.webm` video containers),
/// downmixes to mono, and resamples cleanly to 16,000 Hz float32 via band-limited `rubato` Sinc.
pub fn load_media_as_16k_mono(path: &Path) -> Result<DecodedAudio16k, MediaError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    let is_video_container = matches!(ext.as_str(), "mp4" | "mkv" | "mov" | "webm" | "avi");

    let (mono_samples, orig_sr) = if is_video_container {
        match decode_with_symphonia(path) {
            Ok(res) => res,
            Err(_) => decode_video_via_external_ffmpeg(path)?,
        }
    } else {
        decode_with_symphonia(path)?
    };

    if mono_samples.is_empty() {
        return Err(MediaError::Decode("Audio file contains zero samples".into()));
    }

    let samples_16k = if orig_sr == ASR_SAMPLE_RATE {
        mono_samples
    } else {
        resample_to_16k(&mono_samples, orig_sr)?
    };

    let duration_sec = samples_16k.len() as f32 / ASR_SAMPLE_RATE as f32;
    Ok(DecodedAudio16k {
        samples_16k,
        original_sample_rate: orig_sr,
        duration_sec,
    })
}

fn decode_with_symphonia(path: &Path) -> Result<(Vec<f32>, u32), MediaError> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| MediaError::Decode(e.to_string()))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .ok_or_else(|| MediaError::Decode("No supported audio track found".into()))?;

    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| MediaError::Decode("Unknown sample rate".into()))?;
    let channels = track
        .codec_params
        .channels
        .map(|c| c.count())
        .unwrap_or(1)
        .max(1);

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| MediaError::Decode(e.to_string()))?;

    let mut mono = Vec::<f32>::new();

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(symphonia::core::errors::Error::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(_) => break,
        };

        if packet.track_id() != track_id {
            continue;
        }

        if let Ok(decoded) = decoder.decode(&packet) {
            let spec = *decoded.spec();
            let ch = spec.channels.count().max(channels);
            let mut sample_buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
            sample_buf.copy_interleaved_ref(decoded);
            let interleaved = sample_buf.samples();

            for frame in interleaved.chunks(ch) {
                let sum: f32 = frame.iter().copied().sum();
                mono.push((sum / ch as f32).clamp(-1.0, 1.0));
            }
        }
    }

    Ok((mono, sample_rate))
}

fn decode_video_via_external_ffmpeg(path: &Path) -> Result<(Vec<f32>, u32), MediaError> {
    let tmp_wav = std::env::temp_dir().join(format!(
        "accentflow-demux-{}.wav",
        std::process::id()
    ));

    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &path.to_string_lossy(),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_f32le",
            &tmp_wav.to_string_lossy(),
        ])
        .status()
        .map_err(|e| MediaError::Ffmpeg(e.to_string()))?;

    if !status.success() {
        return Err(MediaError::Ffmpeg(
            "FFmpeg failed to extract audio stream from video".into(),
        ));
    }

    let mut reader =
        hound::WavReader::open(&tmp_wav).map_err(|e| MediaError::Decode(e.to_string()))?;
    let samples: Vec<f32> = reader
        .samples::<f32>()
        .filter_map(Result::ok)
        .collect();
    let _ = std::fs::remove_file(&tmp_wav);
    Ok((samples, ASR_SAMPLE_RATE))
}

fn resample_to_16k(input: &[f32], orig_sr: u32) -> Result<Vec<f32>, MediaError> {
    let chunk_size = 1024usize;
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.94,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };

    let ratio = ASR_SAMPLE_RATE as f64 / orig_sr as f64;
    let mut resampler = SincFixedIn::<f32>::new(ratio, 1.1, params, chunk_size, 1)
        .map_err(|e| MediaError::Resample(e.to_string()))?;

    let mut out = Vec::with_capacity(((input.len() as f64 * ratio) as usize) + 1024);
    let mut pos = 0usize;
    let mut buf = vec![vec![0.0_f32; chunk_size]];

    while pos < input.len() {
        let end = (pos + chunk_size).min(input.len());
        let len = end - pos;
        buf[0][..len].copy_from_slice(&input[pos..end]);
        if len < chunk_size {
            buf[0][len..].fill(0.0);
        }
        let res = resampler
            .process(&buf, None)
            .map_err(|e| MediaError::Resample(e.to_string()))?;
        if let Some(ch0) = res.first() {
            out.extend_from_slice(ch0);
        }
        pos += chunk_size;
    }

    let expected_len = ((input.len() as f64 * ratio).round() as usize).min(out.len());
    out.truncate(expected_len);
    Ok(out)
}

/// Decodes audio/video into stereo 44,100 Hz float32 `[left, right]` for opt-in HTDemucs v4 vocal isolation.
pub fn load_media_as_44k_stereo(path: &Path) -> Result<[Vec<f32>; 2], MediaError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let is_video = matches!(ext.as_str(), "mp4" | "mkv" | "mov" | "webm" | "avi");

    let (left, right, orig_sr) = if is_video {
        match decode_stereo_with_symphonia(path) {
            Ok(res) => res,
            Err(_) => decode_stereo_via_ffmpeg(path)?,
        }
    } else {
        decode_stereo_with_symphonia(path)?
    };

    if left.is_empty() {
        return Err(MediaError::Decode("Media contains zero audio samples".into()));
    }
    if orig_sr == 44_100 {
        return Ok([left, right]);
    }
    let l_44k = resample_channel(&left, orig_sr, 44_100)?;
    let r_44k = resample_channel(&right, orig_sr, 44_100)?;
    Ok([l_44k, r_44k])
}

fn decode_stereo_with_symphonia(path: &Path) -> Result<(Vec<f32>, Vec<f32>, u32), MediaError> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| MediaError::Decode(e.to_string()))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .ok_or_else(|| MediaError::Decode("No supported audio track found".into()))?;
    let track_id = track.id;
    let sr = track
        .codec_params
        .sample_rate
        .ok_or_else(|| MediaError::Decode("Unknown sample rate".into()))?;
    let ch_hint = track.codec_params.channels.map(|c| c.count()).unwrap_or(1).max(1);

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| MediaError::Decode(e.to_string()))?;

    let mut left = Vec::new();
    let mut right = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(symphonia::core::errors::Error::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        if let Ok(decoded) = decoder.decode(&packet) {
            let spec = *decoded.spec();
            let ch = spec.channels.count().max(ch_hint);
            let mut buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
            buf.copy_interleaved_ref(decoded);
            for frame in buf.samples().chunks(ch) {
                let l = frame[0].clamp(-1.0, 1.0);
                let r = if ch >= 2 { frame[1].clamp(-1.0, 1.0) } else { l };
                left.push(l);
                right.push(r);
            }
        }
    }
    Ok((left, right, sr))
}

fn decode_stereo_via_ffmpeg(path: &Path) -> Result<(Vec<f32>, Vec<f32>, u32), MediaError> {
    let tmp = std::env::temp_dir().join(format!("accentflow-demux-44k-{}.wav", std::process::id()));
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &path.to_string_lossy(),
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "pcm_f32le",
            &tmp.to_string_lossy(),
        ])
        .status()
        .map_err(|e| MediaError::Ffmpeg(e.to_string()))?;
    if !status.success() {
        return Err(MediaError::Ffmpeg("FFmpeg stereo extraction failed".into()));
    }
    let mut reader = hound::WavReader::open(&tmp).map_err(|e| MediaError::Decode(e.to_string()))?;
    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut iter = reader.samples::<f32>().filter_map(Result::ok);
    while let (Some(l), Some(r)) = (iter.next(), iter.next()) {
        left.push(l);
        right.push(r);
    }
    let _ = std::fs::remove_file(&tmp);
    Ok((left, right, 44_100))
}

fn resample_channel(input: &[f32], orig_sr: u32, target_sr: u32) -> Result<Vec<f32>, MediaError> {
    let chunk_size = 1024usize;
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.94,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };
    let ratio = target_sr as f64 / orig_sr as f64;
    let mut resampler = SincFixedIn::<f32>::new(ratio, 1.1, params, chunk_size, 1)
        .map_err(|e| MediaError::Resample(e.to_string()))?;

    let mut out = Vec::with_capacity(((input.len() as f64 * ratio) as usize) + 1024);
    let mut buf = vec![vec![0.0_f32; chunk_size]];
    let mut pos = 0usize;
    while pos < input.len() {
        let end = (pos + chunk_size).min(input.len());
        let len = end - pos;
        buf[0][..len].copy_from_slice(&input[pos..end]);
        if len < chunk_size {
            buf[0][len..].fill(0.0);
        }
        let res = resampler
            .process(&buf, None)
            .map_err(|e| MediaError::Resample(e.to_string()))?;
        if let Some(ch0) = res.first() {
            out.extend_from_slice(ch0);
        }
        pos += chunk_size;
    }
    let expected = ((input.len() as f64 * ratio).round() as usize).min(out.len());
    out.truncate(expected);
    Ok(out)
}
