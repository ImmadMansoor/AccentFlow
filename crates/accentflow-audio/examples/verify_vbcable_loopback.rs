use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use accentflow_audio::devices::{list_audio_devices, loopback_pair};
use accentflow_audio::AudioEngine;
use accentflow_protocol::{OutputMode, CANONICAL_SAMPLE_RATE};
use wasapi::{DeviceCollection, Direction, SampleType, ShareMode};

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

fn write_test_tone_wav(path: &std::path::Path, freq_hz: f32, duration_sec: f32) {
    let sr = 24_000u32;
    let n = (sr as f32 * duration_sec) as usize;
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec).expect("create test wav");
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let env = if i < 240 {
            i as f32 / 240.0
        } else if i + 240 > n {
            (n - i) as f32 / 240.0
        } else {
            1.0
        };
        let s = 0.45 * env * (2.0 * std::f32::consts::PI * freq_hz * t).sin();
        writer.write_sample(s).expect("write sample");
    }
    writer.finalize().expect("finalize test wav");
}

fn capture_cable_output(
    capture_id: String,
    stop: Arc<AtomicBool>,
    out_buf: Arc<Mutex<Vec<f32>>>,
    out_sr: Arc<Mutex<u32>>,
) {
    let _ = wasapi::initialize_mta();
    let col = DeviceCollection::new(&Direction::Capture).expect("capture collection");
    let dev = (&col)
        .into_iter()
        .flatten()
        .find(|d| d.get_id().ok().as_deref() == Some(capture_id.as_str()))
        .expect("CABLE Output capture endpoint");
    let mut client = dev.get_iaudioclient().expect("iaudioclient");
    let fmt = client.get_mixformat().expect("mixformat");
    let sr = fmt.get_samplespersec();
    *out_sr.lock().unwrap() = sr;
    let ch = fmt.get_nchannels() as usize;
    let block_align = fmt.get_blockalign() as usize;
    let is_float = fmt.get_subformat().ok() == Some(SampleType::Float);
    let bps = (fmt.get_bitspersample() / 8).max(1) as usize;
    let (def_period, _) = client.get_periods().expect("periods");
    client
        .initialize_client(&fmt, def_period, &Direction::Capture, &ShareMode::Shared, false)
        .expect("init capture");
    let ev = client.set_get_eventhandle().expect("eventhandle");
    let cap = client.get_audiocaptureclient().expect("captureclient");
    client.start_stream().expect("start capture");

    let mut raw = VecDeque::<u8>::with_capacity(block_align * 1024);
    while !stop.load(Ordering::Acquire) {
        let _ = ev.wait_for_event(50);
        if cap.read_from_device_to_deque(&mut raw).is_err() {
            continue;
        }
        let mut mono_batch = Vec::new();
        while raw.len() >= block_align {
            let mut sum = 0.0_f32;
            for c in 0..ch {
                let s = if is_float && bps == 4 {
                    let b = [
                        raw.pop_front().unwrap_or(0),
                        raw.pop_front().unwrap_or(0),
                        raw.pop_front().unwrap_or(0),
                        raw.pop_front().unwrap_or(0),
                    ];
                    f32::from_le_bytes(b)
                } else if !is_float && bps == 2 {
                    let b = [raw.pop_front().unwrap_or(0), raw.pop_front().unwrap_or(0)];
                    i16::from_le_bytes(b) as f32 / 32768.0
                } else {
                    for _ in 0..bps {
                        let _ = raw.pop_front();
                    }
                    0.0
                };
                if c < 2 {
                    sum += s;
                }
            }
            mono_batch.push(sum / ch.min(2).max(1) as f32);
        }
        if !mono_batch.is_empty() {
            out_buf.lock().unwrap().extend_from_slice(&mono_batch);
        }
    }
    let _ = client.stop_stream();
}

/// Explicit opt-in physical VB-Cable loopback verifier (run ONLY with Discord/calls closed!).
/// Tests 3 consecutive converted turns on `CABLE Input -> CABLE Output` + Mute/Cancel flush.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let devs = list_audio_devices();
    let (cable_in, cable_out) = loopback_pair(&devs, None)?;
    let mut engine = AudioEngine::cable_probe(&cable_in.id)?;

    println!("=== ACCENTFLOW PHYSICAL VB-CABLE LOOPBACK VERIFIER ===");
    println!("Render : {} ({} Hz, {} ch)", cable_in.name, cable_in.sample_rate, cable_in.channels);
    println!("Capture: {} ({} Hz, {} ch)", cable_out.name, cable_out.sample_rate, cable_out.channels);

    let cap_stop = Arc::new(AtomicBool::new(false));
    let cap_buf = Arc::new(Mutex::new(Vec::<f32>::new()));
    let cap_sr = Arc::new(Mutex::new(CANONICAL_SAMPLE_RATE));
    let cap_handle = {
        let id = cable_out.id.clone();
        let st = Arc::clone(&cap_stop);
        let b = Arc::clone(&cap_buf);
        let sr = Arc::clone(&cap_sr);
        thread::spawn(move || capture_cable_output(id, st, b, sr))
    };

    thread::sleep(Duration::from_millis(200));

    let freqs = [440.0_f32, 660.0_f32, 880.0_f32];
    let tmp_dir = std::env::temp_dir().join(format!("accentflow-loopback-{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir)?;

    let mut all_passed = true;
    for (idx, &freq) in freqs.iter().enumerate() {
        let wav = tmp_dir.join(format!("turn-{}.wav", idx + 1));
        write_test_tone_wav(&wav, freq, 0.75);
        cap_buf.lock().unwrap().clear();

        let t0 = Instant::now();
        let gen = engine.get_telemetry().output_generation;
        engine.inject_audio_file(&wav.to_string_lossy(), true, false, Some(gen))?;

        let mut saw_active = false;
        while t0.elapsed() < Duration::from_millis(1200) {
            let tel = engine.get_telemetry();
            if tel.converted_playback_active {
                saw_active = true;
            }
            thread::sleep(Duration::from_millis(20));
        }

        let captured = cap_buf.lock().unwrap().clone();
        let sr = *cap_sr.lock().unwrap();
        let peak = captured.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        let amp_target = tone_amplitude(&captured, sr, freq);
        let tel = engine.get_telemetry();
        let pass = saw_active && captured.len() >= sr as usize
            && peak > 0.15 && amp_target > 0.08 && tel.render_stream_healthy;
        if !pass {
            all_passed = false;
        }
        println!(
            "Turn {} ({:.0} Hz): samples={} peak={:.3} target_amp={:.3} saw_active={} healthy={} submitted={} timeouts={} -> {}",
            idx + 1,
            freq,
            captured.len(),
            peak,
            amp_target,
            saw_active,
            tel.render_stream_healthy,
            tel.render_frames_submitted,
            tel.render_event_timeouts,
            if pass { "PASS" } else { "FAIL" }
        );
        let _ = std::fs::remove_file(&wav);
    }

    // Prove the tone was present before each action. Preserve the transition
    // window so a late mute cannot be hidden by clearing the capture buffer.
    for action in ["Cancel", "Mute"] {
        let wav = tmp_dir.join(format!("turn-{action}.wav"));
        write_test_tone_wav(&wav, 520.0, 2.0);
        cap_buf.lock().unwrap().clear();
        let gen = engine.get_telemetry().output_generation;
        engine.inject_audio_file(&wav.to_string_lossy(), true, false, Some(gen))?;
        thread::sleep(Duration::from_millis(400));
        let boundary = cap_buf.lock().unwrap().len();
        if action == "Mute" {
            engine.set_output_mode(OutputMode::Muted, None)?;
        } else {
            engine.cancel_converted_playback()?;
        }
        thread::sleep(Duration::from_millis(600));
        let resume = cap_buf.lock().unwrap().len();
        if action == "Mute" {
            engine.set_output_mode(OutputMode::Converted, Some(cable_in.id.clone()))?;
        }
        thread::sleep(Duration::from_millis(400));
        let sr = *cap_sr.lock().unwrap();
        let samples = cap_buf.lock().unwrap().clone();
        let pass = engine.get_telemetry().render_stream_healthy
            && stop_observed(&samples, sr, boundary, resume);
        all_passed &= pass;
        println!("{action}: {} ({} frames before, {} after, {} after resume)",
            if pass { "PASS" } else { "FAIL or insufficient capture" },
            boundary, resume - boundary, samples.len() - resume);
        let _ = std::fs::remove_file(wav);
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);

    engine.stop();
    cap_stop.store(true, Ordering::Release);
    cap_handle.join().map_err(|_| "Capture worker failed")?;

    if all_passed {
        println!("=== ALL PHYSICAL VB-CABLE LOOPBACK CHECKS PASSED ===");
        Ok(())
    } else {
        Err("One or more VB-Cable loopback checks failed".into())
    }
}

fn stop_observed(samples: &[f32], rate: u32, boundary: usize, resume: usize) -> bool {
    let sr = rate as usize;
    // Allow 180 ms for queued driver audio, then require silence through resume.
    sr > 0 && boundary >= sr * 3 / 10 && resume >= boundary + sr / 2
        && samples.len() >= resume + sr * 3 / 10
        && tone_amplitude(&samples[..boundary], rate, 520.0) > 0.08
        && samples[boundary + sr * 180 / 1000..].iter().all(|v| v.abs() < 0.01)
}

#[test]
fn stop_requires_tone_capture_coverage_and_no_late_replay() {
    let mut samples = vec![0.0; 14000];
    assert!(!stop_observed(&[], 10000, 0, 0));
    assert!(!stop_observed(&samples, 10000, 4000, 10000));
    for (i, v) in samples[..4000].iter_mut().enumerate() {
        *v = 0.45 * (std::f32::consts::TAU * 520.0 * i as f32 / 10000.0).sin();
    }
    assert!(stop_observed(&samples, 10000, 4000, 10000));
    assert!(!stop_observed(&samples[..11000], 10000, 4000, 10000));
    samples[12000] = 0.25;
    assert!(!stop_observed(&samples, 10000, 4000, 10000));
}
