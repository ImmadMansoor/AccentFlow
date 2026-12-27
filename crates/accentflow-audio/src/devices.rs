use accentflow_protocol::{
    AudioDeviceInfo, DeviceList, DiagnosticItem, DiagnosticsReport, CANONICAL_SAMPLE_RATE,
};
use wasapi::{DeviceCollection, Direction, get_default_device};

pub fn is_virtual_cable_name(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.contains("cable input")
        || lower.contains("vb-audio")
        || lower.contains("voicemeeter")
        || lower.contains("virtual audio")
        || lower.contains("wave link")
        || lower.contains("sonar")
        || lower.contains("blackhole")
        || lower.contains("pipewire")
}

/// Prefer standard stereo virtual cable endpoints (`CABLE Input`) over multi-channel variants
/// (`CABLE In 16ch`) when auto-selecting an unset output. Explicit user choices are always preserved.
pub fn is_preferred_stereo_virtual_cable(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.starts_with("cable input (vb-audio virtual cable)")
}

fn inspect_device(
    device: &wasapi::Device,
    default_id: Option<&str>,
    is_capture: bool,
) -> Option<AudioDeviceInfo> {
    let id = device.get_id().ok()?;
    let name = device.get_friendlyname().unwrap_or_else(|_| id.clone());
    let (sample_rate, channels) = device
        .get_iaudioclient()
        .ok()
        .and_then(|client| client.get_mixformat().ok())
        .map(|fmt| (fmt.get_samplespersec(), fmt.get_nchannels()))
        .unwrap_or((CANONICAL_SAMPLE_RATE, if is_capture { 1 } else { 2 }));

    let is_bluetooth_hfp = is_capture && sample_rate <= 16_000;
    let is_virtual_cable = is_virtual_cable_name(&name);

    Some(AudioDeviceInfo {
        is_default: default_id.map(|d| d == id).unwrap_or(false),
        id,
        name,
        sample_rate,
        channels,
        is_virtual_cable,
        is_bluetooth_hfp,
    })
}

pub fn list_audio_devices() -> DeviceList {
    let _ = wasapi::initialize_mta();

    let default_in = get_default_device(&Direction::Capture)
        .ok()
        .and_then(|d| d.get_id().ok());
    let default_out = get_default_device(&Direction::Render)
        .ok()
        .and_then(|d| d.get_id().ok());

    let mut inputs = Vec::new();
    if let Ok(col) = DeviceCollection::new(&Direction::Capture) {
        for dev in (&col).into_iter().flatten() {
            if let Some(info) = inspect_device(&dev, default_in.as_deref(), true) {
                inputs.push(info);
            }
        }
    }

    let mut outputs = Vec::new();
    if let Ok(col) = DeviceCollection::new(&Direction::Render) {
        for dev in (&col).into_iter().flatten() {
            if let Some(info) = inspect_device(&dev, default_out.as_deref(), false) {
                outputs.push(info);
            }
        }
    }

    DeviceList { inputs, outputs }
}

pub fn build_diagnostics(
    active_input_id: Option<&str>,
    active_output_id: Option<&str>,
) -> DiagnosticsReport {
    let list = list_audio_devices();
    let mut items = Vec::new();

    let selected_in = active_input_id
        .and_then(|id| list.inputs.iter().find(|d| d.id == id))
        .or_else(|| list.inputs.iter().find(|d| d.is_default));

    let vb_out = list
        .outputs
        .iter()
        .find(|d| is_preferred_stereo_virtual_cable(&d.name))
        .or_else(|| list.outputs.iter().find(|d| d.is_virtual_cable));

    let selected_out = active_output_id
        .and_then(|id| list.outputs.iter().find(|d| d.id == id))
        .or(vb_out);

    // 1. Virtual Mic check
    let (vb_cable_detected, vb_cable_device_name) = if let Some(v) = vb_out {
        let is_default_hijack = v.is_default && v.name.to_lowercase().contains("cable input");
        if is_default_hijack {
            items.push(DiagnosticItem {
                severity: "warn".into(),
                title: "Windows Default Playback Set to VB-Cable".into(),
                detail: format!(
                    "'{}' is currently your Windows default speakers. Switch Windows Default Playback back to your headphones/speakers in mmsys.cpl so system audio isn't routed into your mic.",
                    v.name
                ),
            });
        } else {
            items.push(DiagnosticItem {
                severity: "ok".into(),
                title: "Virtual Audio Device Detected".into(),
                detail: format!(
                    "Found '{}' ({} Hz). For lowest stable call latency, set VB-Cable Control Panel Max Latency to 3072 samples (64 ms universal safe) or 2048 samples (42.7 ms WASAPI-only) instead of the 7168-sample (149 ms) default.",
                    v.name, v.sample_rate
                ),
            });
        }
        (true, Some(v.name.clone()))
    } else {
        items.push(DiagnosticItem {
            severity: "warn".into(),
            title: "No Virtual Microphone Installed (Optional for Live Calls)".into(),
            detail: "Studio Mode & direct recording work out of the box with zero drivers. To route AccentFlow into Discord/Zoom/Meet, install VB-Cable from vb-audio.com (external user install) and select 'CABLE Output' as your Discord mic.".into(),
        });
        (false, None)
    };

    // 2. Bluetooth HFP check
    let mut bluetooth_hfp_warning = false;
    if let Some(mic) = selected_in {
        if mic.is_bluetooth_hfp {
            bluetooth_hfp_warning = true;
            items.push(DiagnosticItem {
                severity: "warn".into(),
                title: "Bluetooth Hands-Free (HFP) Mic Detected".into(),
                detail: format!(
                    "'{}' is running at {} Hz mono (Bluetooth HFP). Windows Bluetooth HFP adds 100-200 ms latency and clips high frequencies above 8 kHz. A wired or USB mic is strongly recommended for crisp studio quality.",
                    mic.name, mic.sample_rate
                ),
            });
        } else {
            items.push(DiagnosticItem {
                severity: "ok".into(),
                title: "Capture Microphone Ready".into(),
                detail: format!(
                    "'{}' running natively at {} Hz ({} ch).",
                    mic.name, mic.sample_rate, mic.channels
                ),
            });
        }
    } else {
        items.push(DiagnosticItem {
            severity: "error".into(),
            title: "No Active Microphone Found".into(),
            detail: "Connect a microphone and check Windows Privacy > Microphone permissions.".into(),
        });
    }

    // 3. Sample-rate alignment check
    let mut sample_rate_mismatch = false;
    if let Some(mic) = selected_in {
        if mic.sample_rate != CANONICAL_SAMPLE_RATE {
            sample_rate_mismatch = true;
            items.push(DiagnosticItem {
                severity: "warn".into(),
                title: "Non-48 kHz Capture Rate (Conditional Sinc Resampler Active)".into(),
                detail: format!(
                    "Mic runs at {} Hz instead of 48,000 Hz. AccentFlow will engage a band-limited Sinc resampler (+1.5-2.5 ms). Setting your mic to 48 kHz in Windows Sound Settings eliminates this extra stage.",
                    mic.sample_rate
                ),
            });
        }
    }
    if let Some(out) = selected_out {
        if out.sample_rate != CANONICAL_SAMPLE_RATE {
            sample_rate_mismatch = true;
            items.push(DiagnosticItem {
                severity: "warn".into(),
                title: "Virtual Mic Output Not Locked to 48 kHz".into(),
                detail: format!(
                    "'{}' is set to {} Hz. Lock both CABLE Input and CABLE Output to 48,000 Hz in mmsys.cpl to avoid hidden OS resampling.",
                    out.name, out.sample_rate
                ),
            });
        }
    }

    DiagnosticsReport {
        vb_cable_detected,
        vb_cable_device_name,
        bluetooth_hfp_warning,
        sample_rate_mismatch,
        items,
    }
}

/// The tone test supports the standard VB-CABLE pair only. Do not infer a
/// pairing from enumeration order, or replace a missing explicit selection.
pub fn loopback_pair<'a>(
    devices: &'a DeviceList,
    requested: Option<&str>,
) -> Result<(&'a AudioDeviceInfo, &'a AudioDeviceInfo), &'static str> {
    let mut outputs = devices.outputs.iter().filter(|d| {
        d.is_virtual_cable && d.channels == 2
            && d.name.eq_ignore_ascii_case("CABLE Input (VB-Audio Virtual Cable)")
    });
    let mut inputs = devices.inputs.iter().filter(|d| {
        d.is_virtual_cable && d.name.eq_ignore_ascii_case("CABLE Output (VB-Audio Virtual Cable)")
    });
    let output = outputs.next().ok_or("Standard stereo VB-CABLE Input unavailable")?;
    let input = inputs.next().ok_or("Standard VB-CABLE Output unavailable")?;
    if outputs.next().is_some() || inputs.next().is_some() {
        return Err("Multiple VB-CABLE pairs detected. Resolve duplicate devices before testing.");
    }
    if requested.is_some_and(|id| id != output.id) {
        return Err("Select the standard stereo VB-CABLE Input before testing.");
    }
    Ok((output, input))
}

#[cfg(test)]
mod cable_tests {
    use super::*;

    #[test]
    fn cable_test_rejects_speakers_stale_ids_and_ambiguous_pairs() {
        let device = |id: &str, name: &str| AudioDeviceInfo {
            id: id.into(), name: name.into(), channels: 2, sample_rate: 48000,
            is_virtual_cable: is_virtual_cable_name(name),
            is_bluetooth_hfp: false, is_default: false,
        };
        let mut list = DeviceList {
            inputs: vec![device("in", "CABLE Output (VB-Audio Virtual Cable)")],
            outputs: vec![
                device("speaker", "Speakers (Realtek)"),
                device("multi", "CABLE In 16ch (VB-Audio Virtual Cable)"),
                device("out", "CABLE Input (VB-Audio Virtual Cable)"),
            ],
        };
        for id in ["speaker", "stale", "multi", ""] {
            assert!(loopback_pair(&list, Some(id)).is_err());
        }
        assert_eq!(loopback_pair(&list, Some("out")).unwrap().1.id, "in");
        list.inputs.push(list.inputs[0].clone());
        assert!(loopback_pair(&list, None).is_err());
        list.inputs.clear();
        assert!(loopback_pair(&list, None).is_err());
    }
}
