import { useEffect, useRef } from "react";
import { Activity } from "lucide-react";
import type { LiveTelemetry } from "../types";

function drawSignal(canvas: HTMLCanvasElement, levels: number[]) {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (!w || !h) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const scale = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
  }
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const ink = ctx.createLinearGradient(0, 0, w, 0);
  ink.addColorStop(0, "#43bc9c");
  ink.addColorStop(.42, "#befad3");
  ink.addColorStop(.72, "#ffd693");
  ink.addColorStop(1, "#ff875e");
  ctx.fillStyle = ink;
  const step = w / levels.length;
  const width = Math.min(7, step * .65);
  levels.forEach((amplitude, i) => {
    const height = Math.max(2, Math.min(1, (Math.abs(amplitude) * 3.8) ** .72) * (h - 10));
    ctx.beginPath();
    ctx.roundRect((i + .5) * step - width / 2, (h - height) / 2, width, height, 4);
    ctx.fill();
  });
}

export function WaveformCanvas({ telemetry: t }: { telemetry: LiveTelemetry }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const running = t.status === "running";
  const samples = useRef(t.waveform);
  useEffect(() => {
    samples.current = t.waveform;
    if (running && ref.current) drawSignal(ref.current, t.waveform);
  }, [running, t.waveform]);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !running) return;
    const observer = new ResizeObserver(() => drawSignal(canvas, samples.current));
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [running]);

  const meters = [
    ["Input", t.input_rms_db, (t.input_rms_db + 72) / 72],
    ["Output", t.output_rms_db, (t.output_rms_db + 72) / 72],
    ["Gain reduction", -t.gain_reduction_db, t.gain_reduction_db / 18],
  ] as const;
  return (
    <section className="monitor surface">
      <div className="signal-heading">
        <h3><Activity size={18} />Signal monitor</h3>
        <div className="signal-info">
          <span>48 kHz</span>
          <span>Latency <b>{running ? t.estimated_local_latency_ms.toFixed(1) + " ms" : "—"}</b></span>
          <span>Cable <b className="cable-mode">{t.output_mode}</b></span>
        </div>
      </div>
      <div className="scope">
        {running ? <canvas ref={ref} aria-label="Live microphone waveform" /> :
          <div className="standby">Microphone inactive</div>}
      </div>
      <div className="meters">
        {meters.map(([label, db, fraction]) => (
          <div key={label}>
            <div>{label}<b>{running ? db.toFixed(1) + " dB" : "— dB"}</b></div>
            <div className="track"><i style={{width: running ? Math.min(100, Math.max(0, fraction * 100)) + "%" : 0}} /></div>
          </div>
        ))}
      </div>
      <details className="signal-details">
        <summary>Signal details</summary>
        <div className="signal-info">
          <span>Speech {Math.round(t.vad_probability * 100)}%</span>
          <span>Gate {t.gate_open ? "open" : "closed"}</span>
          <span>Peak {t.output_peak_db.toFixed(1)} dB</span>
          <span>ASRC {running && t.output_mode === "enhanced" ? t.asrc_ppm_offset.toFixed(1) + " ppm" : "bypass"}</span>
          <span>Xruns {t.xrun_count}</span>
          <span>0 MB VRAM</span>
        </div>
      </details>
    </section>
  );
}
