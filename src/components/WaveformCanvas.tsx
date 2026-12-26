import React, { useEffect, useRef } from "react";
import type { LiveTelemetry } from "../types";

interface Props {
  telemetry: LiveTelemetry;
}

function dbToPct(db: number): number {
  const clamped = Math.max(-72, Math.min(0, db));
  return ((clamped + 72) / 72) * 100;
}

export const WaveformCanvas: React.FC<Props> = ({ telemetry }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Subtle grid lines
    ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 3; i++) {
      const y = (h / 4) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    const bars = telemetry.waveform.length > 0 ? telemetry.waveform : new Array(64).fill(0);
    const step = w / bars.length;
    const midY = h / 2;
    const isRunning = telemetry.status === "running";

    const grad = ctx.createLinearGradient(0, 0, w, 0);
    grad.addColorStop(0, "#06b6d4");
    grad.addColorStop(0.55, "#38bdf8");
    grad.addColorStop(1, "#818cf8");

    bars.forEach((amp, i) => {
      const visual = isRunning ? Math.min(1, Math.pow(amp * 3.8, 0.72)) : 0.02;
      const barH = Math.max(3, visual * (h * 0.84));
      const x = i * step + 1.5;
      const barW = Math.max(2, step - 3);
      ctx.fillStyle = isRunning ? grad : "rgba(71, 85, 105, 0.45)";
      ctx.beginPath();
      ctx.roundRect(x, midY - barH / 2, barW, barH, 3);
      ctx.fill();
    });

    ctx.restore();
  }, [telemetry]);

  const inPct = dbToPct(telemetry.input_rms_db);
  const outPct = dbToPct(telemetry.output_rms_db);
  const vadPct = Math.round(telemetry.vad_probability * 100);
  const grPct = Math.min(100, (telemetry.gain_reduction_db / 18) * 100);

  return (
    <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-4 shadow-lg">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <span
            className={`h-2.5 w-2.5 rounded-full ${
              telemetry.status === "running"
                ? "animate-pulse bg-emerald-400 shadow-[0_0_10px_#34d399]"
                : telemetry.status === "recovering_hot_plug"
                ? "animate-pulse bg-amber-400"
                : "bg-slate-600"
            }`}
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            48 kHz Broadcast Bus Monitor
          </span>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono text-slate-400">
          <span>
            VAD:{" "}
            <strong className={vadPct > 45 ? "text-cyan-300" : "text-slate-400"}>
              {vadPct}%
            </strong>
          </span>
          <span>
            Gate:{" "}
            <strong className={telemetry.gate_open ? "text-emerald-400" : "text-slate-500"}>
              {telemetry.gate_open ? "OPEN" : "CLOSED"}
            </strong>
          </span>
          <span>
            Peak:{" "}
            <strong className={telemetry.output_peak_db > -2 ? "text-rose-400" : "text-slate-200"}>
              {telemetry.output_peak_db.toFixed(1)} dB
            </strong>
          </span>
        </div>
      </div>

      <canvas ref={canvasRef} className="h-28 w-full rounded-xl bg-[#0a0e16]" />

      <div className="mt-4 grid grid-cols-3 gap-4">
        <div>
          <div className="mb-1 flex justify-between text-[11px] text-slate-400">
            <span>RAW INPUT</span>
            <span className="font-mono">{telemetry.input_rms_db.toFixed(1)} dB</span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-slate-400 transition-all duration-75"
              style={{ width: `${inPct}%` }}
            />
          </div>
        </div>

        <div>
          <div className="mb-1 flex justify-between text-[11px] text-slate-400">
            <span>BROADCAST OUT</span>
            <span className="font-mono text-cyan-300">
              {telemetry.output_rms_db.toFixed(1)} dB
            </span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-sky-400 transition-all duration-75"
              style={{ width: `${outPct}%` }}
            />
          </div>
        </div>

        <div>
          <div className="mb-1 flex justify-between text-[11px] text-slate-400">
            <span>COMP GR</span>
            <span className="font-mono text-amber-300">
              -{telemetry.gain_reduction_db.toFixed(1)} dB
            </span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-amber-400 transition-all duration-75"
              style={{ width: `${grPct}%` }}
            />
          </div>
        </div>
      </div>
    </div>
  );
};
