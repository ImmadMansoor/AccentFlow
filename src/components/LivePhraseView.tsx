import React, { useState } from "react";
import { Clock, Globe, KeyRound, Radio, ShieldCheck, Sparkles } from "lucide-react";
import { AUDITED_VOICES } from "../types";

export const LivePhraseView: React.FC = () => {
  const [accentFilter, setAccentFilter] = useState<"en-GB" | "en-US">("en-GB");
  const [selectedVoice, setSelectedVoice] = useState<string>("stuart_bell");
  const [triggerMode, setTriggerMode] = useState<"ptt" | "auto_pause">("ptt");

  const voices = AUDITED_VOICES.filter((v) => v.accent === accentFilter);

  return (
    <div className="space-y-5">
      {/* Banner explaining consistent 1-2s Live Phrase Mode */}
      <div className="rounded-2xl border border-cyan-500/30 bg-gradient-to-r from-cyan-500/10 via-[#111622] to-indigo-500/10 p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-2xl">
            <div className="mb-1.5 inline-flex items-center gap-2 rounded-full bg-cyan-500/15 px-3 py-1 text-xs font-semibold text-cyan-300">
              <Radio className="h-3.5 w-3.5" />
              Live Phrase Mode • Consistent ~1.0–1.8 s Delay (CPU-Only, 0 VRAM)
            </div>
            <h2 className="text-lg font-bold text-slate-100">
              Speak Naturally → Output Crisp British or American English to Any Call
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-300">
              Hold your Push-to-Talk hotkey (or pause briefly between sentences) and AccentFlow
              transcribes your phrase via <strong>NVIDIA Parakeet-TDT 0.6B v2</strong> and speaks
              it directly into your Virtual Mic using <strong>Kyutai Pocket TTS</strong> in a
              consistent 1–2 second window — with zero GPU VRAM usage.
            </p>
          </div>
          <div className="rounded-xl border border-slate-700/80 bg-[#0b0f19] px-4 py-3 text-right">
            <div className="text-[11px] uppercase tracking-wider text-slate-400">Engine Stage</div>
            <div className="mt-0.5 text-sm font-bold text-amber-300">Phase 2 / 3 ONNX Pack</div>
            <div className="mt-0.5 text-[11px] text-slate-400">~870 MB 1-click download</div>
          </div>
        </div>
      </div>

      {/* Consistent Latency Budget Visualizer */}
      <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-4">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
            <Clock className="h-4 w-4 text-cyan-400" />
            Consistent ≤ 2.0 s Phrase-End-to-Listener Latency Budget
          </div>
          <span className="font-mono text-xs text-emerald-300">Target: 1.0–1.8 s (Locked)</span>
        </div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {[
            { label: "1. VAD / PTT Release", ms: "0–300 ms", note: "0 ms with Push-to-Talk!" },
            { label: "2. Parakeet-TDT INT8", ms: "180–350 ms", note: "Indian English ~8–12% WER" },
            { label: "3. Pocket TTS Streaming", ms: "250–450 ms", note: "First audio chunk on CPU" },
            { label: "4. Virtual Mic + VoIP", ms: "150–250 ms", note: "VB-Cable + Discord Opus" },
          ].map((s) => (
            <div
              key={s.label}
              className="rounded-xl border border-slate-800 bg-[#0b0f19] p-3"
            >
              <div className="text-xs font-semibold text-slate-200">{s.label}</div>
              <div className="mt-1 font-mono text-sm font-bold text-cyan-300">{s.ms}</div>
              <div className="mt-0.5 text-[11px] text-slate-400">{s.note}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Trigger + Audited Commercial-Safe Voice Selector */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="space-y-4 rounded-2xl border border-slate-800/90 bg-[#111622] p-4 lg:col-span-5">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
            <KeyRound className="h-4 w-4 text-cyan-400" />
            Trigger Mode (Keep Delay Under 2 Seconds)
          </div>

          <div className="space-y-2.5">
            <button
              onClick={() => setTriggerMode("ptt")}
              className={`w-full cursor-pointer rounded-xl border p-3.5 text-left transition ${
                triggerMode === "ptt"
                  ? "border-cyan-400/70 bg-cyan-500/15"
                  : "border-slate-800 bg-[#0b0f19] hover:border-slate-700"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-100">
                  Push-to-Speak Hotkey (Recommended — Fastest!)
                </span>
                <span className="rounded bg-emerald-500/20 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
                  ~0.8–1.3 s
                </span>
              </div>
              <p className="mt-1 text-[11px] text-slate-400">
                Eliminates VAD silence waiting completely. Release hotkey → instant British/US
                delivery into your call.
              </p>
            </button>

            <button
              onClick={() => setTriggerMode("auto_pause")}
              className={`w-full cursor-pointer rounded-xl border p-3.5 text-left transition ${
                triggerMode === "auto_pause"
                  ? "border-cyan-400/70 bg-cyan-500/15"
                  : "border-slate-800 bg-[#0b0f19] hover:border-slate-700"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-100">
                  Hands-Free Auto-Pause (Silero VAD)
                </span>
                <span className="rounded bg-cyan-500/20 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                  ~1.2–1.9 s
                </span>
              </div>
              <p className="mt-1 text-[11px] text-slate-400">
                Automatically detects a 320 ms pause at the end of each short phrase and converts
                hands-free.
              </p>
            </button>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-4 lg:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
              <Globe className="h-4 w-4 text-cyan-400" />
              Target Accent & Audited Voices
            </div>
            <div className="flex rounded-xl border border-slate-800 bg-[#0b0f19] p-1 text-xs">
              <button
                onClick={() => {
                  setAccentFilter("en-GB");
                  setSelectedVoice("stuart_bell");
                }}
                className={`cursor-pointer rounded-lg px-3 py-1 font-semibold transition ${
                  accentFilter === "en-GB"
                    ? "bg-cyan-500 text-slate-950"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                British (en-GB)
              </button>
              <button
                onClick={() => {
                  setAccentFilter("en-US");
                  setSelectedVoice("bill_boerst");
                }}
                className={`cursor-pointer rounded-lg px-3 py-1 font-semibold transition ${
                  accentFilter === "en-US"
                    ? "bg-cyan-500 text-slate-950"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                American (en-US)
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {voices.map((v) => {
              const active = selectedVoice === v.id;
              return (
                <button
                  key={v.id}
                  onClick={() => setSelectedVoice(v.id)}
                  className={`cursor-pointer rounded-xl border p-3 text-left transition ${
                    active
                      ? "border-cyan-400/70 bg-cyan-500/15"
                      : "border-slate-800 bg-[#0b0f19] hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-100">{v.label}</span>
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                        v.license === "CC0"
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-sky-500/15 text-sky-300"
                      }`}
                    >
                      {v.license}
                    </span>
                  </div>
                  <div className="mt-1 text-[11px] text-slate-400">
                    {v.regionTag} • {v.gender} • {v.style}
                  </div>
                </button>
              );
            })}
          </div>

          <div className="mt-3 flex items-center gap-2 rounded-xl border border-emerald-500/20 bg-emerald-500/5 px-3 py-2 text-[11px] text-emerald-200">
            <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-400" />
            <span>
              100% Commercial-Safe Allowlist (CC0 & CC-BY-4.0 only — all non-commercial CC-BY-NC
              voices and arbitrary third-party cloning encoders are physically excluded).
            </span>
          </div>

          <div className="mt-3 flex items-center justify-end">
            <span className="inline-flex items-center gap-1.5 rounded-xl bg-slate-800 px-3.5 py-2 text-xs text-slate-300">
              <Sparkles className="h-3.5 w-3.5 text-amber-300" />
              ONNX Runtime & Hugging Face Downloader arrive next in Phase 2
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};
