import React, { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Download,
  Flame,
  Globe,
  Loader2,
  Mic,
  Play,
  Radio,
  ShieldCheck,
  Volume2,
} from "lucide-react";
import { daemonApi, isTauriRuntime } from "../api";
import {
  AUDITED_VOICES,
  type DownloadProgressEvent,
  type LivePhraseResult,
  type ModelPackStatus,
} from "../types";

export const LivePhraseView: React.FC = () => {
  const [accentFilter, setAccentFilter] = useState<"en-GB" | "en-US">("en-GB");
  const [selectedVoice, setSelectedVoice] = useState<string>("stuart_bell");
  const [routeToVirtual, setRouteToVirtual] = useState<boolean>(false);
  const [previewOnSpeakers, setPreviewOnSpeakers] = useState<boolean>(true);

  const [modelStatus, setModelStatus] = useState<ModelPackStatus | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [dlProgress, setDlProgress] = useState<DownloadProgressEvent | null>(null);

  const [engineWarm, setEngineWarm] = useState(false);
  const [warming, setWarming] = useState(false);
  const [holding, setHolding] = useState(false);
  const [converting, setConverting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [history, setHistory] = useState<LivePhraseResult[]>([]);

  const voices = AUDITED_VOICES.filter((v) => v.accent === accentFilter);

  const refreshState = useCallback(async () => {
    if (!isTauriRuntime()) return;
    try {
      const [st, warm] = await Promise.all([
        daemonApi.getModelStatus(),
        daemonApi.isLivePhraseWarm(),
      ]);
      setModelStatus(st);
      setEngineWarm(warm);
    } catch (e) {
      setErrorMsg(String(e));
    }
  }, []);

  useEffect(() => {
    refreshState();
  }, [refreshState]);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    let unlisten: (() => void) | undefined;
    daemonApi.onDownloadProgress((ev) => setDlProgress(ev)).then((fn) => {
      unlisten = fn;
    });
    return () => unlisten?.();
  }, []);

  const handleDownloadPack = async () => {
    if (!isTauriRuntime() || downloading) return;
    setErrorMsg(null);
    setDownloading(true);
    try {
      const st = await daemonApi.downloadCoreModels();
      setModelStatus(st);
    } catch (e) {
      setErrorMsg(`Download failed: ${e}`);
    } finally {
      setDownloading(false);
    }
  };

  const handleToggleWarmup = async () => {
    if (!isTauriRuntime() || warming) return;
    setErrorMsg(null);
    setWarming(true);
    try {
      if (engineWarm) {
        await daemonApi.unloadLivePhrase();
        setEngineWarm(false);
      } else {
        await daemonApi.warmupLivePhrase();
        setEngineWarm(true);
      }
    } catch (e) {
      setErrorMsg(String(e));
    } finally {
      setWarming(false);
    }
  };

  const startHold = async () => {
    if (!isTauriRuntime() || holding || converting) return;
    setErrorMsg(null);
    try {
      await daemonApi.livePhrasePttStart();
      setHolding(true);
    } catch (e) {
      setErrorMsg(`Start Live Mic Engine first in Broadcast Mic tab (${e})`);
    }
  };

  const stopHold = async () => {
    if (!isTauriRuntime() || !holding) return;
    setHolding(false);
    setConverting(true);
    setErrorMsg(null);
    try {
      const res = await daemonApi.livePhrasePttStop(
        selectedVoice,
        [
          ["UPI", "U P I"],
          ["K8s", "Kubernetes"],
          ["lakh", "hundred thousand"],
        ],
        routeToVirtual,
        previewOnSpeakers
      );
      setEngineWarm(true);
      if (res.transcript.trim().length > 0) {
        setHistory((prev) => [res, ...prev.slice(0, 7)]);
      } else {
        setErrorMsg("No speech detected in phrase — hold slightly longer and speak clearly.");
      }
    } catch (e) {
      setErrorMsg(`Live conversion error: ${e}`);
    } finally {
      setConverting(false);
    }
  };

  const latest = history[0] ?? null;

  return (
    <div className="space-y-5">
      {/* Banner + Warmup Action */}
      <div className="rounded-2xl border border-cyan-500/30 bg-gradient-to-r from-cyan-500/10 via-[#111622] to-indigo-500/10 p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="max-w-2xl">
            <div className="mb-1.5 inline-flex items-center gap-2 rounded-full bg-cyan-500/15 px-3 py-1 text-xs font-semibold text-cyan-300">
              <Radio className="h-3.5 w-3.5" />
              Live Phrase Mode • Consistent ~1.0–1.8 s Delay (CPU-Only, 0 VRAM)
            </div>
            <h2 className="text-lg font-bold text-slate-100">
              Hold to Speak → Instant British or American English Output
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-300">
              Keeps <strong>Parakeet-TDT 0.6B v2 INT8</strong> +{" "}
              <strong>Kyutai Pocket TTS INT8</strong> warm in CPU RAM (~1.5 GB, 0 VRAM). Hold the
              Push-to-Speak button, say a short phrase, release — and AccentFlow speaks it in your
              chosen British or American voice straight to your speakers or Virtual Mic.
            </p>
          </div>

          <div className="flex flex-col items-end gap-2">
            {!modelStatus?.all_phase3_ready ? (
              <button
                onClick={handleDownloadPack}
                disabled={downloading || !isTauriRuntime()}
                className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-cyan-500 px-4 py-2.5 text-xs font-bold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
              >
                {downloading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Downloading ({Math.round(dlProgress?.overall_percent ?? 0)}%)...
                  </>
                ) : (
                  <>
                    <Download className="h-4 w-4" />
                    Download Pocket TTS Pack (~165 MB)
                  </>
                )}
              </button>
            ) : (
              <button
                onClick={handleToggleWarmup}
                disabled={warming}
                className={`inline-flex cursor-pointer items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-bold transition ${
                  engineWarm
                    ? "border border-emerald-500/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
                    : "bg-cyan-500 text-slate-950 hover:bg-cyan-400"
                }`}
              >
                {warming ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : engineWarm ? (
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                ) : (
                  <Flame className="h-4 w-4" />
                )}
                {warming
                  ? "Loading Warm CPU Models..."
                  : engineWarm
                  ? "Warm Engine Ready (Click to Unload)"
                  : "Warm Up Live Phrase Engine"}
              </button>
            )}
          </div>
        </div>
      </div>

      {errorMsg && (
        <div className="flex items-center gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Main Hold-to-Speak Console + Voice Picker */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: Push-to-Speak Console + Real Measured Latency */}
        <div className="space-y-4 rounded-2xl border border-slate-800/90 bg-[#111622] p-5 lg:col-span-5">
          <div className="flex flex-col items-center justify-center rounded-2xl border border-slate-800 bg-[#0b0f19] p-6 text-center">
            <button
              onMouseDown={startHold}
              onMouseUp={stopHold}
              onMouseLeave={() => holding && stopHold()}
              disabled={converting || (isTauriRuntime() && !modelStatus?.all_phase3_ready)}
              className={`flex h-28 w-28 cursor-pointer flex-col items-center justify-center rounded-full border-2 font-bold transition select-none disabled:cursor-not-allowed disabled:opacity-40 ${
                holding
                  ? "scale-105 border-rose-400 bg-rose-500/25 text-rose-100 shadow-[0_0_36px_rgba(244,63,94,0.45)]"
                  : converting
                  ? "border-amber-400 bg-amber-500/20 text-amber-100"
                  : "border-cyan-400/70 bg-cyan-500/15 text-cyan-100 shadow-[0_0_24px_rgba(6,182,212,0.25)] hover:bg-cyan-500/25"
              }`}
            >
              {converting ? (
                <Loader2 className="h-8 w-8 animate-spin" />
              ) : (
                <Mic className="h-8 w-8" />
              )}
              <span className="mt-1.5 text-[11px]">
                {holding ? "RELEASE!" : converting ? "CONVERTING" : "HOLD TO SPEAK"}
              </span>
            </button>
            <p className="mt-3 text-[11px] text-slate-400">
              Ensure <strong>Live Mic Engine</strong> is running in the Broadcast Mic tab, then hold
              &amp; speak 1–2 sentences.
            </p>
          </div>

          {/* Routing Switches */}
          <div className="space-y-2">
            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-slate-800 bg-[#0b0f19] px-3.5 py-2.5 text-xs">
              <span className="flex items-center gap-2 text-slate-200">
                <Volume2 className="h-3.5 w-3.5 text-cyan-400" />
                Hear Output on Headphones / Speakers
              </span>
              <input
                type="checkbox"
                checked={previewOnSpeakers}
                onChange={(e) => setPreviewOnSpeakers(e.target.checked)}
                className="h-4 w-4 accent-cyan-500"
              />
            </label>

            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-slate-800 bg-[#0b0f19] px-3.5 py-2.5 text-xs">
              <span className="flex items-center gap-2 text-slate-200">
                <Radio className="h-3.5 w-3.5 text-emerald-400" />
                Inject into Virtual Mic (Discord / Zoom)
              </span>
              <input
                type="checkbox"
                checked={routeToVirtual}
                onChange={(e) => setRouteToVirtual(e.target.checked)}
                className="h-4 w-4 accent-emerald-500"
              />
            </label>
          </div>

          {/* Real Measured Latency Breakdown */}
          <div className="rounded-xl border border-slate-800 bg-[#0b0f19] p-3">
            <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
              <span className="flex items-center gap-1 font-semibold text-slate-200">
                <Clock className="h-3.5 w-3.5 text-cyan-400" /> Last Phrase Telemetry
              </span>
              <span className="font-mono text-emerald-300">
                {latest ? `${(latest.total_ms / 1000).toFixed(2)}s total` : "Waiting..."}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2 text-center font-mono text-[11px]">
              <div className="rounded-lg bg-[#111622] p-2">
                <div className="text-[10px] text-slate-400">ASR</div>
                <div className="text-cyan-300">{latest ? `${latest.asr_ms} ms` : "—"}</div>
              </div>
              <div className="rounded-lg bg-[#111622] p-2">
                <div className="text-[10px] text-slate-400">TTS</div>
                <div className="text-sky-300">{latest ? `${latest.tts_ms} ms` : "—"}</div>
              </div>
              <div className="rounded-lg bg-[#111622] p-2">
                <div className="text-[10px] text-slate-400">AUDIO</div>
                <div className="text-emerald-300">
                  {latest ? `${latest.audio_duration_sec.toFixed(1)}s` : "—"}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Right: Audited Commercial-Safe Voice Selector + Live History */}
        <div className="space-y-4 lg:col-span-7">
          <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                <Globe className="h-4 w-4 text-cyan-400" />
                Target Accent &amp; Audited Voices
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
                100% Commercial-Safe Allowlist (CC0 &amp; CC-BY-4.0 only — non-commercial CC-BY-NC
                voices and arbitrary third-party cloning encoders are physically absent).
              </span>
            </div>
          </div>

          {/* Recent Converted Phrases */}
          <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-4">
            <div className="mb-2.5 text-sm font-semibold text-slate-200">
              Recent Live Phrases
            </div>
            {history.length === 0 ? (
              <div className="rounded-xl border border-slate-800 bg-[#0b0f19] p-4 text-center text-xs text-slate-500">
                Hold the microphone button to convert your first live British/American phrase.
              </div>
            ) : (
              <div className="space-y-2">
                {history.map((h, i) => (
                  <div
                    key={i}
                    className="flex items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#0b0f19] px-3.5 py-2.5 text-xs"
                  >
                    <div className="min-w-0">
                      <div className="truncate font-medium text-slate-100">{h.transcript}</div>
                      <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                        {h.voice_id} • ASR {h.asr_ms}ms + TTS {h.tts_ms}ms ={" "}
                        <strong className="text-cyan-300">{h.total_ms}ms</strong>
                      </div>
                    </div>
                    <button
                      onClick={() =>
                        daemonApi.playWavPreview(h.wav_path, routeToVirtual, previewOnSpeakers)
                      }
                      className="inline-flex shrink-0 cursor-pointer items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-[11px] text-slate-200 hover:bg-slate-700"
                    >
                      <Play className="h-3 w-3" /> Replay
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
