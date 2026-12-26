import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Clock,
  Cpu,
  Download,
  FileAudio,
  FileText,
  FolderOpen,
  Loader2,
  Music2,
  RotateCcw,
  Sparkles,
  Wand2,
  Zap,
} from "lucide-react";
import { daemonApi, isTauriRuntime } from "../api";
import type {
  DownloadProgressEvent,
  ModelPackStatus,
  StudioTranscript,
  TranscriptSegment,
  TranscriptionProgressEvent,
} from "../types";

interface Props {
  lastRecordingPath: string | null;
}

function fmtSec(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(2).padStart(5, "0");
  return `${m}:${s}`;
}

function fmtMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export const StudioWorkbenchView: React.FC<Props> = ({ lastRecordingPath }) => {
  const [qualityMode, setQualityMode] = useState<"fast" | "quality">("fast");
  const [keepMusic, setKeepMusic] = useState(false);
  const [watermarkEnabled, setWatermarkEnabled] = useState(true);
  const [glossaryText, setGlossaryText] = useState(
    "UPI -> U P I\nAPI -> A P I\nSQL -> S Q L\nK8s -> Kubernetes\nBengaluru -> Bengaluru\nlakh -> hundred thousand\ncrore -> ten million"
  );

  // Phase 2 live state
  const [modelStatus, setModelStatus] = useState<ModelPackStatus | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [dlProgress, setDlProgress] = useState<DownloadProgressEvent | null>(null);

  const [selectedMediaPath, setSelectedMediaPath] = useState<string>("");
  const [transcribing, setTranscribing] = useState(false);
  const [txProgress, setTxProgress] = useState<TranscriptionProgressEvent | null>(null);
  const [transcript, setTranscript] = useState<StudioTranscript | null>(null);
  const [segments, setSegments] = useState<TranscriptSegment[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [exportNotice, setExportNotice] = useState<string | null>(null);
  const [onlyFlagged, setOnlyFlagged] = useState(false);

  const refreshModelStatus = useCallback(async () => {
    if (!isTauriRuntime()) return;
    try {
      const st = await daemonApi.getModelStatus();
      setModelStatus(st);
    } catch (e) {
      setErrorMsg(String(e));
    }
  }, []);

  useEffect(() => {
    refreshModelStatus();
  }, [refreshModelStatus]);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    let unlistenDl: (() => void) | undefined;
    let unlistenTx: (() => void) | undefined;

    daemonApi.onDownloadProgress((ev) => setDlProgress(ev)).then((fn) => {
      unlistenDl = fn;
    });
    daemonApi.onTranscriptionProgress((ev) => setTxProgress(ev)).then((fn) => {
      unlistenTx = fn;
    });

    return () => {
      unlistenDl?.();
      unlistenTx?.();
    };
  }, []);

  const glossaryPairs = useMemo(() => {
    return glossaryText
      .split("\n")
      .map((line) => line.trim())
      .filter((line) => line.includes("->"))
      .map((line) => {
        const [from, to] = line.split("->").map((s) => s.trim());
        return { from, to };
      })
      .filter((p) => p.from.length > 0 && p.to.length > 0);
  }, [glossaryText]);

  const handleDownloadModels = async () => {
    if (!isTauriRuntime() || downloading) return;
    setErrorMsg(null);
    setDownloading(true);
    try {
      const updated = await daemonApi.downloadCoreModels();
      setModelStatus(updated);
    } catch (e) {
      setErrorMsg(`Model download failed: ${e}`);
    } finally {
      setDownloading(false);
    }
  };

  const handlePickMedia = async () => {
    if (!isTauriRuntime()) return;
    setErrorMsg(null);
    try {
      const picked = await daemonApi.pickMediaFile();
      if (picked) setSelectedMediaPath(picked);
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const handleTranscribe = async () => {
    if (!isTauriRuntime() || !selectedMediaPath || transcribing) return;
    setErrorMsg(null);
    setExportNotice(null);
    setTranscribing(true);
    setTxProgress({ stage: "starting", detail: "Initializing ONNX Runtime...", percent: 2 });
    try {
      const watchTerms = glossaryPairs.map((p) => p.from);
      const res = await daemonApi.transcribeStudioMedia(selectedMediaPath, watchTerms);
      setTranscript(res);
      setSegments(res.segments);
    } catch (e) {
      setErrorMsg(`Transcription error: ${e}`);
    } finally {
      setTranscribing(false);
    }
  };

  const handleApplyGlossary = () => {
    if (segments.length === 0 || glossaryPairs.length === 0) return;
    setSegments((prev) =>
      prev.map((seg) => {
        let updated = seg.text;
        for (const { from, to } of glossaryPairs) {
          const escaped = from.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
          const re = new RegExp(`\\b${escaped}\\b`, "gi");
          updated = updated.replace(re, to);
        }
        return { ...seg, text: updated };
      })
    );
  };

  const handleEditSegment = (id: number, nextText: string) => {
    setSegments((prev) => prev.map((s) => (s.id === id ? { ...s, text: nextText } : s)));
  };

  const handleResetSegment = (id: number) => {
    setSegments((prev) =>
      prev.map((s) => (s.id === id ? { ...s, text: s.original_text } : s))
    );
  };

  const handleExportSrt = async () => {
    if (!isTauriRuntime() || segments.length === 0) return;
    setErrorMsg(null);
    try {
      const saved = await daemonApi.exportTranscriptSrt(segments);
      if (saved) setExportNotice(`Exported SRT subtitles to ${saved}`);
    } catch (e) {
      setErrorMsg(`Export failed: ${e}`);
    }
  };

  const visibleSegments = onlyFlagged
    ? segments.filter((s) => s.flagged_count > 0)
    : segments;
  const totalFlagged = segments.reduce((acc, s) => acc + s.flagged_count, 0);

  return (
    <div className="space-y-5">
      {/* Fast vs Quality Mode Switcher */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <button
          onClick={() => {
            setQualityMode("fast");
            setKeepMusic(false);
          }}
          className={`cursor-pointer rounded-2xl border p-4 text-left transition ${
            qualityMode === "fast"
              ? "border-cyan-400/70 bg-cyan-500/12 shadow-[0_0_24px_rgba(6,182,212,0.12)]"
              : "border-slate-800 bg-[#111622] hover:border-slate-700"
          }`}
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-bold text-slate-100">
              <Zap className="h-4 w-4 text-cyan-400" />
              Fast Mode (Voiceover & Screencasts)
            </div>
            <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] text-emerald-300">
              1.2–1.6 GB RAM • 0 VRAM
            </span>
          </div>
          <p className="mt-1.5 text-xs text-slate-400">
            Silero VAD (≤20 s) → Parakeet-TDT 0.6B v2 INT8 → Interactive Transcript Review → Kyutai
            Pocket TTS INT8. Strict sequential <code>drop()</code> lifecycle.
          </p>
        </button>

        <button
          onClick={() => {
            setQualityMode("quality");
            setKeepMusic(true);
          }}
          className={`cursor-pointer rounded-2xl border p-4 text-left transition ${
            qualityMode === "quality"
              ? "border-indigo-400/70 bg-indigo-500/12 shadow-[0_0_24px_rgba(129,140,248,0.14)]"
              : "border-slate-800 bg-[#111622] hover:border-slate-700"
          }`}
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-bold text-slate-100">
              <Sparkles className="h-4 w-4 text-indigo-400" />
              Studio Quality Mode (Video & Music Preservation)
            </div>
            <span className="rounded-full bg-indigo-500/15 px-2.5 py-0.5 font-mono text-[11px] text-indigo-300">
              3.5–5.0 GB RAM • 8 GB+ PC
            </span>
          </div>
          <p className="mt-1.5 text-xs text-slate-400">
            Adds opt-in <strong>HTDemucs v4 Vocal Separation</strong> (Phase 4) to preserve
            background music & SFX + 3-stage isochronous timeline alignment.
          </p>
        </button>
      </div>

      {errorMsg && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{errorMsg}</span>
        </div>
      )}

      {exportNotice && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          <span>{exportNotice}</span>
        </div>
      )}

      {/* Main 2-Column Studio Setup: Media + Model Pack + Glossary */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: File Input + Run Transcription */}
        <div className="space-y-4 lg:col-span-7">
          <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-5">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                <FileAudio className="h-4 w-4 text-cyan-400" />
                Step 1: Select Audio or Screen Recording
              </div>
              <span className="font-mono text-[11px] text-slate-400">
                WAV • MP3 • FLAC • MP4 • MKV
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <button
                onClick={handlePickMedia}
                className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-slate-700 bg-slate-800/90 px-4 py-2.5 text-xs font-semibold text-slate-100 transition hover:border-cyan-500/50 hover:bg-slate-800"
              >
                <FolderOpen className="h-4 w-4 text-cyan-400" />
                Browse Audio / Video File
              </button>

              {lastRecordingPath && (
                <button
                  onClick={() => setSelectedMediaPath(lastRecordingPath)}
                  className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5 text-xs font-medium text-emerald-200 hover:bg-emerald-500/20"
                >
                  <FileAudio className="h-3.5 w-3.5" />
                  Use Latest Clean Mic Take
                </button>
              )}
            </div>

            <div className="mt-3">
              <input
                type="text"
                placeholder="Or paste full local path (e.g. G:\Free subscription\AccentFlow\recordings\take.wav)"
                value={selectedMediaPath}
                onChange={(e) => setSelectedMediaPath(e.target.value)}
                className="w-full rounded-xl border border-slate-700/80 bg-[#0b0f19] px-3 py-2 font-mono text-xs text-slate-200 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
              />
            </div>

            {/* Transcribe Action + Live Progress */}
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
              <button
                onClick={handleTranscribe}
                disabled={
                  !selectedMediaPath ||
                  transcribing ||
                  downloading ||
                  (isTauriRuntime() && !modelStatus?.all_phase2_ready)
                }
                className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-cyan-500 px-5 py-2.5 text-xs font-bold text-slate-950 shadow-[0_0_20px_rgba(6,182,212,0.3)] transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {transcribing ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Transcribing on CPU...
                  </>
                ) : (
                  <>
                    <Wand2 className="h-4 w-4" />
                    Transcribe & Align Words (Parakeet-TDT INT8)
                  </>
                )}
              </button>

              {transcript && (
                <div className="flex items-center gap-2 font-mono text-[11px] text-slate-300">
                  <span className="rounded-lg bg-[#0b0f19] px-2.5 py-1">
                    {transcript.duration_sec.toFixed(1)}s audio
                  </span>
                  <span className="rounded-lg bg-[#0b0f19] px-2.5 py-1 text-emerald-300">
                    {transcript.processing_time_sec.toFixed(1)}s (
                    {transcript.rtf > 0 ? (1 / transcript.rtf).toFixed(1) : "—"}× RT)
                  </span>
                  <span className="rounded-lg bg-[#0b0f19] px-2.5 py-1 text-cyan-300">
                    {transcript.vad_chunk_count} VAD chunks
                  </span>
                </div>
              )}
            </div>

            {txProgress && (transcribing || txProgress.stage === "done") && (
              <div className="mt-3 rounded-xl border border-slate-800 bg-[#0b0f19] p-3">
                <div className="mb-1.5 flex items-center justify-between text-[11px]">
                  <span className="text-slate-300">{txProgress.detail}</span>
                  <span className="font-mono text-cyan-300">
                    {Math.round(txProgress.percent)}%
                  </span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-sky-400 transition-all duration-200"
                    style={{ width: `${Math.min(100, txProgress.percent)}%` }}
                  />
                </div>
              </div>
            )}
          </div>

          {/* Pipeline Toggles */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-[#111622] p-3.5">
              <div className="flex items-center gap-2.5">
                <Music2 className="h-4 w-4 text-indigo-400" />
                <div>
                  <div className="text-xs font-semibold text-slate-200">Keep Background Music</div>
                  <div className="text-[11px] text-slate-400">HTDemucs v4 (MIT, Phase 4)</div>
                </div>
              </div>
              <input
                type="checkbox"
                checked={keepMusic}
                onChange={(e) => setKeepMusic(e.target.checked)}
                className="h-4 w-4 cursor-pointer accent-indigo-500"
              />
            </div>

            <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-[#111622] p-3.5">
              <div className="flex items-center gap-2.5">
                <Cpu className="h-4 w-4 text-cyan-400" />
                <div>
                  <div className="text-xs font-semibold text-slate-200">AudioSeal Watermark</div>
                  <div className="text-[11px] text-slate-400">16 kHz residual (Phase 4)</div>
                </div>
              </div>
              <input
                type="checkbox"
                checked={watermarkEnabled}
                onChange={(e) => setWatermarkEnabled(e.target.checked)}
                className="h-4 w-4 cursor-pointer accent-cyan-500"
              />
            </div>
          </div>
        </div>

        {/* Right: 1-Click Model Pack Manager + Technical Glossary */}
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                <Download className="h-4 w-4 text-cyan-400" />
                Phase 2 Local ONNX Pack
              </div>
              <span
                className={`rounded-full px-2.5 py-0.5 text-[10px] font-semibold ${
                  modelStatus?.all_phase2_ready
                    ? "bg-emerald-500/15 text-emerald-300"
                    : "bg-amber-500/15 text-amber-300"
                }`}
              >
                {modelStatus?.all_phase2_ready
                  ? `Ready (${modelStatus.total_installed_mb.toFixed(0)} MB)`
                  : "Download Required"}
              </span>
            </div>

            <div className="space-y-2 text-xs">
              {(
                modelStatus?.assets ?? [
                  {
                    id: "onnxruntime_cpu",
                    label: "ONNX Runtime v1.32.0 CPU DLL",
                    license: "MIT",
                    installed: false,
                    size_bytes: 0,
                    expected_mb: 22,
                  },
                  {
                    id: "silero_vad",
                    label: "Silero VAD v5 (<=20s Chunker)",
                    license: "MIT",
                    installed: false,
                    size_bytes: 0,
                    expected_mb: 2.3,
                  },
                  {
                    id: "parakeet_tdt_v2_int8",
                    label: "Parakeet-TDT 0.6B v2 INT8",
                    license: "CC-BY-4.0",
                    installed: false,
                    size_bytes: 0,
                    expected_mb: 655,
                  },
                ]
              ).map((asset) => (
                <div
                  key={asset.id}
                  className="flex items-center justify-between rounded-xl border border-slate-800 bg-[#0b0f19] px-3 py-2"
                >
                  <div className="min-w-0">
                    <div className="truncate font-medium text-slate-200">{asset.label}</div>
                    <div className="text-[10px] text-slate-400">
                      {asset.license} •{" "}
                      {asset.installed ? fmtMb(asset.size_bytes) : `~${asset.expected_mb} MB`}
                    </div>
                  </div>
                  {asset.installed ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                  ) : (
                    <span className="shrink-0 font-mono text-[10px] text-amber-300">MISSING</span>
                  )}
                </div>
              ))}
            </div>

            {!modelStatus?.all_phase2_ready && (
              <button
                onClick={handleDownloadModels}
                disabled={downloading || !isTauriRuntime()}
                className="mt-3 flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-cyan-500 px-4 py-2.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {downloading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Downloading ({Math.round(dlProgress?.overall_percent ?? 0)}%)...
                  </>
                ) : (
                  <>
                    <Download className="h-4 w-4" />
                    1-Click Download Phase 2 Pack (~680 MB)
                  </>
                )}
              </button>
            )}

            {downloading && dlProgress && (
              <div className="mt-2.5 rounded-xl border border-slate-800 bg-[#0b0f19] p-2.5">
                <div className="mb-1 flex justify-between text-[11px] text-slate-300">
                  <span className="truncate">{dlProgress.asset_label}</span>
                  <span className="font-mono text-cyan-300">
                    {dlProgress.total_bytes > 0
                      ? `${fmtMb(dlProgress.bytes_downloaded)} / ${fmtMb(dlProgress.total_bytes)}`
                      : `${Math.round(dlProgress.overall_percent)}%`}
                  </span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-cyan-400 transition-all duration-150"
                    style={{ width: `${Math.min(100, dlProgress.overall_percent)}%` }}
                  />
                </div>
              </div>
            )}
          </div>

          {/* Glossary */}
          <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-4">
            <div className="mb-2 flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                <BookOpen className="h-4 w-4 text-cyan-400" />
                Indian-English & Tech Glossary
              </div>
              {segments.length > 0 && (
                <button
                  onClick={handleApplyGlossary}
                  className="cursor-pointer rounded-lg bg-cyan-500/15 px-2.5 py-1 text-[11px] font-semibold text-cyan-300 hover:bg-cyan-500/25"
                >
                  Apply to Transcript
                </button>
              )}
            </div>
            <textarea
              rows={4}
              value={glossaryText}
              onChange={(e) => setGlossaryText(e.target.value)}
              className="w-full rounded-xl border border-slate-700/80 bg-[#0b0f19] p-2.5 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
            />
          </div>
        </div>
      </div>

      {/* Step 2: Interactive Segment & Word-Level Transcript Editor */}
      {segments.length > 0 && (
        <div className="rounded-2xl border border-slate-800/90 bg-[#111622] p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-sm font-bold text-slate-100">
                <FileText className="h-4 w-4 text-cyan-400" />
                Step 2: Interactive Transcript Review ({segments.length} Segments)
              </div>
              <p className="mt-0.5 text-xs text-slate-400">
                Amber chips highlight low-confidence (&lt;72%) or Indian-English/technical glossary
                words so you can fix typos before British/American synthesis in Phase 3.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() => setOnlyFlagged((v) => !v)}
                className={`cursor-pointer rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                  onlyFlagged
                    ? "border-amber-400/60 bg-amber-500/15 text-amber-200"
                    : "border-slate-700 bg-slate-800/80 text-slate-300 hover:bg-slate-800"
                }`}
              >
                {onlyFlagged
                  ? `Showing Flagged Only (${totalFlagged})`
                  : `Flagged Words: ${totalFlagged}`}
              </button>

              <button
                onClick={handleExportSrt}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-cyan-500/40 bg-cyan-500/10 px-3.5 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/20"
              >
                <Download className="h-3.5 w-3.5" />
                Export .SRT
              </button>
            </div>
          </div>

          <div className="space-y-3">
            {visibleSegments.map((seg) => (
              <div
                key={seg.id}
                className="rounded-xl border border-slate-800 bg-[#0b0f19] p-3.5"
              >
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                  <div className="flex items-center gap-2 font-mono text-slate-400">
                    <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-200">
                      #{seg.id}
                    </span>
                    <span className="inline-flex items-center gap-1 text-cyan-300">
                      <Clock className="h-3 w-3" />
                      {fmtSec(seg.start_sec)} → {fmtSec(seg.end_sec)}
                    </span>
                    <span>
                      Conf:{" "}
                      <strong
                        className={
                          seg.avg_confidence >= 0.8
                            ? "text-emerald-300"
                            : seg.avg_confidence >= 0.65
                            ? "text-amber-300"
                            : "text-rose-300"
                        }
                      >
                        {Math.round(seg.avg_confidence * 100)}%
                      </strong>
                    </span>
                  </div>

                  {seg.text !== seg.original_text && (
                    <button
                      onClick={() => handleResetSegment(seg.id)}
                      className="inline-flex cursor-pointer items-center gap-1 text-[11px] text-slate-400 hover:text-slate-200"
                    >
                      <RotateCcw className="h-3 w-3" /> Reset
                    </button>
                  )}
                </div>

                {/* Editable Segment Text */}
                <textarea
                  rows={2}
                  value={seg.text}
                  onChange={(e) => handleEditSegment(seg.id, e.target.value)}
                  className="w-full rounded-lg border border-slate-800 bg-[#111622] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
                />

                {/* Word-Level Confidence & Timestamp Chips */}
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {seg.words.map((w, wIdx) => (
                    <span
                      key={wIdx}
                      title={`${fmtSec(w.start_sec)}–${fmtSec(w.end_sec)} • Confidence ${Math.round(
                        w.confidence * 100
                      )}%${w.flag_reason ? ` • ${w.flag_reason}` : ""}`}
                      className={`rounded-md px-1.5 py-0.5 text-[11px] ${
                        w.flagged
                          ? "border border-amber-400/50 bg-amber-500/15 font-medium text-amber-200"
                          : "bg-slate-800/70 text-slate-300"
                      }`}
                    >
                      {w.text}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
