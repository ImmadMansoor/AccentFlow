import type { ModelDownloads } from "../useModelDownloads";
import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRightLeft,
  CheckCircle2,
  Clock,
  Download,
  ExternalLink,
  Flame,
  Globe,
  Loader2,
  Mic,
  Play,
  Radio,
  RefreshCw,
  ShieldCheck,
  Volume2,
  VolumeX,
} from "lucide-react";
import { daemonApi, isTauriRuntime } from "../api";
import {
  AUDITED_VOICES,
  type DeviceList,
  type HandsFreeClauseEvent,
  type HandsFreeSessionSnapshot,
  type LiveDestination,
  type LivePhraseResult,
  type LiveTelemetry,
  type OutputMode,
  type VirtualCableLoopbackResult,
} from "../types";

interface Props {
  isActiveTab: boolean;
  downloads: ModelDownloads;
  devices: DeviceList;
  telemetry: LiveTelemetry;
  selectedOutputId: string;
  handsFreeSnapshot: HandsFreeSessionSnapshot;
  handsFreeSnapshotKnown: boolean;
  onRefreshHandsFreeSnapshot: () => Promise<void>;
  onEnsureEngineStartedMuted: () => Promise<void>;
  onRefreshDevices: () => Promise<void>;
  onOpenVbCableDownload: () => Promise<void>;
  onSetOutputMode: (mode: OutputMode, outputId?: string | null) => Promise<void>;
  onCancelPlayback: () => Promise<void>;
}

type PttPhase = "idle" | "starting" | "recording" | "finishing";

const MAX_PHRASE_SECS = 15;

export const LivePhraseView: React.FC<Props> = ({
  isActiveTab,
  downloads,
  devices,
  telemetry,
  selectedOutputId,
  handsFreeSnapshot,
  handsFreeSnapshotKnown,
  onRefreshHandsFreeSnapshot,
  onEnsureEngineStartedMuted,
  onRefreshDevices,
  onOpenVbCableDownload,
  onSetOutputMode,
  onCancelPlayback,
}) => {
  const [accentFilter, setAccentFilter] = useState<"en-GB" | "en-US">("en-GB");
  const [selectedVoice, setSelectedVoice] = useState<string>("stuart_bell");
  const [destination, setDestination] = useState<LiveDestination>("practice");
  // Live Call monitoring stays OFF by default to prevent laptop speaker-to-mic echo.
  const [monitorOnHeadphones, setMonitorOnHeadphones] = useState<boolean>(false);

  const { modelStatus, downloading, download } = downloads;

  const [engineWarm, setEngineWarm] = useState(false);
  const [warming, setWarming] = useState(false);
  const [preparingLive, setPreparingLive] = useState(false);
  const [testingCable, setTestingCable] = useState(false);
  const [cableTestResult, setCableTestResult] = useState<VirtualCableLoopbackResult | null>(null);
  const [handsFreeWarning, setHandsFreeWarning] = useState<string | null>(null);
  const [handsFreeClauses, setHandsFreeClauses] = useState<HandsFreeClauseEvent[]>([]);
  const [pttPhase, setPttPhase] = useState<PttPhase>("idle");
  const [switchingMode, setSwitchingMode] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [history, setHistory] = useState<LivePhraseResult[]>([]);

  const handsFreeState = handsFreeSnapshot.state;
  const handsFreeActive = handsFreeState !== "idle";
  const handsFreeRunning = handsFreeState === "running";
  const handsFreeUnconfirmed = handsFreeState === "stop_unconfirmed";
  const handsFreeTransitioning =
    handsFreeState === "starting" || handsFreeState === "stopping";

  const routeToVirtual = destination === "live_call";
  const previewOnSpeakers = destination === "practice" ? true : monitorOnHeadphones;

  // Fix B: Synchronous ref-backed PTT state machine (eliminates quick-click & async start races)
  const phaseRef = useRef<PttPhase>("idle");
  const turnIdRef = useRef<number>(0);
  const pendingStopTurnRef = useRef<number | null>(null);
  const pendingCancelTurnRef = useRef<number | null>(null);
  const activePointerIdRef = useRef<number | null>(null);

  const setPhaseSync = useCallback((next: PttPhase) => {
    phaseRef.current = next;
    setPttPhase(next);
  }, []);

  const voices = AUDITED_VOICES.filter((v) => v.accent === accentFilter);
  const engineRunning =
    telemetry.status === "running" || telemetry.status === "recovering_hot_plug";
  const activeCableId = selectedOutputId || telemetry.active_output_id || "";
  const activeCable = devices.outputs.find((o) => o.id === activeCableId && o.is_virtual_cable);
  const hasExplicitVirtualCable = Boolean(activeCable);
  const activeCableName = activeCable?.name ?? "No available virtual cable";
  const virtualModeConflict = routeToVirtual && (
    !activeCable || telemetry.output_mode !== "converted" || telemetry.active_output_id !== activeCableId
  );
  const practiceConflict = !routeToVirtual && telemetry.output_mode !== "muted";

  useEffect(() => {
    if (!isTauriRuntime()) return;
    let active = true;
    void daemonApi.isLivePhraseWarm().then(
      (warm) => { if (active) setEngineWarm(warm); },
      (e) => { if (active) setErrorMsg(String(e)); }
    );
    return () => { active = false; };
  }, []);

  useEffect(() => { setCableTestResult(null); }, [activeCableId]);

  useEffect(() => {
    if (handsFreeState === "idle") {
      setHandsFreeWarning(null);
    }
  }, [handsFreeState]);

  useEffect(() => {
    if (!isTauriRuntime()) return;

    let unlistenHf: (() => void) | undefined;
    let unlistenHfWarn: (() => void) | undefined;
    let unlistenHfErr: (() => void) | undefined;
    daemonApi
      .onHandsFreeClause((ev) => {
        setHandsFreeClauses((prev) => [ev, ...prev.slice(0, 11)]);
        if (ev.playback_error) {
          setErrorMsg(`Hands-free playback error: ${ev.playback_error}`);
        }
      })
      .then((fn) => {
        unlistenHf = fn;
      });
    // Recoverable overload drops show a warning banner WITHOUT flipping the Stop control to Start!
    daemonApi
      .onHandsFreeWarning((msg) => {
        setHandsFreeWarning(msg);
      })
      .then((fn) => {
        unlistenHfWarn = fn;
      });
    daemonApi
      .onHandsFreeError((msg) => {
        setErrorMsg(`Hands-free error: ${msg}`);
      })
      .then((fn) => {
        unlistenHfErr = fn;
      });
    return () => {
      unlistenHf?.();
      unlistenHfWarn?.();
      unlistenHfErr?.();
    };
  }, []);

  const finalizeTake = useCallback(
    async (turnId: number) => {
      if (turnId !== turnIdRef.current) return;
      setPhaseSync("finishing");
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
        if (turnId !== turnIdRef.current) return;
        setEngineWarm(true);
        if (res.transcript.trim().length > 0) {
          setHistory((prev) => [res, ...prev.slice(0, 7)]);
          if (res.playback_error) {
            setErrorMsg(
              `Phrase converted (saved for replay), but playback failed: ${res.playback_error}`
            );
          }
        } else {
          setErrorMsg("No speech detected in phrase — hold slightly longer and speak clearly.");
        }
      } catch (e) {
        if (turnId === turnIdRef.current) {
          setErrorMsg(`Live conversion error: ${e}`);
        }
      } finally {
        if (turnId === turnIdRef.current) {
          pendingStopTurnRef.current = null;
          pendingCancelTurnRef.current = null;
          activePointerIdRef.current = null;
          setPhaseSync("idle");
        }
      }
    },
    [previewOnSpeakers, routeToVirtual, selectedVoice, setPhaseSync]
  );

  const cancelActiveTake = useCallback(async () => {
    const cur = phaseRef.current;
    if (cur === "idle" || cur === "finishing") return;
    const turnId = turnIdRef.current;
    pendingStopTurnRef.current = null;
    if (cur === "starting") {
      pendingCancelTurnRef.current = turnId;
      return;
    }
    activePointerIdRef.current = null;
    setPhaseSync("idle");
    if (isTauriRuntime()) {
      try {
        await daemonApi.livePhrasePttCancel();
      } catch {
        // ignore cancel error if daemon already stopped
      }
    }
  }, [setPhaseSync]);

  // Auto-cancel an in-progress hold on window blur, tab switch, or teardown (never transmit stale take)
  useEffect(() => {
    if (!isActiveTab) {
      void cancelActiveTake();
    }
  }, [isActiveTab, cancelActiveTake]);

  useEffect(() => {
    const onBlur = () => {
      void cancelActiveTake();
    };
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("blur", onBlur);
      if (phaseRef.current === "starting" || phaseRef.current === "recording") {
        void daemonApi.livePhrasePttCancel().catch(() => {});
      }
    };
  }, [cancelActiveTake]);

  // Auto-finalize cleanly once the daemon signals the 15-second preallocated cap is reached
  useEffect(() => {
    if (telemetry.phrase_capture_capped && phaseRef.current === "recording") {
      const turnId = turnIdRef.current;
      void finalizeTake(turnId);
    }
  }, [telemetry.phrase_capture_capped, finalizeTake]);

  const handleDownloadPack = () => {
    setErrorMsg(null);
    return download("core");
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

  const handleSelectDestination = async (next: LiveDestination) => {
    if (switchingMode || handsFreeTransitioning || testingCable || preparingLive) return;
    setErrorMsg(null);

    // Leaving Live Call invalidates any held take, stops active Hands-Free, and flushes/mutes the cable.
    await cancelActiveTake();
    if (handsFreeActive) {
      if (!isTauriRuntime()) return;
      setSwitchingMode(true);
      try {
        await daemonApi.stopHandsFreeLiveAccent();
        await onRefreshHandsFreeSnapshot();
      } catch (e) {
        setErrorMsg(`Could not stop active Hands-Free session before switching destination: ${e}`);
        await onRefreshHandsFreeSnapshot().catch(() => {});
        setSwitchingMode(false);
        return;
      } finally {
        setSwitchingMode(false);
      }
    }

    if (!isTauriRuntime() || !engineRunning) {
      setDestination(next);
      return;
    }

    setSwitchingMode(true);
    try {
      if (next === "practice") {
        await onSetOutputMode("muted");
      } else {
        if (!hasExplicitVirtualCable) {
          setErrorMsg(
            "No Virtual Microphone (VB-Cable) detected. Install VB-Cable and click Refresh in Broadcast Mic to use Live Call mode."
          );
          return;
        }
        await onSetOutputMode("converted", activeCableId);
      }
      setDestination(next);
    } catch (e) {
      setErrorMsg(
        next === "live_call"
          ? `Could not switch Virtual Cable to Live Call mode: ${e}`
          : `Could not mute Virtual Cable for Practice mode: ${e}`
      );
    } finally {
      setSwitchingMode(false);
    }
  };

  const handleSwitchVirtualToConverted = async () => {
    if (!isTauriRuntime() || switchingMode) return;
    setErrorMsg(null);
    setSwitchingMode(true);
    try {
      await onSetOutputMode("converted", activeCableId || null);
    } catch (e) {
      setErrorMsg(`Could not switch virtual cable to Converted mode: ${e}`);
    } finally {
      setSwitchingMode(false);
    }
  };

  const handlePrepareEngineAndRoute = async (targetDest: LiveDestination) => {
    if (!isTauriRuntime()) return;
    setPreparingLive(true);
    try {
      // Never auto-enable Enhanced mic passthrough during cold start!
      await onEnsureEngineStartedMuted();
      if (targetDest === "practice" && practiceConflict) {
        throw new Error("Select Practice to mute the cable first.");
      }
      if (targetDest === "live_call") {
        if (!hasExplicitVirtualCable) {
          throw new Error(
            "No Virtual Microphone (VB-Cable) detected. Download & install VB-Cable below first."
          );
        }
        if (virtualModeConflict || !engineRunning) {
          await onSetOutputMode("converted", activeCableId);
        }
      }
      if (!engineWarm) {
        setWarming(true);
        try {
          await daemonApi.warmupLivePhrase();
          setEngineWarm(true);
        } finally {
          setWarming(false);
        }
      }
    } finally {
      setPreparingLive(false);
    }
  };

  const handleTestVirtualCable = async () => {
    if (!isTauriRuntime() || testingCable || handsFreeActive || converting) return;
    setErrorMsg(null);
    setCableTestResult(null);
    setTestingCable(true);
    try {
      const res = await daemonApi.testVirtualCableLoopback(activeCableId || null);
      setCableTestResult(res);
    } catch (e) {
      setErrorMsg(`Virtual Mic test failed: ${e}`);
    } finally {
      setTestingCable(false);
    }
  };

  const handleToggleHandsFree = async () => {
    if (!isTauriRuntime() || handsFreeTransitioning || switchingMode || preparingLive || testingCable) return;
    setErrorMsg(null);
    setHandsFreeWarning(null);
    try {
      if (handsFreeRunning || handsFreeUnconfirmed) {
        await daemonApi.stopHandsFreeLiveAccent();
        await onRefreshHandsFreeSnapshot();
      } else {
        if (!handsFreeSnapshotKnown) {
          setErrorMsg("Waiting to confirm backend Hands-Free state before starting.");
          await onRefreshHandsFreeSnapshot();
          return;
        }
        // Safe 1-click auto-start & auto-warm (starts Muted, never leaks Enhanced passthrough!)
        if (practiceConflict) throw new Error("Select Practice to mute the cable first.");
        if (!engineRunning || !engineWarm || virtualModeConflict) {
          await handlePrepareEngineAndRoute(destination);
        }
        await daemonApi.startHandsFreeLiveAccent(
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
        await onRefreshHandsFreeSnapshot();
      }
    } catch (e) {
      setErrorMsg(`Hands-Free toggle failed: ${e}`);
      await onRefreshHandsFreeSnapshot().catch(() => {});
    }
  };

  const handleMuteVirtual = async () => {
    if (!isTauriRuntime() || switchingMode) return;
    setErrorMsg(null);
    setSwitchingMode(true);
    try {
      await cancelActiveTake();
      if (handsFreeActive) {
        await daemonApi.stopHandsFreeLiveAccent();
        await onRefreshHandsFreeSnapshot();
      }
      await onSetOutputMode("muted");
      setDestination("practice");
    } catch (e) {
      setErrorMsg(`Mute failed: ${e}`);
    } finally {
      setSwitchingMode(false);
    }
  };

  const handlePointerDown = async (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!isTauriRuntime() || phaseRef.current !== "idle") return;
    if (e.button !== 0) return;

    if (practiceConflict || testingCable || switchingMode || preparingLive) return;
    if (virtualModeConflict) {
      setErrorMsg(
        "Switch Virtual Cable Output Mode to 'Converted Accent' first so original speech cannot leak into the call."
      );
      return;
    }

    e.currentTarget.setPointerCapture(e.pointerId);
    activePointerIdRef.current = e.pointerId;
    const turnId = turnIdRef.current + 1;
    turnIdRef.current = turnId;
    pendingStopTurnRef.current = null;
    pendingCancelTurnRef.current = null;
    setErrorMsg(null);
    setPhaseSync("starting");

    try {
      await daemonApi.livePhrasePttStart(routeToVirtual);
      if (turnId !== turnIdRef.current) return;

      if (pendingCancelTurnRef.current === turnId) {
        pendingCancelTurnRef.current = null;
        setPhaseSync("idle");
        await daemonApi.livePhrasePttCancel().catch(() => {});
        return;
      }

      if (pendingStopTurnRef.current === turnId) {
        // User released during async start IPC — send exactly one stop now
        pendingStopTurnRef.current = null;
        await finalizeTake(turnId);
        return;
      }

      setPhaseSync("recording");
    } catch (err) {
      if (turnId === turnIdRef.current) {
        activePointerIdRef.current = null;
        setPhaseSync("idle");
        setErrorMsg(`Start Live Mic Engine first in Broadcast Mic tab (${err})`);
      }
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (activePointerIdRef.current !== null && e.pointerId !== activePointerIdRef.current) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const turnId = turnIdRef.current;
    if (phaseRef.current === "starting") {
      pendingStopTurnRef.current = turnId;
      return;
    }
    if (phaseRef.current === "recording") {
      void finalizeTake(turnId);
    }
  };

  const handlePointerCancel = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    void cancelActiveTake();
  };

  const handleReplay = async (wavPath: string) => {
    if (!isTauriRuntime()) return;
    setErrorMsg(null);
    try {
      if (practiceConflict || virtualModeConflict || testingCable || switchingMode || preparingLive) {
        throw new Error("Confirm the output destination before replaying.");
      }
      await daemonApi.playWavPreview(wavPath, routeToVirtual, previewOnSpeakers);
    } catch (e) {
      setErrorMsg(`Replay failed: ${e}`);
    }
  };

  const latest = history[0] ?? null;
  const holding = pttPhase === "starting" || pttPhase === "recording";
  const converting = pttPhase === "finishing";
  const captureSecs = telemetry.phrase_capturing ? telemetry.phrase_capture_seconds : 0;
  const remainingSecs = Math.max(0, MAX_PHRASE_SECS - captureSecs);

  const routeStatusLabel = switchingMode
    ? "SWITCHING…"
    : !handsFreeSnapshotKnown
      ? "CHECKING…"
      : converting
        ? "CONVERTING"
        : telemetry.converted_playback_active
          ? "PLAYING TO CABLE"
          : handsFreeRunning
            ? handsFreeSnapshot.route_to_virtual
              ? "HANDS-FREE → CABLE"
              : "HANDS-FREE → SPEAKERS"
            : telemetry.output_mode === "enhanced"
              ? "ENHANCED MIC"
              : destination === "live_call" && telemetry.output_mode === "converted"
                ? "LIVE CALL READY"
                : destination === "practice" && telemetry.output_mode === "muted"
                  ? "PRACTICE (CABLE MUTED)"
                  : telemetry.output_mode === "converted"
                    ? "CABLE RESERVED (PRACTICE)"
                    : "CABLE MUTED";

  return (
    <div className="space-y-5">
      {/* Banner + Warmup Action */}
      <div className="rounded-2xl border border-cyan-500/30 bg-gradient-to-r from-cyan-500/10 via-[#111622] to-indigo-500/10 p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="max-w-2xl">
            <div className="mb-1.5 inline-flex items-center gap-2 rounded-full bg-cyan-500/15 px-3 py-1 text-xs font-semibold text-cyan-300">
              <Radio className="h-3.5 w-3.5" />
              Push-to-Speak Phrase Mode • Warm Post-Release Conversion (CPU-Only, 0 VRAM)
            </div>
            <h2 className="text-lg font-bold text-slate-100">
              Hold to Speak → Exclusive British or American Output
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-300">
              Keeps <strong>Parakeet-TDT 0.6B v2 INT8</strong> +{" "}
              <strong>Kyutai Pocket TTS INT8</strong> warm in CPU RAM (~1.5 GB, 0 VRAM). Daemon
              exclusivity ensures your original mic and converted voice{" "}
              <strong>never play simultaneously</strong> on the Virtual Cable.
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
                    Downloading…
                  </>
                ) : (
                  <>
                    <Download className="h-4 w-4" />
                    Download missing models (~840 MB full pack)
                  </>
                )}
              </button>
            ) : (
              <button
                onClick={handleToggleWarmup}
                disabled={warming || handsFreeActive || holding || converting}
                title={
                  handsFreeActive
                    ? "Stop Hands-Free Live Streaming before unloading the warm engine."
                    : undefined
                }
                className={`inline-flex cursor-pointer items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-bold transition disabled:cursor-not-allowed disabled:opacity-50 ${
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

      {handsFreeUnconfirmed && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-500/50 bg-rose-500/15 px-4 py-2.5 text-xs text-rose-100">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>
            <strong>Local conversion stopped. Cable status unconfirmed.</strong> Click{" "}
            <em>Retry Stop</em> below to confirm the virtual cable is silent before restarting.
          </span>
        </div>
      )}

      {(errorMsg || telemetry.last_playback_error) && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{errorMsg ?? telemetry.last_playback_error}</span>
        </div>
      )}

      {handsFreeWarning && (
        <div className="flex items-center gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>{handsFreeWarning}</span>
        </div>
      )}

      {/* Main Hold-to-Speak Console + Voice Picker */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: Push-to-Speak Console + Exclusive Routing + Measured Telemetry */}
        <div className="space-y-4 rounded-2xl border border-slate-800/90 bg-[#111622] p-5 lg:col-span-5">
          <div className="flex flex-col items-center justify-center rounded-2xl border border-slate-800 bg-[#0b0f19] p-6 text-center">
            {!engineRunning && isTauriRuntime() && modelStatus?.all_phase3_ready && (
              <button
                onClick={() => void handlePrepareEngineAndRoute(destination).catch((e) => setErrorMsg(String(e)))}
                disabled={preparingLive || warming || switchingMode || testingCable}
                className="mb-4 inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-cyan-500 px-4 py-2 text-xs font-bold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
              >
                {preparingLive || warming ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Flame className="h-3.5 w-3.5" />
                )}
                {preparingLive || warming
                  ? "Starting Mic & Loading Models..."
                  : "1-Click Start Mic & Warm Up Live Engine"}
              </button>
            )}

            <button
              onPointerDown={handlePointerDown}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerCancel}
              disabled={
                converting || testingCable || preparingLive || switchingMode || practiceConflict ||
                handsFreeActive ||
                (isTauriRuntime() && !modelStatus?.all_phase3_ready)
              }
              className={`flex h-28 w-28 cursor-pointer flex-col items-center justify-center rounded-full border-2 font-bold transition select-none touch-none disabled:cursor-not-allowed disabled:opacity-40 ${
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
                {pttPhase === "starting"
                  ? "STARTING..."
                  : pttPhase === "recording"
                  ? "RELEASE!"
                  : converting
                  ? "CONVERTING"
                  : "HOLD TO SPEAK"}
              </span>
            </button>

            {holding ? (
              <div className="mt-3 w-full max-w-[220px]">
                <div className="mb-1 flex justify-between font-mono text-[11px] text-rose-300">
                  <span>{captureSecs.toFixed(1)}s captured</span>
                  <span>{remainingSecs.toFixed(1)}s left</span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-rose-400 transition-all duration-75"
                    style={{ width: `${Math.min(100, (captureSecs / MAX_PHRASE_SECS) * 100)}%` }}
                  />
                </div>
              </div>
            ) : (
              <p className="mt-3 text-[11px] text-slate-400">
                Max {MAX_PHRASE_SECS}s per take. Pointer-captured &amp; blur-safe (cancels cleanly
                if focus is lost).
              </p>
            )}

            <button
              onClick={handleToggleHandsFree}
              disabled={
                converting || holding || testingCable ||
                (practiceConflict && !handsFreeActive) ||
                switchingMode ||
                preparingLive ||
                handsFreeTransitioning ||
                (!handsFreeSnapshotKnown && !handsFreeUnconfirmed) ||
                (!handsFreeUnconfirmed && isTauriRuntime() && !modelStatus?.all_phase3_ready)
              }
              className={`mt-4 inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl px-4 py-2 text-xs font-bold transition disabled:cursor-not-allowed disabled:opacity-40 ${
                handsFreeUnconfirmed
                  ? "border border-rose-400/70 bg-rose-500/20 text-rose-100 hover:bg-rose-500/30"
                  : handsFreeRunning
                  ? "border border-emerald-400/60 bg-emerald-500/20 text-emerald-200 hover:bg-emerald-500/30"
                  : handsFreeTransitioning || preparingLive
                  ? "border border-amber-400/50 bg-amber-500/15 text-amber-200"
                  : "border border-cyan-500/35 bg-cyan-500/10 text-cyan-200 hover:bg-cyan-500/20"
              }`}
            >
              {handsFreeTransitioning || preparingLive ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Radio
                  className={`h-3.5 w-3.5 ${
                    handsFreeRunning ? "animate-pulse text-emerald-400" : ""
                  }`}
                />
              )}
              {preparingLive
                ? "Preparing Mic & Models..."
                : handsFreeState === "stopping"
                ? "Stopping Hands-Free Mode..."
                : handsFreeState === "starting"
                ? "Starting Hands-Free Mode..."
                : handsFreeUnconfirmed
                ? "Retry Stop (Confirm Cable Silent)"
                : handsFreeRunning
                ? handsFreeSnapshot.route_to_virtual
                  ? "Stop Hands-Free Live Call Mode"
                  : "Stop Hands-Free Practice Mode"
                : destination === "practice"
                ? "Start Hands-Free Practice (Just Speak — Auto-Converts on Pause)"
                : "Start Hands-Free Live Call (Just Speak — Auto-Converts to Virtual Mic)"}
            </button>
          </div>

          {/* Unified Destination Selector: Practice (Speakers) vs Live Call (Virtual Mic) */}
          <div className="rounded-xl border border-slate-800 bg-[#0b0f19] p-3 text-xs">
            <div className="mb-2 flex items-center justify-between gap-2">
              <span className="font-semibold text-slate-200">Output Destination</span>
              <span
                className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                  switchingMode
                    ? "bg-amber-500/15 text-amber-200"
                    : telemetry.converted_playback_active ||
                        (destination === "live_call" && telemetry.output_mode === "converted")
                      ? "bg-emerald-500/15 text-emerald-300"
                      : telemetry.output_mode === "enhanced"
                        ? "bg-amber-500/15 text-amber-300"
                        : "bg-slate-800 text-slate-300"
                }`}
              >
                {routeStatusLabel}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={() => void handleSelectDestination("practice")}
                disabled={switchingMode || handsFreeTransitioning || testingCable || preparingLive}
                className={`flex cursor-pointer flex-col items-start rounded-xl border px-3 py-2 text-left transition disabled:cursor-not-allowed disabled:opacity-50 ${
                  destination === "practice"
                    ? "border-cyan-400/70 bg-cyan-500/15 text-cyan-100"
                    : "border-slate-800 bg-[#111622] text-slate-400 hover:border-slate-700 hover:text-slate-200"
                }`}
              >
                <span className="flex items-center gap-1.5 font-semibold">
                  <Volume2 className="h-3.5 w-3.5 text-cyan-400" />
                  Practice (Speakers)
                </span>
                <span className="mt-0.5 text-[10px] opacity-80">
                  {telemetry.output_mode === "muted" ? "Cable muted" : "Select to mute cable"}
                </span>
              </button>

              <button
                onClick={() => void handleSelectDestination("live_call")}
                disabled={switchingMode || handsFreeTransitioning || testingCable || preparingLive}
                className={`flex cursor-pointer flex-col items-start rounded-xl border px-3 py-2 text-left transition disabled:cursor-not-allowed disabled:opacity-50 ${
                  destination === "live_call"
                    ? "border-emerald-400/70 bg-emerald-500/15 text-emerald-100"
                    : "border-slate-800 bg-[#111622] text-slate-400 hover:border-slate-700 hover:text-slate-200"
                }`}
              >
                <span className="flex items-center gap-1.5 font-semibold">
                  <Radio className="h-3.5 w-3.5 text-emerald-400" />
                  Live Call (Virtual Mic)
                </span>
                <span className="mt-0.5 text-[10px] opacity-80">Routes to VB-Cable</span>
              </button>
            </div>

            {handsFreeActive && (
              <div className="mt-2 rounded-lg border border-slate-800 bg-[#111622] px-2.5 py-1.5 text-[11px] text-slate-300">
                Active Hands-Free worker:{" "}
                <strong className="text-slate-100">
                  {handsFreeSnapshot.route_to_virtual ? "Live Call (Virtual Mic)" : "Practice (Speakers)"}
                </strong>
                {handsFreeSnapshot.voice_id ? ` • ${handsFreeSnapshot.voice_id}` : ""}
                {handsFreeSnapshot.route_to_virtual && handsFreeSnapshot.preview_on_speakers
                  ? " • Headphones monitor ON"
                  : ""}
              </div>
            )}

            <div className="mt-2 text-[10px] text-slate-400">
              Virtual endpoint: <span className="font-mono text-slate-300">{activeCableName}</span>
              {" • "}Muting the cable silences VB-Cable only (it cannot mute Realtek if Discord is still set to Windows Default Mic).
            </div>

            {!hasExplicitVirtualCable && (
              <div className="mt-2.5 rounded-xl border border-cyan-500/35 bg-cyan-500/10 p-3 text-[11px] text-cyan-100">
                <div className="font-semibold text-cyan-200">
                  Virtual Mic Setup Required for Discord / Zoom Calls
                </div>
                <ol className="mt-1.5 list-decimal space-y-0.5 pl-4 text-slate-200/90">
                  <li>Click Download VB-Cable (free official installer from vb-audio.com).</li>
                  <li>Install VB-Cable (restart Windows if prompted), then click Re-check Devices.</li>
                  <li>In Discord / Zoom, set Input Device to <strong>CABLE Output</strong>.</li>
                </ol>
                <div className="mt-2.5 flex flex-wrap gap-2">
                  <button
                    onClick={() => void onOpenVbCableDownload()}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-cyan-500 px-3 py-1.5 text-[11px] font-bold text-slate-950 hover:bg-cyan-400"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    Download VB-Cable (Free)
                  </button>
                  <button
                    onClick={() => void onRefreshDevices()}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-slate-700"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    Re-check Devices
                  </button>
                </div>
              </div>
            )}

            {destination === "live_call" && hasExplicitVirtualCable && (
              <div className="mt-2.5 rounded-xl border border-slate-800 bg-[#111622] p-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-[11px] font-semibold text-slate-200">
                      Local Virtual Mic Cable Check
                    </div>
                    <div className="text-[10px] text-slate-400">
                      Close active calls first — sends a 0.55s tone into CABLE Input &amp; checks CABLE Output.
                    </div>
                  </div>
                  <button
                    onClick={() => void handleTestVirtualCable()}
                    disabled={testingCable || handsFreeActive || !handsFreeSnapshotKnown || holding || converting ||
                      preparingLive || switchingMode || telemetry.converted_playback_active || !isTauriRuntime()}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1.5 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/25 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    {testingCable ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Activity className="h-3.5 w-3.5" />
                    )}
                    {testingCable ? "Testing Cable…" : "Test Virtual Mic"}
                  </button>
                </div>
                {cableTestResult && (
                  <div
                    className={`mt-2 rounded-lg border px-2.5 py-2 text-[11px] ${
                      cableTestResult.passed
                        ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-200"
                        : "border-rose-500/40 bg-rose-500/10 text-rose-200"
                    }`}
                  >
                    {cableTestResult.detail}
                  </div>
                )}
              </div>
            )}

            {destination === "live_call" && (
              <label className="mt-2.5 flex cursor-pointer items-center justify-between rounded-lg border border-slate-800 bg-[#111622] px-3 py-2 text-[11px]">
                <span className="flex items-center gap-2 text-slate-200">
                  <Volume2 className="h-3.5 w-3.5 text-cyan-400" />
                  Monitor Converted Voice on Headphones
                </span>
                <input
                  type="checkbox"
                  checked={monitorOnHeadphones}
                  disabled={handsFreeActive || testingCable || preparingLive}
                  onChange={(e) => setMonitorOnHeadphones(e.target.checked)}
                  className="h-4 w-4 accent-cyan-500 disabled:opacity-50"
                />
              </label>
            )}

            {destination === "live_call" && monitorOnHeadphones && (
              <p className="mt-1.5 text-[10px] text-amber-300/90">
                Use headphones while monitoring so speaker audio does not echo back into your mic.
              </p>
            )}

            {practiceConflict && (
              <p role="alert" className="mt-2 rounded-lg border border-amber-500/35 bg-amber-500/10 p-2.5 text-xs text-amber-200">
                {telemetry.output_mode === "enhanced"
                  ? "Your microphone is still broadcasting. "
                  : "The virtual cable is still active. "}
                Select Practice (Speakers) to mute it before speaking.
              </p>
            )}

            {virtualModeConflict && (
              <div className="mt-2.5 rounded-lg border border-amber-500/35 bg-amber-500/10 p-2.5 text-[11px] text-amber-200">
                <p className="leading-relaxed">
                  {telemetry.output_mode === "enhanced"
                    ? "Broadcast Enhanced Mic currently owns the Virtual Cable. Switch to Converted Accent so the caller never hears both voices."
                    : "Virtual Cable is not yet confirmed in Converted Accent mode."}
                </p>
                <button
                  onClick={handleSwitchVirtualToConverted}
                  disabled={switchingMode || testingCable || preparingLive || !engineRunning || !hasExplicitVirtualCable}
                  className="mt-2 inline-flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-[11px] font-bold text-slate-950 hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <ArrowRightLeft className="h-3.5 w-3.5" />
                  {switchingMode
                    ? "Switching Virtual Cable..."
                    : !engineRunning
                      ? "Start Live Mic Engine First"
                      : !hasExplicitVirtualCable
                        ? "Install & Select VB-Cable in Broadcast Mic"
                        : "Confirm Switch Cable to Converted Accent"}
                </button>
              </div>
            )}

            <div className="mt-2.5 flex gap-2">
              <button
                onClick={handleMuteVirtual}
                disabled={switchingMode || testingCable || !engineRunning || telemetry.output_mode === "muted"}
                className="inline-flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-1.5 text-[11px] font-semibold text-rose-200 hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <VolumeX className="h-3.5 w-3.5" />
                Mute &amp; Flush Cable
              </button>
              <button
                onClick={() => void onCancelPlayback()}
                disabled={!engineRunning || !telemetry.converted_playback_active}
                className="inline-flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Cancel Playing
              </button>
            </div>
          </div>

          {/* Real Measured Post-Release Conversion Telemetry */}
          <div className="rounded-xl border border-slate-800 bg-[#0b0f19] p-3">
            <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
              <span className="flex items-center gap-1 font-semibold text-slate-200">
                <Clock className="h-3.5 w-3.5 text-cyan-400" /> Post-Release Conversion
              </span>
              <span className="font-mono text-emerald-300">
                {latest ? `${(latest.total_ms / 1000).toFixed(2)}s WAV→WAV` : "Waiting..."}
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

          {/* Hands-Free Streaming Clause Log (Gate 2) */}
          {handsFreeClauses.length > 0 && (
            <div className="rounded-2xl border border-emerald-500/25 bg-[#111622] p-4">
              <div className="mb-2.5 flex items-center justify-between gap-2">
                <div>
                  <span className="text-sm font-semibold text-emerald-200">
                    Hands-Free Clauses
                  </span>
                  <span className="ml-2 text-[10px] text-slate-400">
                    Streams chunks to Virtual Mic • Local preview plays full clause
                  </span>
                </div>
                {handsFreeClauses[0].backlog_warning && (
                  <span className="rounded-full bg-amber-500/20 px-2.5 py-0.5 text-[10px] font-semibold text-amber-300">
                    Backlog +{handsFreeClauses[0].cumulative_backlog_sec.toFixed(1)}s — consider PTT
                  </span>
                )}
              </div>
              <div className="space-y-2">
                {handsFreeClauses.slice(0, 6).map((c) => (
                  <div
                    key={`${c.clause_id}-${c.tts_total_ms}`}
                    className="rounded-xl border border-slate-800 bg-[#0b0f19] px-3 py-2 text-xs"
                  >
                    <div className="font-medium text-slate-100">{c.transcript}</div>
                    <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                      #{c.clause_id} ({c.split_reason}) • ASR {c.asr_ms}ms
                      {c.tts_first_chunk_ms != null && (
                        <> • TTS 1st chunk {c.tts_first_chunk_ms}ms</>
                      )}
                      {c.first_audio_from_start_ms != null && (
                        <>
                          {" "}
                          •{" "}
                          <strong className="text-emerald-300">
                            To 1st chunk {c.first_audio_from_start_ms}ms
                          </strong>
                        </>
                      )}{" "}
                      • Total TTS {c.tts_total_ms}ms • {c.input_duration_sec.toFixed(1)}s →{" "}
                      {c.output_duration_sec.toFixed(1)}s
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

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
                      onClick={() => void handleReplay(h.wav_path)}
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
