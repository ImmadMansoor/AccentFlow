import { WorkspaceHeader } from "./WorkspaceHeader";
import type { ModelDownloads } from "../useModelDownloads";
import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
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
  selectedInputId: string;
  onSelectInput: (id: string) => void;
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
  selectedInputId,
  onSelectInput,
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

  useEffect(() => {
    if (handsFreeSnapshot.state === "running" && handsFreeSnapshot.voice_id) {
      setDestination(handsFreeSnapshot.route_to_virtual ? "live_call" : "practice");
    }
  }, [handsFreeSnapshot]);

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
  const needsCable = routeToVirtual && !hasExplicitVirtualCable;
  const needsModels = !modelStatus?.all_phase3_ready;
  const [startingSession, setStartingSession] = useState(false);
  const [scanFailed, setScanFailed] = useState(false);

  useEffect(() => {
    if (!isActiveTab || !needsCable || !isTauriRuntime()) return;
    let active = true;
    let timer: number;
    async function checkCable() {
      try {
        await onRefreshDevices();
        if (active) setScanFailed(false);
      } catch {
        if (active) setScanFailed(true);
      }
      if (active) timer = window.setTimeout(checkCable, 5000);
    }
    void checkCable();
    return () => { active = false; window.clearTimeout(timer); };
  }, [isActiveTab, needsCable, onRefreshDevices]);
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

  const handleUnload = async () => {
    if (!isTauriRuntime() || warming) return;
    setErrorMsg(null);
    setWarming(true);
    try {
      await daemonApi.unloadLivePhrase();
      setEngineWarm(false);
    } catch (e) {
      setErrorMsg(String(e));
    } finally {
      setWarming(false);
    }
  };

  const handleSelectDestination = async (next: LiveDestination) => {
    if (switchingMode || handsFreeTransitioning || testingCable || preparingLive || startingSession) return;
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
          setDestination(next);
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
            "No Virtual Microphone (VB-Cable) detected. Install VB-CABLE using the link above."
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
    if (!isTauriRuntime() || handsFreeTransitioning || switchingMode || preparingLive || testingCable || startingSession) return;
    if (!handsFreeActive && (needsCable || needsModels)) return;
    setStartingSession(true);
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
    } finally {
      setStartingSession(false);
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
        "Enable hold to speak to connect the virtual microphone."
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
        setErrorMsg(`Couldn’t start recording. Check your microphone and try again. ${err}`);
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
  const busy = switchingMode || preparingLive || testingCable || warming || startingSession || handsFreeTransitioning;
  const mic = devices.inputs.find(input => engineRunning && telemetry.active_input_id
    ? input.id === telemetry.active_input_id
    : selectedInputId ? input.id === selectedInputId : input.is_default);
  const invalidMic = mic?.is_virtual_cable || (!engineRunning && !!selectedInputId && !mic);
  const canHold = engineRunning && engineWarm && !virtualModeConflict;
  const showSetup = !handsFreeActive && (needsModels || needsCable);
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
              : destination === "live_call" && !virtualModeConflict && engineRunning
                ? "CONVERTED AUDIO"
                : destination === "practice" && telemetry.output_mode === "muted"
                  ? "PRACTICE (CABLE MUTED)"
                  : telemetry.output_mode === "converted"
                    ? "CABLE RESERVED (PRACTICE)"
                    : "CABLE MUTED";

  return (
    <div className="space-y-5">
      <WorkspaceHeader scene="accent" title="Live Phrase Accent"
        status={handsFreeActive ? routeStatusLabel : "Choose an output"}
        active={handsFreeActive}
        description={routeToVirtual ? "Send converted speech to Discord or Zoom." : "Listen on this computer. No virtual microphone needed."}>
        <button aria-pressed={!routeToVirtual} disabled={busy || converting || holding || handsFreeActive}
          onClick={() => void handleSelectDestination("practice")}>
          <Volume2 /> Practice (Speakers)
        </button>
        <button aria-pressed={routeToVirtual} disabled={busy || converting || holding || handsFreeActive}
          onClick={() => void handleSelectDestination("live_call")}>
          <Radio /> Live Call (Virtual Mic)
        </button>
      </WorkspaceHeader>

      <section className="surface setup" aria-label="Voice setup">
        {needsModels && !handsFreeActive && (
          <div>
            <Download />
            <div>
              <h3>Get the voices</h3>
              <p>One download for both modes. You can switch tabs while it finishes.</p>
            </div>
            <button onClick={handleDownloadPack} disabled={downloading || !isTauriRuntime() || (!modelStatus && !downloads.error)}>
              {downloading ? "Downloading…" : !modelStatus && !downloads.error ? "Checking files…" : "Download voice models (~840 MB)"}
            </button>
          </div>
        )}
        {needsCable && (
          <div>
            <ExternalLink />
            <div>
              <h3>Install VB-CABLE for calls</h3>
              <p>On vb-audio.com, download the Windows ZIP, extract it, run Setup as administrator and restart Windows.</p>
              <p role="status">{scanFailed ? "Couldn’t read your devices. Retrying…" : "AccentFlow checks for the cable automatically."}</p>
            </div>
            <button onClick={() => void onOpenVbCableDownload()}>Download VB-CABLE <ExternalLink size={14} /></button>
          </div>
        )}
        {routeToVirtual && activeCable && (
          <div>
            <CheckCircle2 />
            <div>
              <h3>Virtual microphone detected</h3>
              <p>In Discord, go to Settings → Voice &amp; Video → Input Device. In Zoom, open Audio → Microphone.
                Choose <strong>{activeCable.name.toLowerCase().includes("cable input") ? "CABLE Output" : "the recording end of " + activeCable.name}</strong>.</p>
              <p>Using your laptop mic there sends your original voice, even when AccentFlow is muted.</p>
            </div>
          </div>
        )}
        {devices.outputs.some(output => output.is_default && output.is_virtual_cable) && (
          <div role="alert">
            <AlertTriangle />
            <div>
              <h3>Check your Windows sound output</h3>
              <p>Choose headphones or speakers as your Windows output. A default virtual cable can send computer audio into your call.</p>
            </div>
          </div>
        )}
        {invalidMic && !handsFreeActive && (
          <div role="alert">
            <AlertTriangle />
            <div>
              <h3>Choose your laptop or headset microphone</h3>
              <p>{engineRunning ? "Stop the microphone in Broadcast Mic first. Then choose a physical microphone here." :
                "Select a connected microphone below. The virtual cable is for the call app."}</p>
            </div>
          </div>
        )}
        {practiceConflict && !handsFreeActive && (
          <div role="alert">
            <AlertTriangle />
            <div><h3>{routeStatusLabel}</h3><p>Select Practice (Speakers) above to mute the cable before practicing.</p></div>
          </div>
        )}
        {!showSetup && (
          <div>
            <Radio />
            <div>
              <h3>{handsFreeActive ? "Hands-free session" : "Speak naturally"}</h3>
              <p>{handsFreeActive ? "Stop hands-free mode to change voices." : routeToVirtual
                ? "Start turns on your mic. Pause after each phrase to send the converted voice to your call."
                : "Start turns on your mic. Pause after each phrase to hear the converted voice."}</p>
            </div>
            <button
              onClick={handleToggleHandsFree}
              disabled={
                converting || holding || busy ||
                ((practiceConflict || !!invalidMic) && !handsFreeActive) ||
                (!handsFreeSnapshotKnown && !handsFreeActive) ||
                (!handsFreeActive && isTauriRuntime() && needsModels)
              }
              data-stop={handsFreeActive}
            >
              {(busy && !testingCable) && <Loader2 size={15} className="animate-spin" />}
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
                ? "Start Hands-Free Practice"
                : "Start Hands-Free Live Call"}
            </button>
          </div>
        )}
      </section>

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
        <div className="space-y-4 rounded-2xl border border-slate-800/90 surface p-5 lg:col-span-5">
          {engineRunning && (
            <div className="text-xs text-slate-300">
              <div className="mb-1 flex items-center gap-2 font-semibold text-cyan-200"><Mic size={15}/> Microphone on</div>
              {mic?.name || "Current microphone"}
            </div>
          )}
          {!engineRunning && (
            <label className="block text-xs text-slate-300">
              Microphone
              <select className="mt-2 w-full rounded-xl border border-slate-700 bg-inset p-2"
                value={selectedInputId} disabled={busy} onChange={e => onSelectInput(e.target.value)}>
                <option value="">System default microphone</option>
                {invalidMic && selectedInputId && <option disabled value={selectedInputId}>Choose a physical microphone</option>}
                {devices.inputs.filter(input => !input.is_virtual_cable).map(input =>
                  <option key={input.id} value={input.id}>{input.name}</option>
                )}
              </select>
            </label>
          )}
          {!showSetup && !handsFreeActive && (
          <div className="flex flex-col items-center justify-center rounded-2xl border border-slate-800 bg-inset p-6 text-center">
            <h3 className="mb-3 text-sm font-semibold">Push to talk</h3>
            {!canHold && !practiceConflict && !invalidMic && isTauriRuntime() && (
              <button
                onClick={() => void handlePrepareEngineAndRoute(destination).catch((e) => setErrorMsg(String(e)))}
                disabled={busy}
                className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-slate-700 bg-slate-800 px-4 py-2 text-xs font-semibold text-cyan-100 hover:border-cyan-400 disabled:opacity-50"
              >
                {preparingLive || warming ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Flame className="h-3.5 w-3.5" />
                )}
                {preparingLive || warming
                  ? "Starting Mic & Loading Models..."
                  : "Enable hold to speak"}
              </button>
            )}

            {(canHold || practiceConflict || holding || converting) && <>
            <button
              onPointerDown={handlePointerDown}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerCancel}
              disabled={
                converting || busy || !canHold || !!invalidMic || practiceConflict ||
                handsFreeActive ||
                (isTauriRuntime() && !modelStatus?.all_phase3_ready)
              }
              className={`speak-button flex h-28 w-28 cursor-pointer flex-col items-center justify-center rounded-full border-2 font-bold transition select-none touch-none disabled:cursor-not-allowed disabled:opacity-40 ${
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
                Hold for up to {MAX_PHRASE_SECS} seconds. Release to convert.
              </p>
            )}

            </>}
          </div>
          )}
          {((routeToVirtual && !needsCable) || handsFreeActive || telemetry.output_mode !== "muted") && (
          <div className="rounded-xl border border-slate-800 bg-inset p-3 text-xs">
            <div className="flex items-center justify-between gap-2">
              <strong>Audio output</strong>
              <span className="font-mono text-[11px] text-cyan-200">{routeStatusLabel}</span>
            </div>
            {handsFreeActive && (
              <div className="mt-2 rounded-lg border border-slate-800 surface px-2.5 py-1.5 text-[11px] text-slate-300">
                Playing through{" "}
                <strong className="text-slate-100">
                  {handsFreeSnapshot.route_to_virtual ? "Live Call (Virtual Mic)" : "Practice (Speakers)"}
                </strong>
                {handsFreeSnapshot.voice_id ? ` • ${handsFreeSnapshot.voice_id}` : ""}
                {handsFreeSnapshot.route_to_virtual && handsFreeSnapshot.preview_on_speakers
                  ? " • Headphones monitor ON"
                  : ""}
              </div>
            )}

            {routeToVirtual && activeCable && (
              <p className="mt-2 text-slate-400">Virtual cable · {activeCable.name}</p>
            )}

            {destination === "live_call" && hasExplicitVirtualCable && (
              <div className="mt-2.5 rounded-xl border border-slate-800 surface p-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-[11px] font-semibold text-slate-200">
                      Optional microphone test
                    </div>
                    <div className="text-[10px] text-slate-400">
                      Close active calls first — sends a 0.55s tone into CABLE Input &amp; checks CABLE Output.
                    </div>
                  </div>
                  <button
                    onClick={() => void handleTestVirtualCable()}
                    disabled={busy || handsFreeActive || !handsFreeSnapshotKnown || holding || converting ||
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
              <label className="mt-2.5 flex cursor-pointer items-center justify-between rounded-lg border border-slate-800 surface px-3 py-2 text-[11px]">
                <span className="flex items-center gap-2 text-slate-200">
                  <Volume2 className="h-3.5 w-3.5 text-cyan-400" />
                  Also listen on headphones
                </span>
                <input
                  type="checkbox"
                  checked={monitorOnHeadphones}
                  disabled={handsFreeActive || busy}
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

            <div className="mt-2.5 flex gap-2">
              <button
                onClick={handleMuteVirtual}
                disabled={busy || !engineRunning || telemetry.output_mode === "muted"}
                className="inline-flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-1.5 text-[11px] font-semibold text-rose-200 hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <VolumeX className="h-3.5 w-3.5" />
                Mute cable
              </button>
              <button
                onClick={() => void onCancelPlayback()}
                disabled={!engineRunning || !telemetry.converted_playback_active}
                className="inline-flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Stop playback
              </button>
            </div>
          </div>

          )}
          {engineWarm && (
            <button className="text-xs text-slate-400 hover:text-cyan-200" onClick={handleUnload}
              disabled={busy || handsFreeActive || holding || converting}>Unload voice models from memory</button>
          )}
          {latest && <div className="rounded-xl border border-slate-800 bg-inset p-3">
            <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
              <span className="flex items-center gap-1 font-semibold text-slate-200">
                <Clock className="h-3.5 w-3.5 text-cyan-400" /> Conversion timing
              </span>
              <span className="font-mono text-emerald-300">
                {latest ? `${(latest.total_ms / 1000).toFixed(2)}s WAV→WAV` : "Waiting..."}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2 text-center font-mono text-[11px]">
              <div className="rounded-lg surface p-2">
                <div className="text-[10px] text-slate-400">ASR</div>
                <div className="text-cyan-300">{latest ? `${latest.asr_ms} ms` : "—"}</div>
              </div>
              <div className="rounded-lg surface p-2">
                <div className="text-[10px] text-slate-400">TTS</div>
                <div className="text-sky-300">{latest ? `${latest.tts_ms} ms` : "—"}</div>
              </div>
              <div className="rounded-lg surface p-2">
                <div className="text-[10px] text-slate-400">AUDIO</div>
                <div className="text-emerald-300">
                  {latest ? `${latest.audio_duration_sec.toFixed(1)}s` : "—"}
                </div>
              </div>
            </div>
          </div>}
        </div>

        {/* Right: Audited Commercial-Safe Voice Selector + Live History */}
        <div className="space-y-4 lg:col-span-7">
          <div className="rounded-2xl border border-slate-800/90 surface p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="section-title">
                <Globe className="h-4 w-4 text-cyan-400" />
                Accent &amp; voice
              </div>
              <div className="flex rounded-xl border border-slate-800 bg-inset p-1 text-xs">
                <button
                  disabled={busy || handsFreeActive || holding || converting}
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
                  British
                </button>
                <button
                  disabled={busy || handsFreeActive || holding || converting}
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
                  American
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              {voices.map((v) => {
                const active = selectedVoice === v.id;
                return (
                  <button
                    key={v.id}
                    disabled={busy || handsFreeActive || holding || converting}
                    onClick={() => setSelectedVoice(v.id)}
                    className={`cursor-pointer rounded-xl border p-3 text-left transition ${
                      active
                        ? "border-cyan-400/70 bg-cyan-500/15"
                        : "border-slate-800 bg-inset hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="voice-name text-xs font-semibold text-slate-100">{v.label}</span>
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
                Voices use CC0 or CC BY 4.0. Credit the creator for CC BY voices.
              </span>
            </div>
          </div>

          {/* Hands-Free Streaming Clause Log (Gate 2) */}
          {handsFreeClauses.length > 0 && (
            <div className="rounded-2xl border border-emerald-500/25 surface p-4">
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
                    className="rounded-xl border border-slate-800 bg-inset px-3 py-2 text-xs"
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
          <div className="rounded-2xl border border-slate-800/90 surface p-4">
            <div className="mb-2.5 text-sm font-semibold text-slate-200">
              Recent phrases
            </div>
            {history.length === 0 ? (
              <div className="rounded-xl border border-slate-800 bg-inset p-4 text-center text-xs text-slate-500">
                Your converted phrases will appear here.
              </div>
            ) : (
              <div className="space-y-2">
                {history.map((h, i) => (
                  <div
                    key={i}
                    className="flex items-center justify-between gap-3 rounded-xl border border-slate-800 bg-inset px-3.5 py-2.5 text-xs"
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
