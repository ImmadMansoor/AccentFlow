import { useEffect, useRef, useState } from "react";
import { daemonApi, isTauriRuntime } from "./api";
import type { DownloadProgressEvent, ModelPackStatus } from "./types";

const commands = {
  core: daemonApi.downloadCoreModels,
  audioseal: daemonApi.downloadAudioSeal,
  htdemucs: daemonApi.downloadHtDemucs,
};

export type ModelDownloads = ReturnType<typeof useModelDownloads>;

// App owns the invocation and listener for the entire job, across tab unmounts.
export function useModelDownloads() {
  const [modelStatus, setStatus] = useState<ModelPackStatus | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [dlProgress, setProgress] = useState<DownloadProgressEvent | null>(null);
  const [error, setError] = useState("");
  const busy = useRef(false);
  const generation = useRef(0);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    const id = ++generation.current;
    daemonApi.getModelStatus().then(
      (status) => { if (generation.current === id) setStatus(status); },
      (e) => { if (generation.current === id) setError(String(e)); },
    );
    return () => { generation.current++; };
  }, []);

  async function download(kind: keyof typeof commands) {
    if (busy.current || !isTauriRuntime()) return;
    busy.current = true;
    const id = ++generation.current;
    setError("");
    setProgress(null);
    setDownloading(true);
    let stop: (() => void) | undefined;
    try {
      stop = await daemonApi.onDownloadProgress((event) => {
        if (generation.current === id) setProgress(event);
      });
      setStatus(await commands[kind]());
    } catch (e) {
      setError(`Download failed. ${e}`);
      await daemonApi.getModelStatus().then(setStatus, () => {});
    } finally {
      generation.current++;
      busy.current = false;
      setDownloading(false);
      stop?.();
    }
  }

  return { modelStatus, downloading, dlProgress, download, error };
}

export function DownloadStatus({ job }: { job: ModelDownloads }) {
  const { error, downloading, dlProgress: p } = job;
  if (error) return <p role="alert" className="break-words text-xs text-rose-300">{error}</p>;
  if (!downloading) return null;
  const mb = (bytes: number) => (bytes / 1e6).toFixed(1);
  return (
    <div className="rounded-xl border border-cyan-900 bg-cyan-950/30 p-3 text-xs text-cyan-200">
      <div className="font-medium">{p?.asset_label ?? "Preparing download…"}</div>
      <div className="my-1 tabular-nums">
        {p?.stage === "connecting" ? "Connecting…" : p && (
          <>{mb(p.bytes_downloaded)}{p.total_bytes > 0 && ` / ${mb(p.total_bytes)}`} MB</>
        )}
      </div>
      <progress aria-label="Current file" className="w-full accent-cyan-400"
        value={p?.total_bytes ? p.bytes_downloaded / p.total_bytes : undefined} />
      <div className="mt-1 text-slate-300">Switch tabs freely. Keep the app open.</div>
    </div>
  );
}
