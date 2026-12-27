import { useEffect, useRef, useState } from "react";
import { useTabState } from "./workspaceState";
import { api } from "./api";
import { useStudioText } from "./preferences";
import { algorithmName } from "./workbench";
import { JobLogs } from "./runConsole";

const levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"];
export function LogLevel({ value, change }: { value?: string; change?: (value: string) => void }) {
  const { t } = useStudioText();
  return <label>{t("Log level")}
    <select name="log_level" value={change ? value ?? "INFO" : undefined} defaultValue={change ? undefined : "INFO"}
      onChange={(event) => change?.(event.target.value)}>
      {levels.map((level) => <option key={level}>{level}</option>)}
    </select>
  </label>;
}

interface ActiveTask {
  id: string; attempt_id: string; algorithm?: string; workers?: number; cpus?: number;
  created_at: string; started_ms?: number; state: string; last_progress?: string;
  cancel_requested: boolean; log_level: string;
}
type Kind = "runs" | "predictions";

function useMonitor<T>(token: string, path: string, live: boolean, revision = 0) {
  const [snapshot, setSnapshot] = useState<{ path: string; data: T }>();
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    let timer: number;
    async function refresh() {
      try {
        const data = await api<T>(token, "/platform/" + path, { signal: controller.signal });
        if (controller.signal.aborted) return;
        setSnapshot({ path, data });
        setError("");
      } catch (e) {
        if (!controller.signal.aborted) setError((e as Error).message);
      }
      if (live && !controller.signal.aborted) timer = window.setTimeout(refresh, 4000);
    }
    void refresh();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [token, path, live, revision]);
  return { data: snapshot?.path === path ? snapshot.data : undefined, error };
}

export function RunningTasks({ token, kind, open, refresh }: {
  token: string; kind: Kind; open: (id: string) => void; refresh: () => void;
}) {
  const { t } = useStudioText();
  const [revision, update] = useState(0);
  const { data, error } = useMonitor<ActiveTask[]>(token, kind + "/active", true, revision);
  const [selected, select] = useTabState(kind + ".active", "");
  const [pending, setPending] = useState("");
  const [failure, setFailure] = useState("");
  const previous = useRef<string | undefined>(undefined);
  const ids = data?.map((item) => item.attempt_id).join(",");
  useEffect(() => {
    if (ids === undefined) return;
    if (previous.current !== undefined && ids !== previous.current) refresh();
    previous.current = ids;
  }, [ids, refresh]);
  const task = data?.find((item) => item.attempt_id === selected) ?? data?.[0];
  if (!task) return error ? <p role="alert">{t(error)}</p> : null;
  async function cancel(item: ActiveTask) {
    setFailure(""); setPending(item.attempt_id);
    try {
      await api(token, "/platform/" + kind + "/" + item.id + "/cancel?attempt_id=" + item.attempt_id, { method: "POST" });
      update((n) => n + 1);
      refresh();
    } catch (e) { setFailure((e as Error).message); }
    finally { setPending(""); }
  }
  return <section className="dashboard-panel task-monitor">
    <h2>{t("Running tasks")} · {data?.length}</h2>
    {(error || failure) && <p role="alert">{t(error || failure)}</p>}
    {data?.map((item) => {
      const start = item.started_ms || Date.parse(item.created_at);
      const elapsed = Math.max(0, Math.floor((Date.now() - start) / 1000));
      const stale = Date.now() - (item.last_progress ? Date.parse(item.last_progress) : start) > 300000;
      return <div className="task-row" key={item.attempt_id}>
        <button aria-pressed={task.attempt_id === item.attempt_id} onClick={() => select(item.attempt_id)}>
          {item.algorithm ? algorithmName(item.algorithm) : t("Inference")} · {item.id.slice(0, 8)}
        </button>
        <strong>{t(item.cancel_requested ? "Cancelling" : item.state.replaceAll("_", " "))}</strong>
        <span>{new Date(start).toLocaleString()} · {Math.floor(elapsed / 60)}m {elapsed % 60}s</span>
        <span>{t(kind === "runs" ? "Workers" : "Concurrency")} {item.workers} × {item.cpus} CPU</span>
        <button onClick={() => open(item.id)}>{t("Details")}</button>
        <button disabled={!!pending || item.cancel_requested || item.state === "confirming"}
          onClick={() => void cancel(item)}>{t("Cancel")}</button>
        {stale && <span className="task-stale">{t("No new progress reported for 5 minutes.")}</span>}
      </div>;
    })}
    <JobLogs token={token} kind={kind} run={task.id} attempt={task.attempt_id} key={task.attempt_id} live />
  </section>;
}

export interface Evaluation {
  threshold_counts?: number[][]; lift?: number[][];
  seconds: number; throughput: number; evaluated?: number; unavailable?: boolean;
  metrics?: Record<string, number>; confusion?: number[]; clusters?: Record<string, number>;
  distribution?: { counts: number[]; edges: number[] };
  roc?: number[][]; pr?: number[][]; scatter?: number[][]; uplift?: number[][];
  evaluation_reason?:string;
  cohorts?: {count:number;mean:number;low:number;high:number}[];
  pu?: {observed:number;prior:number;independent_truth:boolean};
  residuals?: { counts:number[]; edges:number[] };
}

export { EvaluationCharts as ResultCharts } from "./analytics";
