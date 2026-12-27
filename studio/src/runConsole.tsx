import { lazy, Suspense, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api } from "./api";
import { createPortal } from "react-dom";
import { useStudioText } from "./preferences";
import { useTabState } from "./workspaceState";
import { AlgorithmIcon, algorithmName } from "./workbench";

import type { LogControls } from "./LogTerminal";

const LogTerminal = lazy(() => import("./LogTerminal"));

type LogEvent = {
  id: number;
  at?: string | null;
  observed?: boolean;
  level: string;
  component: string;
  phase: string;
  message: string;
};
type Page = {
  entries?: LogEvent[];
  lines?: string[];
  cursor?: number;
  more?: boolean;
  log_level?: string;
  legacy?: boolean;
};
type Attempt = { id: string; number: number; state: string; cancel_requested?: boolean };
export const activeState = (state: string) =>
  !["succeeded", "failed", "cancelled", "result_unconfirmed"].includes(state);
export function elapsed(seconds?: number | null) {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "—";
  if (seconds < 60) return Number(seconds.toFixed(2)) + " s";
  return Math.floor(seconds / 60) + "m " + Math.floor(seconds % 60) + "s";
}
export function RunHeading({
  run,
  algorithm,
  attempts,
  viewed,
  change,
  children,
  inference = false,
}: {
  run: string;
  algorithm?: string;
  attempts: Attempt[];
  viewed?: Attempt;
  change: (id: string) => void;
  children: ReactNode;
  inference?: boolean;
}) {
  const { t } = useStudioText();
  const title = t(inference ? "Inference run" : "Training run") + " " + run.slice(0, 8);
  return (
    <header className="lifecycle-heading">
      <div className="run-identity">
        {algorithm && <AlgorithmIcon name={algorithm} />}
        <div>
          <h1 aria-label={title}>{algorithm ? algorithmName(algorithm) : title}</h1>
          {algorithm && <code title={run}>{title}</code>}
        </div>
        {viewed && (
          <span className="insight-state" data-state={viewed.state}>
            {t(viewed.cancel_requested && activeState(viewed.state) ? "Cancelling" : viewed.state.replaceAll("_", " "))}
          </span>
        )}
      </div>
      <div className="actions">
        {attempts.length > 1 && (
          <select aria-label={t("Attempt")} value={viewed?.id} onChange={(e) => change(e.target.value)}>
            {attempts.map((a) => (
              <option key={a.id} value={a.id}>
                {t("Attempt")} {a.number} · {t(a.state.replaceAll("_", " "))}
              </option>
            ))}
          </select>
        )}
        {children}
      </div>
    </header>
  );
}

export function RunFacts({ items }: { items: [string, ReactNode][] }) {
  const { t } = useStudioText();
  return (
    <dl className="lifecycle-facts">
      {items
        .filter(([, v]) => v != null && v !== "" && v !== "—")
        .map(([k, v]) => (
          <div key={k}>
            <dt>{t(k)}</dt>
            <dd>{v}</dd>
          </div>
        ))}
    </dl>
  );
}

function useStream(token: string, path: string, live: boolean) {
  const [entries, setEntries] = useState<LogEvent[]>([]);
  const [status, update] = useState<{ legacy?: boolean; level?: string; loaded?: boolean; error?: string }>({});
  const cursor = useRef(0);
  const [revision, retry] = useState(0);
  useEffect(() => {
    const ctrl = new AbortController();
    let timer: number | undefined;
    async function refresh() {
      try {
        let more = true;
        while (more && !ctrl.signal.aborted) {
          const after = cursor.current;
          const page = await api<Page>(token, "/platform/" + path + (after ? "?after=" + after : ""), {
            signal: ctrl.signal,
          });
          if (ctrl.signal.aborted) return;
          const batch = Array.isArray(page.entries)
            ? page.entries
            : (page.lines ?? []).map((line, i) => ({
                id: i + 1,
                level: line.split(" ")[0],
                message: line,
                phase: "",
                component: "",
              }));
          if (Array.isArray(page.entries) && after) {
            if (batch.length) setEntries((old) => [...old, ...batch]);
          } else setEntries(batch);
          cursor.current = page.legacy ? 0 : (page.cursor ?? 0);
          more = !!page.more && cursor.current > after;
          update({ level: page.log_level, legacy: page.legacy, loaded: !more });
        }
      } catch (error) {
        if (!ctrl.signal.aborted) update((old) => ({ ...old, error: (error as Error).message }));
      }
      if (live && !ctrl.signal.aborted) timer = window.setTimeout(refresh, 4000);
    }
    void refresh();
    return () => {
      ctrl.abort();
      window.clearTimeout(timer);
    };
  }, [token, path, live, revision]);
  return { entries, status, retry: () => retry((v) => v + 1) };
}

const phaseNames: Record<string, string> = {
  submitted: "Submitted",
  preparing: "Preparing",
  queued: "Queued",
  running: "Running",
  loading: "Loading data",
  preprocessing: "Preprocessing",
  tuning: "Tuning",
  training: "Training",
  inference: "Inference",
  writing: "Writing results",
  evaluation: "Evaluation",
  exporting: "Exporting",
  publishing: "Publishing",
  confirming: "Confirming",
  cancelling: "Cancelling",
  succeeded: "Succeeded",
  failed: "Failed",
  cancelled: "Cancelled",
  result_unconfirmed: "Result unconfirmed",
};
function Timeline({ entries, live, jump }: { entries: LogEvent[]; live: boolean; jump: (id: number) => void }) {
  const { t, locale } = useStudioText();
  const steps = useMemo(() => {
    const list: LogEvent[] = [];
    for (const event of entries) {
      if (!phaseNames[event.phase] || event.phase === list.at(-1)?.phase) continue;
      if (
        event.phase === "running" &&
        list.some((s) => ["training", "inference", "loading", "running", "tuning"].includes(s.phase))
      )
        continue;
      if (event.phase === "submitted" && list.length) continue;
      list.push(event);
    }
    return list;
  }, [entries]);
  if (!steps.length) return null;
  return (
    <nav aria-label={t("Execution timeline")} className="stage-track">
      {steps.map((event, index) => {
        const next = steps[index + 1];
        const seconds = event.at && next?.at ? (Date.parse(next.at) - Date.parse(event.at)) / 1000 : undefined;
        return (
          <button
            key={event.id}
            type="button"
            data-state={event.phase}
            aria-current={!next && live ? "step" : undefined}
            onClick={() => jump(event.id)}
            title={event.at ? new Date(event.at).toLocaleString(locale) : t("Unrecorded")}
          >
            <strong>{t(phaseNames[event.phase])}</strong>
            <small>
              {event.at ? new Date(event.at).toLocaleTimeString(locale, { hour12: false }) : "—"}
              {seconds != null &&
                seconds >= 0 &&
                " · " + (event.observed || next.observed ? "≈" : "") + elapsed(seconds)}
            </small>
          </button>
        );
      })}
    </nav>
  );
}

export function JobLogs({
  token,
  kind,
  run,
  attempt,
  live,
  children,
  target = "Overview",
  logsFirst = live,
}: {
  token: string;
  kind: "runs" | "predictions";
  run: string;
  attempt: string;
  live: boolean;
  children?: ReactNode;
  target?: string;
  logsFirst?: boolean;
}) {
  const { t, locale } = useStudioText();
  const { entries, status, retry } = useStream(
    token,
    kind + "/" + encodeURIComponent(run) + "/attempts/" + encodeURIComponent(attempt) + "/logs",
    live,
  );
  const [level, setLevel] = useTabState("logs." + attempt + ".level", "");
  const [query, setQuery] = useTabState("logs." + attempt + ".query", "");
  const [component, setComponent] = useTabState("logs." + attempt + ".component", "");
  const [follow, setFollow] = useState(live);
  const [wrap, setWrap] = useState(true);
  const [full, setFull] = useState(false);
  const [feedback, notify] = useState("");
  const [focus, jump] = useState<number>();
  const panel = useRef<HTMLDivElement>(null);
  const clock = useMemo(
    () =>
      new Intl.DateTimeFormat(locale, {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        fractionalSecondDigits: 3,
        hourCycle: "h23",
      }),
    [locale],
  );
  const raw = useMemo(() => entries.filter(e => e.phase === "raw"), [entries]);
  const events = useMemo(() => entries.filter(e => e.phase !== "raw"), [entries]);
  const [showEvents,setShowEvents] = useState(false);
  const rawMode = !!raw.length && !showEvents;
  const records = rawMode ? raw : events;
  const components = useMemo(() => [...new Set(records.map((e) => e.component).filter(Boolean))], [records]);
  const [matchCase, setMatchCase] = useState(false);
  const terminal = useRef<LogControls>(null);
  const [result, setResult] = useState({resultCount:0, resultIndex:-1});
  const [index, setIndex] = useState(0);
  const filtered = useMemo(() => records.filter(e =>
    (!level || e.level === level) && (!component || e.component === component)
  ), [records, level, component]);
  const eventHits = useMemo(() => {
    const offsets = new Map<number, number[]>();
    let count = 0;
    if (!rawMode && query) {
      const pattern = new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), matchCase ? "g" : "gi");
      for (const row of filtered) {
        const positions = Array.from(row.message.matchAll(pattern), m => m.index ?? 0);
        if (positions.length) offsets.set(row.id, positions);
        count += positions.length;
      }
    }
    return { offsets, count };
  }, [filtered, query, matchCase, rawMode]);
  const hits = rawMode ? {count:filtered.length ? result.resultCount : 0} : eventHits;
  const current = rawMode ? result.resultIndex : index < hits.count ? index : 0;
  function move(delta: number) {
    if (rawMode) return terminal.current?.move(delta);
    if (hits.count) setIndex((current + delta + hits.count) % hits.count);
  }
  useEffect(() => setIndex(0), [query, matchCase, level, component, rawMode]);
  useEffect(() => {
    if (rawMode || !hits.count) return;
    const view = panel.current;
    const mark = view?.querySelector<HTMLElement>("mark[aria-current]");
    if (view && mark) {
      view.scrollTop += mark.getBoundingClientRect().top - view.getBoundingClientRect().top - view.clientHeight / 2;
      if (!wrap) view.scrollLeft += mark.getBoundingClientRect().left - view.getBoundingClientRect().left - view.clientWidth / 2;
    }
  }, [current, query, matchCase, level, component, rawMode, !!hits.count, wrap, full]);
  useEffect(() => {
    if (target === "Overview" || target === "Configuration") return;
    const sections = panel.current?.closest(".lifecycle-body")?.querySelectorAll<HTMLElement>("[data-section]");
    sections?.forEach(section => {
      if (section.dataset.section === target) section.scrollIntoView?.({block:"start"});
    });
  }, [target, attempt]);
  let ordinal = 0;
  function highlightEvent(row: LogEvent) {
    const positions = eventHits.offsets.get(row.id);
    if (!positions) return row.message;
    let start = 0;
    const parts: ReactNode[] = [];
    for (const pos of positions) {
      parts.push(row.message.slice(start,pos));
      start = pos + query.length;
      parts.push(<mark key={pos} aria-current={ordinal++ === current || undefined}>{row.message.slice(pos,start)}</mark>);
    }
    parts.push(row.message.slice(start));
    return parts;
  }
  const lines = (rows: LogEvent[]) => rawMode ? rows.map(e => e.message).join("") :
    rows.map((e) => [e.at ?? "—", e.level, e.component, e.phase, e.message].join("\t")).join("\n");
  useEffect(() => {
    const view = panel.current;
    if (!view || rawMode) return;
    if (focus) {
      view.querySelector<HTMLElement>('[data-seq="' + focus + '"]')?.scrollIntoView?.({ block: "nearest" });
      jump(undefined);
    } else if (follow && !query) view.scrollTop = view.scrollHeight;
  }, [filtered, follow, focus, wrap, full, query, rawMode]);
  useEffect(() => {
    if (!full) return;
    function escape(e: KeyboardEvent) {
      if (e.key === "Escape") setFull(false);
    }
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [full]);
  function download() {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([lines(records)], { type: "text/plain;charset=utf-8" }));
    link.download = kind + "-" + attempt + ".log";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  const consoleView = (
    <div className="run-console" data-section="Logs" data-expanded={target==="Logs"} data-full={full}>
      <div className="console-tools">
        <strong>
          {t(rawMode ? "Raw logs" : "Events")} · {status.level ?? "—"}
        </strong>
        <small>
          {filtered.length} / {records.length}
        </small>
        {!!raw.length && <button onClick={()=>{setShowEvents(!showEvents);setLevel("");setComponent("");setQuery("")}}>{t(rawMode?"Events":"Raw logs")}</button>}
        <select aria-label={t("Filter log level")} value={level} onChange={(e) => setLevel(e.target.value)}>
          <option value="">{t("All levels")}</option>
          {["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL", ...(rawMode?["STDOUT"]:[])].map((key) => (
            <option key={key}>{key}</option>
          ))}
        </select>
        <select aria-label={t("Component")} value={component} onChange={(e) => setComponent(e.target.value)}>
          <option value="">{t("All components")}</option>
          {components.map((key) => (
            <option key={key}>{key}</option>
          ))}
        </select>
        <input
          type="search"
          aria-label={t("Search logs")}
          placeholder={t("Search logs")}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={e=>{
            if(e.key==="Enter"){e.preventDefault();move(e.shiftKey?-1:1)}
            if(e.key==="Escape" && query){e.stopPropagation();setQuery("")}
          }}
        />
        <button aria-label={t("Match case")} title={t("Match case")} aria-pressed={matchCase}
          onClick={()=>setMatchCase(!matchCase)}>Aa</button>
        {query && <>
          <small aria-live="polite">{hits.count && current < 0 ? "–" : hits.count ? current+1 : 0} / {hits.count}{rawMode && hits.count === 1000 ? "+" : ""}</small>
          <button disabled={!hits.count} aria-label={t("Previous match")} onClick={()=>move(-1)}>↑</button>
          <button disabled={!hits.count} aria-label={t("Next match")} onClick={()=>move(1)}>↓</button>
        </>}
        {(query || level || component) && (
          <button
            onClick={() => {
              setLevel("");
              setQuery("");
              setComponent("");
            }}
          >
            {t("Clear filters")}
          </button>
        )}
        <button onClick={() => {
          if (query) setQuery("");
          setFollow(query ? true : !follow);
        }}>{t(follow && !query ? "Pause scroll" : "Follow logs")}</button>
        <button aria-pressed={wrap} onClick={() => setWrap(!wrap)}>
          {t("Wrap lines")}
        </button>
        <button
          disabled={!filtered.length}
          onClick={async () => {
            try {
              await navigator.clipboard.writeText(lines(filtered));
              notify("Copied");
            } catch {
              notify("Copy failed");
            }
          }}
        >
          {t("Copy logs")}
        </button>
        <button disabled={!records.length || !status.loaded || !!status.error} onClick={download}>
          {t("Download logs")}
        </button>
        <button onClick={() => setFull(!full)}>{t(full ? "Exit full screen" : "Full screen")}</button>
      </div>
      {status.error && (
        <p role="alert">
          {t(status.error)} <button onClick={retry}>{t("Retry")}</button>
        </p>
      )}
      {status.legacy && (
        <p className="console-notice">{t("Historical attempt. Only previously recorded events are available.")}</p>
      )}
      {feedback && <span role="status">{t(feedback)}</span>}
      <div
        ref={panel}
        className="console-scroll"
        data-terminal={rawMode}
        role="region"
        aria-label={t("Execution logs")}
        tabIndex={0}
        data-wrap={wrap}
        onScroll={(e) => {
          const el = e.currentTarget;
          if (!rawMode && follow && !query && el.scrollHeight - el.clientHeight - el.scrollTop > 32) setFollow(false);
        }}
      >
        {rawMode ? filtered.length > 0 && (
          <Suspense fallback={<p>{t("Loading…")}</p>}>
            <LogTerminal ref={terminal} rows={filtered} query={query} matchCase={matchCase}
              follow={follow} wrap={wrap} focus={focus} onResults={setResult} onJump={jump} onFollow={setFollow}/>
          </Suspense>
        ) : <>
        <div className="console-line console-columns">
          {["Timestamp", "Level", "Component", "Message"].map((k) => (
            <span key={k}>{t(k)}</span>
          ))}
        </div>
        {filtered.map((e) => (
          <div className="console-line" key={e.id} data-level={e.level} data-seq={e.id}>
            <time
              title={
                e.at
                  ? (e.observed ? t("Capture time") + " · " : "") + new Date(e.at).toLocaleString(locale)
                  : t("Unrecorded")
              }
            >
              {e.at ? (e.observed ? "≈" : "") + clock.format(new Date(e.at)) : "—"}
            </time>
            <b>{e.level}</b>
            <span>{e.component || "—"}</span>
            <code>{highlightEvent(e)}</code>
          </div>
        ))}
        </>}
        {!filtered.length && <p>{t(status.loaded ? "No matching log entries" : "Loading…")}</p>}
      </div>
    </div>
  );
  const root = full ? document.querySelector(".studio") : null;
  return (
    <>
      <Timeline
        entries={events}
        live={live}
        jump={(id) => {
          setLevel("");
          setQuery("");
          setComponent("");
          setFollow(false);
          jump(rawMode ? raw.find(line=>line.id>=id)?.id ?? raw.at(-1)?.id : id);
        }}
      />
      {!logsFirst && children}
      {root ? createPortal(consoleView, root) : consoleView}
      {logsFirst && children}
    </>
  );
}
