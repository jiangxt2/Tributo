import { useContext, useEffect, useRef, useState } from "react";
import { api, type JsonObject } from "./api";
import { ExportTools } from "./dataTools";
import { Dashboard, EvaluationCharts } from "./analytics";
import { DatasetLocation } from "./datasetLocation";
import { RunningTasks, type Evaluation } from "./monitoring";
import { usePlatformList, ConfigurationDrawer, type TrainingSession, type PredictionDraft } from "./platform";
import { useStudioText } from "./preferences";
import { activeState, elapsed, JobLogs, RunFacts, RunHeading } from "./runConsole";
import { WorkspaceState, readTab, useRouteField, useTabState, writeTab } from "./workspaceState";
import { AlgorithmIcon, algorithmName } from "./workbench";

interface Prediction {
  doris_output?: string;
  id: string;
  attempt_id: string;
  algorithm?: string;
  state: string;
  model_version: string;
  dataset_name?: string;
  source_type?: string;
  created_at: string;
  duration?: number;
  seconds?: number;
  throughput?: number;
  rows?: number;
}
interface Attempt {
  id: string;
  number: number;
  state: string;
  algorithm?: string;
  submission_id: string;
  diagnostic?: string;
  cancel_requested?: boolean;
  dataset_name?: string;
  example?: boolean;
  source_type?: string;
  profile?: string;
  started_ms?: number;
  ended_ms?: number;
  log_level?: string;
  result?: { doris_output: string; rows: number | null; evaluation?: never } | { doris_output?: never; delivery?: {uri:string;rows:number;kind:string}; directory: string; fragments: string[]; columns?: string[]; extra_columns?: string[]; rows: number; evaluation?: Evaluation };
}
interface Configuration {
  model_version: string;
  profile_revision: string;
  dataset_revision?: string;
  connection?: PredictionDraft["connection"];
  destination?: PredictionDraft["destination"];
  doris_output?: string;
  input_path?: string;
  input_binding: object;
  output_binding: object;
  preprocessing?: object;
  label_column?: string;
  treatment_column?: string; truth_column?: string; evaluation_id?:string;
  log_level?: string;
  resources?: { concurrency: number; num_cpus_per_actor: number; num_gpus_per_actor: number; ray_options?: JsonObject };
}
interface Detail {
  model_version: string;
  created_at?: string;
  configuration?: Configuration;
  attempts: Attempt[];
}
type Props = { token: string; session: TrainingSession };

function useOperations({ token, session }: Props, refresh: () => void) {
  const nav = useContext(WorkspaceState);
  const [pending, setPending] = useState(false);
  const [feedback, setFeedback] = useState("");
  const controller = useRef<AbortController | undefined>(undefined);
  useEffect(() => () => controller.current?.abort(), []);
  async function operate(
    run: string,
    operation: "duplicate" | "cancel" | "retry" | "recheck-result",
    attempt?: string,
  ) {
    controller.current?.abort();
    const signal = (controller.current = new AbortController()).signal;
    setPending(true);
    setFeedback("");
    const base = "/platform/predictions/" + encodeURIComponent(run);
    try {
      if (operation === "duplicate") {
        const detail = await api<Detail>(token, base, { signal });
        const c = detail.configuration;
        const current = detail.attempts.find((a) => a.id === attempt) ?? detail.attempts[0];
        if (!c || !current || !nav || !session.scope) throw Error("Prediction configuration unavailable.");
        const dataset = current.example
          ? current.dataset_name === "Criteo Uplift"
            ? "builtin-criteo-uplift"
            : "builtin-covertype"
          : c.dataset_revision;
        const draft: PredictionDraft = {
          model: c.model_version,
          profile: c.profile_revision,
          dataset,
          connection: c.connection,
          destination:c.destination,
          doris_output:c.doris_output,
          inputDraft: JSON.stringify(c.input_binding, null, 2),
          outputDraft: JSON.stringify(c.output_binding, null, 2),
          path: c.input_path,
          binding: "",
          appliedVersion: "",
          label: c.label_column,
          treatmentColumn:c.treatment_column,truthColumn:c.truth_column,evaluationId:c.evaluation_id,
          logLevel: c.log_level,
          preprocessing: c.preprocessing ? JSON.stringify(c.preprocessing, null, 2) : "",
          cpus: String(c.resources?.num_cpus_per_actor ?? 1),
          gpus: String(c.resources?.num_gpus_per_actor ?? 0),
          concurrency: String(c.resources?.concurrency ?? 1),
          rayOptions: c.resources?.ray_options ? JSON.stringify(c.resources.ray_options, null, 2) : "",
        };
        if (signal.aborted || session.abort.signal.aborted) return;
        const key = "copy." + crypto.randomUUID();
        writeTab(session.scope, "inference." + key, draft);
        if (!readTab<PredictionDraft | undefined>(session.scope, "inference." + key, undefined))
          throw Error("Prediction configuration unavailable.");
        nav.navigate("predictions", { section: "new", model: draft.model, dataset, draft: key });
        return;
      }
      const suffix = operation === "cancel" && attempt ? "?attempt_id=" + encodeURIComponent(attempt) : "";
      await api(token, base + "/" + operation + suffix, { method: "POST", signal, body: "{}" });
      if (signal.aborted) return;
      refresh();
      setFeedback(
        {
          cancel: "Cancellation requested.",
          retry: "A new Attempt was queued.",
          "recheck-result": "Result check requested.",
        }[operation],
      );
      if (operation === "retry") nav?.navigate("predictions", { run });
    } catch (e) {
      if (!signal.aborted) setFeedback((e as Error).message);
    } finally {
      if (!signal.aborted) setPending(false);
    }
  }
  return { pending, operate, feedback };
}

export function InferenceList({
  token,
  session,
  monitoring,
  open,
}: Props & { monitoring?: boolean; open: (id: string) => void }) {
  const nav = useContext(WorkspaceState)!;
  const { t, locale } = useStudioText();
  const [generation, refresh] = useState(0);
  const reload = () => refresh((n) => n + 1);
  const [offset, page] = useTabState("inference.offset", 0);
  const [query, search] = useTabState("inference.search", "");
  const [status, filter] = useTabState("inference.state", "");
  const [order, sort] = useTabState("inference.sort", "newest");
  const history = usePlatformList<Prediction[]>(
    token,
    offset ? "predictions?offset=" + offset : "predictions",
    generation,
  );
  const { operate, pending, feedback } = useOperations({ token, session }, reload);
  useEffect(() => {
    const timer = window.setInterval(reload, 4000);
    return () => window.clearInterval(timer);
  }, []);
  const rows = history.items ?? [];
  const matching = rows.filter(
    (row) =>
      (!status || row.state === status) &&
      [row.algorithm, row.model_version, row.dataset_name, row.source_type, row.id]
        .join(" ")
        .toLowerCase()
        .includes(query.trim().toLowerCase()),
  );
  if (order === "oldest") matching.reverse();
  return (
    <article className="platform inference-list">
      <Dashboard token={token} area="predictions" revision={generation} />
      {monitoring && <RunningTasks token={token} kind="predictions" open={open} refresh={reload} />}
      <div className="train-toolbar">
        <div className="list-filters">
          <label>
            {t("Search predictions")}
            <input type="search" value={query} onChange={(e) => search(e.target.value)} />
          </label>
          <label>
            {t("Run status")}
            <select value={status} onChange={(e) => filter(e.target.value)}>
              <option value="">{t("All statuses")}</option>
              {[...new Set([...rows.map((row) => row.state), status].filter(Boolean))].map((state) => (
                <option key={state} value={state}>
                  {t(state.replaceAll("_", " "))}
                </option>
              ))}
            </select>
          </label>
          <label>
            {t("Sort runs")}
            <select value={order} onChange={(e) => sort(e.target.value)}>
              <option value="newest">{t("Newest first")}</option>
              <option value="oldest">{t("Oldest first")}</option>
            </select>
          </label>
        </div>
        <button className="primary" onClick={() => nav.navigate("predictions", { section: "new" })}>
          {t("New inference")}
        </button>
      </div>
      {feedback && <p role="status">{t(feedback)}</p>}
      {history.error ? (
        <p role="alert">{t(history.error)}</p>
      ) : !history.items ? (
        <p>{t("Loading…")}</p>
      ) : !matching.length ? (
        <p className="insight-empty">{t(rows.length || offset ? "No matching runs." : "No inference runs yet.")}</p>
      ) : (
        <div className="table-scroll">
          <table className="record-table inference-table">
            <thead>
              <tr>
                {["Model", "Dataset", "Status", "Rows", "Rows / second", "Duration", "Created", "Actions"].map(
                  (name) => (
                    <th key={name} scope="col">
                      {t(name)}
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {matching.map((row) => (
                <tr key={row.id}>
                  <td>
                    <button className="text-button asset-name" onClick={() => open(row.id)}>
                      {row.algorithm && <AlgorithmIcon name={row.algorithm} />}
                      <span>
                        <strong>{row.algorithm ? algorithmName(row.algorithm) : t("Inference")}</strong>
                        <code title={row.id}>{row.id.slice(0, 8)}</code>
                      </span>
                    </button>
                  </td>
                  <td data-label={t("Dataset")}>{row.dataset_name ?? row.source_type ?? "—"}</td>
                  <td>
                    <span className="insight-state" data-state={row.state}>
                      {t(row.state.replaceAll("_", " "))}
                    </span>
                  </td>
                  <td data-label={t("Rows")}>{row.rows?.toLocaleString(locale) ?? "—"}</td>
                  <td data-label={t("Rows / second")}>
                    {row.throughput?.toLocaleString(locale, { maximumFractionDigits: 1 }) ?? "—"}
                  </td>
                  <td data-label={t("Duration")}>{elapsed(row.duration ?? row.seconds)}</td>
                  <td>
                    <time dateTime={row.created_at}>{new Date(row.created_at).toLocaleString(locale)}</time>
                  </td>
                  <td>
                    <div className="actions">
                      <button onClick={() => open(row.id)}>{t("Details")}</button>
                      {session.scope && (
                        <button disabled={pending} onClick={() => void operate(row.id, "duplicate", row.attempt_id)}>
                          {t("Duplicate run")}
                        </button>
                      )}
                      {row.state === "succeeded" && (
                        <button
                          onClick={() =>
                            nav.navigate("predictions", { run: row.id, tab: "Results", attempt: row.attempt_id })
                          }
                        >
                          {t("Results")}
                        </button>
                      )}
                      {!row.doris_output && (row.state === "failed" || row.state === "cancelled") ? (
                        <button disabled={pending} onClick={() => void operate(row.id, "retry")}>
                          {t("Retry prediction")}
                        </button>
                      ) : (
                        activeState(row.state) &&
                        row.state !== "confirming" && (
                          <button
                            disabled={pending || !row.attempt_id}
                            onClick={() => void operate(row.id, "cancel", row.attempt_id)}
                          >
                            {t("Cancel")}
                          </button>
                        )
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {(offset > 0 || rows.length === 100) && (
        <div className="actions">
          <button disabled={!offset} onClick={() => page(offset - 100)}>
            {t("Previous page")}
          </button>
          <span>
            {t("Page")} {offset / 100 + 1}
          </span>
          <button disabled={rows.length < 100} onClick={() => page(offset + 100)}>
            {t("Next page")}
          </button>
        </div>
      )}
    </article>
  );
}

function Results({ token, run, attempt }: { token: string; run: string; attempt: Attempt }) {
  const { t, locale } = useStudioText();
  const [show, setShow] = useState(false);
  const preview = usePlatformList<{ columns: string[]; rows: unknown[][] }>(
    token,
    show ? "predictions/" + encodeURIComponent(run) + "/attempts/" + encodeURIComponent(attempt.id) + "/preview" : "",
  );
  const result = attempt.result;
  if (!result) return <p className="muted">{t("No confirmed result for this attempt.")}</p>;
  if (result.doris_output !== undefined) return (
    <div className="dashboard-panel">
      <h2>{t("Results")} · {result.doris_output} · Doris Stream Load</h2>
      <p>{t("Direct Doris writes have no Parquet preview, download or evaluation.")}</p>
    </div>
  );
  return (
    <div className="dashboard-panel">
      <header className="section-heading">
        <h2>
          {t("Results")} · {result.rows.toLocaleString(locale)} {t("rows")}
        </h2>
        <button disabled={show || !result.rows} onClick={() => setShow(true)}>
          {t("Preview results")}
        </button>
      </header>
      <ExportTools key={attempt.id} token={token} kind="predictions" run={run} attempt={attempt.id} columns={result.columns} extra={result.extra_columns} />
      {result.delivery&&<><h3>{t("Output destination")} · {result.delivery.rows.toLocaleString(locale)} {t("rows")}</h3><DatasetLocation value={result.delivery.uri}/><h3>{t("Local Parquet")}</h3></>}
      <DatasetLocation value={result.directory} />
      <h3>
        {t("Parquet files")} · {result.fragments.length}
      </h3>
      <ul>
        {result.fragments.map((name) => (
          <li key={name}>
            <code>{name}</code>
          </li>
        ))}
      </ul>
      {preview.error && <p role="alert">{t(preview.error)}</p>}
      {preview.items && (
        <div className="table-scroll">
          <table className="record-table">
            <thead>
              <tr>
                {preview.items.columns.map((c) => (
                  <th key={c}>{c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {preview.items.rows.map((row, i) => (
                <tr key={i}>
                  {row.map((v, j) => (
                    <td key={j}>{String(v ?? "—")}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function pollDetail(detail: Detail) {
  return !!detail.attempts[0] && activeState(detail.attempts[0].state);
}
const tabs = ["Overview", "Metrics", "Logs", "Configuration", "Results"] as const;
export function InferenceDetails({ token, session, run, back }: Props & { run: string; back: () => void }) {
  const { t, locale } = useStudioText();
  const [generation, refresh] = useState(0);
  const [attempt, pick] = useRouteField<string>("attempt", "");
  const [tab, select] = useRouteField<(typeof tabs)[number]>("tab", "Overview", tabs);
  const { items, error } = usePlatformList<Detail>(
    token,
    "predictions/" + encodeURIComponent(run),
    generation,
    pollDetail,
  );
  const current = items?.attempts[0];
  const viewed = items?.attempts.find((item) => item.id === attempt) ?? current;
  const { operate, pending, feedback } = useOperations({ token, session }, () => refresh((n) => n + 1));
  const result = viewed?.result;
  const ended = viewed?.ended_ms ?? (viewed && activeState(viewed.state) ? Date.now() : undefined);
  const duration = viewed?.started_ms && ended ? (ended - viewed.started_ms) / 1000 : result?.evaluation?.seconds;
  return (
    <article className="platform lifecycle">
      <button className="text-button" onClick={back}>
        ← {t("Back to inference")}
      </button>
      {error && <p role="alert">{t(error)}</p>}
      {items && (
        <>
          <RunHeading
            inference
            run={run}
            algorithm={viewed?.algorithm}
            attempts={items.attempts}
            viewed={viewed}
            change={pick}
          >
            {session.scope && items.configuration && (
              <button disabled={pending} onClick={() => void operate(run, "duplicate", viewed?.id)}>
                {t("Duplicate run")}
              </button>
            )}
            {!items.configuration?.doris_output && current && viewed === current && (current.state === "failed" || current.state === "cancelled") && (
              <button disabled={pending} onClick={() => void operate(run, "retry")}>
                {t("Retry prediction")}
              </button>
            )}
            {current && viewed === current && activeState(current.state) && current.state !== "confirming" && (
              <button
                disabled={pending || current.cancel_requested}
                onClick={() => void operate(run, "cancel", current.id)}
              >
                {t(current.cancel_requested ? "Cancelling" : "Cancel prediction")}
              </button>
            )}
            {current && viewed === current && current.state === "result_unconfirmed" && (
              <button disabled={pending} onClick={() => void operate(run, "recheck-result")}>
                {t("Check result again")}
              </button>
            )}
            {items.configuration && <button onClick={()=>select("Configuration")}>{t("Configuration")}</button>}
          </RunHeading>
          <div className="run-model">
            {t("Pinned model version")} · <code>{items.model_version}</code>
          </div>
          {feedback && <p role="status">{t(feedback)}</p>}
          {viewed && (
            <>
              {tab==="Configuration" && <ConfigurationDrawer raw={JSON.stringify(items.configuration ?? {},null,2)} close={()=>select("Overview")}/>}
              <div className="lifecycle-body">
                {viewed.diagnostic && <p role="status">{t(viewed.diagnostic)}</p>}
                  <RunFacts
                    items={[
                      ["Dataset", viewed.dataset_name ?? viewed.source_type],
                      ["Runtime", viewed.profile],
                      ["Rows written", result?.rows?.toLocaleString(locale)],
                      [
                        "Rows / second",
                        result?.evaluation?.throughput?.toLocaleString(locale, { maximumFractionDigits: 1 }),
                      ],
                      ["Duration", elapsed(duration)],
                      ["Created", items.created_at && new Date(items.created_at).toLocaleString(locale)],
                    ]}
                  />
                <JobLogs key={viewed.id} token={token} kind="predictions" run={run} attempt={viewed.id}
                  target={tab} logsFirst={viewed.state!=="succeeded"} live={activeState(viewed.state) && viewed === current}>
                  {result?.evaluation && <div data-section="Metrics" className="run-scores">
                    <h2>{t("Evaluation")}</h2><EvaluationCharts result={result.evaluation}/>
                  </div>}
                  {result && <div data-section="Results"><Results token={token} run={run} attempt={viewed}/></div>}
                </JobLogs>
              </div>
            </>
          )}
        </>
      )}
    </article>
  );
}
