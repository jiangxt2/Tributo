import { useContext, useState } from "react";
import type { JsonObject } from "./api";
import { EvaluationCharts, MetricHistory, MetricNumber, Plot, useReport } from "./analytics";
import type { Evaluation } from "./monitoring";
import type { SearchResult } from "./examples";
import { algorithmName } from "./workbench";
import { useStudioText } from "./preferences";
import { WorkspaceState, useRouteField } from "./workspaceState";

interface Observation {
  id: string;
  run_id: string;
  number: number;
  state: string;
  created_at: string;
  example: boolean;
  dataset_revision?: string;
  dataset_name?: string;
  label?: string;
  rows?: number;
  has_evaluation: boolean;
  evaluated?: number;
  metrics?: Record<string, number>;
  seconds?: number;
  throughput?: number;
  benchmark?: string;
}
export interface ModelAnalysis {
  attempt_id: string;
  algorithm: string;
  bundle_id: string;
  version?: string;
  duration?: number;
  parameters: JsonObject;
  metric_points?: Record<string, [number, number][]>;
  library_input?: boolean;
  metrics: JsonObject;
  features: { name: string; type?: string }[];
  steps: { op: string; columns: string[]; value?: string; enabled?: boolean }[];
  label?: string;
  weight?: string;
  preprocessing?: JsonObject;
  tuning?: SearchResult;
  predictions: Observation[];
}
export const analysisPath = (id: string) => "models/" + encodeURIComponent(id);
const datasetKey = (row: Observation) => row.dataset_revision ?? (row.example ? "example" : "run-" + row.run_id);
function observationLabel(row: Observation, locale: string) {
  return new Date(row.created_at).toLocaleString(locale) + " · " + row.run_id.slice(0, 8) + " #" + row.number;
}
function datasetLabel(row: Observation) {
  return row.dataset_name ?? row.run_id.slice(0, 8);
}
export function FeatureReport({ data, output }: { data: ModelAnalysis; output?: string[] }) {
  const { t } = useStudioText();
  return (
    <div className="module-grid">
      <div className="dashboard-panel">
        <h2>
          {t("Ordered features")} · {data.features.length}
        </h2>
        {data.features.length ? (
          <table className="record-table">
            <thead>
              <tr>
                <th>#</th>
                <th>{t("Column")}</th>
                <th>{t("Type")}</th>
              </tr>
            </thead>
            <tbody>
              {data.features.map((f, i) => (
                <tr key={f.name}>
                  <td>{i + 1}</td>
                  <td>
                    <code>{f.name}</code>
                  </td>
                  <td>{f.type || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p>{t("Unrecorded")}</p>
        )}
        <p>
          {t("Label")} · {data.label ?? "—"}　{t("Sample weight")} · {data.weight ?? "—"}
        </p>
      </div>
      <div className="dashboard-panel">
        <h2>{t("Preprocessing")}</h2>
        {data.steps.length ? (
          <ol className="ds-pipeline">
            {data.steps.map((s, i) => (
              <li key={i}>
                <strong>{s.op}</strong> {s.columns.join(", ")} {s.value}
              </li>
            ))}
          </ol>
        ) : (
          <p>{t("No recorded transformations.")}</p>
        )}
        {!!output?.length && (
          <p>
            {t("Fitted model columns")} · {output.join(", ")}
          </p>
        )}
        {data.preprocessing && (
          <details>
            <summary>{t("Preprocessing")}</summary>
            <pre>{JSON.stringify(data.preprocessing, null, 2)}</pre>
          </details>
        )}
      </div>
    </div>
  );
}

export function PredictionLineage({ rows }: { rows: Observation[] }) {
  const { t, locale } = useStudioText();
  const nav = useContext(WorkspaceState);
  return (
    <div className="dashboard-panel">
      <h2>
        {t("Prediction runs")} · {rows.length}
      </h2>
      {!rows.length ? (
        <p className="muted">{t("No related runs.")}</p>
      ) : (
        <div className="table-scroll">
          <table className="record-table">
            <thead>
              <tr>
                <th>{t("Run")}</th>
                <th>{t("Dataset")}</th>
                <th>{t("Status")}</th>
                <th>{t("Rows")}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id}>
                  <td>
                    <button className="text-button" onClick={() => nav?.navigate("predictions", { run: r.run_id })}>
                      {observationLabel(r, locale)}
                    </button>
                  </td>
                  <td>{datasetLabel(r)}</td>
                  <td>{t(r.state.replaceAll("_", " "))}</td>
                  <td>{r.rows?.toLocaleString(locale) ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export function ModelEvaluation({ token, data }: { token: string; data: ModelAnalysis }) {
  const { t, locale } = useStudioText();
  const nav = useContext(WorkspaceState);
  const [chosen, choose] = useRouteField<string>("evaluation", "");
  const rows = data.predictions.filter((r) => r.has_evaluation);
  const datasets = new Map(rows.map((row) => [datasetKey(row), datasetLabel(row)]));
  const current = rows.find((r) => r.id === chosen) ?? rows[0];
  const matching = current ? rows.filter((r) => datasetKey(r) === datasetKey(current)) : [];
  const { data: result, error } = useReport<Evaluation>(
    token,
    current ? analysisPath(data.attempt_id) + "/evaluations/" + encodeURIComponent(current.id) : "",
  );
  const times = [...matching].reverse().filter((row) => row.seconds != null && row.throughput != null);
  if (!current)
    return (
      <div className="dashboard-panel">
        <h2>{t("Training metrics")}</h2>
        <MetricHistory metrics={data.metrics} points={data.metric_points} />
        <p className="muted">{t("No confirmed prediction evaluation for this model.")}</p>
      </div>
    );
  return (
    <>
      <div className="actions insight-filters">
        <label>
          {t("Evaluation dataset")}
          <select
            value={datasetKey(current)}
            onChange={(e) => {
              const next = rows.find((r) => datasetKey(r) === e.target.value);
              if (next) choose(next.id);
            }}
          >
            {Array.from(datasets, ([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <label>
          {t("Prediction run")}
          <select value={current.id} onChange={(e) => choose(e.target.value)}>
            {matching.map((row) => (
              <option key={row.id} value={row.id}>
                {observationLabel(row, locale)}
              </option>
            ))}
          </select>
        </label>
        <button onClick={() => nav?.navigate("predictions", { run: current.run_id })}>{t("Open run")}</button>
      </div>
      {error ? (
        <p role="alert">{t(error)}</p>
      ) : result ? (
        <EvaluationCharts result={result} />
      ) : (
        <p role="status">{t("Loading…")}</p>
      )}
      {times.length > 1 && (
        <div className="insight-grid">
          {(["seconds", "throughput"] as const).map((key, i) => {
            const title = t(i ? "Rows / second" : "Seconds");
            return (
              <Plot
                key={key}
                type="line"
                title={title}
                labels={times.map((r) => observationLabel(r, locale))}
                series={[{ name: title, data: times.map((r) => r[key] ?? null), tone: i }]}
              />
            );
          })}
        </div>
      )}
    </>
  );
}

const directions: Record<string, number> = {
  AUC: 1,
  KS: 1,
  F1: 1,
  Accuracy: 1,
  Precision: 1,
  Recall: 1,
  "Average precision": 1,
  RMSE: -1,
  MAE: -1,
  "R²": 1,
  AUUC: 1,
  Qini: 1,
};
export function winningIndexes(rows: Observation[], metric: string) {
  const key = rows[0]?.benchmark;
  if (
    !key ||
    !Object.hasOwn(directions, metric) ||
    rows.length < 2 ||
    !rows.every((r) => r.benchmark === key && Number.isFinite(r.metrics?.[metric]))
  )
    return [];
  const scores = rows.map((r) => directions[metric] * r.metrics![metric]);
  const best = Math.max(...scores);
  return scores.flatMap((s, i) => (s === best ? [i] : []));
}

export function ModelComparison({ token, ids, close }: { token: string; ids: string[]; close: () => void }) {
  const { t, locale } = useStudioText();
  // Fixed hook count across a two-to-four model selection.
  const reports = [
    useReport<ModelAnalysis>(token, analysisPath(ids[0])),
    useReport<ModelAnalysis>(token, analysisPath(ids[1])),
    useReport<ModelAnalysis>(token, ids[2] ? analysisPath(ids[2]) : ""),
    useReport<ModelAnalysis>(token, ids[3] ? analysisPath(ids[3]) : ""),
  ].slice(0, ids.length);
  const [selected, setSelected] = useState<Record<string, string>>({});
  const [metric, setMetric] = useState("");
  const models = reports.flatMap((r) => (r.data ? [r.data] : []));
  const runs = models.map((model) => model.predictions.filter((p) => p.has_evaluation && p.metrics));
  const common = runs[0]?.find(
    (r) => r.benchmark && runs.every((group) => group.some((row) => row.benchmark === r.benchmark)),
  )?.benchmark;
  const chosen = runs.map(
    (rows, i) =>
      rows.find((row) => row.id === selected[ids[i]]) ??
      (common ? rows.find((row) => row.benchmark === common) : undefined) ??
      rows[0],
  );
  const keys = [...new Set(chosen.flatMap((row) => Object.keys(row?.metrics ?? {})))];
  const names = models.map((m) => algorithmName(m.algorithm) + " · " + m.bundle_id.slice(0, 8));
  const comparable =
    chosen.every(Boolean) && !!chosen[0]?.benchmark && chosen.every((r) => r.benchmark === chosen[0].benchmark);
  const available = keys.filter((k) => chosen.every((row) => Number.isFinite(row?.metrics?.[k])));
  const plotted = available.includes(metric) ? metric : available[0];
  const error = reports.find((r) => r.error)?.error;
  const trainingKeys = [
    ...new Set(
      models.flatMap((model) => Object.keys(model.metrics).filter((key) => typeof model.metrics[key] === "number")),
    ),
  ];
  return (
    <section className="comparison-board">
      <header className="section-heading">
        <h2>{t("Model comparison")}</h2>
        <button onClick={close}>{t("Close comparison")}</button>
      </header>
      {error ? (
        <p role="alert">{t(error)}</p>
      ) : models.length !== ids.length ? (
        <p role="status">{t("Loading…")}</p>
      ) : (
        <>
          {!comparable && <p className="muted">{t("Evaluation inputs or objectives differ. Ranking is disabled.")}</p>}
          <div className="table-scroll">
            <table className="record-table">
              <thead>
                <tr>
                  <th>{t("Model")}</th>
                  {names.map((name, i) => (
                    <th key={ids[i]}>{name}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th>{t("Features")}</th>
                  {models.map((model) => (
                    <td key={model.attempt_id}>{model.features?.length ?? "—"}</td>
                  ))}
                </tr>
                <tr>
                  <th>{t("Duration")}</th>
                  {models.map((model) => (
                    <td key={model.attempt_id}>
                      {model.duration != null
                        ? model.duration.toLocaleString(locale, { maximumFractionDigits: 2 }) + " s"
                        : "—"}
                    </td>
                  ))}
                </tr>
                <tr>
                  <th>{t("Evaluation dataset")}</th>
                  {runs.map((rows, i) => (
                    <td key={ids[i]}>
                      {rows.length ? (
                        <select
                          aria-label={t("Evaluation dataset") + " · " + names[i]}
                          value={chosen[i].id}
                          onChange={(e) => setSelected({ ...selected, [ids[i]]: e.target.value })}
                        >
                          {rows.map((row) => (
                            <option key={row.id} value={row.id}>
                              {datasetLabel(row)} · {observationLabel(row, locale)}
                            </option>
                          ))}
                        </select>
                      ) : (
                        "—"
                      )}
                    </td>
                  ))}
                </tr>
                {keys.map((key) => {
                  const best = comparable ? winningIndexes(chosen, key) : [];
                  return (
                    <tr key={key}>
                      <th>{t(key)}</th>
                      {chosen.map((row, i) => (
                        <td key={ids[i]} className={best.includes(i) ? "best-score" : ""}>
                          {row?.metrics?.[key] != null ? <MetricNumber name={key} value={row.metrics[key]} /> : "—"}{" "}
                          {best.includes(i) && <strong>{t("Best")}</strong>}
                        </td>
                      ))}
                    </tr>
                  );
                })}
                <tr>
                  <th colSpan={models.length + 1}>{t("Training metrics")}</th>
                </tr>
                {trainingKeys.map((k) => (
                  <tr key={k}>
                    <th>{k}</th>
                    {models.map((m) => (
                      <td key={m.attempt_id}>
                        {typeof m.metrics[k] === "number"
                          ? <MetricNumber name={k} value={Number(m.metrics[k])} />
                          : "—"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {comparable && plotted && (
            <>
              <label>
                {t("Metric")}
                <select value={plotted} onChange={(e) => setMetric(e.target.value)}>
                  {available.map((key) => (
                    <option key={key} value={key}>
                      {t(key)}
                    </option>
                  ))}
                </select>
              </label>
              <Plot
                title={t(plotted)}
                type="bar"
                horizontal
                labels={names}
                series={[{ name: t(plotted), data: chosen.map((r) => r.metrics![plotted]) }]}
              />
            </>
          )}
        </>
      )}
    </section>
  );
}
