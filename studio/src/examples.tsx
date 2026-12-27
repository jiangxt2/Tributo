import { useEffect, useState, type ReactNode } from "react";
import { findNodeAtLocation, parseTree } from "jsonc-parser";
import { api } from "./api";
import { MetricNumber, TrialPlots } from "./analytics";
import type { Algorithm, JsonObject } from "./api";
import { useStudioText } from "./preferences";
import { AlgorithmIcon, algorithmName } from "./workbench";
import { useTabState } from "./workspaceState";
import { DatasetLocation } from "./datasetLocation";

export interface Example {
  config: JsonObject;
  inputs: JsonObject;
  grid: [string, number[]];
}

export interface BuiltinDataset {
  name: string;
  ready: boolean;
  location?: string | null;
  features: string[];
  preview: Record<string, number>[];
  algorithms: string[];
}

export function builtinId(item: BuiltinDataset) {
  return "builtin-" + item.name.toLowerCase().replaceAll(" ", "-");
}

export function useBuiltinDatasets(token: string, enabled: boolean, generation: number) {
  const [items, setItems] = useState<BuiltinDataset[]>();
  const [error, setError] = useState("");
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    api<BuiltinDataset[]>(token, "/examples", { signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) {
          setItems(data);
          setError("");
        }
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [token, enabled, generation]);
  return { items: enabled ? items : undefined, error: enabled ? error : "" };
}

export function builtinSource(item: BuiltinDataset) {
  return item.name === "Criteo Uplift" ? "Criteo" : "UCI";
}

export const simulatedUplift = "Covertype uses simulated treatment and outcomes for X-Learner.";
const fullCommand = "uv run --project server --locked --extra full tributo-server studio --studio-dist studio/dist";

export function DependencyStatus({ missing }: { missing?: string[] | null }) {
  const { t } = useStudioText();
  const [feedback, setFeedback] = useState("");
  if (!missing) return null;
  if (!missing.length) return <small className="deps-ready">{t("Local dependencies ready")}</small>;
  return (
    <div className="deps-notice">
      <strong>{t("Local dependencies required")}</strong>
      <code>{missing.join(", ")}</code>
      <p>{t("Studio does not support installing packages with pip from the browser.")}</p>
      <p>{t("After jobs finish, stop Studio and run this command from the repository root to enable all nine examples. Keep your existing port and data directory options.")}</p>
      <div>
        <code>{fullCommand}</code>
        <button type="button" onClick={async () => {
          try {
            await navigator.clipboard.writeText(fullCommand);
            setFeedback("Copied");
          } catch {
            setFeedback("Copy failed");
          }
        }}>{t("Copy command")}</button>
        {feedback && <small role="status">{t(feedback)}</small>}
      </div>
    </div>
  );
}

export function BuiltinTraining({
  token,
  dataset,
  available,
  busy,
  launch,
  back,
}: {
  token: string;
  dataset: string;
  available: Algorithm[];
  busy: boolean;
  launch: (algorithm: string) => void;
  back: () => void;
}) {
  const { t } = useStudioText();
  const { items, error } = useBuiltinDatasets(token, true, 0);
  const [choice, choose] = useTabState("training.algorithm." + dataset, "");
  const item = items?.find((row) => builtinId(row) === dataset);
  const algorithms = item?.algorithms.filter((name) => available.some(a => a.name === name)) ?? [];
  const algorithm = algorithms.includes(choice) ? choice : algorithms[0];
  const missing = available.find(a => a.name === algorithm)?.missing_dependencies;
  return (
    <article className="platform">
      <header className="section-heading page-heading">
        <h1>{t("Create training run")}</h1>
      </header>
      <section className="dashboard-panel ds-example">
        <h2>{t("Training input")}</h2>
        {item ? (
          <>
            <div className="ds-name">
              <strong>{item.name}</strong>
              <span className="ds-origin builtin">{t("Built-in")}</span>
            </div>
            <p className="muted">
              100,000 {t("Training rows")} · {t(item.ready ? "Local" : "Download on demand")}
            </p>
            {algorithms.length ? (
              <label>
                {t("Algorithm")}
                <select value={algorithm} disabled={busy} onChange={(event) => choose(event.target.value)}>
                  {algorithms.map((name) => (
                    <option key={name} value={name}>
                      {algorithmName(name)}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <p role="status">{t("No algorithms available.")}</p>
            )}
            <DependencyStatus key={algorithm} missing={missing} />
            {algorithm === "x_learner" && item.name === "Covertype" && <small>{t(simulatedUplift)}</small>}
            {!item.ready && item.name === "Criteo Uplift" && (
              <small>CC BY-NC-SA 4.0 · {t("Non-commercial only")}</small>
            )}
          </>
        ) : error || items ? (
          <p role="alert">{t(error || "Dataset unavailable.")}</p>
        ) : (
          <p role="status">{t("Loading…")}</p>
        )}
      </section>
      <footer className="section-heading wizard-footer">
        <button onClick={back}>{t("Back to datasets")}</button>
        <button className="primary" disabled={busy || !algorithm || !!missing?.length} onClick={() => launch(algorithm)}>
          {t("Next")} · {t("Review")}
        </button>
      </footer>
    </article>
  );
}

export function BuiltinDetails({ item, children }: { item: BuiltinDataset; children: ReactNode }) {
  const { t } = useStudioText();
  const uplift = item.name === "Criteo Uplift";
  return (
    <>
      <header className="section-heading">
        <div className="ds-name">
          <h2>{item.name}</h2>
          <span className="ds-origin builtin">{t("Built-in")}</span>
        </div>
        {children}
      </header>
      <p>
        {builtinSource(item)} · {t(uplift ? "Ad exposure and visits" : "Forest cover and elevation")} ·{" "}
        {item.features.length} {t("Features")}
      </p>
      <dl className="ds-locations">
        <dt>{t("Location")}</dt>
        <dd><DatasetLocation value={item.location} />{!item.ready && <small>{t("Download on demand")}</small>}</dd>
      </dl>
      <dl className="metric-strip">
        {[
          ["Train", "100,000"],
          ["Validation", "20,000"],
          ["Inference", "100,000"],
        ].map(([key, n]) => (
          <div key={key}>
            <dt>{t(key)}</dt>
            <dd>{n}</dd>
          </div>
        ))}
      </dl>
      <section className="dashboard-panel ds-example">
        <h3>{t("Algorithms")}</h3>
        {!uplift && item.algorithms.includes("x_learner") && <p>{t(simulatedUplift)}</p>}
        <div className="ds-supported">
          {item.algorithms.map((name) => (
            <span key={name}>
              <AlgorithmIcon name={name} />
              {algorithmName(name)}
            </span>
          ))}
        </div>
        <small>
          {uplift ? (
            <>
              <a href="https://huggingface.co/datasets/criteo/criteo-uplift" target="_blank" rel="noreferrer">
                Diemert et al. · Criteo
              </a>{" "}
              · CC BY-NC-SA 4.0 · {t("Non-commercial only")}
            </>
          ) : (
            <>
              <a href="https://doi.org/10.24432/C50K5N" target="_blank" rel="noreferrer">
                Blackard · UCI
              </a>{" "}
              · CC BY 4.0
            </>
          )}
        </small>
      </section>
      <section className="dashboard-panel ds-example">
        <h3>{t("Fields and sample rows")}</h3>
        <p className="muted">{item.features.join(", ")}</p>
        {item.preview.length > 0 ? (
          <div className="table-scroll ds-sample">
            <table className="record-table">
              <thead>
                <tr>
                  {Object.keys(item.preview[0]).map((field) => (
                    <th key={field}>{field}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {item.preview.map((row) => (
                  <tr key={row.row_id}>
                    {Object.keys(item.preview[0]).map((field) => (
                      <td key={field}>{Number(row[field].toFixed(3))}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p>{t("Preview available after download.")}</p>
        )}
      </section>
    </>
  );
}

export interface SearchResult {
  metric: string; mode: string; parameters: Record<string, number>;
  parameters_json?: string;
  best_index?: number | null;
  trials: {
    parameter: number; parameters?: Record<string, number>; parameters_json?: string;
    status?: string; score: number | null;
  }[];
}

function parameterText(raw: string, key: string) {
  const tree = parseTree(raw);
  const node = tree && findNodeAtLocation(tree, [key]);
  return node ? raw.slice(node.offset, node.offset + node.length) : "—";
}

export function TrialResults({ result }: { result: SearchResult }) {
  const { t } = useStudioText();
  const keys = Object.keys(result.parameters);
  const path = keys[0] ?? "—";
  const bestJson = result.parameters_json ?? JSON.stringify(result.parameters);
  const ranked = [...result.trials].sort((a, b) =>
    a.score == null ? 1 : b.score == null ? -1 : (a.score - b.score) * (result.mode === "min" ? 1 : -1));
  const winner = result.best_index === undefined ? ranked[0] : result.trials[result.best_index ?? -1];

  return <section className="dashboard-panel">
    <h3>{t("Hyperparameter tuning")} · {t("Best parameters")}</h3>
    <p><code>{keys.map(key => key + " = " + parameterText(bestJson, key)).join(" · ")}</code></p>
    <p><button onClick={() => void navigator.clipboard.writeText(bestJson)}>{t("Copy best parameters")}</button></p>
    <TrialPlots result={result} />
    <table className="record-table"><thead><tr><th>{t("Rank")}</th><th>{keys.length > 1 ? t("Parameters") : path}</th><th>{result.metric} {result.mode === "min" ? "↓" : "↑"}</th></tr></thead>
      <tbody>{ranked.map((trial, i) => {
        const raw = trial.parameters_json ?? JSON.stringify(trial.parameters ?? { [path]: trial.parameter });
        return <tr key={i}>
          <td>{trial.score == null ? "—" : i + 1}</td>
          <td>{keys.length > 1 ? raw : parameterText(raw, path)}
            {trial.score != null && trial === winner && " ✓"}
            {trial.status === "ineligible" && " · " + t("Ineligible")}</td>
          <td>{trial.score == null ? "—" : <MetricNumber name={result.metric} value={trial.score} />}</td>
        </tr>;
      })}</tbody></table>
  </section>;
}
