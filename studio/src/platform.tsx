import { DatasetSelect, DatasetTraining, useLibrary, type LibraryDataset } from "./datasetLibrary";
import { WorkspaceState, submissionKey, useRouteField, useTabState, writeTab } from "./workspaceState";
import { DraftPicker, saveDraft } from "./drafts";
import { LogLevel, RunningTasks } from "./monitoring";
import { ServingPanel } from "./serving";
import { JobLogs, RunHeading, RunFacts, activeState, elapsed } from "./runConsole";
import { lazy, Suspense } from "react";
import { Experiments, SearchSettings, searchBody, type SearchDraft, type SearchConfig } from "./experiments";
import { builtinId, TrialResults, useBuiltinDatasets, type SearchResult } from "./examples";
import { useConnections } from "./connections";
import { ConnectionPicker, type Choice } from "./connectionPicker";
import { PredictionBindings, signatureBindings, TrainingSourceEditor } from "./bindingForms";
import { DatasetLocation } from "./datasetLocation";
import { Dashboard, MetricHistory, MetricNumber, MetricValue, Plot, primaryMetric, useReport } from "./analytics";
import { ExplainPanel, setTreeShap } from "./insights";
import { FeatureReport, ModelComparison, ModelEvaluation, PredictionLineage, analysisPath, type ModelAnalysis } from "./modelAnalytics";
import { AlgorithmIllustration } from "./algorithmIllustration";
import { useAlgorithmGuide } from "./algorithmGuide";
import { useStudioText } from "./preferences";
import { createContext, useContext, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import type { ReactNode } from "react";
import { ExportTools } from "./dataTools";
import { findNodeAtLocation, parseTree } from "jsonc-parser";
import { api, isConfigObject, jsonWithObject, jsonWithObjects, modelDestinationIssue } from "./api";
import type { Json, JsonObject, TrainingSpec } from "./api";
import { AlgorithmIcon, ScientificFigure, WorkspaceTabs, algorithmName } from "./workbench";

interface RecordRevision {
  id: string;
  revision: string;
  name: string;
}
interface Source extends RecordRevision { target: string; dialect?: "doris" | "clickhouse" | null }
interface Column { name: string; type: string; nullable?: boolean | null }
interface Dataset extends RecordRevision {
  source_revision: string;
  table: string;
  columns: string[];
  schema_columns: Column[];
  filters_json: string;
}
type TargetKind = "local" | "ray_cluster";
const runtimeNames: Record<TargetKind, string> = { local: "Local", ray_cluster: "Ray Cluster" };
interface Profile extends Source {
  instance: string; environment: string; kind?: TargetKind; prediction_available?: boolean; prediction_storage?: "shared" | "s3" | null; doris_outputs?: string[];
}
export const RuntimeContext = createContext<{ defaultId?: string | null; generation: number }>({ generation: 0 });

function useTaskProfiles(token: string, prediction = false) {
  const { defaultId, generation } = useContext(RuntimeContext);
  const profiles = usePlatformList<Profile[]>(token, "profiles", generation);
  const items = prediction ? profiles.items?.filter((item) => item.prediction_available !== false) : profiles.items;
  const preferred = items?.find((item) => defaultId && item.id === defaultId)
    ?? items?.find((item) => item.kind === "local");
  return { ...profiles, items, preferred };
}

interface Targets { sources: string[]; clusters: string[]; runtime_kinds?: Record<string, TargetKind> }
interface RuntimeResult {
  resources: "unknown" | "sufficient_capacity" | "insufficient_capacity";
  evidence: { read: boolean; reason: string; observed_at: string; packages: Record<string, string[]>; algorithm_dependency: string };
}

function save<T>(token: string, path: string, body: string, replacement = "") {
  return api<T>(token, `/platform/${path}${replacement ? `/${replacement}` : ""}`, {
    method: replacement ? "PUT" : "POST", body,
  });
}

export function usePlatformList<T>(token: string, name: string, generation = 0, poll?: (data: T) => boolean) {
  const [snapshot, setSnapshot] = useState<{ name: string; data: T }>();
  const [failure, setFailure] = useState<{ name: string; error: string }>();
  useEffect(() => {
    if (!name) return;
    const controller = new AbortController();
    let timer: number | undefined;
    async function load() {
      let continuePolling = Boolean(poll);
      try {
        const data = await api<T>(token, `/platform/${name}`, { signal: controller.signal });
        if (controller.signal.aborted) return;
        setSnapshot({ name, data });
        setFailure(undefined);
        continuePolling = poll?.(data) ?? false;
      } catch (failure) {
        if (controller.signal.aborted) return;
        setFailure({ name, error: (failure as Error).message });
      }
      if (continuePolling) timer = window.setTimeout(() => void load(), 4000);
    }
    void load();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [token, name, generation, poll]);
  return { items: snapshot?.name === name ? snapshot.data : undefined, error: failure?.name === name ? failure.error : "" };
}

function useAction() {
  const { t } = useStudioText();
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [pending, setPending] = useState(false);
  async function run(action: () => Promise<string>) {
    setPending(true);
    setStatus("");
    setError("");
    try {
      setStatus(await action());
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setPending(false);
    }
  }
  function clear() {
    setStatus("");
    setError("");
  }
  return { run, pending, clear, feedback: <>
    {status && <p role="status">{t(status)}</p>}
    {error && <p role="alert">{t(error)}</p>}
  </> };
}

function Options({ values }: { values: readonly (string | [string, string])[] }) {
  return <>{values.map((item) => {
    const [value, label] = typeof item === "string" ? [item, item] : item;
    return <option key={value} value={value}>{label}</option>;
  })}</>;
}

function Selector({ label, displayLabel, values, value, update, optional = false }: {
  label: string; displayLabel?: string; values: readonly (string | [string, string])[];
  value?: string; update?: (value: string) => void; optional?: boolean;
}) {
  const { t } = useStudioText();
  return <label>{displayLabel ?? t(label)}
    <select name={label} required={!optional} value={value} defaultValue={value === undefined ? "" : undefined}
      onChange={update ? (event) => update(event.target.value) : undefined}>
      <option value="">{t("Select…")}</option>
      <Options values={values} />
    </select>
  </label>;
}

const datasetTabs = ["Schema", "Filters", "Revisions", "Related runs"] as const;

function filterSummaries(raw: string) {
  const tree = parseTree(raw);
  const steps = tree && findNodeAtLocation(tree, ["steps"]);
  const operators: Record<string, string> = { lt: "<", lte: "≤", gt: ">", gte: "≥" };
  return (steps?.children ?? []).flatMap((step) => {
    const type = findNodeAtLocation(step, ["type"])?.value;
    const column = findNodeAtLocation(step, ["column"])?.value;
    if (typeof type !== "string" || typeof column !== "string") return [];
    const op = type === "filter_eq" ? "=" : type === "filter_not_eq" ? "≠" : type === "filter_comparison"
      ? operators[findNodeAtLocation(step, ["operator"])?.value ?? ""] : undefined;
    const value = findNodeAtLocation(step, ["value", "value"]) ?? findNodeAtLocation(step, ["value"]);
    return [op && value ? `${column} ${op} ${raw.slice(value.offset, value.offset + value.length)}` :
      `${column} · ${type.replaceAll("_", " ")}`];
  });
}

function DatasetEditor({ token, sources, datasets, onSave, train, revision, select, openRun, predict, runtime }: {
  token: string; sources: Source[]; datasets: Dataset[]; onSave: () => void;
  train?: (revision: string) => void;
  revision: string; select: (revision: string) => void; openRun?: (id: string) => void;
  predict?: (revision: string) => void;
  runtime?: string;
}) {
  const { t } = useStudioText();
  const [section, setSection] = useState<typeof datasetTabs[number]>("Schema");
  const [mode, setMode] = useState<"view" | "create" | "edit">("view");
  const [savedRevision, setSavedRevision] = useState("");
  const [query, setQuery] = useState("");
  const [datasetQuery, setDatasetQuery] = useState("");
  const [evidence, setEvidence] = useState<{ key: string; result: RuntimeResult }>();
  const readCheck = useAction();
  const request = useRef<AbortController | null>(null);
  const selected = usePlatformList<Dataset>(token, revision ? `datasets/${encodeURIComponent(revision)}` : "");
  const current = selected.items ?? datasets.find((item) => item.revision === revision);
  const history = usePlatformList<string[]>(token, current ? `datasets/${encodeURIComponent(current.revision)}/revisions` : "");
  const related = usePlatformList<RunSummary[]>(token, current && openRun && section === "Related runs"
    ? `runs?dataset_revision=${encodeURIComponent(current.revision)}` : "");
  const source = sources.find(({ revision: sourceRevision }) => sourceRevision === current?.source_revision);
  const targetProfile = usePlatformList<Profile>(token, current && runtime ? `profiles/${encodeURIComponent(runtime)}` : "");
  const columns: Column[] = current?.schema_columns?.length ? current.schema_columns :
    current?.columns.map((name) => ({ name, type: "" })) ?? [];
  const filters = filterSummaries(current?.filters_json ?? "");
  const visible = columns.filter(({ name }) => name.toLowerCase().includes(query.trim().toLowerCase()));
  const revisionIds = history.items ?? (revision ? [revision] : []);
  const evidenceKey = `${revision}/${runtime ?? ""}`;
  const currentEvidence = evidence?.key === evidenceKey ? evidence.result : undefined;
  useEffect(() => () => request.current?.abort(), [evidenceKey]);
  useEffect(() => { setMode("view"); }, [revision]);

  function checkDataAccess() {
    if (!revision || !runtime) return;
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    void readCheck.run(async () => {
      const result = await api<RuntimeResult>(token, `/platform/profiles/${encodeURIComponent(runtime)}/check`, {
        method: "POST", signal: controller.signal, body: JSON.stringify({
          dataset_revision: revision, workers: 1, cpus_per_worker: 1,
        }),
      }).catch((error) => {
        if (!controller.signal.aborted) throw error;
        return undefined;
      });
      if (result && !controller.signal.aborted) setEvidence({ key: evidenceKey, result });
      return "";
    });
  }

  function choose(next: string) {
    setMode("view");
    setSection("Schema");
    setQuery("");
    select(next);
  }
  if (mode !== "view" || (!revision && !datasets.length)) {
    const original = mode === "edit" ? current : undefined;
    return <section>
      <header className="section-heading">
        <h1>{t(original ? "Edit dataset" : "Create dataset")}</h1>
        {datasets.length > 0 && <button onClick={() => setMode("view")}>{t("Back to datasets")}</button>}
      </header>
      <DatasetForm key={original?.revision ?? "new"} token={token} sources={sources} current={original}
        onSave={(saved) => { setSavedRevision(saved.revision); onSave(); choose(saved.revision); }} />
    </section>;
  }
  if (!revision) return <section>
    <div className="dataset-toolbar">
      <label className="compact-search">{t("Search datasets")}
        <input type="search" value={datasetQuery} onChange={(event) => setDatasetQuery(event.target.value)} />
      </label>
      <button className="primary" onClick={() => setMode("create")}>{t("Create dataset")}</button>
    </div>
    <div className="table-scroll"><table className="record-table"><thead><tr>
      <th scope="col">{t("Dataset name")}</th><th scope="col">{t("Source table")}</th><th scope="col">{t("Columns")}</th>
    </tr></thead><tbody>{datasets.filter(({ name, table }) =>
      `${name} ${table}`.toLocaleLowerCase().includes(datasetQuery.trim().toLocaleLowerCase())).map((dataset) => <tr key={dataset.id}>
      <td><button onClick={() => choose(dataset.revision)}>{dataset.name}</button></td>
      <td><code>{dataset.table}</code></td><td>{dataset.columns.length}</td>
    </tr>)}</tbody></table></div>
  </section>;
  if (!current) return <section>
    <button onClick={() => choose("")}>{t("Back to datasets")}</button>
    {selected.error ? <p role="alert">{t(selected.error)}</p> : <p role="status">{t("Loading dataset revision…")}</p>}
    {savedRevision === revision && <p role="status">{t("Dataset revision saved.")}</p>}
  </section>;
  return <section>
    <button className="text-button" onClick={() => choose("")}>{t("Back to datasets")}</button>
    <header className="section-heading page-heading">
      <div>
        <h1>{current.name}</h1>
        <p className="muted">{source?.dialect ? (source.dialect === "doris" ? "Apache Doris" : "ClickHouse")
          : (source?.name ?? current.source_revision)} / <code>{current.table}</code></p>
      </div>
      <div className="actions">
        <Selector label="Revision" value={revision} update={(value) => { if (value) choose(value); }}
          values={revisionIds.map((id) => [id, `${t("Revision")} ${id.slice(0, 8)}`])} />
        <button onClick={() => setMode("edit")}>{t("Edit dataset")}</button>
        {predict && <button onClick={() => predict(current.revision)}>{t("Create prediction binding")}</button>}
        {train && <button className="primary" onClick={() => train(current.revision)}>{t("Train with this dataset")}</button>}
      </div>
    </header>
    {savedRevision === revision && <p role="status">{t("Dataset revision saved.")}</p>}
    <WorkspaceTabs label="Dataset details" tabs={datasetTabs} value={section} change={setSection} />
    <div className="detail-grid">
      <div role="tabpanel" aria-label={t(section)}>
        {section === "Schema" && <>
          <div className="section-heading">
            <h2>{t("Columns")} <span className="muted">{columns.length}</span></h2>
            <input className="compact-search" type="search" aria-label={t("Search columns")} value={query}
              onChange={(event) => setQuery(event.target.value)} />
          </div>
          <div className="table-scroll"><table className="record-table">
            <thead><tr><th scope="col">{t("Column name")}</th><th scope="col">{t("Column type")}</th>
              <th scope="col">{t("Nullable")}</th></tr></thead>
            <tbody>{visible.map(({ name, type, nullable }) => <tr key={name}>
              <td><code>{name}</code></td><td><code>{type || "—"}</code></td>
              <td>{nullable == null ? "—" : t(nullable ? "Yes" : "No")}</td>
            </tr>)}</tbody>
          </table></div>
          {!visible.length && <p>{t("No matching columns.")}</p>}
          {filters.length > 0 && <div className="active-filters">
            <strong>{t("Active filters")}</strong>
            {filters.map((filter, index) => <code key={index}>{filter}</code>)}
          </div>}
        </>}
        {section === "Filters" && <pre>{current.filters_json ?? "—"}</pre>}
        {section === "Revisions" && <>
          {history.error && <p role="alert">{t(history.error)}</p>}
          <ul className="object-list">{revisionIds.map((id) => <li key={id}>
            <button aria-current={id === revision ? "true" : undefined} onClick={() => {
              setQuery("");
              select(id);
            }}><code>{id}</code></button>
            {datasets.some((dataset) => dataset.revision === id) && <span>{t("Current revision")}</span>}
          </li>)}</ul>
        </>}
        {section === "Related runs" && <>
          {!openRun && <p>{t("Training submission is unavailable for this connection.")}</p>}
          {related.error && <p role="alert">{t(related.error)}</p>}
          {openRun && !related.items && !related.error && <p role="status">{t("Loading training runs…")}</p>}
          {related.items?.length === 0 && <p>{t("No training runs yet.")}</p>}
          {!!related.items?.length && openRun && <RunTable runs={related.items} open={openRun} />}
        </>}
      </div>
      <aside className="summary-panel">
        <h2>{t("Data access")}</h2>
        <ScientificFigure kind="flow" compact />
        <p className="muted">{source?.name ?? "—"} → {targetProfile.items?.name ?? "—"}</p>
        <dl>
          <div><dt>{t("Revision")}</dt><dd><code>{current.revision.slice(0, 8)}</code></dd></div>
          <div><dt>{t("Metadata")}</dt><dd>{t(selected.items ? "Verified" : selected.error ? "Unavailable" : "Unchecked")}</dd></div>
          <div><dt>{t("Worker read")}</dt><dd>{t(currentEvidence ? currentEvidence.evidence.read ? "Verified" : "Unverified" : "Unchecked")}</dd></div>
        </dl>
        {runtime && <button disabled={readCheck.pending} onClick={checkDataAccess}>{t("Check Worker read")}</button>}
        {readCheck.feedback}
        {currentEvidence && <p className="muted">{t(currentEvidence.evidence.reason)}</p>}
        {selected.error && <p role="alert">{t(selected.error)}</p>}
        <h3>{t("Live reference")}</h3>
        <p className="muted">{t("The revision fixes the query. Source rows may change.")}</p>
        <button className="text-button" onClick={() => setSection("Revisions")}>{t("View revisions")}</button>
      </aside>
    </div>
  </section>;
}

function DatasetForm({ token, sources, current, onSave }: {
  token: string; sources: Source[]; current?: Dataset; onSave: (dataset: Dataset) => void;
}) {
  const { t } = useStudioText();
  const [source, setSource] = useState(current?.source_revision ?? "");
  const [table, setTable] = useState(current?.table ?? "");
  const [tablePrefix, setTablePrefix] = useState("");
  const [columnPrefix, setColumnPrefix] = useState("");
  const [projection, setProjection] = useState<string[]>(current?.columns ?? []);
  const base = `sources/${source}/tables`;
  const tables = usePlatformList<string[]>(token, source ? `${base}?prefix=${encodeURIComponent(tablePrefix)}` : "");
  const columns = usePlatformList<Column[]>(token, table
    ? `${base}/${encodeURIComponent(table)}/columns?prefix=${encodeURIComponent(columnPrefix)}` : "");

  function selectTable(value: string) {
    setTable(value);
    setProjection([]);
    setColumnPrefix("");
  }
  const action = useAction();

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    void action.run(async () => {
      if (!projection.length) throw new Error("Choose at least one column.");
      const filters = String(fields.get("Filters"));
      if (!isConfigObject(filters)) throw new Error("Enter a valid JSON filter object.");
      const saved = await save<Dataset>(token, "datasets", jsonWithObject({
        name: String(fields.get("Dataset name")), source_revision: source, table, columns: projection,
      }, "filters", filters), current?.id);
      onSave(saved);
      return "Dataset revision saved.";
    });
  }

  const choices = sources.map(({ revision, name }): [string, string] => [revision, name]);
  if (current && !choices.some(([id]) => id === current.source_revision)) {
    choices.push([current.source_revision, "Pinned connection revision"]);
  }
  return <form onSubmit={submit}>
    <fieldset disabled={action.pending}>
      <label>{t("Dataset name")}<input required name="Dataset name" maxLength={128} defaultValue={current?.name} /></label>
      <Selector label="Connection" values={choices} value={source}
        update={(value) => { setSource(value); setTablePrefix(""); selectTable(""); }} />
      {source && <label>{t("Table name prefix")}
        <input value={tablePrefix} maxLength={128} onChange={(event) => setTablePrefix(event.target.value)} />
      </label>}
      <Selector label="Source table" values={[...new Set([...(tables.items ?? []), ...(table ? [table] : [])])]}
        value={table} update={selectTable} />
      {source && tables.error && <p role="alert">{tables.error}</p>}
      {table && <label>{t("Column name prefix")}
        <input value={columnPrefix} maxLength={128} onChange={(event) => setColumnPrefix(event.target.value)} />
      </label>}
      {table && columns.error && <p role="alert">{columns.error}</p>}
      {table && projection.length > 0 && <p>{t("Selected columns:")} {projection.join(", ")}</p>}
      {table && columns.items && <fieldset>
        <legend>{t("Columns")}</legend>
        {columns.items.map((column) => <label key={column.name}>
          <input type="checkbox" name="column" value={column.name} checked={projection.includes(column.name)}
            onChange={(event) => setProjection(event.target.checked
              ? [...projection, column.name] : projection.filter((name) => name !== column.name))} />
          {column.name} · {column.type}
        </label>)}
      </fieldset>}
      <label>{t("Filters")}
        <textarea name="Filters" rows={4} defaultValue={current?.filters_json ?? '{"version":1,"steps":[]}'} />
      </label>
      <button className="primary" disabled={!table || projection.length === 0}>{t("Save dataset revision")}</button>
    </fieldset>
    {action.feedback}
  </form>;
}

export function TaskDatasets({ token, choose }: { token: string; choose?: (revision: string) => void }) {
  const [generation, setGeneration] = useState(0);
  const [revision, setRevision] = useState("");
  const sources = usePlatformList<Source[]>(token, "sources", generation);
  const datasets = usePlatformList<Dataset[]>(token, "datasets", generation);
  if (sources.error || datasets.error) return <p role="alert">{sources.error || datasets.error}</p>;
  if (!sources.items || !datasets.items) return null;
  return <DatasetEditor token={token} sources={sources.items} datasets={datasets.items}
    revision={revision} select={setRevision} train={choose} onSave={() => setGeneration((v) => v + 1)} />;
}

interface RoleDraft {
  revision: string;
  features: string;
  label: string;
  identity: string;
  treatment: string;
}
export type BindingDraft = Record<string, RoleDraft>;
interface SavedBinding {
  revision: string;
  roles: Record<string, { revision: string; features: string[]; label?: string | null; identity?: string | null; treatment?: string | null }>;
}

const EMPTY_ROLE: RoleDraft = { revision: "", features: "", label: "", identity: "", treatment: "" };

function RoleMapping({ role, required, datasets, spec, mapping, update }: {
  required: boolean; spec?: TrainingSpec;
  role: string; datasets: Dataset[]; mapping: RoleDraft;
  update: (mapping: RoleDraft) => void;
}) {
  const { t } = useStudioText();
  const dataset = datasets.find(({ revision }) => revision === mapping.revision);
  const columns = dataset?.columns ?? [];
  const fieldLabel = (field: string) => `${t(role)} ${t(field)}`;
  return <fieldset>
    <legend>{t(role)}</legend>
    <Selector label={`${role} dataset`} displayLabel={fieldLabel("dataset")} values={datasets.map(({ revision, name }) => [revision, name])}
      value={mapping.revision} update={(revision) => update({ ...EMPTY_ROLE, revision })} optional={!required} />
    {dataset && <>
      <label>{t("Ordered features")}
        <input name={`${role} features`} required aria-describedby={`${role}-columns`}
          value={mapping.features} onChange={(event) => update({ ...mapping, features: event.target.value })} />
        <small id={`${role}-columns`}>{t("Comma-separated. Available:")} {columns.join(", ")}</small>
      </label>
      {spec?.labeled && <Selector label={`${role} label`} displayLabel={fieldLabel("label")} values={columns}
        value={mapping.label} update={(label) => update({ ...mapping, label })} />}
      {(!spec || spec.column_mapping === "treatment") && <Selector label={`${role} identity`} displayLabel={fieldLabel("identity")} values={columns}
        value={mapping.identity} update={(identity) => update({ ...mapping, identity })} />}
      {spec?.column_mapping === "treatment" && <Selector label={`${role} treatment`} displayLabel={fieldLabel("treatment")} values={columns}
        value={mapping.treatment} update={(treatment) => update({ ...mapping, treatment })} />}
    </>}
  </fieldset>;
}

function useBindingDatasets(token: string, datasets: Dataset[], mappings: BindingDraft) {
  const [historical, setHistorical] = useState<Dataset[]>([]);
  const [historyError, setHistoryError] = useState("");
  const missing = new Set(Object.values(mappings).map(({ revision }) => revision)
    .filter((revision) => revision && !datasets.some((item) => item.revision === revision)));
  const missingRevisions = [...missing].sort().join(",");

  useEffect(() => {
    setHistorical([]);
    setHistoryError("");
    if (!missingRevisions) return;
    const controller = new AbortController();
    Promise.all(missingRevisions.split(",").map((revision) =>
      api<Dataset>(token, `/platform/datasets/${encodeURIComponent(revision)}`, { signal: controller.signal })
    )).then((items) => { if (!controller.signal.aborted) setHistorical(items); })
      .catch((failure: Error) => { if (!controller.signal.aborted) setHistoryError(failure.message); });
    return () => controller.abort();
  }, [token, missingRevisions]);

  return { choices: [...datasets, ...historical.filter(({ revision }) => missing.has(revision))], historyError };
}

function BindingEditor({ token, workflow, spec, datasets, configuration, mappings, update, historyError, onSavedSelection, initialBinding }: {
  token: string; workflow: string; spec?: TrainingSpec; datasets: Dataset[]; configuration?: string;
  mappings: BindingDraft; update: (mapping: BindingDraft) => void; historyError: string;
  onSavedSelection?: (revision: string) => void;
  initialBinding?: string;
}) {
  const { t } = useStudioText();
  const [selected, setSelected] = useState(initialBinding ?? "");
  const [generation, setGeneration] = useState(0);
  const loadRequest = useRef<AbortController | null>(null);
  const saved = usePlatformList<SavedBinding[]>(token, `bindings?workflow=${encodeURIComponent(workflow)}`, generation);
  const action = useAction();
  const roles = spec?.roles ?? [{ name: "test", required: true }];

  useEffect(() => () => loadRequest.current?.abort(), [token, workflow]);

  function load() {
    onSavedSelection?.("");
    loadRequest.current?.abort();
    const controller = new AbortController();
    loadRequest.current = controller;
    void action.run(async () => {
      const binding = await api<SavedBinding>(token, `/platform/bindings/${encodeURIComponent(selected)}`, {
        signal: controller.signal,
      });
      if (controller.signal.aborted) return "";
      update(Object.fromEntries(Object.entries(binding.roles).map(([role, mapping]) => [role, {
        revision: mapping.revision, features: mapping.features.join(", "),
        label: mapping.label ?? "", identity: mapping.identity ?? "", treatment: mapping.treatment ?? "",
      }])));
      onSavedSelection?.(binding.revision);
      return "Input binding loaded.";
    });
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void action.run(async () => {
      const raw = configuration ?? "{}";
      if (!isConfigObject(raw)) throw new Error("Enter a valid JSON configuration object.");
      const bindings: JsonObject = Object.fromEntries(roles.flatMap(({ name: role }) => {
        const mapping = mappings[role];
        if (!mapping?.revision) return [];
        return [[role, {
          revision: mapping.revision,
          features: mapping.features.split(",").map((value) => value.trim()),
          label: mapping.label || null,
          identity: mapping.identity || null,
          treatment: mapping.treatment || null,
        }]];
      }));
      const binding = await save<SavedBinding>(token, "bindings", jsonWithObject({
        workflow, roles: bindings,
      }, "configuration", raw));
      setSelected(binding.revision);
      onSavedSelection?.(binding.revision);
      setGeneration((value) => value + 1);
      return "Dataset binding saved.";
    });
  }
  return <section>
    <h2>{workflow === "prediction" ? t("Prediction input") : t("Training inputs")}</h2>
    {saved.error && <p role="alert">{saved.error}</p>}
    {historyError && <p role="alert">{historyError}</p>}
    {saved.items && saved.items.length > 0 && <fieldset disabled={action.pending}>
      <Selector label="Saved input binding" values={saved.items.map(({ revision, roles: boundRoles }) => {
        const names = Object.values(boundRoles).map((mapping) =>
          datasets.find((dataset) => dataset.revision === mapping.revision)?.name ?? mapping.revision);
        return [revision, `${names.join(" / ")} · ${revision.slice(0, 8)}`];
      })} value={selected} update={(revision) => { setSelected(revision); onSavedSelection?.(""); }} optional />
      <button type="button" disabled={!selected} onClick={load}>{t("Load input binding")}</button>
    </fieldset>}
    {datasets.length === 0 ? <p>{t("Save a dataset to map its columns.")}</p> : <form onSubmit={submit}>
      <fieldset disabled={action.pending}>
        {roles.map(({ name: role, required }) => <RoleMapping key={role} role={role} required={required} spec={spec} datasets={datasets}
          mapping={mappings[role] ?? EMPTY_ROLE} update={(mapping) => {
            onSavedSelection?.("");
            update({ ...mappings, [role]: mapping });
          }} />)}
        <button className="primary">{t("Save input binding")}</button>
      </fieldset>
    </form>}
    {action.feedback}
  </section>;
}

export interface TrainingSession {
  scope?: string;
  requests: Map<string, string>;
  abort: AbortController;
}

interface TrainingResources { rayOptions?: string; logLevel?: string; workers: string; cpus: string }
export interface TrainingSetup extends TrainingResources {
  search?: SearchDraft;
  profile: string; binding: string; inputMode: "sdk" | "binding" | "dataset";
  datasetInputs?: string; identity?: string; treatment?: string;
  step?: typeof trainingSteps[number];
  explain?: boolean;
  grid?: [string, number[]];
  tune?: boolean;
}

interface GuidedTraining {
  setup?: TrainingSetup;
  parameters: ReactNode;
  chooseAlgorithm: ((datasets: LibraryDataset[]) => ReactNode) | null;
  updateSetup: (setup: TrainingSetup) => void;
  saveDraft: () => void;
  saving?: boolean;
  configurationValidated?: boolean;
}

const trainingSteps = ["Data", "Algorithm", "Runtime", "Review"] as const;

function sdkInputExample(spec: TrainingSpec) {
  const features = ["signal", "secondary"];
  if (spec.column_mapping === "treatment") features.push("row_id", "treatment");
  return JSON.stringify({
    train: {
      ingestion: { engine: "tributo.ray_data", source: { type: "parquet", path: "/path/train.parquet" } },
      features,
      ...(spec.labeled ? { label: "label" } : {}),
    },
  }, null, 2);
}

function sdkInputSummary(inputs: JsonObject, role: string) {
  const input = inputs[role];
  if (!input || typeof input !== "object" || Array.isArray(input)) return undefined;
  if (typeof input.dataset_revision === "string" && input.dataset_revision && Array.isArray(input.features) && input.features.length) {
    return { source: input.dataset_revision, features: input.features.length, label: typeof input.label === "string" ? input.label : undefined };
  }
  if (input.connection && typeof input.connection === "object" && !Array.isArray(input.connection)) {
    const choice = input.connection;
    if (!choice.resource || !choice.revision || !Array.isArray(input.features) || !input.features.length) return undefined;
    return { source: String(choice.resource), features: input.features.length, label: typeof input.label === "string" ? input.label : undefined };
  }
  const ingestion = input.ingestion;
  const features = input.features;
  if (!ingestion || typeof ingestion !== "object" || Array.isArray(ingestion) ||
    !Array.isArray(features) || !features.length || !features.every((item) => typeof item === "string" && item.trim())) {
    return undefined;
  }
  const source = ingestion.source;
  if (!source || typeof source !== "object" || Array.isArray(source)) return undefined;
  if (source.type === "parquet" || source.type === "csv") {
    if (typeof source.path !== "string" || !source.path.trim() || /^(s3|hdfs):\/\/$/.test(source.path)) return undefined;
  }
  if (source.type === "sql" && !source.table && !source.sql) return undefined;
  if (source.type === "iceberg" && (!source.catalog || !source.table)) return undefined;
  return {
    source: source && typeof source === "object" && !Array.isArray(source) && typeof source.type === "string"
      ? source.type : undefined,
    features: features.length,
    label: typeof input.label === "string" ? input.label : undefined,
  };
}

export function TrainingInputs({ token, workflow, spec, configuration, draft, onDraftChange, openRun, session,
  sdkDraft, onSdkDraftChange, guided }: {
  token: string; workflow: string; spec: TrainingSpec; configuration: string;
  draft?: BindingDraft; onDraftChange?: (draft: BindingDraft) => void;
  openRun?: (id: string) => void;
  session?: TrainingSession;
  sdkDraft?: string; onSdkDraftChange?: (draft: string) => void;
  guided?: GuidedTraining;
}) {
  const { t } = useStudioText();
  const datasets = usePlatformList<Dataset[]>(token, "datasets");
  const profiles = useTaskProfiles(token);
  const [profile, setProfile] = useTabState(workflow + ".profile", "");
  const [savedBinding, setSavedBinding] = useTabState(workflow + ".binding", "");
  const [inputMode, setInputMode] = useTabState(workflow + ".mode", draft?.train?.revision ? "binding" : "sdk");
  const [busy, setBusy] = useState(false);
  const [preflightFailed, setPreflightFailed] = useState(false);
  const guide = useAlgorithmGuide(workflow);
  const [localDraft, setLocalDraft] = useState<BindingDraft>({});
  const [localSdkDraft, setLocalSdkDraft] = useState("");
  const [localSession] = useState<TrainingSession>(() => ({ requests: new Map(), abort: new AbortController() }));
  const savedInputs = guided?.setup?.inputMode === "dataset" ? guided.setup.datasetInputs : undefined;
  const pinned = savedInputs && isConfigObject(savedInputs) ?
    Object.values(JSON.parse(savedInputs)).flatMap(item=>item && typeof item==="object" && "dataset_revision" in item &&
      typeof item.dataset_revision==="string" ? [item.dataset_revision] : []) : [];
  const library = useLibrary(token, !!guided && !!session?.scope, pinned);
  const mappings = draft ?? localDraft;
  const { choices, historyError } = useBindingDatasets(token, datasets.items ?? [], mappings);
  const trainRevision = mappings.train?.revision || "";
  const setup = guided?.setup ?? {
    profile, binding: savedBinding,
    inputMode: (library.items.length && !sdkDraft && !trainRevision ? "dataset" : inputMode === "binding" ? "binding" : "sdk") as TrainingSetup["inputMode"],
    workers: String(spec.min_workers), cpus: String(spec.min_cpus),
  };
  const step = guided?.setup?.step ?? "Data";
  const setStep = (step: typeof trainingSteps[number]) => guided?.updateSetup({ ...setup, step });
  const selected = setup.profile ? profiles.items?.find(({ revision }) => revision === setup.profile)
    : setup.grid ? profiles.items?.find((item) => item.kind === "local") : profiles.preferred;
  const sdkInputs = setup.inputMode === "dataset" ? setup.datasetInputs ?? "" : sdkDraft ?? localSdkDraft;
  const setSdkInputs = onSdkDraftChange ?? setLocalSdkDraft;
  const updateSetup = (changes: Partial<TrainingSetup>) => guided?.updateSetup({ ...setup, ...changes });
  const bindingEditor = <BindingEditor key={workflow} token={token} workflow={workflow} spec={spec} datasets={choices}
    configuration={guided ? undefined : configuration} mappings={mappings} update={onDraftChange ?? setLocalDraft}
    initialBinding={guided?.setup?.binding} historyError={historyError}
    onSavedSelection={guided ? (binding) => updateSetup({ binding }) : setSavedBinding} />;
  const error = datasets.error || profiles.error;
  if (error) return <p role="alert">{error}</p>;
  if (!datasets.items || !profiles.items) return <p role="status">{t("Loading training inputs…")}</p>;
  if (guided) {
    const train = choices.find(({ revision }) => revision === trainRevision);
    const stage = trainingSteps.indexOf(step);
    const usesSDKInputs = setup.inputMode !== "binding";
    const inputs: JsonObject = usesSDKInputs && isConfigObject(sdkInputs) ? JSON.parse(sdkInputs) : {};
    const sdkTrain = sdkInputSummary(inputs, "train");
    function describe(source?: string) {
      const row = library.items.find(d => d.revision === source);
      return row ? row.name + " · v" + row.version : source ?? "—";
    }
    const validInput = usesSDKInputs
      ? Object.keys(inputs).every((key) => spec.roles.some(({ name }) => name === key)) &&
        spec.roles.every(({ name, required }) => {
          if (!required && !Object.hasOwn(inputs, name)) return true;
          const input = sdkInputSummary(inputs, name);
          return input && Boolean(input.label) === spec.labeled &&
            (setup.inputMode !== "dataset" || (spec.column_mapping !== "treatment" || !!(setup.identity && setup.treatment && setup.identity !== setup.treatment)));
        })
      : Boolean(setup.binding);
    const featureCount = usesSDKInputs ? sdkTrain?.features :
      mappings.train?.features.split(",").filter((value) => value.trim()).length;
    const workers = Number(setup.workers);
    const cpus = Number(setup.cpus);
    const validRuntime = Boolean(selected) && Number.isInteger(workers) && workers >= spec.min_workers &&
      workers <= spec.max_workers && Number.isFinite(cpus) && cpus >= spec.min_cpus && cpus <= 1024;
    const parsed = isConfigObject(configuration);
    const config: { output?: { bundle_uri?: unknown }; ray?: { storage_path?: unknown } } =
      parsed ? JSON.parse(configuration) : {};
    const destinationIssue = modelDestinationIssue(config.output?.bundle_uri);
    const validConfig = parsed && !destinationIssue && guided.configurationValidated !== false;
    const output = typeof config.output?.bundle_uri === "string" ? config.output.bundle_uri : "—";
    const storage = typeof config.ray?.storage_path === "string" ? config.ray.storage_path : "—";
    const missingPath = (value: string) => !value.trim() || value === "—" || /^(s3|file):\/\/\/?$/.test(value);
    const missingOutput = missingPath(output) || (spec.requires_storage && missingPath(storage));
    return <article className="platform">
      <header className="section-heading page-heading">
        <h1>{t("Create training run")}</h1><button disabled={guided.saving || busy} onClick={guided.saveDraft}>{t("Save draft")}</button>
      </header>
      {setup.grid && <section className="dashboard-panel">
        <strong>{algorithmName(workflow)} · {workflow === "x_learner" ? (sdkTrain?.label === "outcome" ? t("Covertype (simulated uplift)") : "Criteo Uplift") : "Covertype"} · 100,000 {t("Training rows")}</strong>
        <label className="example-tune"><input type="checkbox" disabled={busy} checked={!!setup.tune}
          onChange={(event) => updateSetup({ tune: event.target.checked })} />{t("Hyperparameter tuning")}</label>
        {setup.tune && <p>{t("Grid search")} · <code>{setup.grid[0]} = [{setup.grid[1].join(", ")}]</code> · {t("3 serial trials, then train with the best parameters.")}</p>}
      </section>}
      <ol className="wizard-steps" aria-label={t("Training setup")}>
        {trainingSteps.map((item, index) => <li key={item}>
          <button type="button" aria-current={step === item ? "step" : undefined}
            disabled={busy || index > stage} onClick={() => setStep(item)}>
            <span>{index + 1}</span>{t(item)}
          </button>
        </li>)}
      </ol>
      <div className="detail-grid">
        <div>
          <section hidden={step !== "Data"}>
            <h2>{t("Training input")}</h2>
            {step === "Data" && guided.chooseAlgorithm?.(library.items)}
            {setup.grid ? <pre className="example-inputs">{sdkInputs}</pre> : <>
            <Selector label="Training input"
              values={[["dataset", t("Dataset")], ["sdk", t("SDK inputs")], ["binding", t("Saved dataset binding")]]}
              value={setup.inputMode} update={(mode) => updateSetup({ inputMode: mode === "dataset" ? "dataset" : mode === "binding" ? "binding" : "sdk" })} />
            {library.error && <p role="alert">{t(library.error)}</p>}
            {setup.inputMode === "binding" && <details>
              <summary>{t("Datasets")}</summary>
              <TaskDatasets token={token} choose={(revision) => {
                (onDraftChange ?? setLocalDraft)({ train: { ...EMPTY_ROLE, revision } });
                updateSetup({ binding: "" });
              }} />
            </details>}
            {setup.inputMode === "binding" ? bindingEditor : setup.inputMode === "dataset" ?
              <DatasetTraining items={library.items} spec={spec} value={sdkInputs} identity={setup.identity} treatment={setup.treatment}
                change={(datasetInputs,extra) => updateSetup({datasetInputs,...extra})} /> :
              <TrainingSourceEditor token={token} spec={spec} value={sdkInputs} change={setSdkInputs} example={sdkInputExample(spec)} />}
            {usesSDKInputs && <p className="muted">{t("Input roles")} · {spec.roles.map(({ name, required }) =>
              name + " (" + t(required ? "required" : "optional") + ")").join(", ")} · {t(spec.labeled ? "Label required" : "Features only")}</p>}
            {usesSDKInputs && sdkInputs.trim() && !validInput &&
              <p role="status">{t("Check input roles, ingestion, ordered features and labels.")}</p>}
            </>}
          </section>
          <section className="model-parameters" hidden={step !== "Algorithm"}>
            {step === "Algorithm" && guided.chooseAlgorithm?.(library.items)}
            {workflow==="xgboost" && <label className="example-tune"><input type="checkbox"
              checked={setup.explain ?? (isConfigObject(configuration) && JSON.parse(configuration).output?.explainability?.enabled === true)} onChange={e=>updateSetup({explain:e.target.checked})}/>
              {t("Include Tree SHAP artifact")}</label>}
            {workflow==="pu" && <p>{t("1 means confirmed positive. 0 means unlabeled. Set the prior for the unlabeled population.")}</p>}
            {guided.parameters}
            {!setup.grid && usesSDKInputs && <SearchSettings algorithm={workflow} value={setup.search} change={search=>updateSetup({search})}/>}
          </section>
          <section hidden={step !== "Runtime"}>
            <h2>{t("Training environment")}</h2>
            <Selector label="Runtime profile"
              values={profiles.items.map(({ revision, name, kind }) =>
                [revision, kind ? `${name} · ${t(runtimeNames[kind])}` : name])}
              value={selected?.revision ?? ""} update={(revision) => updateSetup({ profile: revision })} optional />
            {!profiles.items.length && <p>{t("Save a profile in Settings → Runtime to check the target environment.")}</p>}
          </section>
          {selected && <div hidden={step !== "Runtime" && step !== "Review"}>
            <RuntimeCheckPanel key={`${workflow}/${selected.revision}/${trainRevision}/${!!setup.explain}`} token={token}
              profile={selected} datasets={choices} initialDatasetRevision={trainRevision} algorithm={workflow} spec={spec}
              guided={{ formId: "training-runtime", resources: setup, update: updateSetup, busy: setBusy, failed: setPreflightFailed,
                showControls: step === "Runtime" }}
              training={openRun ? { binding: setup.binding, configuration, openRun, session: session ?? localSession,
                sdkInputs, setSdkInputs, inputMode: setup.inputMode, setInputMode } : undefined} />
          </div>}
          <section hidden={step !== "Review"}>
            <h2>{t("Review")}</h2>
            {setup.search && usesSDKInputs && <p>{t(setup.search.action==="search"?"Search only":"Search and train")} · <code>{setup.search.grid}</code></p>}
            <LogLevel value={setup.logLevel} change={(logLevel) => updateSetup({ logLevel })} />
            <dl className="facts">
              <div><dt>{t("Bundle location")}</dt><dd><code>{output}</code></dd></div>
              {(spec.requires_storage || storage !== "—") && <div><dt>{t("Ray Train storage")}</dt><dd><code>{storage}</code></dd></div>}
              <div><dt>{t("Workers")}</dt><dd>{setup.workers || "—"}</dd></div>
              <div><dt>{t("CPUs per worker")}</dt><dd>{setup.cpus || "—"}</dd></div>
            </dl>
            <p className="muted">{t("Submitting uses the selected runtime. Review the input and output paths before proceeding.")}</p>
            {destinationIssue && <p role="alert">{t(destinationIssue)}</p>}
            {!destinationIssue && missingOutput &&
              <p role="status">{t(spec.requires_storage ? "Set new Bundle and checkpoint paths in the algorithm configuration." : "Set the Bundle path in the algorithm configuration.")}</p>}
          </section>
        </div>
        <aside className="summary-panel">
          <h2>{t("Run summary")}</h2>
          <dl>
            <div><dt>{t("Algorithm")}</dt><dd>{algorithmName(workflow)}</dd></div>
            <div><dt>{t("Training input")}</dt><dd>{usesSDKInputs
              ? describe(sdkTrain?.source ?? t("SDK inputs")) : train?.name ?? "—"}</dd></div>
            {spec.labeled && <div><dt>{t("Label")}</dt><dd>{(usesSDKInputs ? sdkTrain?.label : mappings.train?.label) || "—"}</dd></div>}
            <div><dt>{t("Features")}</dt><dd>{featureCount ?? "—"}</dd></div>
            {spec.roles.filter(({ name }) => name !== "train").map(({ name }) =>
              <div key={name}><dt>{t(name)}</dt><dd>{usesSDKInputs
                ? describe(sdkInputSummary(inputs, name)?.source)
                : choices.find(({ revision }) => revision === mappings[name]?.revision)?.name ?? "—"}</dd></div>)}
            <div><dt>{t("Runtime profile")}</dt><dd>{selected?.name ?? "—"}</dd></div>
            <div><dt>{t("Configuration")}</dt><dd>{t(!validConfig || preflightFailed
              ? "Unverified" : guided.configurationValidated ? "Verified" : "Unchecked")}</dd></div>
          </dl>
          {guide && <AlgorithmIllustration key={workflow} compact name={workflow}
            stages={guide.stages} explanation={guide.explanation} />}
        </aside>
      </div>
      <footer className="section-heading wizard-footer">
        <button disabled={stage === 0 || busy} onClick={() => setStep(trainingSteps[stage - 1])}>{t("Back")}</button>
        {step === "Review"
          ? <div className="actions">
            <button type="submit" form="training-runtime" value="validate" disabled={busy || !validInput || !validRuntime || !validConfig}>
              {t("Check parameters")}</button>
            <button className="primary" type="submit" form="training-runtime" value="train"
              disabled={busy || !validInput || !validConfig || !validRuntime || preflightFailed || missingOutput}>{t(usesSDKInputs && setup.search?.action==="search"?"Start search":"Submit training")}</button></div>
          : <button className="primary" disabled={busy || !(step === "Data" ? validInput : step === "Algorithm" ? validConfig : validRuntime)}
              onClick={() => setStep(trainingSteps[stage + 1])}>{t("Next")} · {t(trainingSteps[stage + 1])}</button>}
      </footer>
    </article>;
  }
  return <>
    {bindingEditor}
    <section className="platform">
      <h2>{t("Training environment")}</h2>
      {profiles.items.length > 0
        ? <Selector label="Runtime profile" values={profiles.items.map(({ revision, name }) => [revision, name])}
            value={selected?.revision ?? ""} update={setProfile} optional />
        : <p>{t("Save a profile in Settings → Runtime to check the target environment.")}</p>}
      {selected && <RuntimeCheckPanel key={`${selected.revision}/${trainRevision}`} token={token}
        profile={selected} datasets={choices} initialDatasetRevision={trainRevision} algorithm={workflow} spec={spec}
        training={openRun ? { binding: savedBinding, configuration, openRun, session: session ?? localSession,
          sdkInputs, setSdkInputs,
          inputMode, setInputMode } : undefined} />}
    </section>
  </>;
}

function RuntimeCheckPanel({ token, profile, datasets, initialDatasetRevision = "", disabled = false, training,
  algorithm = "xgboost", spec, guided }: {
  token: string; profile: Profile; datasets: Dataset[]; initialDatasetRevision?: string; disabled?: boolean;
  training?: { binding: string; configuration: string; openRun: (id: string) => void; session: TrainingSession;
    sdkInputs: string; setSdkInputs: (value: string) => void; inputMode: string; setInputMode: (value: string) => void };
  algorithm?: string; spec?: TrainingSpec;
  guided?: { formId: string; resources: TrainingSetup; update: (changes: Partial<TrainingResources>) => void;
    busy: (pending: boolean) => void; failed: (value: boolean) => void; showControls: boolean };
}) {
  const { t } = useStudioText();
  const [datasetRevision, setDatasetRevision] = useState(initialDatasetRevision);
  const [defaults, setDefaults] = useTabState<Partial<TrainingResources>>("inputs." + algorithm + ".resources", {});
  const [result, setResult] = useState<RuntimeResult>();
  const checking = useAction();
  const mounted = useRef(false);
  const setBusy = guided?.busy;
  const failed = guided?.failed;
  useEffect(() => {
    checking.clear();
    failed?.(false);
  }, [failed, training?.configuration, training?.sdkInputs, training?.binding, training?.inputMode,
    guided?.resources.search, guided?.resources.tune, guided?.resources.logLevel, guided?.resources.workers, guided?.resources.cpus, guided?.resources.rayOptions]);
  useEffect(() => {
    setBusy?.(checking.pending);
    return () => setBusy?.(false);
  }, [setBusy, checking.pending]);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const hasSelectedDataset = datasets.some(({ revision }) => revision === datasetRevision);
  const destinationIssue = !guided && training && isConfigObject(training.configuration)
    ? modelDestinationIssue(JSON.parse(training.configuration).output?.bundle_uri) : undefined;

  function check(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (checking.pending || disabled) return;
    const fields = new FormData(event.currentTarget);
    const resources = {
      workers: Number(fields.get("Workers")), cpus_per_worker: Number(fields.get("CPUs per worker")),
    };
    const operation = (event.nativeEvent as SubmitEvent).submitter?.getAttribute("value");
    if ((operation === "train" || operation === "validate") && training) {
      void checking.run(async () => {
        if (!isConfigObject(training.configuration)) throw new Error("Enter a valid algorithm configuration.");
        const request: JsonObject = { algorithm, profile_revision: profile.revision, ...resources };
        request.log_level = guided?.resources.logLevel ?? String(fields.get("log_level") ?? "INFO");
        if (guided?.resources.grid) {
          request.example = true;
          request.tune = !!guided.resources.tune;
        }
        const objects: Record<string, string> = { config: training.configuration };
        const native = (guided?.resources ?? defaults).rayOptions?.trim();
        if (native) {
          if (!isConfigObject(native)) throw new Error("Enter Ray options as a JSON object.");
          objects.ray_options = native;
        }
        if (algorithm==="xgboost" && guided?.resources.explain !== undefined) {
          objects.config=setTreeShap(training.configuration,guided.resources.explain);
        }
        if (training.inputMode !== "binding") {
          if (guided?.resources.search && !guided.resources.grid) {
            objects.search = searchBody(guided.resources.search);
          }
          if (!isConfigObject(training.sdkInputs)) throw new Error("Enter SDK inputs as a JSON object.");
          objects.sdk_inputs = training.sdkInputs;
        } else {
          if (!training.binding) throw new Error("Load or save a binding before submitting.");
          request.binding_revision = training.binding;
        }
        const payload = jsonWithObjects(request, objects);
        const { requests, abort } = training.session;
        const { key, slot } = await submissionKey(training.session.scope, payload, requests);
        if (abort.signal.aborted || !mounted.current) return "";
        const options = { method: "POST", signal: abort.signal, body: jsonWithObjects({ ...request, request_key: key }, objects) };
        if (!requests.has(payload) || operation === "validate") {
          try {
            const checked = await api<{ valid: boolean }>(token, "/platform/runs/validate", options);
            if (!checked.valid) throw new Error("Invalid parameter value.");
          } catch (error) {
            if (mounted.current && !abort.signal.aborted) failed?.(true);
            throw error;
          }
          if (!mounted.current || abort.signal.aborted) return "";
          failed?.(false);
          if (operation === "validate") return "Parameters verified.";
        }
        if (slot) writeTab(training.session.scope, slot, key);
        requests.set(payload, key);
        const run = await api<{ id: string }>(token, "/platform/runs", options);
        if (mounted.current && !abort.signal.aborted && requests.get(payload) === key) {
          if (slot) writeTab(training.session.scope, slot, undefined);
          requests.delete(payload);
          training.openRun(run.id);
        }
        return "";
      });
      return;
    }
    setResult(undefined);
    void checking.run(async () => {
      const evidence = await save<RuntimeResult>(token, `profiles/${profile.revision}/check`, JSON.stringify({
        dataset_revision: datasetRevision,
        algorithm,
        ...resources,
      }));
      setResult(evidence);
      return "";
    });
  }

  return <div>
    {(!guided || guided.showControls) && <p>{profile.instance} · {profile.environment}</p>}
    <form hidden={guided && !guided.showControls} id={guided?.formId} onSubmit={check} onChange={() => {
      setResult(undefined);
      checking.clear();
    }}>
      <fieldset disabled={checking.pending || disabled}>
        {!guided && training && <LogLevel value={defaults.logLevel} change={(logLevel) => setDefaults({ ...defaults, logLevel })} />}
        <Selector label="Probe dataset"
          values={datasets.map(({ revision, name }) => [revision, `${name} · ${revision.slice(0, 8)}`])}
          value={hasSelectedDataset ? datasetRevision : ""} update={setDatasetRevision} optional={Boolean(training)} />
        {spec && <p className="muted">{t("Workers")} · {spec.min_workers}–{spec.max_workers} · {t("CPUs per worker")} ≥ {spec.min_cpus}</p>}
        <label>{t("Workers")}{guided
          ? <input name="Workers" required type="number" min={spec?.min_workers ?? 1} max={spec?.max_workers ?? 1024} value={guided.resources.workers}
              onChange={(event) => guided.update({ workers: event.target.value })} />
          : <input name="Workers" required type="number" min={spec?.min_workers ?? 1} max={spec?.max_workers ?? 1024} value={defaults.workers ?? spec?.min_workers ?? 1} onChange={(e) => setDefaults({ ...defaults, workers: e.target.value })} />}</label>
        <label>{t("CPUs per worker")}{guided
          ? <input name="CPUs per worker" required type="number" min={spec?.min_cpus ?? .1} max={1024} step="any" value={guided.resources.cpus}
              onChange={(event) => guided.update({ cpus: event.target.value })} />
          : <input name="CPUs per worker" required type="number" min={spec?.min_cpus ?? .1} step="any" value={defaults.cpus ?? spec?.min_cpus ?? 1} onChange={(e) => setDefaults({ ...defaults, cpus: e.target.value })} />}</label>
        {training && <details>
          <summary>Ray options</summary>
          <label>Native Ray options (JSON)
            <textarea rows={5} spellCheck={false} placeholder="{}"
              value={(guided?.resources ?? defaults).rayOptions ?? ""}
              onChange={(event) => guided ? guided.update({ rayOptions: event.target.value })
                : setDefaults({ ...defaults, rayOptions: event.target.value })} />
          </label>
          <p className="muted">Use train, tune, tasks or actors for the selected runtime.
            {algorithm === "x_learner" && " For X-Learner, use x_learner for data operations such as pseudo.batch_size."}
            {" "}Keep credentials in connection settings.</p>
        </details>}
        <button className="primary" disabled={!hasSelectedDataset} value="probe">{checking.pending ? t("Working…") : t("Check Worker read")}</button>
        {training && !guided && <>
          <Selector label="Training input" values={[["sdk", t("SDK inputs")], ["binding", t("Saved dataset binding")]]}
            value={training.inputMode} update={training.setInputMode} />
          {training.inputMode === "sdk" && spec && <TrainingSourceEditor token={token} spec={spec} value={training.sdkInputs}
            change={training.setSdkInputs} example={sdkInputExample(spec)} />}
          {training.inputMode === "binding" && !training.binding && <p>{t("Load or save a binding to submit training.")}</p>}
          {destinationIssue && <p role="alert">{t(destinationIssue)}</p>}
          <button disabled={!!destinationIssue || (training.inputMode === "sdk" ? !training.sdkInputs.trim() : !training.binding)} value="train">{t("Submit training")}</button>
        </>}
      </fieldset>
    </form>
    {checking.feedback}
    {result && hasSelectedDataset && <>
      <p role="status">{result.evidence.reason}</p>
      <dl className="facts">
        <div><dt>{t("Worker read")}</dt><dd>{result.evidence.read ? t("Verified") : t("Unverified")}</dd></div>
        <div><dt>{t("Worker CPU capacity")}</dt><dd>{t(result.resources.replaceAll("_", " "))}</dd></div>
        <div><dt>{algorithmName(algorithm)} {t("dependency")}</dt><dd>{t(result.evidence.algorithm_dependency.replaceAll("_", " "))}</dd></div>
        <div><dt>{t("Installed distributions")}</dt><dd>{Object.entries(result.evidence.packages).map(([name, versions]) =>
          `${name} ${[...new Set(versions)].join(", ")}`).join(" · ") || t("Unknown")}</dd></div>
      </dl>
    </>}
  </div>;
}

interface RunSummary {
  search_only?: boolean;
  id: string; created_at: string; state: string;
  algorithm?: string | null; profile_revision?: string | null;
  attempt_id?:string; dataset_name?:string; duration?:number|null; metrics?:JsonObject; has_model?:boolean;
}

function RunTable({ runs, selected, open, comparison, duplicate, model, retry, pending }: {
  runs: RunSummary[]; selected?: string; open: (id: string) => void;
  duplicate?: (id:string,attempt:string)=>void; model?:(attempt:string)=>void; retry?:(run:string)=>void; pending?:boolean;
  comparison?: { ids: string[]; toggle: (id: string) => void };
}) {
  const { t, locale } = useStudioText();
  const training=!!comparison;
  const showAlgorithm = training || runs.some(({ algorithm }) => algorithm);
  return <div className="table-scroll">
    <table className={"record-table"+(training?" asset-table training-table":"")}>
      <thead><tr>
        {comparison && <th scope="col">{t("Select")}</th>}
        <th scope="col">{t(training?"Algorithm":"Run")}</th>
        {training ? <th>{t("Dataset")}</th> : showAlgorithm && <th>{t("Algorithm")}</th>}
        <th scope="col">{t("Status")}</th>
        {training&&<><th>{t("Duration")}</th><th>{t("Primary metric")}</th></>}
        <th scope="col">{t("Created")}</th>
        {training&&<th>{t("Actions")}</th>}
      </tr></thead>
      <tbody>{runs.map(row => {
        const {id,state,created_at,algorithm,attempt_id:attempt}=row;
        return <tr key={id}>
        {comparison && <td>{state === "succeeded" && <input type="checkbox"
          aria-label={t("Select run")+" "+id} checked={comparison.ids.includes(id)}
          disabled={comparison.ids.length >= 4 && !comparison.ids.includes(id)}
          onChange={() => comparison.toggle(id)} />}</td>}
        <td><button className={training?"text-button asset-name":""} aria-current={selected === id ? "true" : undefined}
          aria-label={t("Open run")+" "+id} data-run-id={id} onClick={() => open(id)}>
          {training&&algorithm&&<AlgorithmIcon name={algorithm}/>}<span>
          {training&&algorithm&&<strong>{algorithmName(algorithm)}{row.search_only?" · "+t("Search only"):""}</strong>}<code title={id}>{id.slice(0, 8)}</code></span></button></td>
        {training?<td data-label={t("Dataset")}>{row.dataset_name || t("SDK inputs")}</td>:
          showAlgorithm&&<td>{algorithm??"—"}</td>}
        <td><span className="insight-state" data-state={state}>{t(state.replaceAll("_", " "))}</span></td>
        {training&&<>
          <td data-label={t("Duration")}>{row.duration==null?"—":row.duration.toLocaleString(locale,{maximumFractionDigits:2})+" s"}</td>
          <td><MetricValue metrics={row.metrics}/></td>
        </>}
        <td><time dateTime={created_at}>{new Date(created_at).toLocaleString(locale)}</time></td>
        {training&&<td><div className="actions">
          <button onClick={()=>open(id)}>{t("Details")}</button>
          {duplicate&&attempt&&<button disabled={pending} onClick={()=>duplicate(id,attempt)}>{t("Duplicate run")}</button>}
          {retry && ["failed", "cancelled"].includes(state) && <button disabled={pending} onClick={()=>retry(id)}>{t("Retry run")}</button>}
          {model&&attempt&&row.has_model&&<button onClick={()=>model(attempt)}>{t("Model")}</button>}
        </div></td>}
      </tr>})}</tbody>
    </table>
  </div>;
}

interface RunAttempt {
  dataset_name?:string;
  id: string; number: number; state: string; submission_id: string;
  cancel_requested: boolean; diagnostic?: string; first_error?: string; stages: string[];
  series?: JsonObject;
  metric_points?:Record<string,[number,number][]>;
  bundle_root: string; storage_path: string;
  configuration_json?: string;
  profile?: { name: string; revision: string; kind?: TargetKind };
  receipt?: {
    metrics: JsonObject; bundle: { canonical_uri: string };
    tuning?: SearchResult;
    execution_receipt?: { workers?: { node_id: string }[] };
  };
  comparison?: {
    algorithm: string; objective?: string; rounds?: number;
    workers: number; cpus_per_worker: number; input_revisions: Record<string, string>;
  };
}

interface AttemptTiming {
  started_ms: number | null;
  ended_ms: number | null;
  cancel_requested_at: string | null;
  confirmed_at: string | null;
}

export interface RunDraft {
  ray_options_json?: string;
  search?: SearchConfig | null;
  grid?: [string, number[]] | null;
  tune?: boolean;
  log_level?: string;
  algorithm: string;
  configuration_json: string;
  sdk_inputs_json: string | null;
  binding_revision?: string | null;
  profile_revision: string;
  workers: number;
  cpus_per_worker: number;
  roles: SavedBinding["roles"];
}

const attemptTabs = ["Overview", "Metrics", "Tuning", "Logs", "Configuration", "Artifacts"] as const;

export function ConfigurationDrawer({raw,close}:{raw?:string;close:()=>void}) {
  const {t}=useStudioText();
  const ref=useRef<HTMLDialogElement>(null);
  useEffect(()=>{
    const dialog=ref.current!;
    if(dialog.showModal) dialog.showModal();
    else dialog.setAttribute("open","");
    return ()=>dialog.close?.();
  },[]);
  return <dialog ref={ref} className="connection-drawer run-config" aria-label={t("Configuration")}
    onCancel={event=>{event.preventDefault();close()}}>
    <header><h2>{t("Configuration")}</h2><button onClick={close} aria-label={t("Close")}>×</button></header>
    <div className="drawer-body"><ConfigurationView raw={raw}/></div>
  </dialog>;
}

function ConfigurationView({raw}:{raw?:string}) {
  const {t}=useStudioText();
  const parsed=raw&&isConfigObject(raw)?JSON.parse(raw):{};
  return <><div className="insight-grid">{Object.entries(parsed).map(([group,fields])=>
    <div key={group} className="dashboard-panel"><h3>{group}</h3>
      {fields&&typeof fields==="object"&&!Array.isArray(fields)?<dl className="input-facts">{Object.entries(fields).map(([k,v])=>
        <div key={k}><dt>{k}</dt><dd><code>{JSON.stringify(v)}</code></dd></div>)}</dl>:<code>{JSON.stringify(fields)}</code>}
    </div>)}</div><details><summary>{t("Configuration JSON")}</summary><pre>{raw??"—"}</pre></details></>;
}

function RunComparison({ runs, close }: {
  runs: { id: string; attempt: RunAttempt }[]; close: () => void;
}) {
  const { t } = useStudioText();
  const first = runs[0].attempt.comparison;
  const sameDefinition = first !== undefined && runs.every(({ attempt }) =>
    attempt.comparison?.algorithm === first.algorithm && attempt.comparison?.objective === first.objective);
  const sameInputs = sameDefinition && Object.keys(first.input_revisions).length > 0 &&
    runs.every(({ attempt }) => {
      const revisions = attempt.comparison?.input_revisions;
      return revisions && Object.keys(revisions).length === Object.keys(first.input_revisions).length &&
        Object.entries(first.input_revisions).every(([role, revision]) => revisions[role] === revision);
    });
  const metricKeys = [...new Set(runs.flatMap(({ attempt }) =>
    Object.entries(attempt.receipt?.metrics ?? {}).flatMap(([key, value]) =>
      typeof value === "number" && Number.isFinite(value) ? [key] : [],
    )))].sort();
  const data = runs.map(({ attempt }) => attempt.comparison);
  const rows: { label: string; values: (string | number | null | undefined)[]; metric?: boolean }[] = [
    { label: t("Algorithms"), values: data.map((item) => item?.algorithm) },
    { label: t("Objective"), values: data.map((item) => item?.objective) },
    { label: t("Training rounds"), values: data.map((item) => item?.rounds) },
    { label: t("Workers"), values: data.map((item) => item?.workers) },
    { label: t("CPUs per worker"), values: data.map((item) => item?.cpus_per_worker) },
  ];
  if (sameDefinition) {
    for (const key of metricKeys) {
      rows.push({ label: key, metric: true, values: runs.map(({ attempt }) => {
        const value = attempt.receipt?.metrics[key];
        return typeof value === "number" ? value : undefined;
      }) });
    }
  }
  function renderRows(entries: typeof rows, heading: string) {
    return <div className="table-scroll"><table className="record-table">
      <thead><tr><th scope="col">{t(heading)}</th>{runs.map(({ id }, index) =>
        <th key={id} scope="col" title={id}><span className={`series-key series-key-${index}`} /><code>{id.slice(0, 8)}</code></th>)}</tr></thead>
      <tbody>{entries.map(({ label, values, metric }) => <tr key={label}>
        <th scope="row">{label}</th>
        {values.map((value, index) => <td key={runs[index].id}
          className={values[0] !== value && !metric ? "comparison-difference" : undefined}>
          {typeof value === "number" && metric ? <MetricNumber name={label} value={value}/> : value ?? "—"}
        </td>)}
      </tr>)}</tbody>
    </table></div>;
  }
  const metrics = rows.filter(({ metric }) => metric);
  const chartMetrics = sameInputs ? metrics.filter(({ values }) =>
    values.every((value) => typeof value === "number" && Number.isFinite(value))) : [];
  return <section className="comparison-board" aria-labelledby="comparison-heading">
    <header className="section-heading">
      <h2 id="comparison-heading">{t("Comparison results")}</h2>
      <button onClick={close}>{t("Close comparison")}</button>
    </header>
    {!sameDefinition && <p>{t("Metric definitions differ or are unavailable.")}</p>}
    {sameDefinition && !sameInputs && <p>{t("Input revisions differ or are unverified.")}</p>}
    {sameDefinition && !metricKeys.length && <p>{t("No comparable metrics were recorded.")}</p>}
    {metrics.length > 0 && <div className="dashboard-panel">{renderRows(metrics, "Metrics")}</div>}
    {chartMetrics.length > 0 && <div className="module-grid">
      {chartMetrics.slice(0, 4).map(({label,values})=><Plot key={label} title={label} type="bar" horizontal
        labels={runs.map(r=>r.id.slice(0,8))} series={[{name:label,data:values as number[]}]}/>)}
    </div>}
    <div className="dashboard-panel">
      <h3>{t("Parameters")}</h3>
      {renderRows(rows.filter(({ metric }) => !metric), "Parameters")}
    </div>
  </section>;
}

export function TrainingRuns({ token, run, select, duplicate, start, visible = true, monitoring = false }: {
  monitoring?: boolean;
  token: string; run: string; select: (id: string) => void;
  duplicate?: (draft: RunDraft) => void; start?: () => void; visible?: boolean;
}) {
  const { t, locale } = useStudioText();
  const [generation, setGeneration] = useState(0);
  const navigation=useContext(WorkspaceState);
  const [offset,setOffset]=useTabState("train.offset",0);
  const [query, setQuery] = useTabState("train.search", "");
  const [state, setState] = useTabState("train.filter", "");
  const [compareIds, setCompareIds] = useTabState<string[]>("train.compare", []);
  const [comparison, setComparison] = useState<{ id: string; attempt: RunAttempt }[]>([]);
  const [compareOpen, setCompareOpen] = useTabState("train.comparing", false);
  const [sort, setSort] = useTabState<"newest" | "oldest">("train.sort", "newest");
  const [requestedTab, setTab] = useRouteField<typeof attemptTabs[number]>("tab", "Overview", attemptTabs);
  const [attemptId, setAttemptId] = useRouteField<string>("attempt", "");
  const listPosition = useRef(0);
  const focusRun = useRef("");
  const runList = useRef<HTMLElement>(null);
  const compareButton = useRef<HTMLButtonElement>(null);
  const compareRequest = useRef<AbortController | null>(null);
  const detailRequest = useRef<AbortController | null>(null);
  const compareAction = useAction();
  const history = usePlatformList<RunSummary[]>(token, visible && !run ? (offset ? "runs?offset="+offset : "runs") : "", generation);
  const detail = usePlatformList<{ created_at?: string; attempts: RunAttempt[] }>(
    token, visible && run ? `runs/${encodeURIComponent(run)}` : "", generation);
  const action = useAction();
  const current = detail.items?.attempts[0];
  const active = current && ["pending_submission", "submitting", "queued", "running"].includes(current.state);
  const viewed = detail.items?.attempts.find(({ id }) => id === attemptId) ?? current;

  const timing = usePlatformList<AttemptTiming>(token,
    visible && run && viewed
      ? `runs/${encodeURIComponent(run)}/attempts/${encodeURIComponent(viewed.id)}/timing` : "",
    viewed && ["pending_submission", "submitting", "queued", "running"].includes(viewed.state) ? generation : 0);
  const states = Array.from(new Set(history.items?.map((item) => item.state) ?? [])).sort();
  const [members, setMembers] = useState<string[] | null>(null);
  const matching = history.items?.filter((item) => (!members || members.includes(item.id)) &&
    (!state || item.state === state) && [item.id,item.dataset_name, item.algorithm && algorithmName(item.algorithm),item.algorithm].join(" ").toLowerCase().includes(query.trim().toLowerCase())) ?? [];
  const visibleRuns = sort === "oldest" ? [...matching].reverse() : matching;
  const refresh = () => setGeneration((value) => value + 1);
  useEffect(() => {
    if (!visible) return;
    const timer = window.setInterval(() => setGeneration((value) => value + 1), 4000);
    return () => window.clearInterval(timer);
  }, [visible]);
  useEffect(() => () => detailRequest.current?.abort(), [run, attemptId, visible]);
  useEffect(() => {
    if (!visible || run || !history.items || !focusRun.current) return;
    window.scrollTo({ top: listPosition.current });
    Array.from(runList.current?.querySelectorAll<HTMLButtonElement>("button[data-run-id]") ?? [])
      .find((button) => button.dataset.runId === focusRun.current)?.focus({ preventScroll: true });
    focusRun.current = "";
    listPosition.current = 0;
  }, [visible, run, history.items]);
  useEffect(() => () => compareRequest.current?.abort(), []);

  function changeSelection(ids: string[]) {
    compareRequest.current?.abort();
    compareAction.clear();
    setComparison([]);
    setCompareOpen(false);
    setCompareIds(ids);
  }

  function compareRuns() {
    compareRequest.current?.abort();
    const controller = new AbortController();
    compareRequest.current = controller;
    void compareAction.run(async () => {
      const result = await Promise.all(compareIds.map(async (id) => {
        const { attempts } = await api<{ attempts: RunAttempt[] }>(token,
          `/platform/runs/${encodeURIComponent(id)}`, { signal: controller.signal });
        const attempt = attempts[0];
        if (attempt?.state !== "succeeded") throw new Error("Only completed runs can be compared.");
        return { id, attempt };
      })).catch((error) => {
        if (!controller.signal.aborted) throw error;
        return undefined;
      });
      if (!controller.signal.aborted && result) { setComparison(result); setCompareOpen(true); }
      return "";
    });
  }

  useEffect(() => {
    if (visible && !run && compareOpen && !comparison.length && compareIds.length >= 2) compareRuns();
  }, [visible, run]);

  function operate(operation: "retry" | "cancel" | "recheck-result", runId = run) {
    void action.run(async () => {
      await save(token, `runs/${encodeURIComponent(runId)}/${operation}${operation === "cancel" && current ? "?attempt_id=" + current.id : ""}`, "{}");
      refresh();
      return {
        cancel: "Cancellation requested.",
        retry: "A new Attempt was queued.",
        "recheck-result": "Result check requested.",
      }[operation];
    });
  }

  function register(attempt: RunAttempt) {
    void action.run(async () => {
      const result = await save<{ id: string }>(token, "models", JSON.stringify({
        run_id: run, attempt_id: attempt.id,
      }));
      return `${t("Registered model version")} ${result.id}.`;
    });
  }

  function duplicateRun(runId:string,attempt:string) {
    if(!duplicate)return;
    detailRequest.current?.abort();
    const controller = new AbortController();
    detailRequest.current = controller;
    void action.run(async () => {
      const draft = await api<RunDraft>(token,
        `/platform/runs/${encodeURIComponent(runId)}/draft?attempt_id=${encodeURIComponent(attempt)}`,
        { signal: controller.signal }).catch((error) => {
        if (!controller.signal.aborted) throw error;
        return undefined;
      });
      if (!controller.signal.aborted && draft) duplicate(draft);
      return "";
    });

  }
  const observed = timing.items;
  const started = observed?.started_ms;
  const ended = observed?.ended_ms;
  const endTime=ended??(viewed&&activeState(viewed.state)?Date.now():undefined);
  const duration = started && endTime && endTime >= started ? (endTime - started) / 1000 : undefined;
  if (run) return <article className="platform lifecycle">
    <section>
      <button className="text-button" onClick={() => select("")}>{t("Back to runs")}</button>
      <RunHeading run={run} algorithm={viewed?.comparison?.algorithm} attempts={detail.items?.attempts??[]} viewed={viewed} change={setAttemptId}>
        {viewed===current&&<>
          {active && <button disabled={action.pending || current.cancel_requested} onClick={() => operate("cancel")}>{t(current.cancel_requested ? "Cancelling" : "Cancel run")}</button>}
          {current && ["failed", "cancelled"].includes(current.state) &&
            <button disabled={action.pending} onClick={() => operate("retry")}>{t("Retry run")}</button>}
          {current?.state === "result_unconfirmed" &&
            <button disabled={action.pending} onClick={() => operate("recheck-result")}>{t("Check result again")}</button>}
        </>}
          {viewed && duplicate && <button disabled={action.pending} onClick={()=>duplicateRun(run,viewed.id)}>{t(viewed.receipt?.tuning && !viewed.receipt.bundle ? "Use best parameters" : "Duplicate run")}</button>}
          {viewed && <button onClick={()=>setTab("Configuration")}>{t("Configuration")}</button>}
      </RunHeading>
      {detail.error && <p role="alert">{t(detail.error)}</p>}
      {!detail.items && !detail.error && <p role="status">{t("Loading training runs…")}</p>}
      {action.feedback}
      {viewed && <>
          <ExportTools key={viewed.id} token={token} kind="runs" run={run} attempt={viewed.id}/>
          {visible && requestedTab==="Configuration" && <ConfigurationDrawer raw={viewed.configuration_json} close={()=>setTab("Overview")}/>}
        <div className="lifecycle-body">
            <RunFacts items={[
              ["Dataset",viewed.dataset_name??t("SDK inputs")],["Runtime",viewed.profile?.name],
              ["Workers",viewed.comparison?.workers],["CPUs per worker",viewed.comparison?.cpus_per_worker],
              ["Configured rounds",viewed.comparison?.rounds],["Created",detail.items?.created_at&&new Date(detail.items.created_at).toLocaleString(locale)],
              ["Execution duration",elapsed(duration)],
            ]}/>
            {viewed.first_error&&<p role="alert">{viewed.first_error}</p>}
            {viewed.diagnostic&&viewed.diagnostic!==viewed.first_error&&<p role="status">{viewed.diagnostic}</p>}
          {visible && <JobLogs key={viewed.id} token={token} kind="runs" run={run} attempt={viewed.id}
            live={activeState(viewed.state)&&viewed.id===current?.id} target={requestedTab} logsFirst={viewed.state!=="succeeded"}>
            {(Object.keys(viewed.receipt?.metrics??{}).length>0||Object.keys(viewed.metric_points??{}).length>0||Object.keys(viewed.series??{}).length>0)&&
              <div data-section="Metrics" className="run-scores"><h2>{t("Training metrics")}</h2>
                <MetricHistory metrics={viewed.receipt?.metrics??{}} series={viewed.series} points={viewed.metric_points} progress/>
              </div>}
            {viewed.receipt?.tuning && <div data-section="Tuning"><TrialResults result={viewed.receipt.tuning}/></div>}
            <div data-section="Artifacts" className="dashboard-panel run-artifacts">
              <header className="section-heading"><h2>{t("Artifacts")}</h2>
                {viewed.receipt?.bundle && navigation && <button onClick={()=>navigation.navigate("models",{model:viewed.id})}>{t("Model")}</button>}
                {viewed.state==="succeeded" && viewed.receipt?.bundle &&
                  <button disabled={action.pending} onClick={()=>register(viewed)}>{t("Register model")}</button>}
              </header>
              <dl className="input-facts">
                <div><dt>{t("Bundle location")}</dt><dd><DatasetLocation value={viewed.receipt?.bundle?.canonical_uri ?? viewed.bundle_root ?? "—"}/></dd></div>
                <div><dt>{t("Ray Train storage")}</dt><dd><DatasetLocation value={viewed.storage_path ?? "—"}/></dd></div>
                <div><dt>{t("Ray submission")}</dt><dd>{viewed.submission_id}</dd></div>
              </dl>
            </div>
          </JobLogs>}
        </div>
      </>}
    </section>
  </article>;

  const comparisonResult = comparison.length > 0 && <RunComparison runs={comparison} close={() => {
    setComparison([]);
    setCompareOpen(false);
    compareButton.current?.focus();
  }} />;
  return <article className="platform">
    {visible&&navigation&&<Dashboard token={token} area="training" revision={generation}/>}
    {visible && monitoring && <RunningTasks token={token} kind="runs" open={select} refresh={refresh} />}
    <Experiments token={token} selected={compareIds} filter={setMembers} />
    <section ref={runList}>
      {(history.error || detail.error) && <p role="alert">{history.error || detail.error}</p>}
      {history.items && history.items.length === 0 && <p>{t(offset ? "No matching runs." : "No training runs yet.")}</p>}
      <div className="train-toolbar">
        {!!history.items?.length && <div className="list-filters">
          <label>{t("Search loaded runs")}
            <input type="search" value={query} onChange={(event) => setQuery(event.target.value)} />
          </label>
          <label>{t("Run status")}
            <select value={state} onChange={(event) => setState(event.target.value)}>
              <option value="">{t("All statuses")}</option>
              <Options values={states.map((item) => [item, t(item.replaceAll("_", " "))])} />
            </select>
          </label>
          <label>{t("Sort runs")}
            <select value={sort} onChange={(event) => setSort(event.target.value === "oldest" ? "oldest" : "newest")}>
              <option value="newest">{t("Newest first")}</option><option value="oldest">{t("Oldest first")}</option>
            </select>
          </label>
        </div>}
        <div className="actions">
          {compareIds.length > 0 && <>
            <span className="muted">{t("Selected")} {compareIds.length}/4</span>
            {compareIds.length >= 2 && <button ref={compareButton} disabled={compareAction.pending}
              onClick={compareRuns}>{t("Compare")}</button>}
            <button disabled={compareAction.pending} onClick={() => void compareAction.run(async () => {
              await navigator.clipboard.writeText(compareIds.join("\n"));
              return "Run IDs copied.";
            })}>{t("Copy selected IDs")}</button>
            <button onClick={() => changeSelection([])}>{t("Clear selection")}</button>
          </>}
          {start && <button className="primary" onClick={start}>{t("New run")}</button>}
        </div>
      </div>
      {action.feedback}
      {compareAction.feedback}
      {comparisonResult}
      {!!history.items?.length && <>
        {visibleRuns.length > 0 ? <div>
          <RunTable runs={visibleRuns} pending={action.pending} retry={id=>operate("retry",id)} duplicate={duplicate?duplicateRun:undefined}
            model={navigation?attempt=>navigation.navigate("models",{model:attempt}):undefined} open={(id) => {
            listPosition.current = window.scrollY;
            focusRun.current = id;
            select(id);
          }} comparison={{
            ids: compareIds,
            toggle: (id) => changeSelection(compareIds.includes(id)
              ? compareIds.filter((item) => item !== id) : [...compareIds, id].slice(0, 4)),
          }} /></div> : <p>{t("No matching runs.")}</p>}
      </>}
      {(offset>0||history.items?.length===100)&&<div className="actions">
        <button disabled={!offset} onClick={()=>setOffset(offset-100)}>{t("Previous page")}</button>
        <span>{t("Page")} {offset/100+1}</span>
        <button disabled={history.items?.length!==100} onClick={()=>setOffset(offset+100)}>{t("Next page")}</button>
      </div>}
    </section>
  </article>;
}

interface SignatureField { name: string; dtype: string; shape: (number | string)[] }

interface ModelVersion {
  dataset?: { revision: string; features: string[] };
  fitted?: { raw: string[]; output: string[]; requires_trust: boolean };
  example?: { path: string; features: string[]; dataset?: string };
  id: string;
  run_id: string;
  attempt_id: string;
  algorithm: string;
  binding_revision: string | null;
  batch_supported: boolean;
  flavor: string;
  bundle: { canonical_uri: string; bundle_id: string };
  metrics: JsonObject;
  input_signature?: { input_fields: SignatureField[] };
  output_signature?: { output_fields: SignatureField[] };
}

interface ModelAsset {
  tree_shap?: boolean;
  dataset_name?:string; example?:boolean; fitted?:{output:string[]};
  storage_profile?: string | null;
  attempt_id: string;
  number: number;
  run_id: string;
  created_at: string;
  algorithm: string;
  bundle: ModelVersion["bundle"] & { manifest_sha256: string };
  version_id: string | null;
  aliases: string[];
  batch_supported: boolean | null;
  flavor: string | null;
  input_signature: { input_names?: string[]; input_fields?: SignatureField[] } | null;
  output_signature: { output_names?: string[]; output_fields?: SignatureField[] } | null;
  metrics: JsonObject;
  model: JsonObject | null;
  training: JsonObject | null;
  profile: string | null;
  sdk_version: string | null;
  dataset_revision: string | null;
  binding_revision: string | null;
}

const modelTabs=["Overview","Evaluation","Features","Parameters","Lineage"] as const;

function Signature({ fields, names }: { fields?: SignatureField[]; names?: string[] }) {
  const { t } = useStudioText();
  if (!fields?.length) return <>{names?.join(", ") || t("Undeclared")}</>;
  return <>{fields.map((field) => <div key={field.name}>
    <code>{field.name}</code> · {field.dtype} [{field.shape.join(", ")}]
  </div>)}</>;
}

interface ModelLinks {
  serving?: boolean;
  openRun?: (id: string, attempt?:string) => void;
  predict?: (version: string) => void;
}

function ModelDetails({ token, asset, openRun, predict, refresh, back, serving }: ModelLinks & {
  token: string; asset: ModelAsset; refresh: () => void; back: () => void;
}) {
  const { t, locale } = useStudioText();
  const guide = useAlgorithmGuide(asset.algorithm);
  const [alias, setAlias] = useState("");
  const action = useAction();
  const navigation=useContext(WorkspaceState);
  const [tab,setTab]=useRouteField<typeof modelTabs[number]>("tab","Overview",modelTabs);
  const analysis=useReport<ModelAnalysis>(token,analysisPath(asset.attempt_id),asset.version_id?1:0);
  const data=analysis.data;
  const metric = primaryMetric(asset.metrics??{});
  const version = asset.version_id;
  const objective = asset.model?.objective;
  const parameters = data?.parameters??{ model: asset.model, training: asset.training };
  const supportedBundle = /^(?:(?:file:\/\/)?\/|s3:\/\/)/.test(asset.bundle.canonical_uri);
  const metricNotes = [
    [/logloss$/i, "Log loss penalizes confident mistakes. Lower is better."],
    [/auc$/i, "AUC measures how well the model ranks positives above negatives. Higher is better."],
    [/rmse$/i, "RMSE measures prediction error in the target units. Lower is better."],
    [/mae$/i, "MAE is the mean absolute prediction error. Lower is better."],
    [/rounds$/i, "Rounds count boosting iterations, not prediction quality."],
  ] as const;
  const note = metric && metricNotes.find(([pattern]) => pattern.test(metric.key))?.[1];

  return <article className="platform model-details">
    <div className="actions"><button className="text-button" onClick={back}>← {t("Back to models")}</button></div>
    <header className="section-heading model-heading">
      <div className="algorithm-title">
        <AlgorithmIcon name={asset.algorithm} />
        <div><h1>{algorithmName(asset.algorithm)} · {asset.bundle.bundle_id}</h1>
          {guide && <p className="muted">{guide.summary}</p>}
        </div>
      </div>
      <div className="actions">
        {openRun && <button onClick={() => openRun(asset.run_id,asset.attempt_id)}>{t("Open training run")}</button>}
        {!version && supportedBundle && <button className="primary" disabled={action.pending} onClick={() => void action.run(async () => {
          await save(token, "models", JSON.stringify({ run_id: asset.run_id, attempt_id: asset.attempt_id }));
          refresh();
          return "Model registered.";
        })}>{t("Register model")}</button>}
        {version && asset.batch_supported && predict &&
          <button className="primary" onClick={() => predict(version)}>{t("Run inference")}</button>}
      </div>
    </header>
    {action.feedback}
    <WorkspaceTabs label="Model details" tabs={modelTabs} value={tab} change={setTab}/>
    {analysis.error&&<p role="alert">{t(analysis.error)}</p>}
    {tab==="Overview"&&<>
    {serving && version && asset.flavor==="onnx-runtime-v1" &&
      <ServingPanel key={version} token={token} version={version} width={asset.input_signature?.input_fields?.[0]?.shape[1]}/>}
    <dl className="metric-strip">
      <div><dt>{t("Dataset")}</dt><dd>{asset.dataset_name??t("SDK inputs")}</dd></div>
      <div><dt>{t("Flavor")}</dt><dd>{asset.flavor ?? t("Unverified")}</dd></div>
      <div><dt>{t("Objective")}</dt><dd>{typeof objective === "string" ? objective : t("Undeclared")}</dd></div>
      <div><dt>{t("Batch capability")}</dt><dd>{t(!version ? "Unverified" : asset.batch_supported ? "Declared by SDK" : "Unavailable")}</dd></div>
      <div><dt>{t("Training run date")}</dt><dd>{new Date(asset.created_at).toLocaleString(locale)}</dd></div>
    </dl>
    <div className="module-grid">
      <div className="dashboard-panel">
        <h2>{t("Training metrics")}</h2>
        <MetricHistory metrics={asset.metrics??{}} points={data?.metric_points} compact />
        {metric && note && <p className="muted"><code>{metric.key}</code> · {t(note)}</p>}
        <details><summary>{t("All recorded metrics")}</summary><pre>{JSON.stringify(asset.metrics, null, 2)}</pre></details>
      </div>
      <div className="dashboard-panel">
        <h2>{t("Inputs and outputs")}</h2>
        {version ? <dl className="input-facts">
          <div><dt>{t("Inputs")}</dt><dd><Signature fields={asset.input_signature?.input_fields} names={asset.input_signature?.input_names} /></dd></div>
          <div><dt>{t("Output")}</dt><dd><Signature fields={asset.output_signature?.output_fields} names={asset.output_signature?.output_names} /></dd></div>
        </dl> : <p>{t(supportedBundle
          ? "Registration verifies the Bundle and reads its input and output signatures."
          : "Registration requires a local or S3 Bundle.")}</p>}
        {guide && <p className="input-hint">{guide.inputs}</p>}
      </div>
    </div>
    <div className="dashboard-panel">
      <h2>{t("Artifacts")}</h2>
      <dl className="input-facts">
        <div><dt>{t("Bundle location")}</dt><dd><DatasetLocation value={asset.bundle.canonical_uri}/></dd></div>
        {asset.storage_profile && <div><dt>{t("Storage profile")}</dt><dd>{asset.storage_profile}</dd></div>}
        <div><dt>Manifest SHA-256</dt><dd><code>{asset.bundle.manifest_sha256}</code></dd></div>
        {version && <div><dt>{t("Model version")}</dt><dd><code>{version}</code></dd></div>}
        {version && <div><dt>{t("Aliases")}</dt><dd>{asset.aliases.join(", ") || t("None")}</dd></div>}
      </dl>
      {version && <form className="alias-form" onSubmit={(event) => {
        event.preventDefault();
        void action.run(async () => {
          await save(token, "models/aliases", JSON.stringify({ version_id: version }), encodeURIComponent(alias));
          setAlias("");
          refresh();
          return "Alias saved.";
        });
      }}>
        <label>{t("Model alias")}<input required pattern="[A-Za-z_][A-Za-z0-9_]*" maxLength={128}
          value={alias} onChange={(event) => setAlias(event.target.value)} /></label>
        <button disabled={action.pending}>{t("Set alias")}</button>
      </form>}
    </div>
    </>}
    {tab!=="Overview"&&!data&&!analysis.error&&<p role="status">{t("Loading…")}</p>}
    {tab==="Evaluation"&&data?.predictions&&<ModelEvaluation token={token} data={data}/>}
    {tab==="Evaluation" && version && asset.tree_shap && data && <ExplainPanel token={token} analysis={data}/>}
    {tab==="Features"&&data?.features&&<FeatureReport data={data} output={asset.fitted?.output}/>}
    {tab==="Parameters"&&<>
      <div className="dashboard-panel">
        <h2>{t("Training parameters")}</h2>
        <dl className="input-facts">{guide?.parameters.map(({ key, description }) => {
          const [group, field] = key.split(".");
          const value = group === "model" ? asset.model?.[field] : group === "training" ? asset.training?.[field] : undefined;
          return value !== undefined && <div key={key}><dt>{description}</dt><dd><code>{JSON.stringify(value)}</code></dd></div>;
        })}</dl>
        <details><summary>{t("Model and training configuration")}</summary><pre>{JSON.stringify(parameters, null, 2)}</pre></details>
      </div>
      {data?.tuning&&<TrialResults result={data.tuning}/>}
    </>}
    {tab==="Lineage"&&<>
      <div className="lineage-trail">
        <button disabled={!data?.library_input&&!asset.example} onClick={()=>navigation?.navigate("data",{
          tab:"Datasets",dataset:asset.example?(asset.dataset_name==="Criteo Uplift"?"builtin-criteo-uplift":"builtin-covertype"):asset.dataset_revision??undefined,
        })}>{asset.dataset_name??t("SDK inputs")}</button> →
        <button disabled={!openRun} onClick={()=>openRun?.(asset.run_id, asset.attempt_id)}>{t("Training run")} · {asset.run_id.slice(0,8)}</button> →
        <strong>{algorithmName(asset.algorithm)} · {asset.bundle.bundle_id.slice(0,12)}</strong> →
        <span>{t("Prediction runs")} · {data?.predictions?.length??0}</span>
      </div>
      <div className="dashboard-panel">
        <h2>{t("Lineage")}</h2>
        <dl className="input-facts">
          <div><dt>{t("Training run")}</dt><dd><code>{asset.run_id}</code></dd></div>
          <div><dt>{t("Training attempt")} #{asset.number}</dt><dd><code>{asset.attempt_id}</code></dd></div>
          <div><dt>{t("Runtime profile")}</dt><dd>{asset.profile ?? "—"}</dd></div>
          <div><dt>SDK</dt><dd>{asset.sdk_version ?? "—"}</dd></div>
          {asset.dataset_revision && <div><dt>{t("Dataset revision")}</dt><dd>{asset.dataset_revision}</dd></div>}
          {asset.binding_revision && <div><dt>{t("Input binding")}</dt><dd>{asset.binding_revision}</dd></div>}
        </dl>
      </div>
      {data?.predictions&&<PredictionLineage rows={data.predictions}/>}
    </>}
  </article>;
}

const modelPageSize = 20;

export function ModelWorkspace({ token, openRun, predict, serving }: ModelLinks & { token: string }) {
  const { t, locale } = useStudioText();
  const [generation, setGeneration] = useState(0);
  const [selected, setSelected] = useRouteField<string>("model", "");
  const navigation=useContext(WorkspaceState);
  const [compareIds,setCompareIds]=useTabState<string[]>("models.compare",[]);
  const [comparing,compare]=useState(false);
  function changeSelection(ids:string[]){compare(false);setCompareIds(ids);}
  function show(id:string){
    if(navigation)navigation.navigate("models",id?{model:id}:{});
    else setSelected(id);
  }
  const [query, setQuery] = useTabState("models.query", "");
  const [order, setOrder] = useTabState("models.order", "newest");
  const [offset, setOffset] = useTabState("models.offset", 0);
  const params = new URLSearchParams({ q: query.trim(), order, offset: String(offset), limit: String(modelPageSize) });
  const models = usePlatformList<{ items: ModelAsset[]; has_more: boolean }>(token, `models/assets?${params}`, generation);
  const page = models.items;
  const inPage = page?.items.find((item) => item.attempt_id === selected);
  const linked = usePlatformList<{ items: ModelAsset[] }>(token, selected && page && !inPage
    ? "models/assets?attempt_id=" + encodeURIComponent(selected) : "", generation);
  const asset = inPage ?? linked.items?.items[0];
  const refresh = () => setGeneration((value) => value + 1);

  if (asset) return <>
    {models.error && <p role="alert">{t(models.error)}</p>}
    <ModelDetails key={asset.attempt_id} serving={serving} asset={asset} token={token} openRun={openRun} predict={predict}
      refresh={refresh} back={() => show("")} />
  </>;

  return <article className="platform">
    {selected && (linked.error || (linked.items && !asset)) && <p role="alert">
      {t(linked.error || "Model unavailable.")} <button onClick={() => show("")}>{t("Back to models")}</button>
    </p>}
    {!selected&&<Dashboard area="models" token={token} revision={generation}/>}
    <div className="model-toolbar">
      <label>{t("Search models")}<input type="search" value={query} maxLength={256}
        placeholder={t("Algorithm, format, Bundle ID or path")}
        onChange={(event) => { setQuery(event.target.value); setOffset(0); }} /></label>
      <label>{t("Training run date")}<select value={order} onChange={(event) => { setOrder(event.target.value); setOffset(0); }}>
        <option value="newest">{t("Newest first")}</option><option value="oldest">{t("Oldest first")}</option>
      </select></label>
      {compareIds.length>0&&<div className="actions">
        <span>{t("Selected")} {compareIds.length}/4</span>
        {compareIds.length>=2&&<button className="primary" onClick={()=>compare(true)}>{t("Compare")}</button>}
        <button onClick={()=>changeSelection([])}>{t("Clear selection")}</button>
      </div>}
    </div>
    {comparing&&compareIds.length>=2&&<ModelComparison token={token} ids={compareIds} close={()=>compare(false)}/>}
    {models.error && <p role="alert">{t(models.error)}</p>}
    {!page && !models.error && <p role="status">{t("Loading models…")}</p>}
    {page && !page.items.length && <p>{t(query || offset ? "No matching models." : "No training Bundles yet.")}</p>}
    {!!page?.items.length && <div className="table-scroll">
      <table className="record-table asset-table model-table">
        <thead><tr>{["Select","Model","Dataset","Location","Primary metric","Training run date","Actions"].map(label=>
          <th key={label} scope="col">{t(label)}</th>)}</tr></thead>
        <tbody>{page.items.map(item=>{
          const version=item.version_id;
          const id=item.attempt_id;
          return <tr key={id}>
            <td><input type="checkbox" aria-label={t("Select model")+" "+item.bundle.bundle_id}
              checked={compareIds.includes(id)} disabled={!compareIds.includes(id)&&compareIds.length>=4}
              onChange={()=>changeSelection(compareIds.includes(id)?compareIds.filter(value=>value!==id):[...compareIds,id])}/></td>
            <td><button className="text-button asset-name" onClick={()=>show(id)}>
              <AlgorithmIcon name={item.algorithm}/>
              <span><strong>{algorithmName(item.algorithm)}</strong>
                <code title={item.bundle.bundle_id}>{item.bundle.bundle_id.slice(0,12)}</code>
              </span>
            </button></td>
            <td data-label={t("Dataset")}>{item.dataset_name??t("SDK inputs")}</td>
            <td className="asset-path" data-label={t("Location")}><DatasetLocation value={item.bundle.canonical_uri} compact={item.bundle.canonical_uri.length>28}/></td>
            <td><MetricValue metrics={item.metrics??{}}/></td>
            <td><time dateTime={item.created_at}>{new Date(item.created_at).toLocaleString(locale)}</time></td>
            <td><div className="actions">
              <button onClick={()=>show(id)}>{t("Details")}</button>
              {version&&item.batch_supported&&predict?<button onClick={()=>predict(version)}>{t("Inference")}</button>:
                !version?<button onClick={()=>show(id)}>{t("Register model")}</button>:<span className="muted">{t("Unavailable")}</span>}
              {openRun&&<button onClick={()=>openRun(item.run_id,id)}>{t("Training run")}</button>}
            </div></td>
          </tr>;
        })}</tbody>
      </table>
    </div>}
    {(offset > 0 || page?.has_more) && <div className="actions">
      <button disabled={!offset} onClick={() => setOffset(offset - modelPageSize)}>{t("Previous page")}</button>
      <span>{t("Page")} {offset / modelPageSize + 1}</span>
      <button disabled={!page?.has_more} onClick={() => setOffset(offset + modelPageSize)}>{t("Next page")}</button>
    </div>}
  </article>;
}


function sortJsonKeys(value: Json): Json {
  if (Array.isArray(value)) return value.map(sortJsonKeys);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(Object.keys(value).sort().map((key) => [key, sortJsonKeys(value[key])]));
  }
  return value;
}

const InferenceDetails = lazy(() => import("./inference").then(module => ({ default: module.InferenceDetails })));
const InferenceList = lazy(() => import("./inference").then(module => ({ default: module.InferenceList })));

type PredictionProps={monitoring?:boolean;token:string;session:TrainingSession;initialModel?:string;initialBinding?:string;initialDataset?:string;localExamples?:boolean};
export function PredictionWorkspace(props:PredictionProps) {
  const navigation=useContext(WorkspaceState);
  const [run,setRun]=useRouteField<string>("run","");
  const open=(id:string)=>navigation?navigation.navigate("predictions",id?{run:id}:{}):setRun(id);
  const { t } = useStudioText();
  if (!run && (!navigation || navigation.route.params.section === "new" || props.initialDataset || props.initialModel))
    return <PredictionForm key={navigation?.route.params.draft} {...props} open={open} />;
  return <Suspense fallback={<p role="status">{t("Loading…")}</p>}>
    {run ? <InferenceDetails key={run} token={props.token} run={run} session={props.session} back={() => open("")} />
      : <InferenceList token={props.token} session={props.session} monitoring={props.monitoring} open={open} />}
  </Suspense>;
}

export interface PredictionDraft {
  destination?: {revision:string;resource:string};
  doris_output?: string;
  dataset?: string;
  model: string; profile: string; connection?: Choice; binding: string;
  inputDraft?: string; outputDraft?: string; appliedVersion: string; preprocessing: string;
  evaluationId?: string; treatmentColumn?: string; truthColumn?: string;
  rayOptions?: string; path?: string; label?: string; concurrency?: string; cpus?: string; gpus?: string; logLevel?: string;
  savedId?: string;
}
function PredictionForm({ token, session, initialModel = "", initialBinding = "", initialDataset = "", localExamples = false,open }: PredictionProps & {open:(id:string)=>void}) {
  const { t } = useStudioText();
  const navigation = useContext(WorkspaceState);
  const draftKey=navigation?.route.params.draft;
  const catalog=useConnections(0,token,session.scope?"picker":"inactive");
  const [draft, setDraft] = useTabState<PredictionDraft>(draftKey ? "inference."+draftKey : "inference.draft", {
    model: initialModel, profile: "", binding: initialBinding, preprocessing: "", appliedVersion: "", dataset: initialDataset,
  });
  const [draftGeneration, refreshDrafts] = useState(0);
  const outputs=catalog.data?.manual?catalog.data.items.filter(item=>!item.managed&&["doris","s3"].includes(item.settings.kind)):[];
  const destination=outputs.find(item=>item.revision===draft.destination?.revision);
  const { model, connection, profile, binding, inputDraft, outputDraft, preprocessing, appliedVersion } = draft;
  function update(changes: Partial<PredictionDraft>) {
    setDraft((current) => ({ ...current, ...changes }));
  }
  const setInputBinding = (value?: string) => update({ inputDraft: value });
  const setOutputBinding = (value?: string) => update({ outputDraft: value });
  const setAppliedVersion = (value: string) => update({ appliedVersion: value });
  const [trusted, setTrusted] = useState(false);
  const builtinMode = !!draft.dataset?.startsWith("builtin-");
  const builtins = useBuiltinDatasets(token, builtinMode && localExamples, 0);
  const builtin = builtins.items?.find(item => builtinId(item) === draft.dataset);
  const library = useLibrary(token, !!session.scope && !builtinMode, draft.dataset && !builtinMode ? [draft.dataset] : []);
  const dataset = library.items.find(item => item.revision === draft.dataset);
  function changeDataset(revision?: string) {
    setTrusted(false);
    update({ dataset: revision, connection: undefined, binding: "", inputDraft: undefined, appliedVersion: "",
      ...(revision?.startsWith("builtin-") || builtinMode ? { model: initialModel, outputDraft: undefined } : {}),
      preprocessing: "", label: undefined, evaluationId: undefined, treatmentColumn: undefined, truthColumn: undefined, path: undefined, savedId: undefined });
  }
  useEffect(() => {
    setTrusted(false);
    if (initialModel && initialModel !== model) {
      setDraft({ model: initialModel, profile: "", binding: initialBinding, preprocessing: "", appliedVersion: "", dataset: initialDataset });
    } else if ((initialModel || initialDataset) && initialDataset !== (draft.dataset ?? "")) {
      changeDataset(initialDataset);
    }
  }, [initialModel, initialDataset]);
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const models = usePlatformList<{ versions: ModelVersion[]; aliases: Record<string, string> }>(token, "models");
  const profiles = useTaskProfiles(token, true);
  const bindings = usePlatformList<SavedBinding[]>(token, builtinMode ? "" : "bindings?workflow=prediction");
  const mapping = usePlatformList<SavedBinding>(token, binding ? `bindings/${encodeURIComponent(binding)}` : "");

  const action = useAction();
  const versions = models.items?.versions.filter(version => {
    if (!version.batch_supported) return false;
    if (!builtinMode) return true;
    const example = version.example;
    return builtin?.ready && builtin.algorithms.includes(version.algorithm) && example?.path &&
      (!example.dataset || example.dataset === builtin.name) &&
      example.features.length > 0 && example.features.every(name => builtin.features.includes(name));
  }) ?? [];
  const selected = versions.find(({ id }) => id === model || id === models.items?.aliases[model]);
  const expected = selected?.dataset?.features ?? selected?.example?.features ?? dataset?.definition.features;
  const features = draft.dataset ? selected?.fitted?.output ?? expected : selected?.example?.features;
  const raw = selected?.fitted?.raw ?? expected ?? [];
  const missing = dataset ? raw.filter(name => !dataset.schema.some(c => c.name === name)) : [];
  const requireTrust = !!(draft.dataset && selected?.fitted?.requires_trust);
  const datasetBlocked = builtinMode ? !selected : !!draft.dataset && (!dataset || missing.length > 0 || (requireTrust && !trusted));
  const defaults = signatureBindings(selected?.input_signature?.input_fields, selected?.output_signature?.output_fields,
    features, draft.dataset && !builtinMode ? (dataset?.definition.identity ? [dataset.definition.identity] : []) : undefined);
  const inputBinding = inputDraft ?? defaults.input;
  const outputBinding = outputDraft ?? defaults.output;
  const predictionProfiles = profiles.items ?? [];
  const selectedProfile = profile ? predictionProfiles.find(({ revision }) => revision === profile) : profiles.preferred;
  const remoteStorage = selectedProfile?.prediction_storage;
  const directOutputs = selectedProfile?.doris_outputs ?? [];
  const direct = draft.doris_output;
  const storageLabel = remoteStorage === "s3" ? "Cluster S3" : remoteStorage === "shared" ? "Shared Parquet" : "Local Parquet";
  const options: [string, string][] = [
    ...versions.map(({ id, algorithm }): [string, string] => [id, `${algorithm} · ${id.slice(0, 8)}`]),
    ...Object.entries(models.items?.aliases ?? {}).filter(([, id]) =>
      versions.some((version) => version.id === id),
    ).map(([name]): [string, string] => [name, `${t("Alias")} · ${name}`]),
  ];
  const bindingOutdated = Boolean(appliedVersion && appliedVersion !== selected?.id);

  function applyBinding() {
    const role = mapping.items?.roles.test;
    if (!selected || !role) return;
    void action.run(async () => {
      const fields = selected.input_signature?.input_fields ?? [];
      const [field] = fields;
      if (fields.length !== 1 || field.shape.length < 1 || field.shape.length > 2 ||
        (field.shape.length === 1 && role.features.length !== 1) ||
        (typeof field.shape[1] === "number" && field.shape[1] !== role.features.length)) {
        throw new Error("Use the JSON editor for this model input signature.");
      }
      setInputBinding(JSON.stringify({
        tensors: [{ tensor_name: field.name, columns: role.features, dtype: field.dtype,
          single_column_mode: field.shape.length === 1 ? "scalar" : "vector" }],
        passthrough_columns: role.identity ? [role.identity] : [],
      }, null, 2));
      const outputs = selected.output_signature?.output_fields ?? [];
      if (!outputDraft && outputs.length) {
        setOutputBinding(JSON.stringify({
          tensors: outputs.map(({ name }) => ({ tensor_name: name, column: name, semantic: "tensor" })),
        }, null, 2));
      }
      setAppliedVersion(selected.id);
      return "Prediction binding applied. Verify the columns against your local Parquet file.";
    });
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const validateOnly = (event.nativeEvent as SubmitEvent).submitter?.getAttribute("value") === "validate";
    const form = new FormData(event.currentTarget);
    void action.run(async () => {
      if (!selected || !selectedProfile) throw new Error("Choose a model and runtime profile.");
      if (!builtinMode && draft.dataset && (!dataset || missing.length)) throw new Error("Check the dataset columns against the model.");
      if (requireTrust && (!trusted || model !== selected.id)) throw new Error("Select and trust a specific model version.");
      if (bindingOutdated) throw new Error("Apply the saved binding for this model or edit the input JSON.");
      const input = inputBinding;
      const output = outputBinding;
      if (!isConfigObject(input) || !isConfigObject(output) || (preprocessing && !isConfigObject(preprocessing))) {
        throw new Error("Enter JSON objects for the binding and preprocessing fields.");
      }
      let source: JsonObject;
      if (builtinMode) {
        if (!selected.example?.path) throw new Error("Dataset unavailable.");
        source = { input_path: selected.example.path };
      } else if (draft.dataset) {
        source = { dataset_revision: draft.dataset, ...(requireTrust && trusted ? { trust_preprocessing: true } : {}) };
      } else {
        source = connection ? { connection } : { input_path: String(form.get("input_path")) };
      }
      const fields = {
        profile_revision: selectedProfile.revision,
        log_level: String(form.get("log_level") ?? "INFO"),
        ...Object.fromEntries(["truth_column","treatment_column","evaluation_id"].flatMap(key=>{
          const value=String(form.get(key)??"").trim(); return value?[[key,value]]:[];
        })),
        ...(form.get("label_column") ? { label_column: String(form.get("label_column")).trim() } : {}),

        ...source,
        ...(direct ? { doris_output: direct } : draft.destination ? { destination: draft.destination } : {}),
        ...(builtinMode || model === selected.id || appliedVersion ? { model_version: selected.id } : { alias: model }),
      };
      const native = draft.rayOptions?.trim();
      if (native && !isConfigObject(native)) throw new Error("Enter Ray options as a JSON object.");
      const resources = jsonWithObjects({
        concurrency: Number(form.get("concurrency")),
        num_cpus_per_actor: Number(form.get("num_cpus_per_actor")),
        num_gpus_per_actor: Number(form.get("num_gpus_per_actor")),
      }, native ? {ray_options: native} : {});
      const objects: Record<string, string> = { input_binding: input, output_binding: output, resources };
      if (!draft.dataset && preprocessing) objects.preprocessing = preprocessing;
      const payload = `prediction:${JSON.stringify(sortJsonKeys(JSON.parse(jsonWithObjects(fields, objects))))}`;
      const { requests, abort } = session;
      const { key, slot, pending } = await submissionKey(session.scope, payload, requests);
      if (abort.signal.aborted || !mounted.current) return "";
      const options = { method: "POST", signal: abort.signal, body: jsonWithObjects({ ...fields, request_key: key }, objects) };
      // A completed Doris write makes the table nonempty. Let the server look up a pending key first.
      if (!pending || validateOnly) {
        const checked = await api<{ valid: boolean }>(token, "/platform/predictions/validate", options);
        if (!checked.valid) throw new Error("Invalid parameter value.");
        if (validateOnly) return "Parameters verified.";
        if (!mounted.current || abort.signal.aborted) return "";
      }
      if (slot) writeTab(session.scope, slot, key);
      requests.set(payload, key);
      const result = await api<{ id: string }>(token, "/platform/predictions", options);
      if (!mounted.current || abort.signal.aborted || requests.get(payload) !== key) return "";
      if (slot) writeTab(session.scope, slot, undefined);
      requests.delete(payload);
      open(result.id);
      return "Prediction queued.";
    });
  }

  return <article className="platform inference-form">
    <header className="section-heading"><button className="text-button" onClick={()=>open("")}>← {t("Back to inference")}</button></header>
    {session.scope && <DraftPicker<PredictionDraft> token={token} kind="prediction" generation={draftGeneration}
      restore={({ content, id }) => {
        setDraft({ ...content, savedId: id });
        setTrusted(false);
        navigation?.navigate("predictions", { section: "new",draft:draftKey,model: content.model, dataset: content.dataset });
        action.clear();
      }} />}
    <div className="detail-grid">
    <div className="dashboard-panel">
      <h2>{t("Prediction configuration")}</h2>
      {(models.error || profiles.error || bindings.error || mapping.error) &&
        <p role="alert">{t(models.error || profiles.error || bindings.error || mapping.error)}</p>}
      <form onSubmit={submit} onChange={action.clear}>
        <fieldset disabled={action.pending} className="prediction-fields">
          {builtinMode && <div className="ds-match">
            <div className="section-heading">
              <button type="button" className="text-button" onClick={() => navigation?.navigate("data", { tab: "Datasets" })}>
                ← {t("Back to datasets")}
              </button>
              <button type="button" onClick={() => {
                changeDataset();
                update({ model: "" });
                navigation?.navigate("predictions",{section:"new",draft:draftKey});
                action.clear();
              }}>{t("Manual input")}</button>
            </div>
            {builtin ? <>
              <p><strong>{builtin.name}</strong> · {t("Example inference")} · 100,000 {t("rows")}</p>
              {selected?.example && <code>{selected.example.path}</code>}
              {models.items && !versions.length && <>
                <p role="status">{t("Train and register a model for this dataset before inference.")}</p>
                <button type="button" onClick={() => navigation?.navigate("new-run", { dataset: draft.dataset })}>
                  {t("Train")}
                </button>
              </>}
            </> : builtins.error || builtins.items || !localExamples ?
              <p role="alert">{t(builtins.error || "Dataset unavailable.")}</p> : <p role="status">{t("Loading…")}</p>}
          </div>}
          {(!builtinMode || !!versions.length) && <>
          <Selector label="Model or alias" values={options} value={model} update={(next) => {
            setTrusted(false);
            navigation?.navigate("predictions", { section:"new",draft:draftKey,model: next, dataset: draft.dataset });
            update({ model: next, path: undefined, label: undefined, savedId: undefined });
            if (models.items?.versions.find(({ id }) => id === next || id === models.items?.aliases[next])?.example) update({ connection: undefined });
            if (!appliedVersion) {
              setInputBinding(undefined);
              setOutputBinding(undefined);
            }
          }} optional />
          {selected?.example && !draft.dataset && !connection && <p>{t("Example inference")} · 100,000 {t("rows")}</p>}
          {selected && <p>{t("Resolved model version")} <code>{selected.id}</code></p>}
          <Selector label="Runtime profile" values={predictionProfiles.map(({ revision, name, kind }) =>
            [revision, kind ? `${name} · ${t(runtimeNames[kind])}` : name])}
            value={selectedProfile?.revision ?? ""} update={(profile) => update({ profile, destination: undefined, doris_output: undefined })} optional />
          {remoteStorage && !direct && <p role="status">{t("Output destination")} · {t(storageLabel)}. {t("Use an approved cluster input and model.")}</p>}
          <LogLevel value={draft.logLevel} change={(logLevel) => update({ logLevel })} />
          <details className="actor-resources">
            <summary>{t("Inference resources")}</summary>
            <div className="field-grid">
              <label>{t("Concurrency")}<input name="concurrency" type="number" min="1" max="1024" required value={draft.concurrency ?? "1"} onChange={(e) => update({ concurrency: e.target.value })} /></label>
              <details><summary>Ray options</summary><label>Prediction map_batches options (JSON)
                <textarea rows={4} spellCheck={false} placeholder='{"map_batches":{}}' value={draft.rayOptions ?? ""} onChange={e => update({rayOptions:e.target.value})} />
              </label></details>
              <label>{t("CPUs per actor")}<input name="num_cpus_per_actor" type="number" min="0" max="1024" step="any" required value={draft.cpus ?? "1"} onChange={(e) => update({ cpus: e.target.value })} /></label>
              <label>{t("GPUs per actor")}<input name="num_gpus_per_actor" type="number" min="0" max="1024" step="any" required value={draft.gpus ?? "0"} onChange={(e) => update({ gpus: e.target.value })} /></label>
            </div>
          </details>
          {profiles.items && predictionProfiles.length === 0 && <p>{t("Configure a local profile in Settings → Runtime for batch prediction.")}</p>}
          {!builtinMode && session.scope && <DatasetSelect label={t("Dataset")} revision={draft.dataset} items={library.items}
            change={item => {
              changeDataset(item?.revision);
              navigation?.navigate("predictions", { section:"new",draft:draftKey,model, dataset: item?.revision });
            }} />}
          {!builtinMode && library.error && <p role="alert">{t(library.error)}</p>}
          {draft.dataset && !builtinMode && <div className="ds-match">
            {dataset && <strong>{dataset.name} · v{dataset.version} · {dataset.definition.connection.resource}</strong>}
            <p>{t("Raw columns")} · {raw.join(", ") || "—"}</p>
            {selected?.fitted && <p>{t("Fitted model columns")} · {features?.join(", ")}</p>}
            {missing.length > 0 && <p role="alert">{t("Missing")} · {missing.join(", ")}</p>}
            {requireTrust && (model === selected?.id ?
              <label><input type="checkbox" checked={trusted} onChange={event => setTrusted(event.target.checked)} />
                {t("I trust this model version and allow its preprocessing code to run.")}</label> :
              <p role="alert">{t("Select and trust a specific model version.")}</p>)}
          </div>}
          {!draft.dataset && <>
          <ConnectionPicker token={token} value={connection} change={(connection) => update({ connection })} />
          {!connection && <label>{t(remoteStorage ? "Shared Parquet path" : "Local test Parquet path")}
            <input key={selected?.example?.path ?? "manual"} name="input_path" value={draft.path ?? selected?.example?.path ?? ""} onChange={(e) => update({ path: e.target.value })} required placeholder="/path/test.parquet" />
          </label>}
          {(!!bindings.items?.length || binding) && <div className="actions">
            <Selector label="Saved input binding" value={binding} update={(binding) => update({ binding })} optional
              values={bindings.items?.map(({ revision, roles }) =>
                [revision, `${revision.slice(0, 8)} · ${roles.test?.features.join(", ") ?? ""}`]) ?? []} />
            <button type="button" disabled={!mapping.items || !selected || action.pending} onClick={applyBinding}>
              {t("Apply binding")}
            </button>
          </div>}
          </>}
          {bindingOutdated && <p role="status">{t("Apply the saved binding for this model or edit the input JSON.")}</p>}
          <PredictionBindings automaticPreprocessing={!!draft.dataset} key={(selected?.id ?? "unselected") + (draft.dataset ?? "")} input={inputBinding} output={outputBinding}
            preprocessing={preprocessing} setPreprocessing={(preprocessing) => update({ preprocessing })} setOutput={setOutputBinding}
            setInput={(value) => { setInputBinding(value); setAppliedVersion(""); }} />
          {!builtinMode && (!selected?.example || connection || draft.dataset) && selected?.algorithm==="x_learner" &&
            <div className="field-grid">
              <label>{t("Outcome column")}<input name="label_column" value={draft.label??""} onChange={e=>update({label:e.target.value})}/></label>
              <label>{t("Treatment column")}<input name="treatment_column" value={draft.treatmentColumn??""} onChange={e=>update({treatmentColumn:e.target.value})}/></label>
              <label>{t("Evaluation row ID")}<input name="evaluation_id" value={draft.evaluationId??""} onChange={e=>update({evaluationId:e.target.value})}/></label>
              <small>{t("Supply all three columns for uplift, or leave them blank for CATE only.")}</small>
            </div>}
          {!builtinMode && (!selected?.example || connection || draft.dataset) && selected?.algorithm==="pu" &&
            <div className="field-grid">
              <label>{t("Independent truth (optional)")}<input name="truth_column" value={draft.truthColumn??""} onChange={e=>update({truthColumn:e.target.value})}/></label>
              {draft.truthColumn && <label>{t("Evaluation row ID")}<input name="evaluation_id" value={draft.evaluationId??""} onChange={e=>update({evaluationId:e.target.value})}/></label>}
              <small>{t("The evaluation label marks confirmed positives. Supply independent truth only when available.")}</small>
            </div>}
          {!builtinMode && (!selected?.example || connection || draft.dataset) && selected?.algorithm !== "kmeans" && selected?.algorithm !== "x_learner" &&
            <label key={"label-" + selected?.id}>{t("Evaluation label column (optional)")}
              <input name="label_column" placeholder="label" value={draft.label ?? ""} onChange={(e) => update({ label: e.target.value })} />
              <small>{t("Included in the result, excluded from model features.")}</small>
            </label>}
          {(direct || directOutputs.length > 0 || (!remoteStorage && (outputs.length > 0 || draft.destination))) && <div className="ds-match">
            <label>{t("Output destination")}
              <select value={direct ? "direct:" + direct : draft.destination?.revision ?? ""} onChange={e=>{
                const value = e.target.value;
                const target = outputs.find(item => item.revision === value);
                update({
                  doris_output: value.startsWith("direct:") ? value.slice(7) : undefined,
                  destination: target ? {revision:target.revision,resource:target.settings.kind==="s3"?"predictions":""} : undefined,
                });
              }}>
                <option value="">{t(storageLabel)}</option>
                {direct && !directOutputs.includes(direct) && <option value={"direct:" + direct} disabled>{direct} · {t("Unavailable")}</option>}
                {directOutputs.map(name => <option key={name} value={"direct:" + name}>{name} · Doris Stream Load</option>)}
                {draft.destination&&!destination&&<option value={draft.destination.revision}>{t("Previous revision")}</option>}
                {!remoteStorage && outputs.map(item=><option key={item.revision} value={item.revision}>{item.name} · {item.settings.kind==="s3"?"S3":"Doris"}</option>)}
              </select>
            </label>
            {draft.destination&&<><code>{destination?.display_location??destination?.location}</code>
            <label>{t(destination?.settings.kind==="doris"?"Output table":"Output prefix")}
              <input required maxLength={512} value={draft.destination.resource} onChange={e=>update({destination:{revision:draft.destination!.revision,resource:e.target.value}})} />
            </label>
            <small>{t(destination?.settings.kind==="doris"?"Use an existing empty table matching the output columns.":"A separate directory is created per attempt.")}</small>
            </>}
          </div>}
          {direct && <small>{t("Use an empty table with matching columns in order. Only scalar outputs are supported.")}</small>}
          <p className="muted">{t(direct ? "Direct Doris writes have no Parquet preview, download or evaluation." : draft.destination?"A local Parquet copy is retained for preview and evaluation.":"Results are written to a separate Parquet directory for each attempt.")}</p>
          <div className="actions">
            {session.scope && <button type="button" disabled={!selected || action.pending} onClick={() => void action.run(async () => {
              const { savedId, ...content } = draft;
              const saved = await saveDraft(token, "prediction", selected?.algorithm ?? model, content, savedId);
              update({ savedId: saved.id });
              refreshDrafts((n) => n + 1);
              return "Draft saved.";
            })}>{t("Save draft")}</button>}
            <button type="submit" value="validate" disabled={!model || !selectedProfile || bindingOutdated || action.pending || datasetBlocked}>{t("Check parameters")}</button>
            <button type="submit" value="predict" className="primary" disabled={!model || !selectedProfile || bindingOutdated || action.pending || datasetBlocked}>{t("Submit prediction")}</button>
          </div>
          </>}
        </fieldset>
      </form>
      {action.feedback}
    </div>
    <aside className="summary-panel">
      <h2>{t("Run summary")}</h2>
      <dl>
        <div><dt>{t("Model")}</dt><dd>{selected?algorithmName(selected.algorithm):"—"}</dd></div>
        <div><dt>{t("Dataset")}</dt><dd>{builtin?.name??dataset?.name??connection?.resource??draft.path??selected?.example?.path??"—"}</dd></div>
        <div><dt>{t("Runtime profile")}</dt><dd>{selectedProfile?.name??"—"}</dd></div>
        <div><dt>{t("Output destination")}</dt><dd>{direct ? direct + " · Doris Stream Load" : draft.destination?(destination?.name??t("Previous revision"))+" · "+draft.destination.resource:t(storageLabel)}</dd></div>
        <div><dt>{t("Concurrency")}</dt><dd>{draft.concurrency??1}</dd></div>
        <div><dt>{t("Log level")}</dt><dd>{draft.logLevel??"INFO"}</dd></div>
      </dl>
      {!!features?.length&&<p>{t("Ordered features")} · {features.join(", ")}</p>}
    </aside>
    </div>
  </article>;
}

export function RuntimeSettings({ token, setDefault, saved, close, disabled }: {
  token: string; setDefault: (id: string | null) => void; saved: () => void; close: () => void; disabled: boolean;
}) {
  const { t } = useStudioText();
  const { defaultId, generation } = useContext(RuntimeContext);
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    if (element?.showModal) element.showModal();
    else if (element) element.open = true;
  }, []);
  const [profile, setProfile] = useState(defaultId ?? "");
  const profiles = usePlatformList<Profile[]>(token, "profiles", generation);
  const targets = usePlatformList<Targets>(token, "targets");
  const selected = profiles.items?.find(({ id }) => id === profile);
  const saving = useAction();
  const error = profiles.error || targets.error;

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    void saving.run(async () => {
      const result = await save<Profile>(token, "profiles", JSON.stringify({
        name: fields.get("Profile name"), target: fields.get("Ray target"),
      }), selected?.id);
      setProfile(result.id);
      saved();
      return "Runtime profile saved.";
    });
  }

  return <dialog ref={dialog} className="connection-drawer runtime-settings" aria-label={t("Settings")}
    onCancel={(event) => { event.preventDefault(); if (!saving.pending) close(); }}>
    <header><h2>{t("Settings")} / {t("Runtime")}</h2>
      <button onClick={close} disabled={saving.pending} aria-label={t("Close")}>×</button>
    </header>
    <div className="drawer-body">
      {error ? <p role="alert">{error}</p> : !profiles.items || !targets.items
        ? <p role="status">{t("Loading runtime profiles…")}</p> : <>
        <label>{t("Project default")}
          <select value={defaultId ?? ""} disabled={disabled || saving.pending} onChange={(event) => setDefault(event.target.value || null)}>
            <option value="">{t("Automatic (local)")}</option>
            {profiles.items.map(({ id, name, target }) => <option key={id} value={id}>{name} · {target}</option>)}
          </select>
        </label>
        <section>
          <h3>{t("Ray execution environments")}</h3>
          <dl className="facts">
            {Object.entries(runtimeNames).map(([kind, label]) => {
              const configured = Object.entries(targets.items?.runtime_kinds ?? {})
                .filter(([, mode]) => mode === kind).map(([name]) => name);
              return <div key={kind}><dt>{t(label)}</dt><dd>{configured.join(", ") ||
                t(targets.items?.runtime_kinds ? "Not configured" : "Not declared by Server")}</dd></div>;
            })}
          </dl>
          <label>{t("Existing profile")}
            <select value={profile} disabled={saving.pending} onChange={(event) => setProfile(event.target.value)}>
              <option value="">{t("New profile")}</option>
              {profiles.items.map(({ id, name }) => <option key={id} value={id}>{name}</option>)}
            </select>
          </label>
          <form key={selected?.revision ?? "new"} onSubmit={submit}>
            <fieldset disabled={saving.pending}>
              <label>{t("Profile name")}<input required name="Profile name" maxLength={128} defaultValue={selected?.name} /></label>
              <label>{t("Ray target")}<select required name="Ray target" defaultValue={selected?.target ?? ""}>
                <option value="">{t("Select…")}</option><Options values={targets.items.clusters.map((name) => {
                  const kind = targets.items?.runtime_kinds?.[name];
                  return [name, kind ? `${name} · ${t(runtimeNames[kind])}` : name];
                })} />
              </select></label>
              <button className="primary">{t("Save runtime profile")}</button>
            </fieldset>
          </form>
          {saving.feedback}
        </section>
      </>}
    </div>
  </dialog>;
}
