import { useStudioText } from "./preferences";
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import type { ReactNode } from "react";
import { findNodeAtLocation, parseTree } from "jsonc-parser";
import { api, isConfigObject, jsonWithObject, jsonWithObjects } from "./api";
import type { Json, JsonObject } from "./api";
import { ScientificFigure, WorkspaceDiscovery, WorkspaceTabs, algorithmName } from "./workbench";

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
  instance: string; environment: string; kind?: TargetKind; prediction_available?: boolean;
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

function usePlatformList<T>(token: string, name: string, generation = 0, poll?: (data: T) => boolean) {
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
  return { run, pending, feedback: <>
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

function SourceEditor({ token, sources, targets, onSave }: {
  token: string; sources: Source[]; targets: string[]; onSave: () => void;
}) {
  const { t } = useStudioText();
  const [selected, setSelected] = useState("");
  const source = sources.find(({ id }) => id === selected);
  const action = useAction();

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    void action.run(async () => {
      await save<Source>(token, "sources", JSON.stringify({
        name: fields.get("Connection name"), target: fields.get("Source target"),
      }), selected);
      onSave();
      return "Connection checked and saved.";
    });
  }

  return <section>
    <h2>{t("Data sources")}</h2>
    <Selector label="Existing connection" values={sources.map((item) => [item.id, item.name])}
      value={selected} update={setSelected} optional />
    <form key={source?.revision ?? "new"} onSubmit={submit}>
      <fieldset disabled={action.pending}>
        <label>{t("Connection name")}<input name="Connection name" required maxLength={128} defaultValue={source?.name} /></label>
        <label>{t("Source target")}<select required name="Source target" defaultValue={source?.target ?? ""}>
          <option value="">{t("Select…")}</option><Options values={targets} />
        </select></label>
        <button className="primary">{selected ? t("Save connection revision") : t("Test and save connection")}</button>
      </fieldset>
    </form>
    {source && <button disabled={action.pending} onClick={() => void action.run(async () => {
      await api(token, `/platform/sources/${source.revision}/check`, { method: "POST" });
      return "Server connection succeeded.";
    })}>{t("Test saved connection")}</button>}
    {action.feedback}
  </section>;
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
    <header className="section-heading">
      <h1>{t("Datasets")}</h1>
      <button className="primary" onClick={() => setMode("create")}>{t("Create dataset")}</button>
    </header>
    <label className="compact-search">{t("Search datasets")}
      <input type="search" value={datasetQuery} onChange={(event) => setDatasetQuery(event.target.value)} />
    </label>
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
        {section === "Filters" && <><h2>{t("Filters")}</h2><pre>{current.filters_json ?? "—"}</pre></>}
        {section === "Revisions" && <>
          <h2>{t("Revisions")}</h2>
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
          <h2>{t("Related runs")}</h2>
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

const dataTabs = ["Sources", "Datasets", "Bindings"] as const;

export function DataWorkspace({ token, train, dataset, selectDataset, openRun, canPredict, predict, runtime }: {
  token: string; train?: (revision: string) => void; dataset?: string; selectDataset?: (revision: string) => void;
  openRun?: (id: string) => void; canPredict?: boolean; predict?: (binding: string) => void;
  runtime?: string;
}) {
  const { t } = useStudioText();
  const [generation, setGeneration] = useState(0);
  const [predictionDraft, setPredictionDraft] = useState<BindingDraft>({});
  const [tab, setTab] = useState<typeof dataTabs[number]>("Datasets");
  const [localDataset, setLocalDataset] = useState("");
  const [predictionBinding, setPredictionBinding] = useState("");
  const targets = usePlatformList<Targets>(token, "targets");
  const sources = usePlatformList<Source[]>(token, "sources", generation);
  const datasets = usePlatformList<Dataset[]>(token, "datasets", generation);
  const { choices, historyError } = useBindingDatasets(token, datasets.items ?? [], predictionDraft);
  const refresh = () => setGeneration((value) => value + 1);
  const error = targets.error || sources.error || datasets.error;
  useEffect(() => { if (dataset) setTab("Datasets"); }, [dataset]);
  if (error) return <p role="alert">{error}</p>;
  if (!targets.items || !sources.items || !datasets.items) return <p role="status">{t("Loading data sources…")}</p>;
  return <article className="platform">
    <WorkspaceTabs label="Data" tabs={dataTabs} value={tab} change={setTab} />
    <div hidden={tab !== "Sources"} role="tabpanel" aria-label={t("Sources")}>
      <SourceEditor token={token} targets={targets.items.sources} sources={sources.items} onSave={refresh} />
    </div>
    <div hidden={tab !== "Datasets"} role="tabpanel" aria-label={t("Datasets")}>
      <DatasetEditor token={token} sources={sources.items} datasets={datasets.items} onSave={refresh} train={train}
        revision={dataset ?? localDataset} select={selectDataset ?? setLocalDataset} openRun={openRun} runtime={runtime} predict={canPredict ? (revision) => {
          setPredictionDraft({ test: { ...EMPTY_ROLE, revision } });
          setPredictionBinding("");
          setTab("Bindings");
        } : undefined} />
    </div>
    {tab === "Bindings" && <div role="tabpanel" aria-label={t("Bindings")}>
      <BindingEditor token={token} workflow="prediction" datasets={choices}
        mappings={predictionDraft} update={setPredictionDraft} historyError={historyError} onSavedSelection={setPredictionBinding} />
      {canPredict && predictionBinding && predict && <button className="primary" onClick={() => predict(predictionBinding)}>
        {t("Use binding in prediction")}
      </button>}
    </div>}
  </article>;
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

function RoleMapping({ role, datasets, workflow, mapping, update }: {
  role: string; datasets: Dataset[]; workflow: string; mapping: RoleDraft;
  update: (mapping: RoleDraft) => void;
}) {
  const { t } = useStudioText();
  const dataset = datasets.find(({ revision }) => revision === mapping.revision);
  const columns = dataset?.columns ?? [];
  const fieldLabel = (field: string) => `${t(role)} ${t(field)}`;
  return <fieldset>
    <legend>{t(role)}</legend>
    <Selector label={`${role} dataset`} displayLabel={fieldLabel("dataset")} values={datasets.map(({ revision, name }) => [revision, name])}
      value={mapping.revision} update={(revision) => update({ ...EMPTY_ROLE, revision })} optional={role === "validation"} />
    {dataset && <>
      <label>{t("Ordered features")}
        <input name={`${role} features`} required aria-describedby={`${role}-columns`}
          value={mapping.features} onChange={(event) => update({ ...mapping, features: event.target.value })} />
        <small id={`${role}-columns`}>{t("Comma-separated. Available:")} {columns.join(", ")}</small>
      </label>
      {workflow !== "prediction" && <Selector label={`${role} label`} displayLabel={fieldLabel("label")} values={columns}
        value={mapping.label} update={(label) => update({ ...mapping, label })} />}
      {workflow !== "xgboost" && <Selector label={`${role} identity`} displayLabel={fieldLabel("identity")} values={columns}
        value={mapping.identity} update={(identity) => update({ ...mapping, identity })} />}
      {workflow === "x_learner" && <Selector label={`${role} treatment`} displayLabel={fieldLabel("treatment")} values={columns}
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

function BindingEditor({ token, workflow, datasets, configuration, mappings, update, historyError, onSavedSelection, initialBinding }: {
  token: string; workflow: string; datasets: Dataset[]; configuration?: string;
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
  const roles = workflow === "prediction" ? ["test"] : workflow === "xgboost" ? ["train", "validation"] : ["train"];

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
      const bindings: JsonObject = Object.fromEntries(roles.flatMap((role) => {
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
        {roles.map((role) => <RoleMapping key={role} role={role} datasets={datasets} workflow={workflow}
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
  requests: Map<string, string>;
  abort: AbortController;
}

interface TrainingResources { workers: string; cpus: string }
export interface TrainingSetup extends TrainingResources {
  profile: string; binding: string; inputMode: "sdk" | "binding";
  step?: typeof trainingSteps[number];
}

interface GuidedTraining {
  setup?: TrainingSetup;
  defaultProfile: string;
  parameters: ReactNode;
  chooseAlgorithm: ReactNode;
  updateSetup: (setup: TrainingSetup) => void;
  saveDraft: () => void;
  needsOutput?: boolean;
  configurationValidated?: boolean;
}

const trainingSteps = ["Data", "Algorithm", "Runtime", "Review"] as const;

function sdkInputSummary(raw: string, role: "train" | "validation") {
  if (!isConfigObject(raw)) return undefined;
  const inputs: JsonObject = JSON.parse(raw);
  const input = inputs[role];
  if (!input || typeof input !== "object" || Array.isArray(input)) return undefined;
  const ingestion = input.ingestion;
  const features = input.features;
  if (!ingestion || typeof ingestion !== "object" || Array.isArray(ingestion) ||
    !Array.isArray(features) || !features.length || !features.every((item) => typeof item === "string" && item.trim())) {
    return undefined;
  }
  const source = ingestion.source;
  return {
    source: source && typeof source === "object" && !Array.isArray(source) && typeof source.type === "string"
      ? source.type : undefined,
    features: features.length,
    label: typeof input.label === "string" ? input.label : undefined,
  };
}

export function TrainingInputs({ token, workflow, configuration, draft, onDraftChange, openRun, session,
  sdkDraft, onSdkDraftChange, guided }: {
  token: string; workflow: string; configuration: string;
  draft?: BindingDraft; onDraftChange?: (draft: BindingDraft) => void;
  openRun?: (id: string) => void;
  session?: TrainingSession;
  sdkDraft?: string; onSdkDraftChange?: (draft: string) => void;
  guided?: GuidedTraining;
}) {
  const { t } = useStudioText();
  const datasets = usePlatformList<Dataset[]>(token, "datasets");
  const profiles = usePlatformList<Profile[]>(token, "profiles");
  const [profile, setProfile] = useState("");
  const [savedBinding, setSavedBinding] = useState("");
  const [inputMode, setInputMode] = useState(draft?.train?.revision ? "binding" : "sdk");
  const [busy, setBusy] = useState(false);
  const [localDraft, setLocalDraft] = useState<BindingDraft>({});
  const [localSdkDraft, setLocalSdkDraft] = useState("");
  const [localSession] = useState<TrainingSession>(() => ({ requests: new Map(), abort: new AbortController() }));
  const mappings = draft ?? localDraft;
  const { choices, historyError } = useBindingDatasets(token, datasets.items ?? [], mappings);
  const trainRevision = mappings.train?.revision || "";
  const setup = guided?.setup ?? {
    profile: guided?.defaultProfile ?? profile, binding: savedBinding,
    inputMode: (inputMode === "binding" ? "binding" : "sdk") as TrainingSetup["inputMode"],
    workers: "1", cpus: "1",
  };
  const step = guided?.setup?.step ?? "Data";
  const setStep = (step: typeof trainingSteps[number]) => guided?.updateSetup({ ...setup, step });
  const selected = profiles.items?.find(({ revision }) => revision === setup.profile);
  const sdkInputs = sdkDraft ?? localSdkDraft;
  const setSdkInputs = onSdkDraftChange ?? setLocalSdkDraft;
  const updateSetup = (changes: Partial<TrainingSetup>) => guided?.updateSetup({ ...setup, ...changes });
  const bindingEditor = <BindingEditor key={workflow} token={token} workflow={workflow} datasets={choices}
    configuration={guided ? undefined : configuration} mappings={mappings} update={onDraftChange ?? setLocalDraft}
    initialBinding={guided?.setup?.binding} historyError={historyError}
    onSavedSelection={guided ? (binding) => updateSetup({ binding }) : setSavedBinding} />;
  const error = datasets.error || profiles.error;
  if (error) return <p role="alert">{error}</p>;
  if (!datasets.items || !profiles.items) return <p role="status">{t("Loading training inputs…")}</p>;
  if (guided) {
    const train = choices.find(({ revision }) => revision === trainRevision);
    const validation = choices.find(({ revision }) => revision === mappings.validation?.revision);
    const stage = trainingSteps.indexOf(step);
    const usesSDKInputs = setup.inputMode === "sdk";
    const sdkTrain = usesSDKInputs ? sdkInputSummary(sdkInputs, "train") : undefined;
    const sdkValidation = usesSDKInputs ? sdkInputSummary(sdkInputs, "validation") : undefined;
    const validInput = usesSDKInputs ? Boolean(sdkTrain) : Boolean(setup.binding);
    const featureCount = usesSDKInputs ? sdkTrain?.features :
      mappings.train?.features.split(",").filter((value) => value.trim()).length;
    const workers = Number(setup.workers);
    const cpus = Number(setup.cpus);
    const validRuntime = Boolean(selected) && Number.isInteger(workers) && workers >= 1 &&
      workers <= 1024 && Number.isFinite(cpus) && cpus >= .1 && cpus <= 1024;
    const validConfig = isConfigObject(configuration);
    const config: { output?: { bundle_uri?: unknown }; ray?: { storage_path?: unknown } } =
      validConfig ? JSON.parse(configuration) : {};
    const output = typeof config.output?.bundle_uri === "string" ? config.output.bundle_uri : "—";
    const storage = typeof config.ray?.storage_path === "string" ? config.ray.storage_path : "—";
    return <article className="platform">
      <header className="section-heading page-heading">
        <h1>{t("Create training run")}</h1><button onClick={guided.saveDraft}>{t("Save draft")}</button>
      </header>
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
            {step === "Data" && guided.chooseAlgorithm}
            <Selector label="Training input"
              values={[["sdk", t("SDK inputs (JSON)")], ["binding", t("Saved dataset binding")]]}
              value={setup.inputMode} update={(mode) => updateSetup({ inputMode: mode === "binding" ? "binding" : "sdk" })} />
            {setup.inputMode === "binding" ? bindingEditor : <label>{t("SDK inputs")}
              <textarea value={sdkInputs} rows={8} onChange={(event) => setSdkInputs(event.target.value)} />
            </label>}
            {usesSDKInputs && sdkInputs.trim() && !sdkTrain &&
              <p role="status">{t("Provide a train input with ingestion and ordered features.")}</p>}
          </section>
          <section className="model-parameters" hidden={step !== "Algorithm"}>
            {step === "Algorithm" && guided.chooseAlgorithm}
            {guided.parameters}
          </section>
          <section hidden={step !== "Runtime"}>
            <h2>{t("Training environment")}</h2>
            <Selector label="Runtime profile"
              values={profiles.items.map(({ revision, name, kind }) =>
                [revision, kind ? `${name} · ${t(runtimeNames[kind])}` : name])}
              value={setup.profile} update={(revision) => updateSetup({ profile: revision })} optional />
            {!profiles.items.length && <p>{t("Save a profile in Runtime to check the target environment.")}</p>}
          </section>
          {selected && <div hidden={step !== "Runtime" && step !== "Review"}>
            <RuntimeCheckPanel key={`${workflow}/${selected.revision}/${trainRevision}`} token={token}
              profile={selected} datasets={choices} initialDatasetRevision={trainRevision} algorithm={workflow}
              guided={{ formId: "training-runtime", resources: setup, update: updateSetup, busy: setBusy,
                showControls: step === "Runtime" }}
              training={openRun ? { binding: setup.binding, configuration, openRun, session: session ?? localSession,
                sdkInputs, setSdkInputs, inputMode: setup.inputMode, setInputMode } : undefined} />
          </div>}
          <section hidden={step !== "Review"}>
            <h2>{t("Review")}</h2>
            <dl className="facts">
              <div><dt>{t("Bundle location")}</dt><dd><code>{output}</code></dd></div>
              <div><dt>{t("Ray Train storage")}</dt><dd><code>{storage}</code></dd></div>
              <div><dt>{t("Workers")}</dt><dd>{setup.workers || "—"}</dd></div>
              <div><dt>{t("CPUs per worker")}</dt><dd>{setup.cpus || "—"}</dd></div>
            </dl>
            <p className="muted">{t("Submitting uses the selected runtime. Review the input and output paths before proceeding.")}</p>
            {guided.needsOutput && (output === "—" || storage === "—") &&
              <p role="status">{t("Set new Bundle and checkpoint paths in the algorithm configuration.")}</p>}
          </section>
        </div>
        <aside className="summary-panel">
          <h2>{t("Run summary")}</h2>
          <dl>
            <div><dt>{t("Algorithms")}</dt><dd>{workflow}</dd></div>
            <div><dt>{t("Training input")}</dt><dd>{usesSDKInputs
              ? (sdkTrain?.source ?? t("SDK inputs (JSON)")) : train?.name ?? "—"}</dd></div>
            <div><dt>{t("Label")}</dt><dd>{(usesSDKInputs ? sdkTrain?.label : mappings.train?.label) || "—"}</dd></div>
            <div><dt>{t("Features")}</dt><dd>{featureCount ?? "—"}</dd></div>
            <div><dt>{t("Validation")}</dt><dd>{usesSDKInputs
              ? sdkValidation?.source ?? (sdkValidation ? t("SDK validation input") : "—")
              : validation?.name ?? "—"}</dd></div>
            <div><dt>{t("Runtime profile")}</dt><dd>{selected?.name ?? "—"}</dd></div>
            <div><dt>{t("Configuration")}</dt><dd>{t(guided.configurationValidated === undefined
              ? "Unchecked" : guided.configurationValidated ? "Verified" : "Unverified")}</dd></div>
          </dl>
          <ScientificFigure compact />
        </aside>
      </div>
      <footer className="section-heading wizard-footer">
        <button disabled={stage === 0 || busy} onClick={() => setStep(trainingSteps[stage - 1])}>{t("Back")}</button>
        {step === "Review"
          ? <button className="primary" type="submit" form="training-runtime" value="train"
              disabled={busy || !validInput || !validConfig || !validRuntime ||
                Boolean(guided.needsOutput && (output === "—" || storage === "—"))}>{t("Submit training")}</button>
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
            value={profile} update={setProfile} optional />
        : <p>{t("Save a profile in Runtime to check the target environment.")}</p>}
      {selected && <RuntimeCheckPanel key={`${selected.revision}/${trainRevision}`} token={token}
        profile={selected} datasets={choices} initialDatasetRevision={trainRevision} algorithm={workflow}
        training={openRun ? { binding: savedBinding, configuration, openRun, session: session ?? localSession,
          sdkInputs, setSdkInputs,
          inputMode, setInputMode } : undefined} />}
    </section>
  </>;
}

function RuntimeCheckPanel({ token, profile, datasets, initialDatasetRevision = "", disabled = false, training,
  algorithm = "xgboost", guided }: {
  token: string; profile: Profile; datasets: Dataset[]; initialDatasetRevision?: string; disabled?: boolean;
  training?: { binding: string; configuration: string; openRun: (id: string) => void; session: TrainingSession;
    sdkInputs: string; setSdkInputs: (value: string) => void; inputMode: string; setInputMode: (value: string) => void };
  algorithm?: string;
  guided?: { formId: string; resources: TrainingResources; update: (changes: Partial<TrainingResources>) => void;
    busy: (pending: boolean) => void; showControls: boolean };
}) {
  const { t } = useStudioText();
  const [datasetRevision, setDatasetRevision] = useState(initialDatasetRevision);
  const [result, setResult] = useState<RuntimeResult>();
  const checking = useAction();
  const mounted = useRef(false);
  const setBusy = guided?.busy;
  useEffect(() => {
    setBusy?.(checking.pending);
    return () => setBusy?.(false);
  }, [setBusy, checking.pending]);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const hasSelectedDataset = datasets.some(({ revision }) => revision === datasetRevision);

  function check(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (checking.pending || disabled) return;
    const fields = new FormData(event.currentTarget);
    const resources = {
      workers: Number(fields.get("Workers")), cpus_per_worker: Number(fields.get("CPUs per worker")),
    };
    if ((event.nativeEvent as SubmitEvent).submitter?.getAttribute("value") === "train" && training) {
      void checking.run(async () => {
        if (!isConfigObject(training.configuration)) throw new Error("Enter a valid algorithm configuration.");
        const request: JsonObject = { algorithm, profile_revision: profile.revision, ...resources };
        const objects: Record<string, string> = { config: training.configuration };
        if (training.inputMode === "sdk") {
          if (!isConfigObject(training.sdkInputs)) throw new Error("Enter SDK inputs as a JSON object.");
          objects.sdk_inputs = training.sdkInputs;
        } else {
          if (!training.binding) throw new Error("Load or save a binding before submitting.");
          request.binding_revision = training.binding;
        }
        const payload = jsonWithObjects(request, objects);
        const { requests, abort } = training.session;
        const key = requests.get(payload) ?? crypto.randomUUID();
        requests.set(payload, key);
        const run = await api<{ id: string }>(token, "/platform/runs", {
          method: "POST", signal: abort.signal,
          body: jsonWithObjects({ ...request, request_key: key }, objects),
        });
        if (mounted.current && !abort.signal.aborted && requests.get(payload) === key) {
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
    <form hidden={guided && !guided.showControls} id={guided?.formId} onSubmit={check} onChange={() => setResult(undefined)}>
      <fieldset disabled={checking.pending || disabled}>
        <Selector label="Probe dataset"
          values={datasets.map(({ revision, name }) => [revision, `${name} · ${revision.slice(0, 8)}`])}
          value={hasSelectedDataset ? datasetRevision : ""} update={setDatasetRevision} optional={Boolean(training)} />
        <label>{t("Workers")}{guided
          ? <input name="Workers" required type="number" min={1} max={1024} value={guided.resources.workers}
              onChange={(event) => guided.update({ workers: event.target.value })} />
          : <input name="Workers" required type="number" min={1} defaultValue={1} />}</label>
        <label>{t("CPUs per worker")}{guided
          ? <input name="CPUs per worker" required type="number" min={.1} max={1024} step="any" value={guided.resources.cpus}
              onChange={(event) => guided.update({ cpus: event.target.value })} />
          : <input name="CPUs per worker" required type="number" min={.1} step="any" defaultValue={1} />}</label>
        <button className="primary" disabled={!hasSelectedDataset} value="probe">{checking.pending ? t("Working…") : t("Check Worker read")}</button>
        {training && !guided && <>
          <Selector label="Training input" values={[["sdk", t("SDK inputs (JSON)")], ["binding", t("Saved dataset binding")]]}
            value={training.inputMode} update={training.setInputMode} />
          {training.inputMode === "sdk" && <label>{t("SDK inputs")}
            <textarea value={training.sdkInputs} rows={6} onChange={(event) => training.setSdkInputs(event.target.value)}
              placeholder='{"train":{"ingestion":{"engine":"tributo.ray_data","source":{"type":"parquet","path":"/path/train.parquet"}},"features":["signal"],"label":"label"}}' />
          </label>}
          {training.inputMode === "binding" && !training.binding && <p>{t("Load or save a binding to submit training.")}</p>}
          <button disabled={training.inputMode === "sdk" ? !training.sdkInputs.trim() : !training.binding} value="train">{t("Submit training")}</button>
        </>}
      </fieldset>
    </form>
    {checking.feedback}
    {result && hasSelectedDataset && <>
      <p role="status">{result.evidence.reason}</p>
      <dl className="facts">
        <div><dt>{t("Worker read")}</dt><dd>{result.evidence.read ? t("Verified") : t("Unverified")}</dd></div>
        <div><dt>{t("Worker CPU capacity")}</dt><dd>{t(result.resources.replaceAll("_", " "))}</dd></div>
        <div><dt>{algorithm === "x_learner" ? "X-Learner" : "XGBoost"} {t("dependency")}</dt><dd>{t(result.evidence.algorithm_dependency.replaceAll("_", " "))}</dd></div>
        <div><dt>{t("Installed distributions")}</dt><dd>{Object.entries(result.evidence.packages).map(([name, versions]) =>
          `${name} ${[...new Set(versions)].join(", ")}`).join(" · ") || t("Unknown")}</dd></div>
      </dl>
    </>}
  </div>;
}

interface RunSummary {
  id: string; created_at: string; state: string;
  algorithm?: string | null; profile_revision?: string | null;
}

function RunTable({ runs, selected, open, comparison }: {
  runs: RunSummary[]; selected?: string; open: (id: string) => void;
  comparison?: { ids: string[]; toggle: (id: string) => void };
}) {
  const { t, locale } = useStudioText();
  const showAlgorithm = runs.some(({ algorithm }) => algorithm);
  return <div className="table-scroll">
    <table className="record-table">
      <thead><tr>
        {comparison && <th scope="col">{t("Select")}</th>}
        <th scope="col">{t("Run")}</th>{showAlgorithm && <th scope="col">{t("Algorithm")}</th>}
        <th scope="col">{t("Status")}</th><th scope="col">{t("Created")}</th>
      </tr></thead>
      <tbody>{runs.map(({ id, state, created_at, algorithm }) => <tr key={id}>
        {comparison && <td>{state === "succeeded" && <input type="checkbox"
          aria-label={`${t("Select run")} ${id}`} checked={comparison.ids.includes(id)}
          disabled={comparison.ids.length >= 4 && !comparison.ids.includes(id)}
          onChange={() => comparison.toggle(id)} />}</td>}
        <td><button aria-current={selected === id ? "true" : undefined} aria-label={`${t("Open run")} ${id}`}
          data-run-id={id} onClick={() => open(id)}><code>{id.slice(0, 8)}</code></button></td>
        {showAlgorithm && <td>{algorithm ?? "—"}</td>}
        <td className="run-status">{t(state.replaceAll("_", " "))}</td>
        <td><time dateTime={created_at}>{new Date(created_at).toLocaleString(locale)}</time></td>
      </tr>)}</tbody>
    </table>
  </div>;
}

export function OverviewWorkspace({ token, canSubmit, openRun, openData, openRuntime,
  openRuns, start, dataset, runtime, recentDatasets, catalog,
  sourceTypes }: {
  token: string; canSubmit: boolean; openRun: (id: string) => void;
  openData: (revision?: string) => void; openRuntime: () => void;
  openRuns: () => void; start?: (revision?: string) => void; dataset: string;
  runtime: string;
  recentDatasets: string[]; catalog: string[];
  sourceTypes: string[];
}) {
  const { t } = useStudioText();
  const history = usePlatformList<RunSummary[]>(token, canSubmit ? "runs" : "");
  const datasets = usePlatformList<Dataset[]>(token, "datasets");
  const sources = usePlatformList<Source[]>(token, "sources");
  const profiles = usePlatformList<Profile[]>(token, "profiles");
  const selected = datasets.items?.find(({ revision }) => revision === dataset) ??
    recentDatasets.flatMap((id) => datasets.items?.filter(({ revision }) => revision === id) ?? [])[0];
  const recent = recentDatasets.flatMap((id) => datasets.items?.filter(({ revision }) => revision === id) ?? []);
  const target = profiles.items?.find(({ revision }) => revision === runtime);
  const lastCompleted = history.items?.find(({ profile_revision, state }) =>
    profile_revision === target?.revision && state === "succeeded");
  const observed = usePlatformList<{ attempts: RunAttempt[] }>(token,
    lastCompleted ? `runs/${encodeURIComponent(lastCompleted.id)}` : "");
  const workers = observed.items?.attempts[0]?.receipt?.execution_receipt?.workers;
  const nodes = workers && new Set(workers.map(({ node_id }) => node_id).filter(Boolean));
  const recentRun = history.items?.[0];
  const displayedDatasets = recent.length ? recent : datasets.items?.slice(0, 6) ?? [];
  return <article className="platform">
    <header className="section-heading page-heading">
      <h1>{t("Workspace")}</h1>
    </header>
    <dl className="metric-strip">
      <div><dt>{t("Recent training runs")}</dt><dd>{history.items?.length ?? "—"}</dd></div>
      <div><dt>{t("Datasets")}</dt><dd>{datasets.items?.length ?? "—"}</dd></div>
      <div><dt>{t("Algorithm library")}</dt><dd>{catalog.length}</dd></div>
      <div><dt>{t("Runtime profiles")}</dt><dd>{profiles.items?.length ?? "—"}</dd></div>
    </dl>
    <WorkspaceDiscovery sourceTypes={sourceTypes} algorithms={catalog} />
    {(selected || recentRun) && <section className="continue-work">
      <div>
        <p className="eyebrow">{t("Continue working")}</p>
        {selected ? <>
          <h2>{selected.name}</h2>
          <p className="muted">{sources.items?.find(({ revision }) => revision === selected.source_revision)?.name ?? "—"}
            {" / "}<code>{selected.table}</code> / {selected.columns.length} {t("Columns")}</p>
          <div className="actions">
          <button className="primary" onClick={() => openData(selected.revision)}>{t("Open dataset")}</button>
          {start && <button onClick={() => start(selected.revision)}>{t("Train with this dataset")}</button>}
          </div>
        </> : recentRun && <>
          <h2>{t("Training run")} <code>{recentRun.id.slice(0, 8)}</code></h2>
          <p className="muted">{recentRun.algorithm ?? "—"} · {t(recentRun.state.replaceAll("_", " "))}</p>
          <button className="primary" onClick={() => openRun(recentRun.id)}>{t("Open run")}</button>
        </>}
      </div>
      <ScientificFigure compact />
    </section>}
    <div className="module-grid overview-dashboard">
      <div className="platform">
        <div className="dashboard-panel">
          <header className="section-heading">
            <h2>{t("Recent training runs")}</h2>
            {canSubmit && <button className="text-button" onClick={openRuns}>{t("View all runs")}</button>}
          </header>
          {!canSubmit && <p>{t("Training submission is unavailable for this connection.")}</p>}
          {history.error && <p role="alert">{t(history.error)}</p>}
          {canSubmit && !history.items && !history.error && <p role="status">{t("Loading training runs…")}</p>}
          {history.items?.length === 0 && <p>{t("No training runs yet.")}</p>}
          {!!history.items?.length && <RunTable runs={history.items.slice(0, 8)} open={openRun} />}
        </div>
        <div className="dashboard-panel">
          <header className="section-heading">
            <h2>{t(recent.length ? "Recent datasets" : "Datasets")}</h2>
            <button className="text-button" onClick={() => openData()}>{t("Open data workspace")}</button>
          </header>
          {datasets.error && <p role="alert">{t(datasets.error)}</p>}
          {datasets.items && displayedDatasets.length === 0 && <p>{t("No datasets saved.")}</p>}
          {!!displayedDatasets.length && <ul className="object-list">{displayedDatasets.slice(0, 6).map((item) => <li key={item.revision}>
            <button className="text-button" onClick={() => openData(item.revision)}>{item.name}</button>
            <span className="muted">{sources.items?.find(({ revision }) => revision === item.source_revision)?.name ?? "—"}</span>
            <code>{item.revision.slice(0, 8)}</code>
          </li>)}</ul>}
        </div>
      </div>
      <aside className="dashboard-panel summary-panel">
        <header className="section-heading">
          <h2>{t("Runtime")}</h2>
          <button className="text-button" onClick={openRuntime}>{t("Check runtime")}</button>
        </header>
        {profiles.error && <p role="alert">{t(profiles.error)}</p>}
        {target ? <dl>
          <div><dt>{t("Runtime profile")}</dt><dd>{target.name}</dd></div>
          <div><dt>{t("Environment")}</dt><dd>{target.environment}</dd></div>
          <div><dt>{t("Workers in last completed run")}</dt><dd>{workers?.length ?? "—"}</dd></div>
          <div><dt>{t("Nodes in last completed run")}</dt><dd>{nodes?.size || "—"}</dd></div>
          {lastCompleted && <div><dt>{t("Last completed run")}</dt><dd>
            <button className="text-button" onClick={() => openRun(lastCompleted.id)}><code>{lastCompleted.id.slice(0, 8)}</code></button>
          </dd></div>}
        </dl> : <p>{t("No runtime profile selected.")}</p>}
      </aside>
    </div>
  </article>;
}

interface RunAttempt {
  id: string; number: number; state: string; submission_id: string;
  cancel_requested: boolean; diagnostic?: string; first_error?: string; stages: string[];
  bundle_root: string; storage_path: string;
  configuration_json?: string;
  profile?: { name: string; revision: string; kind?: TargetKind };
  receipt?: {
    metrics: JsonObject; bundle: { canonical_uri: string };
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
  algorithm: string;
  configuration_json: string;
  sdk_inputs_json: string | null;
  binding_revision?: string | null;
  profile_revision: string;
  workers: number;
  cpus_per_worker: number;
  roles: SavedBinding["roles"];
}

const attemptTabs = ["Overview", "Metrics", "Logs", "Configuration", "Artifacts"] as const;

function MetricHistory({ metrics }: { metrics: JsonObject }) {
  const { t, locale } = useStudioText();
  const series = Object.entries(metrics).flatMap(([name, value]) =>
    Array.isArray(value) && value.length > 1 && value.every((item) => typeof item === "number" && Number.isFinite(item))
      ? [{ name, values: value as number[] }] : []);
  const groups = new Map<string, typeof series>();
  for (const item of series) {
    const metric = item.name.replace(/^(?:train|validation)[_-]/, "");
    const group = groups.get(metric);
    if (group) group.push(item);
    else groups.set(metric, [item]);
  }
  const format = new Intl.NumberFormat(locale, { maximumSignificantDigits: 8 });
  const scalars = Object.entries(metrics).filter((entry): entry is [string, number] => typeof entry[1] === "number");
  return <>
    {groups.size > 0 && <div className="module-grid metric-panels">{Array.from(groups, ([metric, group]) => {
      const points = group.flatMap(({ values }) => values);
      const min = points.reduce((lowest, value) => Math.min(lowest, value), Infinity);
      const max = points.reduce((highest, value) => Math.max(highest, value), -Infinity);
      const count = group.reduce((longest, { values }) => Math.max(longest, values.length), 0);
      return <figure className="metric-chart" key={metric}>
      <h3>{metric}</h3>
      <svg viewBox="0 0 440 166" role="img" aria-label={`${metric} · ${t("Recorded training metrics by round")}`}>
        {[18, 49, 80, 111].map((y) => <path key={y} d={`M62 ${y}H428`} className="metric-gridline" />)}
        <path d="M62 18V142H428" className="metric-axis" />
        <text x="4" y="22">{format.format(max)}</text><text x="4" y="142">{format.format(min)}</text>
        <text x="62" y="161">1</text><text x="390" y="161">{format.format(count)}</text>
        {group.map(({ name, values }, index) => <polyline key={name}
          strokeDasharray={index % 2 === 0 ? undefined : "4 3"} className={`metric-tone-${index % 3}`}
          points={values.map((value, round) =>
            `${62 + round / (count - 1) * 366},${max === min ? 80 : 142 - (value - min) / (max - min) * 124}`).join(" ")} />)}
      </svg>
      <figcaption>{group.map(({ name }, index) => <span key={name}>
        <span className={`series-key series-key-${index}`} />{name}
      </span>)}</figcaption>
    </figure>;
    })}</div>}
    {scalars.length ? <dl className="facts">{scalars.map(([name, value]) =>
      <div key={name}><dt>{name}</dt><dd>{format.format(value)}</dd></div>)}</dl>
      : !series.length && <p>{t("No training metrics were returned.")}</p>}
  </>;
}

function RunComparison({ runs, close }: {
  runs: { id: string; attempt: RunAttempt }[]; close: () => void;
}) {
  const { t, locale } = useStudioText();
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
      typeof value === "number" && (key.startsWith("train-") || key.startsWith("validation-")) ? [key] : [],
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
          {typeof value === "number" ? value.toLocaleString(locale, { maximumSignificantDigits: 10 }) : value ?? "—"}
        </td>)}
      </tr>)}</tbody>
    </table></div>;
  }
  const metrics = rows.filter(({ metric }) => metric);
  const chartMetrics = sameInputs ? metrics.filter(({ values }) =>
    values.every((value) => typeof value === "number" && Number.isFinite(value))) : [];
  return <section className="comparison-board" aria-labelledby="comparison-heading">
    <header className="section-heading">
      <h2 id="comparison-heading">{t("Run comparison")}</h2>
      <button onClick={close}>{t("Close comparison")}</button>
    </header>
    {!sameDefinition && <p>{t("Metric definitions differ or are unavailable.")}</p>}
    {sameDefinition && !sameInputs && <p>{t("Input revisions differ or are unverified.")}</p>}
    {sameDefinition && !metricKeys.length && <p>{t("No comparable metrics were recorded.")}</p>}
    {metrics.length > 0 && <div className="dashboard-panel">{renderRows(metrics, "Metrics")}</div>}
    {chartMetrics.length > 0 && <div className="module-grid">
      {chartMetrics.slice(0, 4).map(({ label, values }) => {
        const numbers = values as number[];
        const low = Math.min(0, ...numbers);
        const high = Math.max(0, ...numbers);
        return <div className="dashboard-panel" key={label}>
          <h3>{label}</h3>
          <ul className="comparison-bars">{numbers.map((value, index) => <li key={runs[index].id}>
            <code>{runs[index].id.slice(0, 8)}</code>
            <meter className={`series-key-${index}`} min={low} max={high || 1} value={value}
              aria-label={`${label} · ${runs[index].id}`} />
            <span>{value.toLocaleString(locale, { maximumSignificantDigits: 8 })}</span>
          </li>)}</ul>
        </div>;
      })}
    </div>}
    <div className="dashboard-panel">
      <h3>{t("Parameters")}</h3>
      {renderRows(rows.filter(({ metric }) => !metric), "Parameters")}
    </div>
  </section>;
}

export function TrainingRuns({ token, run, select, duplicate, start, visible = true, comparisonView = false }: {
  token: string; run: string; select: (id: string) => void;
  duplicate?: (draft: RunDraft) => void; start?: () => void; visible?: boolean;
  comparisonView?: boolean;
}) {
  const { t, locale } = useStudioText();
  const [generation, setGeneration] = useState(0);
  const [logs, setLogs] = useState<{ attempt: string; available: boolean; lines: string[] }>();
  const [query, setQuery] = useState("");
  const [state, setState] = useState("");
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [comparison, setComparison] = useState<{ id: string; attempt: RunAttempt }[]>([]);
  const [sort, setSort] = useState<"newest" | "oldest">("newest");
  const [tab, setTab] = useState<typeof attemptTabs[number]>("Overview");
  const [attemptId, setAttemptId] = useState("");
  const listPosition = useRef(0);
  const focusRun = useRef("");
  const runList = useRef<HTMLElement>(null);
  const compareButton = useRef<HTMLButtonElement>(null);
  const compareRequest = useRef<AbortController | null>(null);
  const detailRequest = useRef<AbortController | null>(null);
  const compareAction = useAction();
  const history = usePlatformList<RunSummary[]>(token, visible && !run ? "runs" : "", generation);
  const detail = usePlatformList<{ created_at?: string; attempts: RunAttempt[] }>(
    token, visible && run ? `runs/${encodeURIComponent(run)}` : "", generation);
  const action = useAction();
  const current = detail.items?.attempts[0];
  const active = current && ["pending_submission", "submitting", "queued", "running"].includes(current.state);
  const viewed = detail.items?.attempts.find(({ id }) => id === attemptId) ?? current;
  const timing = usePlatformList<AttemptTiming>(token,
    visible && run && viewed && tab === "Overview"
      ? `runs/${encodeURIComponent(run)}/attempts/${encodeURIComponent(viewed.id)}/timing` : "",
    viewed && ["pending_submission", "submitting", "queued", "running"].includes(viewed.state) ? generation : 0);
  const states = Array.from(new Set(history.items?.map((item) => item.state) ?? [])).sort();
  const matching = history.items?.filter((item) =>
    (!comparisonView || item.state === "succeeded") &&
    (comparisonView || !state || item.state === state) && item.id.toLowerCase().includes(query.trim().toLowerCase())) ?? [];
  const visibleRuns = sort === "oldest" ? [...matching].reverse() : matching;
  const refresh = () => setGeneration((value) => value + 1);
  useEffect(() => {
    if (!visible) return;
    const timer = window.setInterval(() => setGeneration((value) => value + 1), 4000);
    return () => window.clearInterval(timer);
  }, [visible]);
  useEffect(() => { setTab("Overview"); setAttemptId(""); setLogs(undefined); }, [run]);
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
      if (!controller.signal.aborted && result) setComparison(result);
      return "";
    });
  }

  function operate(operation: "retry" | "cancel" | "recheck-result") {
    void action.run(async () => {
      await save(token, `runs/${encodeURIComponent(run)}/${operation}`, "{}");
      refresh();
      return {
        cancel: "Cancellation requested.",
        retry: "A new Attempt was queued.",
        "recheck-result": "Result check requested.",
      }[operation];
    });
  }

  function loadLogs(id: string) {
    detailRequest.current?.abort();
    const controller = new AbortController();
    detailRequest.current = controller;
    void action.run(async () => {
      const result = await api<{ available: boolean; lines: string[] }>(token,
        `/platform/runs/${encodeURIComponent(run)}/attempts/${encodeURIComponent(id)}/logs`, { signal: controller.signal })
        .catch((error) => { if (!controller.signal.aborted) throw error; return undefined; });
      if (!controller.signal.aborted && result) setLogs({ ...result, attempt: id });
      return "";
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

  const observed = timing.items;
  const started = observed?.started_ms;
  const ended = observed?.ended_ms;
  const duration = started && ended && ended >= started ? Math.floor((ended - started) / 1000) : undefined;
  const clock = new Intl.DateTimeFormat(locale, { hour: "numeric", minute: "2-digit", second: "2-digit" });
  const events: { label: string; timestamp: number }[] = [];
  if (viewed?.number === 1 && detail.items?.created_at) {
    events.push({ label: "Run created", timestamp: Date.parse(detail.items.created_at) });
  }
  if (started) events.push({ label: "Ray job started", timestamp: started });
  if (ended) events.push({ label: "Ray job ended", timestamp: ended });
  if (observed?.cancel_requested_at) events.push({
    label: "Cancellation requested.", timestamp: Date.parse(observed.cancel_requested_at),
  });
  if (observed?.confirmed_at) events.push({
    label: "Training result confirmed", timestamp: Date.parse(observed.confirmed_at),
  });
  const recordedEvents = events.filter(({ timestamp }) => Number.isFinite(timestamp))
    .sort((left, right) => left.timestamp - right.timestamp);
  if (run) return <article className="platform">
    <section>
      <button className="text-button" onClick={() => select("")}>{t("Back to runs")}</button>
      <header className="section-heading page-heading">
        <div><h1>{t("Training run")} <code>{run.slice(0, 8)}</code></h1>
          {current && <p className="muted">{t(current.state.replaceAll("_", " "))}</p>}
        </div>
        <div className="actions">
          {active && <button disabled={action.pending || current.cancel_requested} onClick={() => operate("cancel")}>{t("Cancel run")}</button>}
          {current && ["failed", "cancelled"].includes(current.state) &&
            <button disabled={action.pending} onClick={() => operate("retry")}>{t("Retry run")}</button>}
          {current?.state === "result_unconfirmed" &&
            <button disabled={action.pending} onClick={() => operate("recheck-result")}>{t("Check result again")}</button>}
          {viewed && duplicate && <button disabled={action.pending} onClick={() => {
            detailRequest.current?.abort();
            const controller = new AbortController();
            detailRequest.current = controller;
            void action.run(async () => {
              const draft = await api<RunDraft>(token,
                `/platform/runs/${encodeURIComponent(run)}/draft?attempt_id=${encodeURIComponent(viewed.id)}`,
                { signal: controller.signal }).catch((error) => {
                if (!controller.signal.aborted) throw error;
                return undefined;
              });
              if (!controller.signal.aborted && draft) duplicate(draft);
              return "";
            });
          }}>{t("Duplicate run")}</button>}
          {viewed?.receipt?.bundle && <button className="primary" onClick={() => setTab("Artifacts")}>{t("View Bundle")}</button>}
        </div>
      </header>
      {detail.error && <p role="alert">{t(detail.error)}</p>}
      {!detail.items && !detail.error && <p role="status">{t("Loading training runs…")}</p>}
      {!!detail.items?.attempts.length && <Selector label="Attempt"
        values={detail.items.attempts.map(({ id, number, state: attemptState }) =>
          [id, `${t("Attempt")} ${number} · ${t(attemptState.replaceAll("_", " "))}`])}
        value={viewed?.id ?? ""} update={setAttemptId} />}
      {action.feedback}
      {viewed && <>
        <WorkspaceTabs label="Run details" tabs={attemptTabs} value={tab} change={setTab} />
        <div role="tabpanel" aria-label={t(tab)}>
          {tab === "Overview" && <>
            <dl className="metric-strip">
              <div><dt>{t("Runtime")}</dt><dd>{viewed.profile?.name ?? "—"}</dd></div>
              <div><dt>{t("Workers")}</dt><dd>{viewed.comparison?.workers ?? "—"}</dd></div>
              <div><dt>{t("Training rounds")}</dt><dd>{viewed.comparison?.rounds ?? "—"}</dd></div>
              <div><dt>{t("Execution duration")}</dt><dd>{duration === undefined ? "—" :
                `${Math.floor(duration / 60)} ${t("min")} ${duration % 60} ${t("sec")}`}</dd></div>
            </dl>
            <div className="module-grid training-dashboard">
              <div className="dashboard-panel">
                <h2>{t("Training metrics")}</h2>
                <MetricHistory metrics={viewed.receipt?.metrics ?? {}} />
              </div>
              <div className="dashboard-panel summary-panel">
                <h2>{t("Execution")}</h2>
                <dl>
                  <div><dt>{t("Algorithm")}</dt><dd>{viewed.comparison?.algorithm ? algorithmName(viewed.comparison.algorithm) : "—"}</dd></div>
                  <div><dt>{t("Created")}</dt><dd>{detail.items?.created_at ?
                    new Date(detail.items.created_at).toLocaleString(locale) : "—"}</dd></div>
                  <div><dt>{t("Ray submission")}</dt><dd><code>{viewed.submission_id}</code></dd></div>
                </dl>
              </div>
            <div className="dashboard-panel">
              <h2>{t("Run events")}</h2>
            {viewed.cancel_requested && !observed?.cancel_requested_at && <p>{t("Cancellation requested.")}</p>}
            {viewed.first_error && <p role="alert">{viewed.first_error}</p>}
            {viewed.diagnostic && viewed.diagnostic !== viewed.first_error && <p role="status">{viewed.diagnostic}</p>}
            {recordedEvents.length > 0 && <ol className="run-events timed-events">{recordedEvents.map(({ label, timestamp }) =>
              <li key={label}><time dateTime={new Date(timestamp).toISOString()}>{clock.format(timestamp)}</time><span>{t(label)}</span></li>)}</ol>}
            {viewed.stages.length > 0 && <h3>{t("Recorded stages")}</h3>}
            <ol className="run-events">{viewed.stages.map((stage, index) =>
              <li key={`${stage}-${index}`}>{t(stage.replaceAll("_", " "))}</li>)}</ol>
            </div>
            <div className="dashboard-panel">
              <h2>{t("Artifacts")}</h2>
              <dl className="facts">
                <div><dt>{t("Bundle location")}</dt><dd><code>{viewed.receipt?.bundle?.canonical_uri ?? "—"}</code></dd></div>
                <div><dt>{t("Ray Train storage")}</dt><dd><code>{viewed.storage_path ?? "—"}</code></dd></div>
              </dl>
              {viewed.receipt?.bundle && <button onClick={() => setTab("Artifacts")}>{t("View Bundle")}</button>}
            </div>
            </div>
          </>}
          {tab === "Metrics" && <MetricHistory metrics={viewed.receipt?.metrics ?? {}} />}
          {tab === "Configuration" && <pre>{viewed.configuration_json ?? "—"}</pre>}
          {tab === "Logs" && <>
            <button disabled={action.pending} onClick={() => loadLogs(viewed.id)}>{t("Load job logs")}</button>
            {logs?.attempt === viewed.id && <pre>{logs.available
              ? logs.lines.join("\n") || t("The job has not emitted training logs.")
              : [t("Ray job logs are unavailable."), ...logs.lines].join("\n")}</pre>}
          </>}
          {tab === "Artifacts" && <>
            <dl className="facts">
              <div><dt>{t("Ray submission")}</dt><dd>{viewed.submission_id}</dd></div>
              <div><dt>{t("Bundle location")}</dt><dd>{viewed.receipt?.bundle?.canonical_uri ?? viewed.bundle_root ?? "—"}</dd></div>
              <div><dt>{t("Ray Train storage")}</dt><dd>{viewed.storage_path ?? "—"}</dd></div>
            </dl>
            {viewed.state === "succeeded" && viewed.receipt?.bundle &&
              <button disabled={action.pending} className="primary" onClick={() => register(viewed)}>{t("Register model")}</button>}
          </>}
        </div>
      </>}
    </section>
  </article>;

  const comparisonResult = comparison.length > 0 && <RunComparison runs={comparison} close={() => {
    setComparison([]);
    compareButton.current?.focus();
  }} />;
  return <article className="platform">
    <section ref={runList}>
      <header className="section-heading page-heading">
        <h1>{t(comparisonView ? "Run comparison" : "Training runs")}</h1>
        {!comparisonView && start && <button className="primary" onClick={start}>{t("New run")}</button>}
      </header>
      {comparisonView && comparisonResult}
      {(history.error || detail.error) && <p role="alert">{history.error || detail.error}</p>}
      {history.items && history.items.length === 0 && <p>{t("No training runs yet.")}</p>}
      {!!history.items?.length && <>
        <div className="list-filters">
          <label>{t("Search loaded runs")}
            <input type="search" value={query} onChange={(event) => setQuery(event.target.value)} />
          </label>
          {!comparisonView && <label>{t("Run status")}
            <select value={state} onChange={(event) => setState(event.target.value)}>
              <option value="">{t("All statuses")}</option>
              <Options values={states.map((item) => [item, t(item.replaceAll("_", " "))])} />
            </select>
          </label>}
          <label>{t("Sort runs")}
            <select value={sort} onChange={(event) => setSort(event.target.value === "oldest" ? "oldest" : "newest")}>
              <option value="newest">{t("Newest first")}</option><option value="oldest">{t("Oldest first")}</option>
            </select>
          </label>
        </div>
        {visibleRuns.length > 0 ? <div className={comparisonView ? "comparison-source-table" : undefined}>
          <RunTable runs={visibleRuns} open={(id) => {
          listPosition.current = window.scrollY;
          focusRun.current = id;
          select(id);
        }} comparison={{
          ids: compareIds,
          toggle: (id) => setCompareIds((ids) =>
            ids.includes(id) ? ids.filter((item) => item !== id) : [...ids, id].slice(0, 4)),
        }} /></div> : <p>{t("No matching runs.")}</p>}
        <div className="actions">
          <button ref={compareButton} disabled={compareIds.length < 2 || compareAction.pending}
            onClick={compareRuns}>{t("Compare selected runs")}</button>
          <button disabled={!compareIds.length} onClick={() => void compareAction.run(async () => {
            await navigator.clipboard.writeText(compareIds.join("\n"));
            return "Run IDs copied.";
          })}>{t("Copy selected IDs")}</button>
          <button disabled={!compareIds.length} onClick={() => {
            compareRequest.current?.abort();
            setCompareIds([]);
            setComparison([]);
          }}>{t("Clear selection")}</button>
        </div>
        {compareAction.feedback}
      </>}
    </section>
    {!comparisonView && comparisonResult}
  </article>;
}

interface SignatureField { name: string; dtype: string; shape: (number | string)[] }

interface ModelVersion {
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

export function ModelWorkspace({ token, openRun, predict }: {
  token: string; openRun: (id: string) => void; predict?: (version: string) => void;
}) {
  const { t } = useStudioText();
  const [generation, setGeneration] = useState(0);
  const [selected, setSelected] = useState("");
  const [alias, setAlias] = useState("");
  const models = usePlatformList<{ versions: ModelVersion[]; aliases: Record<string, string> }>(token, "models", generation);
  const action = useAction();
  const version = models.items?.versions.find(({ id }) => id === selected);
  const names = Object.entries(models.items?.aliases ?? {}).filter(([, id]) => id === selected);

  return <article className="platform">
    <section>
      <h1>{t("Model versions")}</h1>
      {models.error && <p role="alert">{models.error}</p>}
      {models.items?.versions.length === 0 && <p>{t("Register a Bundle from a successful training attempt.")}</p>}
      {!!models.items?.versions.length && <Selector label="Model version"
        values={models.items.versions.map(({ id, algorithm }) => [id, `${algorithm} · ${id.slice(0, 8)}`])}
        value={selected} update={setSelected} optional />}
    </section>
    {version && <section>
      <h2>{version.algorithm}</h2>
      <dl className="facts">
        <div><dt>Bundle</dt><dd>{version.bundle.canonical_uri}</dd></div>
        <div><dt>{t("Flavor")}</dt><dd>{version.flavor}</dd></div>
        <div><dt>{t("Batch capability")}</dt><dd>{version.batch_supported ? t("Declared by SDK") : t("Unavailable")}</dd></div>
        <div><dt>{t("Training attempt")}</dt><dd>{version.attempt_id}</dd></div>
        {version.binding_revision && <div><dt>{t("Input binding")}</dt><dd>{version.binding_revision}</dd></div>}
        <div><dt>{t("Aliases")}</dt><dd>{names.map(([name]) => name).join(", ") || t("None")}</dd></div>
      </dl>
      <button onClick={() => openRun(version.run_id)}>{t("Open training run")}</button>
      {version.batch_supported && predict && <button onClick={() => predict(version.id)}>
        {t("Predict with this version")}
      </button>}
      <details><summary>{t("Training metrics")}</summary><pre>{JSON.stringify(version.metrics, null, 2)}</pre></details>
      <form onSubmit={(event) => {
        event.preventDefault();
        void action.run(async () => {
          await save(token, "models/aliases", JSON.stringify({ version_id: version.id }), encodeURIComponent(alias));
          setGeneration((value) => value + 1);
          return "Alias saved.";
        });
      }}>
        <label>{t("Model alias")}<input required pattern="[A-Za-z_][A-Za-z0-9_]*" maxLength={128}
          value={alias} onChange={(event) => setAlias(event.target.value)} /></label>
        <button disabled={action.pending}>{t("Set alias")}</button>
      </form>
      {action.feedback}
    </section>}
  </article>;
}

interface PredictionAttempt {
  id: string;
  number: number;
  state: string;
  submission_id: string;
  diagnostic?: string;
  result?: { directory: string; fragments: string[]; rows: number };
}

interface PredictionDetail {
  model_version: string;
  attempts: PredictionAttempt[];
}

function shouldPollPrediction(detail: PredictionDetail): boolean {
  const state = detail.attempts[0]?.state;
  return !["succeeded", "failed", "cancelled", "result_unconfirmed"].includes(state ?? "");
}

function sortJsonKeys(value: Json): Json {
  if (Array.isArray(value)) return value.map(sortJsonKeys);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(Object.keys(value).sort().map((key) => [key, sortJsonKeys(value[key])]));
  }
  return value;
}

export function PredictionWorkspace({ token, session, initialModel = "", initialBinding = "" }: {
  token: string; session: TrainingSession; initialModel?: string; initialBinding?: string;
}) {
  const { t } = useStudioText();
  const [generation, setGeneration] = useState(0);
  const [detailGeneration, setDetailGeneration] = useState(0);
  const [run, setRun] = useState("");
  const [model, setModel] = useState(initialModel);
  const [profile, setProfile] = useState("");
  const [binding, setBinding] = useState(initialBinding);
  const [inputBinding, setInputBinding] = useState("");
  const [outputBinding, setOutputBinding] = useState("");
  const [appliedVersion, setAppliedVersion] = useState("");
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const models = usePlatformList<{ versions: ModelVersion[]; aliases: Record<string, string> }>(token, "models");
  const profiles = usePlatformList<Profile[]>(token, "profiles");
  const bindings = usePlatformList<SavedBinding[]>(token, "bindings?workflow=prediction");
  const mapping = usePlatformList<SavedBinding>(token, binding ? `bindings/${encodeURIComponent(binding)}` : "");
  const history = usePlatformList<RunSummary[]>(token, "predictions", generation);
  const detail = usePlatformList<PredictionDetail>(token, run ? `predictions/${run}` : "", detailGeneration, shouldPollPrediction);
  const action = useAction();
  const selected = models.items?.versions.find(({ id }) => id === model || id === models.items?.aliases[model]);
  const predictionProfiles = profiles.items?.filter(({ prediction_available }) => prediction_available !== false) ?? [];
  const selectedProfile = predictionProfiles.find(({ revision }) => revision === profile);
  const options: [string, string][] = [
    ...(models.items?.versions.filter(({ batch_supported }) => batch_supported).map(({ id, algorithm }): [string, string] => [id, `${algorithm} · ${id.slice(0, 8)}`]) ?? []),
    ...Object.entries(models.items?.aliases ?? {}).filter(([, id]) =>
      models.items?.versions.some((version) => version.id === id && version.batch_supported),
    ).map(([name]): [string, string] => [name, `${t("Alias")} · ${name}`]),
  ];
  const current = detail.items?.attempts[0];
  const bindingOutdated = Boolean(appliedVersion && appliedVersion !== selected?.id);
  const refresh = () => {
    setGeneration((value) => value + 1);
    setDetailGeneration((value) => value + 1);
  };
  useEffect(() => {
    const timer = window.setInterval(() => setGeneration((value) => value + 1), 4000);
    return () => window.clearInterval(timer);
  }, []);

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
      if (!outputBinding.trim() && outputs.length) {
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
    const form = new FormData(event.currentTarget);
    void action.run(async () => {
      if (!selected || !selectedProfile) throw new Error("Choose a model and runtime profile.");
      if (bindingOutdated) throw new Error("Apply the saved binding for this model or edit the input JSON.");
      const input = String(form.get("input_binding"));
      const output = String(form.get("output_binding"));
      const preprocessing = String(form.get("preprocessing")).trim();
      if (!isConfigObject(input) || !isConfigObject(output) || (preprocessing && !isConfigObject(preprocessing))) {
        throw new Error("Enter JSON objects for the binding and preprocessing fields.");
      }
      const fields = {
        profile_revision: profile, input_path: String(form.get("input_path")),
        ...(model === selected.id || appliedVersion ? { model_version: selected.id } : { alias: model }),
      };
      const objects: Record<string, string> = { input_binding: input, output_binding: output };
      if (preprocessing) objects.preprocessing = preprocessing;
      const payload = `prediction:${JSON.stringify(sortJsonKeys(JSON.parse(jsonWithObjects(fields, objects))))}`;
      const { requests, abort } = session;
      const key = requests.get(payload) ?? crypto.randomUUID();
      requests.set(payload, key);
      const result = await api<{ id: string }>(token, "/platform/predictions", {
        method: "POST", signal: abort.signal,
        body: jsonWithObjects({ ...fields, request_key: key }, objects),
      });
      if (!mounted.current || abort.signal.aborted || requests.get(payload) !== key) return "";
      requests.delete(payload);
      setRun(result.id);
      refresh();
      return "Prediction queued.";
    });
  }

  function operate(operation: "cancel" | "retry" | "recheck-result") {
    void action.run(async () => {
      await save(token, `predictions/${run}/${operation}`, "{}");
      refresh();
      return { cancel: "Cancellation requested.", retry: "A new Attempt was queued.", "recheck-result": "Result check requested." }[operation];
    });
  }

  return <article className="platform">
    <header className="section-heading page-heading">
      <h1>{t("Batch predictions")}</h1>
    </header>
    <dl className="metric-strip">
      <div><dt>{t("Prediction runs")}</dt><dd>{history.items?.length ?? "—"}</dd></div>
      <div><dt>{t("Status")}</dt><dd>{current ? t(current.state.replaceAll("_", " ")) : "—"}</dd></div>
      <div><dt>{t("Rows written")}</dt><dd>{current?.result?.rows ?? "—"}</dd></div>
      <div><dt>{t("Pinned model version")}</dt><dd><code>{detail.items?.model_version?.slice(0, 8) ?? "—"}</code></dd></div>
    </dl>
    <div className="module-grid prediction-dashboard">
    <div className="dashboard-panel">
      <h2>{t("Prediction configuration")}</h2>
      {(models.error || profiles.error || history.error || detail.error || bindings.error || mapping.error) &&
        <p role="alert">{t(models.error || profiles.error || history.error || detail.error || bindings.error || mapping.error)}</p>}
      <form onSubmit={submit}>
        <Selector label="Model or alias" values={options} value={model} update={setModel} optional />
        {selected && <p>{t("Resolved model version")} <code>{selected.id}</code></p>}
        <Selector label="Runtime profile" values={predictionProfiles.map(({ revision, name, kind }) =>
          [revision, kind ? `${name} · ${t(runtimeNames[kind])}` : name])}
          value={profile} update={setProfile} optional />
        {profiles.items && predictionProfiles.length === 0 && <p>{t("Configure a local runtime profile for batch prediction.")}</p>}
        <label>{t("Local test Parquet path")}
          <input name="input_path" required placeholder="/path/test.parquet" />
        </label>
        {(!!bindings.items?.length || binding) && <div className="actions">
          <Selector label="Saved input binding" value={binding} update={setBinding} optional
            values={bindings.items?.map(({ revision, roles }) =>
              [revision, `${revision.slice(0, 8)} · ${roles.test?.features.join(", ") ?? ""}`]) ?? []} />
          <button type="button" disabled={!mapping.items || !selected || action.pending} onClick={applyBinding}>
            {t("Apply binding")}
          </button>
        </div>}
        {bindingOutdated && <p role="status">{t("Apply the saved binding for this model or edit the input JSON.")}</p>}
        <label>{t("Input binding")}<textarea name="input_binding" required rows={3} value={inputBinding}
          onChange={(event) => { setInputBinding(event.target.value); setAppliedVersion(""); }}
          placeholder='{"tensors":[{"tensor_name":"features","columns":["signal"]}],"passthrough_columns":["id"]}' /></label>
        <label>{t("Output binding")}<textarea name="output_binding" required rows={3} value={outputBinding}
          onChange={(event) => setOutputBinding(event.target.value)}
          placeholder='{"tensors":[{"tensor_name":"output","column":"prediction","semantic":"score"}]}' /></label>
        <label>{t("Preprocessing JSON (optional)")}<textarea name="preprocessing" rows={2} /></label>
        <button className="primary" disabled={!model || !selectedProfile || bindingOutdated || action.pending}>{t("Submit prediction")}</button>
      </form>
      {action.feedback}
    </div>
    <div className="dashboard-panel">
      <h2>{t("Prediction runs")}</h2>
      {!!history.items?.length && <RunTable runs={history.items.slice(0, 6)} selected={run} open={setRun} />}
      <Selector label="Prediction run" values={history.items?.map(({ id, state }) => [id, `${t(state.replaceAll("_", " "))} · ${id.slice(0, 8)}`]) ?? []}
        value={run} update={setRun} optional />
      {detail.items && <p>{t("Pinned model version")} <code>{detail.items.model_version}</code></p>}
      {current && ["pending_submission", "submitting", "queued", "running"].includes(current.state) &&
        <button disabled={action.pending} onClick={() => operate("cancel")}>{t("Cancel prediction")}</button>}
      {current && ["failed", "cancelled"].includes(current.state) &&
        <button disabled={action.pending} onClick={() => operate("retry")}>{t("Retry prediction")}</button>}
      {current?.state === "result_unconfirmed" &&
        <button disabled={action.pending} onClick={() => operate("recheck-result")}>{t("Check result again")}</button>}
      {detail.items?.attempts.map((attempt) => <div key={attempt.id}>
        <h3>{t("Attempt")} {attempt.number} · {t(attempt.state.replaceAll("_", " "))}</h3>
        <p>{t("Ray submission")} <code>{attempt.submission_id}</code></p>
        {attempt.diagnostic && <p role="status">{attempt.diagnostic}</p>}
        {attempt.result && <>
          <p>{attempt.result.rows} {t("rows in")} <code>{attempt.result.directory}</code></p>
          <details><summary>{t("Parquet files")}</summary><ul>{attempt.result.fragments.map((name) => <li key={name}>{name}</li>)}</ul></details>
        </>}
      </div>)}
    </div>
    </div>
  </article>;
}

export function RuntimeWorkspace({ token, initialProfile = "", selectProfile }: {
  token: string; initialProfile?: string; selectProfile?: (revision: string) => void;
}) {
  const { t } = useStudioText();
  const [generation, setGeneration] = useState(0);
  const [profile, setProfile] = useState("");
  const profiles = usePlatformList<Profile[]>(token, "profiles", generation);
  const datasets = usePlatformList<Dataset[]>(token, "datasets");
  const targets = usePlatformList<Targets>(token, "targets");
  const selected = profiles.items?.find(({ id, revision }) => profile ? id === profile : revision === initialProfile);
  const saving = useAction();
  const error = profiles.error || datasets.error || targets.error;

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    void saving.run(async () => {
      const saved = await save<Profile>(token, "profiles", JSON.stringify({
        name: fields.get("Profile name"), target: fields.get("Ray target"),
      }), selected?.id);
      setProfile(saved.id);
      selectProfile?.(saved.revision);
      setGeneration((value) => value + 1);
      return "Runtime profile saved.";
    });
  }

  if (error) return <p role="alert">{error}</p>;
  if (!profiles.items || !targets.items || !datasets.items) return <p role="status">{t("Loading runtime profiles…")}</p>;
  return <article className="platform">
    <section>
      <h2>{t("Ray execution environments")}</h2>
      <dl className="facts">
        {Object.entries(runtimeNames).map(([kind, label]) => {
          const configured = Object.entries(targets.items?.runtime_kinds ?? {})
            .filter(([, mode]) => mode === kind).map(([name]) => name);
          return <div key={kind}><dt>{t(label)}</dt><dd>{configured.join(", ") ||
            t(targets.items?.runtime_kinds ? "Not configured" : "Not declared by Server")}</dd></div>;
        })}
      </dl>
      <Selector label="Existing profile" values={profiles.items.map(({ id, name }) => [id, name])}
        value={selected?.id ?? ""} update={(id) => {
          setProfile(id);
          selectProfile?.(profiles.items?.find((item) => item.id === id)?.revision ?? "");
        }} optional />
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
    {selected && <section>
      <h2>{t("Worker capability")}</h2>
      <RuntimeCheckPanel key={selected.revision} token={token} profile={selected} datasets={datasets.items} disabled={saving.pending} />
    </section>}
  </article>;
}
