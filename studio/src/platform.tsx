import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { api, isConfigObject, jsonWithObject, jsonWithObjects } from "./api";
import type { Json, JsonObject } from "./api";

interface RecordRevision {
  id: string;
  revision: string;
  name: string;
}
interface Source extends RecordRevision { target: string }
interface Column { name: string; type: string }
interface Dataset extends RecordRevision {
  source_revision: string;
  table: string;
  columns: string[];
  schema_columns: Column[];
  filters_json: string;
}
interface Profile extends Source { instance: string; environment: string }
interface Targets { sources: string[]; clusters: string[] }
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
    {status && <p role="status">{status}</p>}
    {error && <p role="alert">{error}</p>}
  </> };
}

function Options({ values }: { values: readonly (string | [string, string])[] }) {
  return <>{values.map((item) => {
    const [value, label] = typeof item === "string" ? [item, item] : item;
    return <option key={value} value={value}>{label}</option>;
  })}</>;
}

function Selector({ label, values, value, update, optional = false }: {
  label: string; values: readonly (string | [string, string])[];
  value?: string; update?: (value: string) => void; optional?: boolean;
}) {
  return <label>{label}
    <select name={label} required={!optional} value={value} defaultValue={value === undefined ? "" : undefined}
      onChange={update ? (event) => update(event.target.value) : undefined}>
      <option value="">Select…</option>
      <Options values={values} />
    </select>
  </label>;
}

function SourceEditor({ token, sources, targets, onSave }: {
  token: string; sources: Source[]; targets: string[]; onSave: () => void;
}) {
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
    <h2>Data sources</h2>
    <Selector label="Existing connection" values={sources.map((item) => [item.id, item.name])}
      value={selected} update={setSelected} optional />
    <form key={source?.revision ?? "new"} onSubmit={submit}>
      <fieldset disabled={action.pending}>
        <label>Connection name<input name="Connection name" required maxLength={128} defaultValue={source?.name} /></label>
        <label>Source target<select required name="Source target" defaultValue={source?.target ?? ""}>
          <option value="">Select…</option><Options values={targets} />
        </select></label>
        <button className="primary">{selected ? "Save connection revision" : "Test and save connection"}</button>
      </fieldset>
    </form>
    {source && <button disabled={action.pending} onClick={() => void action.run(async () => {
      await api(token, `/platform/sources/${source.revision}/check`, { method: "POST" });
      return "Server connection succeeded.";
    })}>Test saved connection</button>}
    {action.feedback}
  </section>;
}

function DatasetEditor({ token, sources, datasets, onSave }: {
  token: string; sources: Source[]; datasets: Dataset[]; onSave: () => void;
}) {
  const [selected, setSelected] = useState("");
  const current = datasets.find(({ id }) => id === selected);
  return <section>
    <h2>Datasets</h2>
    <Selector label="Existing dataset" values={datasets.map((item) => [item.id, item.name])}
      value={selected} update={setSelected} optional />
    <DatasetForm key={current?.revision ?? "new"} token={token} sources={sources} current={current} onSave={onSave} />
    {datasets.length > 0 && <ul>{datasets.map((item) =>
      <li key={item.id}>{item.name} · {item.table} · Live table · {item.columns.join(", ")}</li>
    )}</ul>}
  </section>;
}

function DatasetForm({ token, sources, current, onSave }: {
  token: string; sources: Source[]; current?: Dataset; onSave: () => void;
}) {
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
      await save<Dataset>(token, "datasets", jsonWithObject({
        name: String(fields.get("Dataset name")), source_revision: source, table, columns: projection,
      }, "filters", filters), current?.id);
      onSave();
      return "Dataset revision saved.";
    });
  }

  const choices = sources.map(({ revision, name }): [string, string] => [revision, name]);
  if (current && !choices.some(([id]) => id === current.source_revision)) {
    choices.push([current.source_revision, "Pinned connection revision"]);
  }
  return <form onSubmit={submit}>
    <fieldset disabled={action.pending}>
      <label>Dataset name<input required name="Dataset name" maxLength={128} defaultValue={current?.name} /></label>
      <Selector label="Connection" values={choices} value={source}
        update={(value) => { setSource(value); setTablePrefix(""); selectTable(""); }} />
      {source && <label>Table name prefix
        <input value={tablePrefix} maxLength={128} onChange={(event) => setTablePrefix(event.target.value)} />
      </label>}
      <Selector label="Source table" values={[...new Set([...(tables.items ?? []), ...(table ? [table] : [])])]}
        value={table} update={selectTable} />
      {source && tables.error && <p role="alert">{tables.error}</p>}
      {table && <label>Column name prefix
        <input value={columnPrefix} maxLength={128} onChange={(event) => setColumnPrefix(event.target.value)} />
      </label>}
      {table && columns.error && <p role="alert">{columns.error}</p>}
      {table && projection.length > 0 && <p>Selected columns: {projection.join(", ")}</p>}
      {table && columns.items && <fieldset>
        <legend>Columns</legend>
        {columns.items.map((column) => <label key={column.name}>
          <input type="checkbox" name="column" value={column.name} checked={projection.includes(column.name)}
            onChange={(event) => setProjection(event.target.checked
              ? [...projection, column.name] : projection.filter((name) => name !== column.name))} />
          {column.name} · {column.type}
        </label>)}
      </fieldset>}
      <label>Filters
        <textarea name="Filters" rows={4} defaultValue={current?.filters_json ?? '{"version":1,"steps":[]}'} />
      </label>
      <button className="primary" disabled={!table || projection.length === 0}>Save dataset revision</button>
    </fieldset>
    {action.feedback}
  </form>;
}

export function DataWorkspace({ token }: { token: string }) {
  const [generation, setGeneration] = useState(0);
  const [predictionDraft, setPredictionDraft] = useState<BindingDraft>({});
  const targets = usePlatformList<Targets>(token, "targets");
  const sources = usePlatformList<Source[]>(token, "sources", generation);
  const datasets = usePlatformList<Dataset[]>(token, "datasets", generation);
  const { choices, historyError } = useBindingDatasets(token, datasets.items ?? [], predictionDraft);
  const refresh = () => setGeneration((value) => value + 1);
  const error = targets.error || sources.error || datasets.error;
  if (error) return <p role="alert">{error}</p>;
  if (!targets.items || !sources.items || !datasets.items) return <p role="status">Loading data sources…</p>;
  return <article className="platform">
    <SourceEditor token={token} targets={targets.items.sources} sources={sources.items} onSave={refresh} />
    <DatasetEditor token={token} sources={sources.items} datasets={datasets.items} onSave={refresh} />
    <BindingEditor token={token} workflow="prediction" datasets={choices}
      mappings={predictionDraft} update={setPredictionDraft} historyError={historyError} />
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
  const dataset = datasets.find(({ revision }) => revision === mapping.revision);
  const columns = dataset?.columns ?? [];
  return <fieldset>
    <legend>{role}</legend>
    <Selector label={`${role} dataset`} values={datasets.map(({ revision, name }) => [revision, name])}
      value={mapping.revision} update={(revision) => update({ ...EMPTY_ROLE, revision })} optional={role === "validation"} />
    {dataset && <>
      <label>Ordered features
        <input name={`${role} features`} required aria-describedby={`${role}-columns`}
          value={mapping.features} onChange={(event) => update({ ...mapping, features: event.target.value })} />
        <small id={`${role}-columns`}>Comma-separated. Available: {columns.join(", ")}</small>
      </label>
      {workflow !== "prediction" && <Selector label={`${role} label`} values={columns}
        value={mapping.label} update={(label) => update({ ...mapping, label })} />}
      {workflow !== "xgboost" && <Selector label={`${role} identity`} values={columns}
        value={mapping.identity} update={(identity) => update({ ...mapping, identity })} />}
      {workflow === "x_learner" && <Selector label={`${role} treatment`} values={columns}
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

function BindingEditor({ token, workflow, datasets, configuration, mappings, update, historyError, onSavedSelection }: {
  token: string; workflow: string; datasets: Dataset[]; configuration?: string;
  mappings: BindingDraft; update: (mapping: BindingDraft) => void; historyError: string;
  onSavedSelection?: (revision: string) => void;
}) {
  const [selected, setSelected] = useState("");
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
    <h2>{workflow === "prediction" ? "Prediction input" : "Training inputs"}</h2>
    {saved.error && <p role="alert">{saved.error}</p>}
    {historyError && <p role="alert">{historyError}</p>}
    {saved.items && saved.items.length > 0 && <fieldset disabled={action.pending}>
      <Selector label="Saved input binding" values={saved.items.map(({ revision, roles: boundRoles }) => {
        const names = Object.values(boundRoles).map((mapping) =>
          datasets.find((dataset) => dataset.revision === mapping.revision)?.name ?? mapping.revision);
        return [revision, `${names.join(" / ")} · ${revision.slice(0, 8)}`];
      })} value={selected} update={(revision) => { setSelected(revision); onSavedSelection?.(""); }} optional />
      <button type="button" disabled={!selected} onClick={load}>Load input binding</button>
    </fieldset>}
    {datasets.length === 0 ? <p>Save a dataset to map its columns.</p> : <form onSubmit={submit}>
      <fieldset disabled={action.pending}>
        {roles.map((role) => <RoleMapping key={role} role={role} datasets={datasets} workflow={workflow}
          mapping={mappings[role] ?? EMPTY_ROLE} update={(mapping) => {
            onSavedSelection?.("");
            update({ ...mappings, [role]: mapping });
          }} />)}
        <button className="primary">Save input binding</button>
      </fieldset>
    </form>}
    {action.feedback}
  </section>;
}

export interface TrainingSession {
  requests: Map<string, string>;
  abort: AbortController;
}

export function TrainingInputs({ token, workflow, configuration, draft, onDraftChange, openRun, session,
  sdkDraft, onSdkDraftChange }: {
  token: string; workflow: string; configuration: string;
  draft?: BindingDraft; onDraftChange?: (draft: BindingDraft) => void;
  openRun?: (id: string) => void;
  session?: TrainingSession;
  sdkDraft?: string; onSdkDraftChange?: (draft: string) => void;
}) {
  const datasets = usePlatformList<Dataset[]>(token, "datasets");
  const profiles = usePlatformList<Profile[]>(token, "profiles");
  const [profile, setProfile] = useState("");
  const [savedBinding, setSavedBinding] = useState("");
  const [inputMode, setInputMode] = useState("sdk");
  const [localDraft, setLocalDraft] = useState<BindingDraft>({});
  const [localSdkDraft, setLocalSdkDraft] = useState("");
  const [localSession] = useState<TrainingSession>(() => ({ requests: new Map(), abort: new AbortController() }));
  const mappings = draft ?? localDraft;
  const { choices, historyError } = useBindingDatasets(token, datasets.items ?? [], mappings);
  const trainRevision = mappings.train?.revision || "";
  const selected = profiles.items?.find(({ revision }) => revision === profile);
  const error = datasets.error || profiles.error;
  if (error) return <p role="alert">{error}</p>;
  if (!datasets.items || !profiles.items) return <p role="status">Loading training inputs…</p>;
  return <>
    <BindingEditor token={token} workflow={workflow} datasets={choices} configuration={configuration}
      mappings={mappings} update={onDraftChange ?? setLocalDraft} historyError={historyError} onSavedSelection={setSavedBinding} />
    <section className="platform">
      <h2>Training environment</h2>
      {profiles.items.length > 0
        ? <Selector label="Runtime profile" values={profiles.items.map(({ revision, name }) => [revision, name])}
            value={profile} update={setProfile} optional />
        : <p>Save a profile in Runtime to check the target environment.</p>}
      {selected && <RuntimeCheckPanel key={`${selected.revision}/${trainRevision}`} token={token}
        profile={selected} datasets={choices} initialDatasetRevision={trainRevision} algorithm={workflow}
        training={openRun ? { binding: savedBinding, configuration, openRun, session: session ?? localSession,
          sdkInputs: sdkDraft ?? localSdkDraft, setSdkInputs: onSdkDraftChange ?? setLocalSdkDraft,
          inputMode, setInputMode } : undefined} />}
    </section>
  </>;
}

function RuntimeCheckPanel({ token, profile, datasets, initialDatasetRevision = "", disabled = false, training,
  algorithm = "xgboost" }: {
  token: string; profile: Profile; datasets: Dataset[]; initialDatasetRevision?: string; disabled?: boolean;
  training?: { binding: string; configuration: string; openRun: (id: string) => void; session: TrainingSession;
    sdkInputs: string; setSdkInputs: (value: string) => void; inputMode: string; setInputMode: (value: string) => void };
  algorithm?: string;
}) {
  const [datasetRevision, setDatasetRevision] = useState(initialDatasetRevision);
  const [result, setResult] = useState<RuntimeResult>();
  const checking = useAction();
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const hasSelectedDataset = datasets.some(({ revision }) => revision === datasetRevision);

  function check(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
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
    <p>{profile.instance} · {profile.environment}</p>
    <form onSubmit={check} onChange={() => setResult(undefined)}>
      <fieldset disabled={checking.pending || disabled}>
        <Selector label="Probe dataset"
          values={datasets.map(({ revision, name }) => [revision, `${name} · ${revision.slice(0, 8)}`])}
          value={hasSelectedDataset ? datasetRevision : ""} update={setDatasetRevision} optional={Boolean(training)} />
        <label>Workers<input name="Workers" required type="number" min={1} defaultValue={1} /></label>
        <label>CPUs per worker<input name="CPUs per worker" required type="number" min={0.1} step="any" defaultValue={1} /></label>
        <button className="primary" disabled={!hasSelectedDataset} value="probe">{checking.pending ? "Working…" : "Check Worker read"}</button>
        {training && <>
          <Selector label="Training input" values={[["sdk", "SDK inputs (JSON)"], ["binding", "Saved dataset binding"]]}
            value={training.inputMode} update={training.setInputMode} />
          {training.inputMode === "sdk" && <label>SDK inputs
            <textarea value={training.sdkInputs} rows={6} onChange={(event) => training.setSdkInputs(event.target.value)}
              placeholder='{"train":{"ingestion":{"engine":"tributo.ray_data","source":{"type":"parquet","path":"/path/train.parquet"}},"features":["signal"],"label":"label"}}' />
          </label>}
          {training.inputMode === "binding" && !training.binding && <p>Load or save a binding to submit training.</p>}
          <button disabled={training.inputMode === "sdk" ? !training.sdkInputs.trim() : !training.binding} value="train">Submit training</button>
        </>}
      </fieldset>
    </form>
    {checking.feedback}
    {result && hasSelectedDataset && <>
      <p role="status">{result.evidence.reason}</p>
      <dl className="facts">
        <div><dt>Worker read</dt><dd>{result.evidence.read ? "Verified" : "Unverified"}</dd></div>
        <div><dt>Worker CPU capacity</dt><dd>{result.resources.replaceAll("_", " ")}</dd></div>
        <div><dt>{algorithm === "x_learner" ? "X-Learner" : "XGBoost"} dependency</dt><dd>{result.evidence.algorithm_dependency.replaceAll("_", " ")}</dd></div>
        <div><dt>Installed distributions</dt><dd>{Object.entries(result.evidence.packages).map(([name, versions]) =>
          `${name} ${[...new Set(versions)].join(", ")}`).join(" · ") || "Unknown"}</dd></div>
      </dl>
    </>}
  </div>;
}

interface RunSummary { id: string; created_at: string; state: string }
interface RunAttempt {
  id: string; number: number; state: string; submission_id: string;
  cancel_requested: boolean; diagnostic?: string; first_error?: string; stages: string[];
  bundle_root: string; storage_path: string;
  receipt?: { metrics: JsonObject; bundle: { canonical_uri: string } };
}

export function TrainingRuns({ token, run, select }: {
  token: string; run: string; select: (id: string) => void;
}) {
  const [generation, setGeneration] = useState(0);
  const [logs, setLogs] = useState<{ attempt: string; available: boolean; lines: string[] }>();
  const history = usePlatformList<RunSummary[]>(token, "runs", generation);
  const detail = usePlatformList<{ attempts: RunAttempt[] }>(token, run ? `runs/${encodeURIComponent(run)}` : "", generation);
  const action = useAction();
  const current = detail.items?.attempts[0];
  const active = current && ["pending_submission", "submitting", "queued", "running"].includes(current.state);
  const refresh = () => setGeneration((value) => value + 1);
  useEffect(() => {
    const timer = window.setInterval(() => setGeneration((value) => value + 1), 4000);
    return () => window.clearInterval(timer);
  }, []);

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

  return <article className="platform">
    <section>
      <h1>Training runs</h1>
      {(history.error || detail.error) && <p role="alert">{history.error || detail.error}</p>}
      {history.items && history.items.length === 0 && <p>No training runs yet.</p>}
      {history.items && history.items.length > 0 && <Selector label="Run"
        values={history.items.map(({ id, created_at, state }) => [id, `${new Date(created_at).toLocaleString()} · ${state.replaceAll("_", " ")} · ${id.slice(0, 8)}`])}
        value={run} update={select} optional />}
      {current && <>
        {active && <button disabled={action.pending || current.cancel_requested} onClick={() => operate("cancel")}>Cancel run</button>}
        {["failed", "cancelled"].includes(current.state) && <button disabled={action.pending} onClick={() => operate("retry")}>Retry run</button>}
        {current.state === "result_unconfirmed" && <button disabled={action.pending} onClick={() => operate("recheck-result")}>Check result again</button>}
      </>}
      {action.feedback}
    </section>
    {detail.items?.attempts.map((attempt) => <section key={attempt.id}>
      <h2>Attempt {attempt.number} · {attempt.state.replaceAll("_", " ")}</h2>
      {attempt.cancel_requested && <p>Cancellation requested.</p>}
      {attempt.diagnostic && <p role="status">{attempt.diagnostic}</p>}
      {attempt.first_error && attempt.first_error !== attempt.diagnostic && <p>{attempt.first_error}</p>}
      <dl className="facts">
        <div><dt>Ray submission</dt><dd>{attempt.submission_id}</dd></div>
        <div><dt>Stages</dt><dd>{attempt.stages.map((stage) => stage.replaceAll("_", " ")).join(" → ")}</dd></div>
        <div><dt>Bundle location</dt><dd>{attempt.receipt?.bundle?.canonical_uri ?? attempt.bundle_root}</dd></div>
        <div><dt>Ray Train storage</dt><dd>{attempt.storage_path}</dd></div>
      </dl>
      {attempt.receipt && <details><summary>Training metrics</summary><pre>{JSON.stringify(attempt.receipt.metrics, null, 2)}</pre></details>}
      {attempt.state === "succeeded" && attempt.receipt?.bundle && (
        <button disabled={action.pending} onClick={() => void action.run(async () => {
          const result = await save<{ id: string }>(token, "models", JSON.stringify({
            run_id: run, attempt_id: attempt.id,
          }));
          return `Registered model version ${result.id}.`;
        })}>Register model</button>
      )}
      <button disabled={action.pending} onClick={() => void action.run(async () => {
        const result = await api<{ available: boolean; lines: string[] }>(token,
          `/platform/runs/${encodeURIComponent(run)}/attempts/${encodeURIComponent(attempt.id)}/logs`);
        setLogs({ ...result, attempt: attempt.id });
        return "";
      })}>Load job logs</button>
      {logs?.attempt === attempt.id && <pre>{logs.available
        ? logs.lines.join("\n") || "The job has not emitted training logs."
        : ["Ray job logs are unavailable.", ...logs.lines].join("\n")}</pre>}
    </section>)}
  </article>;
}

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
}

export function ModelWorkspace({ token, openRun }: { token: string; openRun: (id: string) => void }) {
  const [generation, setGeneration] = useState(0);
  const [selected, setSelected] = useState("");
  const [alias, setAlias] = useState("");
  const models = usePlatformList<{ versions: ModelVersion[]; aliases: Record<string, string> }>(token, "models", generation);
  const action = useAction();
  const version = models.items?.versions.find(({ id }) => id === selected);
  const names = Object.entries(models.items?.aliases ?? {}).filter(([, id]) => id === selected);

  return <article className="platform">
    <section>
      <h1>Model versions</h1>
      {models.error && <p role="alert">{models.error}</p>}
      {models.items?.versions.length === 0 && <p>Register a Bundle from a successful training attempt.</p>}
      {!!models.items?.versions.length && <Selector label="Model version"
        values={models.items.versions.map(({ id, algorithm }) => [id, `${algorithm} · ${id.slice(0, 8)}`])}
        value={selected} update={setSelected} optional />}
    </section>
    {version && <section>
      <h2>{version.algorithm}</h2>
      <dl className="facts">
        <div><dt>Bundle</dt><dd>{version.bundle.canonical_uri}</dd></div>
        <div><dt>Flavor</dt><dd>{version.flavor}</dd></div>
        <div><dt>Batch capability</dt><dd>{version.batch_supported ? "Declared by SDK" : "Unavailable"}</dd></div>
        <div><dt>Training attempt</dt><dd>{version.attempt_id}</dd></div>
        {version.binding_revision && <div><dt>Input binding</dt><dd>{version.binding_revision}</dd></div>}
        <div><dt>Aliases</dt><dd>{names.map(([name]) => name).join(", ") || "None"}</dd></div>
      </dl>
      <button onClick={() => openRun(version.run_id)}>Open training run</button>
      <details><summary>Training metrics</summary><pre>{JSON.stringify(version.metrics, null, 2)}</pre></details>
      <form onSubmit={(event) => {
        event.preventDefault();
        void action.run(async () => {
          await save(token, "models/aliases", JSON.stringify({ version_id: version.id }), encodeURIComponent(alias));
          setGeneration((value) => value + 1);
          return "Alias saved.";
        });
      }}>
        <label>Model alias<input required pattern="[A-Za-z_][A-Za-z0-9_]*" maxLength={128}
          value={alias} onChange={(event) => setAlias(event.target.value)} /></label>
        <button disabled={action.pending}>Set alias</button>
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

export function PredictionWorkspace({ token, session }: { token: string; session: TrainingSession }) {
  const [generation, setGeneration] = useState(0);
  const [detailGeneration, setDetailGeneration] = useState(0);
  const [run, setRun] = useState("");
  const [model, setModel] = useState("");
  const [profile, setProfile] = useState("");
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const models = usePlatformList<{ versions: ModelVersion[]; aliases: Record<string, string> }>(token, "models");
  const profiles = usePlatformList<Profile[]>(token, "profiles");
  const history = usePlatformList<RunSummary[]>(token, "predictions", generation);
  const detail = usePlatformList<PredictionDetail>(token, run ? `predictions/${run}` : "", detailGeneration, shouldPollPrediction);
  const action = useAction();
  const selected = models.items?.versions.find(({ id }) => id === model || id === models.items?.aliases[model]);
  const options: [string, string][] = [
    ...(models.items?.versions.filter(({ batch_supported }) => batch_supported).map(({ id, algorithm }): [string, string] => [id, `${algorithm} · ${id.slice(0, 8)}`]) ?? []),
    ...Object.entries(models.items?.aliases ?? {}).filter(([, id]) =>
      models.items?.versions.some((version) => version.id === id && version.batch_supported),
    ).map(([name]): [string, string] => [name, `Alias · ${name}`]),
  ];
  const current = detail.items?.attempts[0];
  const refresh = () => {
    setGeneration((value) => value + 1);
    setDetailGeneration((value) => value + 1);
  };
  useEffect(() => {
    const timer = window.setInterval(() => setGeneration((value) => value + 1), 4000);
    return () => window.clearInterval(timer);
  }, []);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    void action.run(async () => {
      if (!selected || !profile) throw new Error("Choose a model and runtime profile.");
      const input = String(form.get("input_binding"));
      const output = String(form.get("output_binding"));
      const preprocessing = String(form.get("preprocessing")).trim();
      if (!isConfigObject(input) || !isConfigObject(output) || (preprocessing && !isConfigObject(preprocessing))) {
        throw new Error("Enter JSON objects for the binding and preprocessing fields.");
      }
      const fields = {
        profile_revision: profile, input_path: String(form.get("input_path")),
        ...(model === selected.id ? { model_version: model } : { alias: model }),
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
    <section>
      <h1>Batch predictions</h1>
      {(models.error || profiles.error || history.error || detail.error) &&
        <p role="alert">{models.error || profiles.error || history.error || detail.error}</p>}
      <form onSubmit={submit}>
        <Selector label="Model or alias" values={options} value={model} update={setModel} optional />
        <Selector label="Runtime profile" values={profiles.items?.map(({ revision, name }) => [revision, name]) ?? []}
          value={profile} update={setProfile} optional />
        <label>Local test Parquet path<input name="input_path" required placeholder="/path/test.parquet" /></label>
        <label>Input binding<textarea name="input_binding" required rows={3}
          placeholder='{"tensors":[{"tensor_name":"features","columns":["signal"]}],"passthrough_columns":["id"]}' /></label>
        <label>Output binding<textarea name="output_binding" required rows={3}
          placeholder='{"tensors":[{"tensor_name":"output","column":"prediction","semantic":"score"}]}' /></label>
        <label>Preprocessing JSON (optional)<textarea name="preprocessing" rows={2} /></label>
        <button className="primary" disabled={!model || !profile || action.pending}>Submit prediction</button>
      </form>
      {action.feedback}
    </section>
    <section>
      <h2>Prediction runs</h2>
      <Selector label="Prediction run" values={history.items?.map(({ id, state }) => [id, `${state.replaceAll("_", " ")} · ${id.slice(0, 8)}`]) ?? []}
        value={run} update={setRun} optional />
      {detail.items && <p>Pinned model version <code>{detail.items.model_version}</code></p>}
      {current && ["pending_submission", "submitting", "queued", "running"].includes(current.state) &&
        <button disabled={action.pending} onClick={() => operate("cancel")}>Cancel prediction</button>}
      {current && ["failed", "cancelled"].includes(current.state) &&
        <button disabled={action.pending} onClick={() => operate("retry")}>Retry prediction</button>}
      {current?.state === "result_unconfirmed" &&
        <button disabled={action.pending} onClick={() => operate("recheck-result")}>Check result again</button>}
      {detail.items?.attempts.map((attempt) => <div key={attempt.id}>
        <h3>Attempt {attempt.number} · {attempt.state.replaceAll("_", " ")}</h3>
        <p>Ray submission <code>{attempt.submission_id}</code></p>
        {attempt.diagnostic && <p role="status">{attempt.diagnostic}</p>}
        {attempt.result && <>
          <p>{attempt.result.rows} rows in <code>{attempt.result.directory}</code></p>
          <details><summary>Parquet files</summary><ul>{attempt.result.fragments.map((name) => <li key={name}>{name}</li>)}</ul></details>
        </>}
      </div>)}
    </section>
  </article>;
}

export function RuntimeWorkspace({ token }: { token: string }) {
  const [generation, setGeneration] = useState(0);
  const [profile, setProfile] = useState("");
  const profiles = usePlatformList<Profile[]>(token, "profiles", generation);
  const datasets = usePlatformList<Dataset[]>(token, "datasets");
  const targets = usePlatformList<Targets>(token, "targets");
  const selected = profiles.items?.find(({ id }) => id === profile);
  const saving = useAction();
  const error = profiles.error || datasets.error || targets.error;

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    void saving.run(async () => {
      const saved = await save<Profile>(token, "profiles", JSON.stringify({
        name: fields.get("Profile name"), target: fields.get("Ray target"),
      }), profile);
      setProfile(saved.id);
      setGeneration((value) => value + 1);
      return "Runtime profile saved.";
    });
  }

  if (error) return <p role="alert">{error}</p>;
  if (!profiles.items || !targets.items || !datasets.items) return <p role="status">Loading runtime profiles…</p>;
  return <article className="platform">
    <section>
      <h2>Ray execution environments</h2>
      <Selector label="Existing profile" values={profiles.items.map(({ id, name }) => [id, name])}
        value={profile} update={setProfile} optional />
      <form key={selected?.revision ?? "new"} onSubmit={submit}>
        <fieldset disabled={saving.pending}>
          <label>Profile name<input required name="Profile name" maxLength={128} defaultValue={selected?.name} /></label>
          <label>Ray target<select required name="Ray target" defaultValue={selected?.target ?? ""}>
            <option value="">Select…</option><Options values={targets.items.clusters} />
          </select></label>
          <button className="primary">Save runtime profile</button>
        </fieldset>
      </form>
      {saving.feedback}
    </section>
    {selected && <section>
      <h2>Worker capability</h2>
      <RuntimeCheckPanel key={selected.revision} token={token} profile={selected} datasets={datasets.items} disabled={saving.pending} />
    </section>}
  </article>;
}
