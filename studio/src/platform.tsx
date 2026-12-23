import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { api } from "./api";

interface RecordRevision {
  id: string;
  revision: string;
  name: string;
}
interface Source extends RecordRevision { target: string }
interface Column { name: string; type: string }
interface FilterPipeline { version: number; steps: unknown[] }
interface Dataset extends RecordRevision {
  source_revision: string;
  table: string;
  columns: string[];
  schema_columns: Column[];
  filters: FilterPipeline;
}
interface Profile extends Source { instance: string; environment: string }
interface Targets { sources: string[]; clusters: string[] }
interface RuntimeResult {
  resources: "unknown" | "sufficient_capacity" | "insufficient_capacity";
  evidence: { read: boolean; reason: string; observed_at: string; packages: Record<string, string[]>; algorithm_dependency: string };
}

function save<T>(token: string, path: string, body: unknown, replacement = "") {
  return api<T>(token, `/platform/${path}${replacement ? `/${replacement}` : ""}`, {
    method: replacement ? "PUT" : "POST", body: JSON.stringify(body),
  });
}

function usePlatformList<T>(token: string, name: string, generation = 0) {
  const [snapshot, setSnapshot] = useState<{ name: string; data: T }>();
  const [error, setError] = useState("");
  useEffect(() => {
    if (!name) return;
    const controller = new AbortController();
    api<T>(token, `/platform/${name}`, { signal: controller.signal })
      .then((data) => { if (!controller.signal.aborted) { setSnapshot({ name, data }); setError(""); } })
      .catch((failure: Error) => { if (!controller.signal.aborted) setError(failure.message); });
    return () => controller.abort();
  }, [token, name, generation]);
  return { items: snapshot?.name === name ? snapshot.data : undefined, error };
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
      await save<Source>(token, "sources", {
        name: fields.get("Connection name"), target: fields.get("Source target"),
      }, selected);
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
  const base = `sources/${source}/tables`;
  const tables = usePlatformList<string[]>(token, source ? base : "");
  const columns = usePlatformList<Column[]>(token, table ? `${base}/${encodeURIComponent(table)}/columns` : "");
  const action = useAction();

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    void action.run(async () => {
      const projection = fields.getAll("column");
      if (!projection.length) throw new Error("Choose at least one column.");
      let filters: unknown;
      try {
        filters = JSON.parse(String(fields.get("Filters")));
      } catch {
        throw new Error("Enter valid JSON for the filter pipeline.");
      }
      await save<Dataset>(token, "datasets", {
        name: fields.get("Dataset name"), source_revision: source, table, columns: projection, filters,
      }, current?.id);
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
      <Selector label="Connection" values={choices}
        value={source} update={(value) => { setSource(value); setTable(""); }} />
      <Selector label="Source table" values={source && Array.isArray(tables.items) ? tables.items : []}
        value={table} update={setTable} />
      {source && tables.error && <p role="alert">{tables.error}</p>}
      {table && columns.error && <p role="alert">{columns.error}</p>}
      {table && Array.isArray(columns.items) && <fieldset key={`${source}/${table}`}>
        <legend>Columns</legend>
        {columns.items.map((column) => <label key={column.name}>
          <input type="checkbox" name="column" value={column.name} defaultChecked={current?.columns.includes(column.name)} />
          {column.name} · {column.type}
        </label>)}
      </fieldset>}
      <label>Filters
        <textarea name="Filters" rows={4} defaultValue={JSON.stringify(current?.filters ?? { version: 1, steps: [] }, null, 2)} />
      </label>
      <button className="primary" disabled={!table || !Array.isArray(columns.items)}>Save dataset revision</button>
    </fieldset>
    {action.feedback}
  </form>;
}

export function DataWorkspace({ token }: { token: string }) {
  const [generation, setGeneration] = useState(0);
  const targets = usePlatformList<Targets>(token, "targets");
  const sources = usePlatformList<Source[]>(token, "sources", generation);
  const datasets = usePlatformList<Dataset[]>(token, "datasets", generation);
  const refresh = () => setGeneration((value) => value + 1);
  const error = targets.error || sources.error || datasets.error;
  if (error) return <p role="alert">{error}</p>;
  if (!targets.items || !sources.items || !datasets.items) return <p role="status">Loading data sources…</p>;
  return <article className="platform">
    <SourceEditor token={token} targets={targets.items.sources} sources={sources.items} onSave={refresh} />
    <DatasetEditor token={token} sources={sources.items} datasets={datasets.items} onSave={refresh} />
    <BindingEditor token={token} workflow="prediction" datasets={datasets.items} />
  </article>;
}

function RoleMapping({ role, datasets, workflow }: { role: string; datasets: Dataset[]; workflow: string }) {
  const [selected, setSelected] = useState("");
  const dataset = datasets.find(({ revision }) => revision === selected);
  const columns = dataset?.columns ?? [];
  return <fieldset>
    <legend>{role}</legend>
    <Selector label={`${role} dataset`} values={datasets.map(({ revision, name }) => [revision, name])}
      value={selected} update={setSelected} optional={role === "validation"} />
    {dataset && <div key={selected}>
      <label>Ordered features
        <input name={`${role} features`} required aria-describedby={`${role}-columns`} />
        <small id={`${role}-columns`}>Comma-separated. Available: {columns.join(", ")}</small>
      </label>
      {workflow !== "prediction" && <Selector label={`${role} label`} values={columns} />}
      {workflow !== "xgboost" && <Selector label={`${role} identity`} values={columns} />}
      {workflow === "x_learner" && <Selector label={`${role} treatment`} values={columns} />}
    </div>}
  </fieldset>;
}

function BindingEditor({ token, workflow, datasets, configuration }: {
  token: string; workflow: string; datasets: Dataset[]; configuration?: string;
}) {
  const action = useAction();
  const roles = workflow === "prediction" ? ["test"] : workflow === "xgboost" ? ["train", "validation"] : ["train"];
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    void action.run(async () => {
      const bindings = Object.fromEntries(roles.flatMap((role) => {
        const revision = fields.get(`${role} dataset`);
        if (!revision) return [];
        return [[role, {
          revision,
          features: String(fields.get(`${role} features`)).split(",").map((value) => value.trim()),
          label: fields.get(`${role} label`),
          identity: fields.get(`${role} identity`),
          treatment: fields.get(`${role} treatment`),
        }]];
      }));
      await save(token, "bindings", { workflow, roles: bindings, configuration: configuration ? JSON.parse(configuration) : {} });
      return "Dataset binding saved.";
    });
  }
  return <section>
    <h2>{workflow === "prediction" ? "Prediction input" : "Training inputs"}</h2>
    {datasets.length === 0 ? <p>Save a dataset to map its columns.</p> : <form onSubmit={submit}>
      <fieldset disabled={action.pending}>
        {roles.map((role) => <RoleMapping key={role} role={role} datasets={datasets} workflow={workflow} />)}
        <button className="primary">Save input binding</button>
      </fieldset>
    </form>}
    {action.feedback}
  </section>;
}

export function TrainingInputs({ token, workflow, configuration }: {
  token: string; workflow: string; configuration: string;
}) {
  const datasets = usePlatformList<Dataset[]>(token, "datasets");
  const profiles = usePlatformList<Profile[]>(token, "profiles");
  const [profile, setProfile] = useState("");
  const selected = profiles.items?.find(({ revision }) => revision === profile);
  const error = datasets.error || profiles.error;
  if (error) return <p role="alert">{error}</p>;
  if (!datasets.items || !profiles.items) return <p role="status">Loading training inputs…</p>;
  return <>
    <BindingEditor token={token} workflow={workflow} datasets={datasets.items} configuration={configuration} />
    <section className="platform">
      <h2>Training environment</h2>
      {profiles.items.length > 0
        ? <Selector label="Runtime profile" values={profiles.items.map(({ revision, name }) => [revision, name])}
            value={profile} update={setProfile} optional />
        : <p>Save a profile in Runtime to check the target environment.</p>}
      {selected && <RuntimeCheckPanel key={selected.revision} token={token}
        profile={selected} datasets={datasets.items} />}
    </section>
  </>;
}

function RuntimeCheckPanel({ token, profile, datasets, disabled = false }: {
  token: string; profile: Profile; datasets: Dataset[]; disabled?: boolean;
}) {
  const [result, setResult] = useState<RuntimeResult>();
  const checking = useAction();

  function check(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    setResult(undefined);
    void checking.run(async () => {
      const evidence = await save<RuntimeResult>(token, `profiles/${profile.revision}/check`, {
        dataset_revision: fields.get("Probe dataset"),
        workers: Number(fields.get("Workers")), cpus_per_worker: Number(fields.get("CPUs per worker")),
      });
      setResult(evidence);
      return "";
    });
  }

  return <div>
    <p>{profile.instance} · {profile.environment}</p>
    <form onSubmit={check} onChange={() => setResult(undefined)}>
      <fieldset disabled={checking.pending || disabled}>
        <Selector label="Probe dataset" values={datasets.map(({ revision, name }) => [revision, name])} />
        <label>Workers<input name="Workers" required type="number" min={1} defaultValue={1} /></label>
        <label>CPUs per worker<input name="CPUs per worker" required type="number" min={0.1} step="any" defaultValue={1} /></label>
        <button className="primary">{checking.pending ? "Checking…" : "Check Worker read"}</button>
      </fieldset>
    </form>
    {checking.feedback}
    {result && <>
      <p role="status">{result.evidence.reason}</p>
      <dl className="facts">
        <div><dt>Worker read</dt><dd>{result.evidence.read ? "Verified" : "Unverified"}</dd></div>
        <div><dt>Worker CPU capacity</dt><dd>{result.resources.replaceAll("_", " ")}</dd></div>
        <div><dt>XGBoost dependency</dt><dd>{result.evidence.algorithm_dependency.replaceAll("_", " ")}</dd></div>
        <div><dt>Installed distributions</dt><dd>{Object.entries(result.evidence.packages).map(([name, versions]) =>
          `${name} ${[...new Set(versions)].join(", ")}`).join(" · ") || "Unknown"}</dd></div>
      </dl>
    </>}
  </div>;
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
      const saved = await save<Profile>(token, "profiles", {
        name: fields.get("Profile name"), target: fields.get("Ray target"),
      }, profile);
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
