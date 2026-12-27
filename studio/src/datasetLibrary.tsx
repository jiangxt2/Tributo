import { useContext, useEffect, useState } from "react";
import { SplitPanel, type Split } from "./dataTools";
import { api, jsonProblem } from "./api";
import { DatasetLocation, IcebergLocations } from "./datasetLocation";
import type { TrainingSpec } from "./api";
import { Icon, useConnections, type Connection } from "./connections";
import type { Choice } from "./connectionPicker";
import { useStudioText } from "./preferences";
import { WorkspaceState, useTabState } from "./workspaceState";
import { algorithmName, WorkspaceTabs } from "./workbench";
import { builtinId, builtinSource, BuiltinDetails, type BuiltinDataset, useBuiltinDatasets } from "./examples";

const base = "/platform/dataset-library";
const stages = ["Source", "Filters", "Features", "Preview", "Review"] as const;
const sections = ["Overview", "Schema", "Pipeline", "Preview", "Versions", "Related runs"] as const;
const filters = {
  eq: "Equals",
  ne: "Not equal",
  gt: "Greater than",
  gte: "At least",
  lt: "Less than",
  lte: "At most",
  between: "Between",
  in: "In list",
  null: "Is null",
  not_null: "Is not null",
};
const transforms = {
  select: "Select columns",
  drop: "Drop columns",
  rename: "Rename",
  cast: "Cast",
  fill: "Fill null",
  limit: "Limit",
};
const fitted = [
  "SimpleImputer",
  "StandardScaler",
  "MinMaxScaler",
  "MaxAbsScaler",
  "RobustScaler",
  "Normalizer",
  "OrdinalEncoder",
  "OneHotEncoder",
];
const operators: Record<string, string> = {
  ...filters,
  ...transforms,
  ...Object.fromEntries(fitted.map((name) => [name, name])),
};
const options: Record<string, string[]> = {
  cast: ["float32", "float64", "int32", "int64", "string", "bool"],
  SimpleImputer: ["mean", "most_frequent"],
  Normalizer: ["l2", "l1", "max"],
};
type Step = { op: string; columns: string[]; value: string; upper: string; enabled: boolean };
type Field = { name: string; type: string; nullable: boolean };
type Plan = {
  name: string;
  connection: Choice;
  columns: string[];
  steps: Step[];
  features: string[];
  label?: string;
  identity?: string;
  treatment?: string;
  sample_weight?: string;
};
type Snapshot = { version: number; revision: string; updated_at: string; definition: Plan };
export interface LibraryDataset extends Snapshot {
  split?: Split;
  name: string;
  kind: Connection["settings"]["kind"];
  source_name: string;
  location?: string | null;
  catalog_uri?: string | null;
  schema: Field[];
  input_schema: Field[];
  preprocessing?: object;
  snapshot?: string;
}
interface Detail extends LibraryDataset {
  history: Snapshot[];
  removed: boolean;
  runs: { id: string; kind: string; state: string; created_at: string }[];
}
type Sample = {
  schema: Field[];
  rows: unknown[][];
  stats: { name: string; missing: number; distinct: number; outliers?: number | null; distribution: { label: string; count: number }[] }[];
};
type Preview = { before: Sample; after: Sample };
const blank: Plan = { name: "", connection: { revision: "", resource: "" }, columns: [], features: [], steps: [] };
const post = <T,>(token: string, path: string, value: unknown) =>
  api<T>(token, base + path, { method: "POST", body: JSON.stringify(value) });

export function useLibrary(token: string, enabled = true, pinned: string[] = []) {
  const [items, setItems] = useState<LibraryDataset[]>();
  const [error, setError] = useState("");
  const [generation, refresh] = useState(0);
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    api<LibraryDataset[]>(token, base, { signal: controller.signal })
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
  const [history, setHistory] = useState<LibraryDataset[]>([]);
  const [historyError, setHistoryError] = useState("");
  const missing = [...new Set(pinned.filter((id) => id && items && !items.some((row) => row.revision === id)))].join(
    ",",
  );
  useEffect(() => {
    setHistoryError("");
    if (!enabled || !missing) {
      setHistory([]);
      return;
    }
    const controller = new AbortController();
    Promise.all(
      missing
        .split(",")
        .map((id) => api<Detail>(token, base + "/" + encodeURIComponent(id), { signal: controller.signal })),
    )
      .then((rows) => {
        if (controller.signal.aborted) return;
        setHistory(rows.filter((row) => !row.removed));
        if (rows.some((row) => row.removed)) setHistoryError("Dataset was removed.");
      })
      .catch((err) => {
        if (!controller.signal.aborted) setHistoryError(err.message);
      });
    return () => controller.abort();
  }, [token, enabled, missing]);
  const previous = history.filter(
    (row) => pinned.includes(row.revision) && !items?.some((current) => current.revision === row.revision),
  );
  return {
    items: [...(items ?? []), ...previous],
    generation,
    error: error || historyError,
    reload: () => refresh((g) => g + 1),
  };
}

const isColumn = (name: string) => /^[a-zA-Z_][a-zA-Z0-9_]{0,127}$/.test(name);

function outputNames(plan: Plan) {
  let names = plan.columns;
  for (const step of plan.steps.filter((s) => s.enabled)) {
    if (step.op === "drop") names = names.filter((name) => !step.columns.includes(name));
    if (step.op === "select") names = step.columns.filter((name) => names.includes(name));
    if (step.op === "rename" && step.value) names = names.map((name) => (name === step.columns[0] ? step.value : name));
  }
  return names;
}

function updateMappings(plan: Plan, next: Plan) {
  const available = new Set(outputNames(next));
  // Track the same source column through edits to a rename step, including undo.
  function namesFor(p: Plan) {
    const mapping = new Map(p.columns.map((name) => [name, name]));
    for (const step of p.steps) {
      if (step.enabled && step.op === "rename" && step.value) {
        for (const [source, name] of mapping) if (name === step.columns[0]) mapping.set(source, step.value);
      }
    }
    return mapping;
  }
  const original = new Map(Array.from(namesFor(plan), ([source, name]) => [name, source]));
  const renamed = namesFor(next);
  function mapped(name?: string) {
    if (!name) return;
    const output = renamed.get(original.get(name) ?? name);
    return output && available.has(output) ? output : undefined;
  }
  return {
    ...next,
    label: mapped(next.label),
    identity: mapped(next.identity),
    sample_weight: mapped(next.sample_weight),
    treatment: mapped(next.treatment),
    features: next.features.map(mapped).filter((v): v is string => !!v),
  };
}

function Columns({
  names,
  selected,
  update,
}: {
  names: string[];
  selected: string[];
  update: (values: string[]) => void;
}) {
  const { t } = useStudioText();
  const [filter, search] = useState("");
  return (
    <div className="ds-columns">
      <div className="actions">
        <input
          type="search"
          value={filter}
          aria-label={t("Search columns")}
          placeholder={t("Search columns")}
          onChange={(e) => search(e.target.value)}
        />
        <button type="button" onClick={() => update(names)}>
          {t("Select all")}
        </button>
        <button type="button" onClick={() => update([])}>
          {t("Clear selection")}
        </button>
        <small>
          {selected.length} / {names.length}
        </small>
      </div>
      <div className="ds-chips">
        {names
          .filter((n) => n.toLowerCase().includes(filter.toLowerCase()))
          .map((name) => (
            <button
              type="button"
              key={name}
              aria-pressed={selected.includes(name)}
              onClick={() => update(selected.includes(name) ? selected.filter((x) => x !== name) : [...selected, name])}
            >
              {selected.includes(name) && <b>{selected.indexOf(name) + 1}</b>}
              {name}
            </button>
          ))}
      </div>
    </div>
  );
}

function SourceStep({
  token,
  plan,
  change,
  fields,
  load,
  busy,
}: {
  token: string;
  plan: Plan;
  change: (p: Plan) => void;
  fields: Field[];
  load: () => void;
  busy: boolean;
}) {
  const { t } = useStudioText();
  const { data, error } = useConnections(0, token);
  const c = plan.connection;
  const selected = data?.items.find((item) => item.revision === c.revision);
  const kind = selected?.settings.kind;
  const file = kind && ["local", "hdfs", "s3"].includes(kind);
  const [tables, setTables] = useState<string[]>([]);
  const [truncated, setTruncated] = useState(false);
  const [namespaces, setNamespaces] = useState<string[]>([]);
  const [namespace, setNamespace] = useState("");
  const [failure, setFailure] = useState("");
  const [loading, setLoading] = useState(false);
  const set = (value: Partial<Choice>) => change({ ...plan, connection: { ...c, ...value } });
  async function browse(ns: string) {
    setLoading(true);
    setFailure("");
    try {
      const result = await post<{ tables?: string[]; namespaces?: string[]; truncated?: boolean }>(
        token,
        "/resources?namespace=" + encodeURIComponent(ns),
        { ...c, resource: c.resource || "_" },
      );
      if (result.namespaces) setNamespaces(result.namespaces);
      setTables(result.tables ?? []);
      setTruncated(!!result.truncated);
    } catch (err) {
      setFailure((err as Error).message);
    } finally {
      setLoading(false);
    }
  }
  return (
    <>
      <label>
        {t("Dataset name")}
        <input
          maxLength={128}
          value={plan.name}
          placeholder="forest_train"
          onChange={(e) => change({ ...plan, name: e.target.value })}
        />
      </label>
      <label>
        {t("Connection")}
        <select
          value={c.revision}
          disabled={loading}
          onChange={(e) => {
            const item = data?.items.find((row) => row.revision === e.target.value);
            setTables([]);
            setTruncated(false);
            setNamespaces([]);
            setNamespace("");
            setFailure("");
            change({
              ...blank,
              name: plan.name,
              connection: { revision: item?.revision ?? "", managed: item?.managed, resource: "" },
            });
          }}
        >
          <option value="">{t("Select…")}</option>
          {c.revision && !selected && <option value={c.revision}>{t("Previous revision")}</option>}
          {data?.items.map((item) => (
            <option key={item.revision} value={item.revision}>
              {item.name} · {item.settings.kind}
            </option>
          ))}
        </select>
      </label>
      {selected && (
        <p className="muted">
          <code>{selected.location}</code>
        </p>
      )}
      {c.revision && (
        <>
          {file && (
            <label>
              {t("File format")}
              <select value={c.format ?? "parquet"} onChange={(e) => set({ format: e.target.value })}>
                <option value="parquet">Parquet</option>
                <option value="csv">CSV</option>
              </select>
            </label>
          )}
          {namespaces.length > 0 && (
            <label>
              {t("Namespace")}
              <select
                value={namespace}
                disabled={loading}
                onChange={(e) => {
                  setNamespace(e.target.value);
                  void browse(e.target.value);
                }}
              >
                <option value="">{t("Select…")}</option>
                {namespaces.map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
          )}
          <div className="ds-resource">
            <label>
              {t(file ? "Relative file path" : "Table")}
              <input
                list="dataset-tables"
                value={c.resource}
                onChange={(e) => set({ resource: e.target.value, ...(kind === "local" && /\.(csv|parquet)$/i.test(e.target.value) ? {format: e.target.value.split(".").pop()?.toLowerCase()} : {}) })}
                placeholder={file ? "parquet/train.parquet" : kind === "iceberg" ? "studio.train" : "train"}
              />
            </label>
            {(!file || kind === "local") && (
              <button disabled={loading} onClick={() => void browse(kind === "local" ? c.resource.slice(0,c.resource.lastIndexOf("/") + 1) : namespace)}>
                {t("Browse")}
              </button>
            )}
          </div>
          {truncated && <small>{t("Showing the first 256 files. Enter a relative path for another file.")}</small>}
          <datalist id="dataset-tables">
            {tables.map((n) => (
              <option key={n} value={n} />
            ))}
          </datalist>
          {!!tables.length && (
            <div className="ds-chips">
              {tables.map((n) => (
                <button key={n} aria-pressed={c.resource === n} onClick={() => set({ resource: n, ...(kind === "local" ? {format: n.toLowerCase().endsWith(".csv") ? "csv" : "parquet"} : {}) })}>
                  {n}
                </button>
              ))}
            </div>
          )}
          {kind === "iceberg" && (
            <label>
              {t("Snapshot ID")} · {t("optional")}
              <input
                inputMode="numeric"
                value={c.snapshot_id ?? ""}
                placeholder={t("Latest snapshot")}
                onChange={(e) => set({ snapshot_id: e.target.value || undefined })}
              />
            </label>
          )}
          <button disabled={busy || !c.resource.trim()} onClick={load}>
            {t("Load schema")}
          </button>
        </>
      )}
      {(error || failure) && <p role="alert">{t(error || failure)}</p>}
      {fields.length > 0 && (
        <>
          <h3>{t("Read columns")}</h3>
          {fields.some((f) => !isColumn(f.name)) && <p>{t("Only simple column names are selectable.")}</p>}
          <Columns
            names={fields.map((f) => f.name).filter(isColumn)}
            selected={plan.columns}
            update={(columns) => change(updateMappings(plan, { ...plan, columns }))}
          />
          <Schema fields={fields} />
        </>
      )}
    </>
  );
}

function Schema({ fields }: { fields: Field[] }) {
  const { t } = useStudioText();
  return (
    <div className="table-scroll">
      <table className="record-table">
        <thead>
          <tr>
            <th>{t("Column name")}</th>
            <th>{t("Type")}</th>
            <th>{t("Nullable")}</th>
          </tr>
        </thead>
        <tbody>
          {fields.map((field) => (
            <tr key={field.name}>
              <td>{field.name}</td>
              <td>{field.type}</td>
              <td>{t(field.nullable ? "Yes" : "No")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Names({
  label,
  names,
  value,
  update,
}: {
  label: string;
  names: string[];
  value?: string;
  update: (v: string) => void;
}) {
  const { t } = useStudioText();
  return (
    <label>
      {t(label)}
      <select value={value ?? ""} onChange={(e) => update(e.target.value)}>
        <option value="">{t("None")}</option>
        {value && !names.includes(value) && (
          <option value={value}>
            {value} · {t("Missing")}
          </option>
        )}
        {names.map((n) => (
          <option key={n}>{n}</option>
        ))}
      </select>
    </label>
  );
}

function Steps({
  plan,
  change,
  filter,
  fields,
}: {
  plan: Plan;
  change: (next: Plan) => void;
  filter: boolean;
  fields: Field[];
}) {
  const { t } = useStudioText();
  const available = filter ? Object.keys(filters) : [...Object.keys(transforms), ...fitted];
  const [op, choose] = useState(available[0]);
  function commit(steps: Step[]) {
    change(updateMappings(plan, { ...plan, steps }));
  }
  function append() {
    const steps = plan.steps.slice();
    const boundary = steps.findIndex((s) => (filter ? !Object.hasOwn(filters, s.op) : fitted.includes(s.op)));
    const index = fitted.includes(op) || boundary < 0 ? steps.length : boundary;
    const names = outputNames({ ...plan, steps: steps.slice(0, index) });
    const cols = ["select", "Normalizer"].includes(op)
      ? op === "Normalizer"
        ? plan.features
        : names
      : [fitted.includes(op) ? plan.features[0] : names[0]].filter(Boolean);
    steps.splice(index, 0, {
      op,
      enabled: true,
      columns: op === "limit" ? [] : cols,
      value: options[op]?.[0] ?? (op === "limit" ? "100" : ""),
      upper: "",
    });
    commit(steps);
  }
  return (
    <>
      <div className="ds-resource">
        <label>
          {t("Operator")}
          <select value={op} onChange={(e) => choose(e.target.value)}>
            {available.map((name) => (
              <option key={name} value={name}>
                {t(operators[name])}
              </option>
            ))}
          </select>
        </label>
        <button disabled={plan.steps.length >= 64} onClick={append}>
          + {t(filter ? "Add filter" : "Add operator")}
        </button>
      </div>
      {plan.steps.map((step, i) => {
        if (Object.hasOwn(filters, step.op) !== filter) return null;
        const names = outputNames({ ...plan, steps: plan.steps.slice(0, i) });
        const type = filter ? fields.find((field) => field.name === step.columns[0])?.type : "";
        const valueType =
          step.op === "limit" || (step.op !== "in" && /int|float|double|decimal/.test(type ?? ""))
            ? "number"
            : step.op !== "in" && type?.startsWith("date")
              ? "date"
              : "text";
        const edit = (values: Partial<Step>) => commit(plan.steps.map((s, n) => (n === i ? { ...s, ...values } : s)));
        function canMove(delta: number) {
          const dest = plan.steps[i + delta];
          return (
            dest && Object.hasOwn(filters, dest.op) === filter && fitted.includes(step.op) === fitted.includes(dest.op)
          );
        }
        function move(delta: number) {
          const next = plan.steps.slice();
          next.splice(i, 1);
          next.splice(i + delta, 0, step);
          commit(next);
        }
        return (
          <section className="ds-step" key={i + "-" + step.op}>
            <div className="section-heading">
              <label>
                <input type="checkbox" checked={step.enabled} onChange={(e) => edit({ enabled: e.target.checked })} />
                {i + 1} · {t(operators[step.op])}
              </label>
              <div className="actions">
                <button aria-label={t("Move up")} disabled={!canMove(-1)} onClick={() => move(-1)}>
                  ↑
                </button>
                <button aria-label={t("Move down")} disabled={!canMove(1)} onClick={() => move(1)}>
                  ↓
                </button>
                <button onClick={() => commit(plan.steps.filter((_, n) => n !== i))}>{t("Remove")}</button>
              </div>
            </div>
            <div className="field-grid">
              {step.op !== "limit" && !["select", "drop", ...fitted].includes(step.op) && (
                <Names
                  label="Column"
                  names={names}
                  value={step.columns[0]}
                  update={(value) => edit({ columns: value ? [value] : [] })}
                />
              )}
              {type === "bool" && !["null", "not_null", "in"].includes(step.op) ? (
                <Names label="Value" value={step.value} names={["true", "false"]} update={(value) => edit({ value })} />
              ) : options[step.op] ? (
                <Names label="Value" value={step.value} names={options[step.op]} update={(value) => edit({ value })} />
              ) : (
                !["null", "not_null", "select", "drop", ...fitted].includes(step.op) && (
                  <label>
                    {t(step.op === "rename" ? "New name" : step.op === "between" ? "Minimum" : "Value")}
                    <input
                      type={valueType}
                      step={step.op === "limit" ? 1 : "any"}
                      min={step.op === "limit" ? 1 : undefined}
                      value={step.value}
                      placeholder={step.op === "in" ? "a, b, c" : ""}
                      onChange={(e) => edit({ value: e.target.value })}
                    />
                  </label>
                )
              )}
              {step.op === "between" && (
                <label>
                  {t("Maximum")}
                  <input
                    type={valueType}
                    step="any"
                    value={step.upper}
                    onChange={(e) => edit({ upper: e.target.value })}
                  />
                </label>
              )}
            </div>
            {["select", "drop", ...fitted].includes(step.op) && (
              <Columns
                names={fitted.includes(step.op) ? plan.features : names}
                selected={step.columns}
                update={(columns) => edit({ columns })}
              />
            )}
          </section>
        );
      })}
    </>
  );
}

function SampleView({ sample }: { sample: Sample }) {
  const { t } = useStudioText();
  const [index, setIndex] = useState(0);
  const stats = sample.stats[index] ?? sample.stats[0];
  const max = Math.max(1, ...(stats?.distribution ?? []).map((d) => d.count));
  return (
    <>
      <div className="ds-stats">
        <label>
          {t("Column")}
          <select value={index} onChange={(e) => setIndex(Number(e.target.value))}>
            {sample.stats.map((s, i) => (
              <option key={s.name} value={i}>
                {s.name}
              </option>
            ))}
          </select>
        </label>
        <div>
          <small>{t("Rows")}</small>
          <strong>{sample.rows.length}</strong>
        </div>
        <div>
          <small>{t("Missing")}</small>
          <strong>
            {sample.rows.length ? (((stats?.missing ?? 0) * 100) / sample.rows.length).toFixed(1) + "%" : "—"}
          </strong>
        </div>
        <div>
          <small>{t("Distinct")}</small>
          <strong>{stats?.distinct ?? 0}</strong>
        </div>
      </div>
      {!!sample.rows.length && stats && stats.distinct < 2 && <p role="status">{t("This sample has fewer than two distinct values.")}</p>}
      {!!stats?.outliers && <p role="status">{t("Possible outliers in sample (1.5 × IQR)")} · {stats.outliers}</p>}
      {stats && stats.distribution.length > 0 && (
        <figure className="ds-histogram">
          {stats.distribution.map((d, i) => (
            <div key={i} title={d.label + " · " + d.count}>
              <span>{d.count}</span>
              <i style={{ height: (65 * d.count) / max + "px" }} />
              <small>{d.label}</small>
            </div>
          ))}
        </figure>
      )}
      <div className="table-scroll ds-sample">
        <table className="record-table">
          <thead>
            <tr>
              {sample.schema.map((field) => (
                <th key={field.name}>
                  {field.name}
                  <small>{field.type}</small>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sample.rows.map((row, i) => (
              <tr key={i}>
                {row.map((v, j) => (
                  <td key={j}>{v == null ? "—" : typeof v === "number" ? Number(v.toPrecision(6)) : String(v)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function PreviewPanel({ token, plan }: { token: string; plan: Plan }) {
  const { t } = useStudioText();
  const [result, setResult] = useState<Preview>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [side, select] = useState<"Before" | "After">("After");
  async function load() {
    setBusy(true);
    setResult(undefined);
    setError("");
    try {
      setResult(await post<Preview>(token, "/preview", plan));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <div className="section-heading">
        <p className="muted">{t("Up to 100 source rows. Fitted values are sample estimates only.")}</p>
        <button disabled={busy} onClick={() => void load()}>
          {t(busy ? "Loading…" : "Preview data")}
        </button>
      </div>
      {error && <p role="alert">{t(error)}</p>}
      {result && (
        <>
          <WorkspaceTabs label="Preview" tabs={["Before", "After"] as const} value={side} change={select} />
          <p>
            {result.before.rows.length} → {result.after.rows.length} {t("rows")} · {result.before.schema.length} →{" "}
            {result.after.schema.length} {t("Columns")}
          </p>
          <SampleView key={side} sample={side === "After" ? result.after : result.before} />
        </>
      )}
    </>
  );
}

function Pipeline({ plan }: { plan: Plan }) {
  const { t } = useStudioText();
  return (
    <>
      <p>
        <code>{plan.connection.resource}</code> · {plan.columns.length} {t("Columns")}
      </p>
      <ol className="ds-pipeline">
        {plan.steps.map((s, i) => (
          <li key={i} className={s.enabled ? "" : "muted"}>
            <strong>{t(operators[s.op])}</strong> {s.columns.join(", ")} {s.value} {s.upper}{" "}
            {!s.enabled && t("Disabled")}
          </li>
        ))}
      </ol>
      <p>
        {t("Output columns")} · {outputNames(plan).join(", ")}
      </p>
      {plan.identity && (
        <p>
          {t("Row ID")} · {plan.identity}
        </p>
      )}
      {plan.treatment && (
        <p>
          {t("Treatment")} · {plan.treatment}
        </p>
      )}
      {plan.sample_weight && (
        <p>
          {t("Sample weight")} · {plan.sample_weight}
        </p>
      )}
      <p>
        {t("Ordered features")} · {plan.features.join(", ") || "—"}
      </p>
      {plan.label && (
        <p>
          {t("Label")} · {plan.label}
        </p>
      )}
    </>
  );
}

function PlanEditor({
  token,
  original,
  copy,
  finish,
  cancel,
}: {
  token: string;
  original?: Detail;
  copy: boolean;
  finish: (revision: string) => void;
  cancel: () => void;
}) {
  const { t } = useStudioText();
  const [plan, setPlan] = useState<Plan>(() =>
    original ? { ...original.definition, name: original.name + (copy ? " copy" : "") } : blank,
  );
  const [stage, go] = useState(0);
  const [fields, setFields] = useState<Field[]>(original?.input_schema ?? []);
  const [snapshot, setSnapshot] = useState(original?.snapshot);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [raw, setRaw] = useState<string>();
  const step = stages[stage];
  function change(next: Plan) {
    if (JSON.stringify(next.connection) !== JSON.stringify(plan.connection)) {
      setFields([]);
      setSnapshot(undefined);
    }
    setError("");
    setPlan(next);
  }
  async function inspect() {
    setBusy(true);
    setError("");
    try {
      const info = await post<{ columns: Field[]; snapshot?: string }>(token, "/schema", plan.connection);
      setFields(info.columns);
      setSnapshot(info.snapshot);
      const columns = info.columns
        .map((col) => col.name)
        .filter(isColumn)
        .slice(0, 128);
      const features = info.columns
        .filter(
          (col) =>
            columns.includes(col.name) &&
            /int|float|double|decimal/.test(col.type) &&
            !["id", "row_id", "positive", "treatment", "label", "sample_weight", "target"].includes(col.name),
        )
        .map((col) => col.name);
      if (!plan.columns.length)
        change({
          ...plan,
          columns,
          features,
          label: columns.includes("label") ? "label" : undefined,
          identity: columns.includes("row_id") ? "row_id" : undefined,
        });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function save() {
    setBusy(true);
    setError("");
    try {
      const result = await post<LibraryDataset>(token, original && !copy ? "?base=" + original.revision : "", plan);
      finish(result.revision);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function apply() {
    if (!raw || jsonProblem(raw)) {
      setError(jsonProblem(raw ?? "") ?? "Enter a valid JSON object to continue.");
      return;
    }
    const next = JSON.parse(raw);
    const names = (value: unknown) => Array.isArray(value) && value.every((n) => typeof n === "string");
    const c = next.connection;
    if (
      !c ||
      typeof c.revision !== "string" ||
      !c.revision ||
      typeof c.resource !== "string" ||
      typeof next.name !== "string" ||
      (c.snapshot_id !== undefined && (typeof c.snapshot_id !== "string" || !/^\d+$/.test(c.snapshot_id))) ||
      (c.managed !== undefined && typeof c.managed !== "boolean") ||
      (c.format !== undefined && !["csv", "parquet"].includes(c.format)) ||
      [next.label, next.identity, next.treatment, next.sample_weight].some(
        (v) => v !== undefined && typeof v !== "string",
      ) ||
      !names(next.columns) ||
      !names(next.features) ||
      !Array.isArray(next.steps) ||
      next.steps.length > 64 ||
      next.steps.some(
        (s: Step) =>
          !s ||
          typeof s.op !== "string" ||
          !Object.hasOwn(operators, s.op) ||
          !names(s.columns) ||
          (s.enabled !== undefined && typeof s.enabled !== "boolean") ||
          [s.value, s.upper].some((v) => v !== undefined && typeof v !== "string"),
      )
    ) {
      setError("Check the dataset definition.");
      return;
    }
    next.steps = next.steps.map((step: Step) => Object.assign({ enabled: true, value: "", upper: "" }, step));
    if (JSON.stringify(next.connection) !== JSON.stringify(plan.connection)) go(0);
    change(next);
    setRaw(undefined);
  }
  const valid = Boolean(plan.name.trim() && plan.connection.resource.trim() && fields.length && plan.columns.length);
  const output = outputNames(plan);
  return (
    <article className="dataset-editor">
      <header className="section-heading">
        <h2>{t(original && !copy ? "Edit dataset" : "New dataset")}</h2>
        <button onClick={cancel} disabled={busy}>
          {t("Cancel")}
        </button>
      </header>
      <ol className="wizard-steps">
        {stages.map((s, i) => (
          <li key={s}>
            <button
              disabled={busy || raw !== undefined || (!valid && i > 0)}
              aria-current={stage === i ? "step" : undefined}
              onClick={() => {
                setError("");
                go(i);
              }}
            >
              <span>{i + 1}</span>
              {t(s)}
            </button>
          </li>
        ))}
      </ol>
      <div className="ds-builder">
        <fieldset disabled={busy} className="ds-body">
          {step === "Source" && (
            <>
              <SourceStep
                token={token}
                plan={plan}
                change={change}
                fields={fields}
                load={() => void inspect()}
                busy={busy}
              />
              {snapshot && (
                <div className="actions">
                  <code>
                    {t("Snapshot ID")} · {snapshot}
                  </code>
                  {!plan.connection.snapshot_id && (
                    <button
                      onClick={() => setPlan({ ...plan, connection: { ...plan.connection, snapshot_id: snapshot } })}
                    >
                      {t("Pin snapshot")}
                    </button>
                  )}
                </div>
              )}
            </>
          )}
          {step === "Filters" && (
            <>
              <p className="muted">{t("Filters run in order and all conditions must match.")}</p>
              <Steps key={step} fields={fields} filter plan={plan} change={change} />
            </>
          )}
          {step === "Features" && (
            <>
              <Steps key={step} fields={fields} filter={false} plan={plan} change={change} />
              <h3>{t("Suggested mappings")}</h3>
              <div className="field-grid">
                {(["label", "identity", "treatment", "sample_weight"] as const).map((key, i) => (
                  <Names
                    key={key}
                    label={["Label", "Row ID", "Treatment", "Sample weight"][i]}
                    value={plan[key]}
                    names={output}
                    update={(value) =>
                      change({ ...plan, [key]: value || undefined, features: plan.features.filter((n) => n !== value) })
                    }
                  />
                ))}
              </div>
              <h3>{t("Ordered features")}</h3>
              <Columns
                names={output.filter(
                  (n) => ![plan.label, plan.identity, plan.treatment, plan.sample_weight].includes(n),
                )}
                selected={plan.features}
                update={(features) => change({ ...plan, features })}
              />
              <p className="muted">
                {t("Fit on training rows only. Validation and inference reuse the fitted state.")}
              </p>
            </>
          )}
          {step === "Preview" && <PreviewPanel key={JSON.stringify(plan)} token={token} plan={plan} />}
          {step === "Review" && (
            <>
              <h3>{plan.name}</h3>
              <Pipeline plan={plan} />
              <p className="muted">{t("Saving creates a logical dataset, without copying source rows.")}</p>
            </>
          )}
          {raw === undefined ? (
            <button className="ds-json" onClick={() => setRaw(JSON.stringify(plan, null, 2))}>
              {t("Edit JSON")}
            </button>
          ) : (
            <div className="ds-json">
              <label>
                {t("Dataset JSON")}
                <textarea rows={12} value={raw} spellCheck={false} onChange={(e) => setRaw(e.target.value)} />
              </label>
              <div className="actions">
                <button onClick={apply}>{t("Apply")}</button>
                <button onClick={() => setRaw(undefined)}>{t("Discard JSON changes")}</button>
              </div>
            </div>
          )}
          {error && <p role="alert">{t(error)}</p>}
        </fieldset>
        <aside className="summary-panel">
          <h3>{plan.name || t("New dataset")}</h3>
          <p>{plan.connection.resource || "—"}</p>
          <small>{t(plan.connection.snapshot_id ? "Pinned snapshot" : "Live reference")}</small>
          <dl>
            {[
              ["Columns", plan.columns.length],
              ["Operators", plan.steps.filter((s) => s.enabled).length],
              ["Features", plan.features.length],
              ["Label", plan.label || "—"],
            ].map(([k, v]) => (
              <div key={k}>
                <dt>{t(String(k))}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
          <ol className="ds-outline">
            {plan.steps
              .filter((s) => s.enabled)
              .map((s, i) => (
                <li key={i}>
                  {t(operators[s.op])} · {s.columns.join(", ") || s.value}
                </li>
              ))}
          </ol>
        </aside>
      </div>
      <footer className="section-heading">
        <button disabled={!stage || busy || raw !== undefined} onClick={() => go(stage - 1)}>
          {t("Back")}
        </button>
        {stage === stages.length - 1 ? (
          <button className="primary" disabled={!valid || busy || raw !== undefined} onClick={() => void save()}>
            {t("Save dataset")}
          </button>
        ) : (
          <button className="primary" disabled={!valid || busy || raw !== undefined} onClick={() => go(stage + 1)}>
            {t("Next")} · {t(stages[stage + 1])}
          </button>
        )}
      </footer>
    </article>
  );
}

export function DatasetLibrary({
  token,
  train,
  predict,
  examples,
}: {
  token: string;
  examples?: { generation: number };
  train?: (item: LibraryDataset) => void;
  predict?: (item: LibraryDataset) => void;
}) {
  const { t, locale } = useStudioText();
  const navigation = useContext(WorkspaceState)!;
  const { dataset, section, connection } = navigation.route.params;
  const { items, generation, error, reload } = useLibrary(token);
  const catalog = useConnections(generation, token, connection && !dataset ? "usage" : "inactive");
  const linked = catalog.data?.items.find((item) => item.id === connection);
  const revisions = new Set(linked?.datasets?.map((row) => row.revision));
  const builtinRoute = dataset?.startsWith("builtin-");
  const builtins = useBuiltinDatasets(
    token,
    !!examples && ((!dataset && !connection) || !!builtinRoute),
    examples?.generation ?? 0,
  );
  const [origin, filterOrigin] = useTabState("library.origin", "");
  const [normalQuery, searchLibrary] = useTabState("library.query", "");
  const [linkedQuery, searchLinked] = useState("");
  const query = connection ? linkedQuery : normalQuery;
  const search = connection ? searchLinked : searchLibrary;
  const [source, filter] = useTabState("library.source", "");
  const [normalMode, filterLibrary] = useTabState("library.mode", "");
  const [linkedMode, filterLinked] = useState("");
  const mode = connection ? linkedMode : normalMode;
  const filterMode = connection ? filterLinked : filterLibrary;
  const [detail, setDetail] = useState<Detail>();
  const [failure, setFailure] = useState("");
  const [diff, setDiff] = useState("");
  function open(revision?: string, tab?: string) {
    navigation.navigate("data", {
      tab: "Datasets",
      connection: revision === "new" ? undefined : connection,
      dataset: revision,
      section: tab?.replace(" ", "-"),
    });
  }
  useEffect(() => {
    if (!dataset || dataset === "new" || builtinRoute) return;
    const ctrl = new AbortController();
    setFailure("");
    setDiff("");
    api<Detail>(token, base + "/" + encodeURIComponent(dataset), { signal: ctrl.signal })
      .then((result) => {
        if (!ctrl.signal.aborted) setDetail(result);
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) setFailure(e.message);
      });
    return () => ctrl.abort();
  }, [token, dataset, builtinRoute]);
  async function remove(item: LibraryDataset) {
    if (!window.confirm(t("Remove dataset?") + " " + item.name)) return;
    try {
      await api(token, base + "/" + item.revision, { method: "DELETE" });
      reload();
      open();
    } catch (err) {
      setFailure((err as Error).message);
    }
  }
  function actions(item: LibraryDataset | BuiltinDataset, showDetails = false) {
    const custom = "revision" in item;
    const id = custom ? item.revision : builtinId(item);
    return (
      <div className="actions">
        {showDetails && <button onClick={() => open(id)}>{t("Details")}</button>}
        {train && (
          <button onClick={() => (custom ? train(item) : navigation.navigate("new-run", { dataset: id }))}>
            {t("Train")}
          </button>
        )}
        {predict && (
          <button onClick={() => (custom ? predict(item) : navigation.navigate("predictions", { dataset: id }))}>
            {t("Inference")}
          </button>
        )}
        {custom && (
          <>
            <button onClick={() => open(id, "edit")}>{t("Edit")}</button>
            <button className="ds-danger" onClick={() => void remove(item)}>
              {t("Remove")}
            </button>
          </>
        )}
      </div>
    );
  }
  if (builtinRoute) {
    const item = builtins.items?.find((row) => builtinId(row) === dataset);
    return (
      <article className="dataset-editor">
        <button className="text-button" onClick={() => open()}>
          ← {t("Back to datasets")}
        </button>
        {item ? (
          <BuiltinDetails item={item}>{actions(item)}</BuiltinDetails>
        ) : builtins.error || builtins.items || !examples ? (
          <p role="alert">{t(builtins.error || "Dataset unavailable.")}</p>
        ) : (
          <p role="status">{t("Loading…")}</p>
        )}
      </article>
    );
  }
  const current = detail && detail.revision === dataset ? detail : undefined;
  if (dataset === "new" || (current && (section === "edit" || section === "copy"))) {
    const copy = section === "copy";
    if (!current || copy || (!current.removed && current.history[0].revision === current.revision)) {
      return (
        <PlanEditor
          token={token}
          original={current}
          key={dataset}
          copy={copy}
          cancel={() => open(current?.revision)}
          finish={(revision) => {
            reload();
            open(revision);
          }}
        />
      );
    }
  }
  if (dataset) {
    const tab = sections.find((s) => s.replace(" ", "-") === section) ?? "Overview";
    const other =
      current?.history.find((v) => v.revision === diff) ?? current?.history.find((v) => v.revision !== dataset);
    return (
      <article className="dataset-editor">
        <button className="text-button" onClick={() => open()}>
          ← {t("Back to datasets")}
        </button>
        {failure && <p role="alert">{t(failure)}</p>}
        {current && (
          <>
            <header className="section-heading">
              <h2>
                {current.name} · v{current.version}
              </h2>
              {!current.removed && current.history[0].revision === current.revision ? (
                actions(current)
              ) : (
                <button onClick={() => open(dataset, "copy")}>{t("Copy as new dataset")}</button>
              )}
            </header>
            <WorkspaceTabs label="Dataset" tabs={sections} value={tab} change={(next) => open(dataset, next)} />
            {tab === "Overview" && (
              <>
                <dl className="metric-strip">
                  {[
                    ["Connection", current.source_name],
                    ["Columns", current.schema.length],
                    ["Operators", current.definition.steps.filter((s) => s.enabled).length],
                    ["Related runs", current.runs.length],
                  ].map(([key, value]) => (
                    <div key={key}>
                      <dt>{t(String(key))}</dt>
                      <dd>{value}</dd>
                    </div>
                  ))}
                </dl>
                <dl className="ds-locations">
                  <dt>{t("Location")}</dt>
                  <dd>
                    <DatasetLocation value={current.location} />
                  </dd>
                  {current.kind === "iceberg" && (
                    <IcebergLocations
                      key={current.revision}
                      token={token}
                      revision={current.revision}
                      catalog={current.catalog_uri}
                      pinned={current.definition.connection.snapshot_id}
                    />
                  )}
                </dl>
                {current.kind === "local" && !current.removed && <SplitPanel key={current.revision} token={token}
                  revision={current.revision} split={current.split} open={id => {reload(); open(id);}} />}
                {!current.split && !current.definition.connection.snapshot_id && <p>{t("Live reference · source rows can change.")}</p>}
                <p>
                  {t("Last updated")} · {new Date(current.updated_at).toLocaleString(locale)}
                </p>
                <Pipeline plan={current.definition} />
              </>
            )}
            {tab === "Schema" && (
              <div className="ds-grid">
                <div>
                  <h3>{t("Source")}</h3>
                  <Schema fields={current.input_schema} />
                </div>
                <div>
                  <h3>{t("Before fitting")}</h3>
                  <Schema fields={current.schema} />
                </div>
              </div>
            )}
            {tab === "Pipeline" && (
              <>
                <Pipeline plan={current.definition} />
                <pre>{JSON.stringify(current.definition, null, 2)}</pre>
              </>
            )}
            {tab === "Preview" && <PreviewPanel key={dataset} token={token} plan={current.definition} />}
            {tab === "Versions" && (
              <>
                <div className="actions">
                  {current.history.map((v) => (
                    <button
                      key={v.revision}
                      aria-pressed={v.revision === dataset}
                      onClick={() => open(v.revision, "Versions")}
                    >
                      v{v.version} · {new Date(v.updated_at).toLocaleString(locale)}
                    </button>
                  ))}
                </div>
                {other && (
                  <>
                    <label>
                      {t("Compare with")}
                      <select value={other.revision} onChange={(e) => setDiff(e.target.value)}>
                        {current.history
                          .filter((v) => v.revision !== dataset)
                          .map((v) => (
                            <option key={v.revision} value={v.revision}>
                              v{v.version}
                            </option>
                          ))}
                      </select>
                    </label>
                    {[...new Set([...Object.keys(current.definition), ...Object.keys(other.definition)])].map((key) => {
                      const k = key as keyof Plan;
                      const old = JSON.stringify(other.definition[k], null, 2),
                        next = JSON.stringify(current.definition[k], null, 2);
                      return (
                        old !== next && (
                          <div key={k}>
                            <h3>{k}</h3>
                            <div className="ds-grid">
                              <pre>
                                v{other.version}
                                {"\n"}
                                {old ?? "—"}
                              </pre>
                              <pre>
                                v{current.version}
                                {"\n"}
                                {next ?? "—"}
                              </pre>
                            </div>
                          </div>
                        )
                      );
                    })}
                  </>
                )}
                <button onClick={() => open(dataset, "copy")}>{t("Copy as new dataset")}</button>
              </>
            )}
            {tab === "Related runs" &&
              (current.runs.length ? (
                current.runs.map((run) => (
                  <p key={run.id}>
                    <button
                      onClick={() =>
                        navigation.navigate(run.kind === "training" ? "runs" : "predictions", { run: run.id })
                      }
                    >
                      {t(run.kind === "training" ? "Train" : "Inference")} · {run.id.slice(0, 8)}
                    </button>{" "}
                    {t(run.state)} · {new Date(run.created_at).toLocaleString(locale)}
                  </p>
                ))
              ) : (
                <p>{t("No related runs.")}</p>
              ))}
          </>
        )}
      </article>
    );
  }
  const term = query.trim().toLowerCase();
  const matches = (...fields: string[]) => fields.join(" ").toLowerCase().includes(term);
  const samples = builtins.items ?? [];
  const kinds = new Set(items.map((item) => item.kind));
  if (samples.length) kinds.add("local");
  const sampleRows =
    origin === "custom" || mode || (source && source !== "local")
      ? []
      : samples.filter((item) =>
          matches(
            item.name,
            builtinSource(item),
            t("Local Disk"),
            "Parquet",
            item.location ?? "",
            ...item.algorithms.map(algorithmName),
          ),
        );
  const rows =
    !connection && examples && origin === "builtin"
      ? []
      : items.filter(
          (item) =>
            (connection ? revisions.has(item.revision) : !source || source === item.kind) &&
            (!mode || mode === (item.definition.connection.snapshot_id ? "snapshot" : "live")) &&
            matches(item.name, item.source_name, item.location ?? "", item.definition.connection.resource),
        );
  return (
    <article className="dataset-editor">
      <div className="connection-toolbar">
        <input
          type="search"
          value={query}
          placeholder={t("Search datasets")}
          aria-label={t("Search datasets")}
          onChange={(e) => search(e.target.value)}
        />
        {connection && (
          <button
            type="button"
            className="connection-scope"
            aria-label={t("Clear connection filter")}
            title={t("Clear connection filter")}
            onClick={() => navigation.navigate("data", { tab: "Datasets" })}
          >
            {t("Connection")} · {linked?.name ?? (catalog.data ? t("Connection unavailable.") : t("Loading…"))} ×
          </button>
        )}
        {!connection && examples && (
          <select aria-label={t("Dataset origin")} value={origin} onChange={(e) => filterOrigin(e.target.value)}>
            <option value="">{t("All datasets")}</option>
            <option value="builtin">{t("Built-in")}</option>
            <option value="custom">{t("Custom")}</option>
          </select>
        )}
        {!connection && (
          <select aria-label={t("Connection type")} value={source} onChange={(e) => filter(e.target.value)}>
            <option value="">{t("All types")}</option>
            {[...kinds].map((kind) => (
              <option key={kind}>{kind}</option>
            ))}
          </select>
        )}
        <select aria-label={t("Reference")} value={mode} onChange={(e) => filterMode(e.target.value)}>
          <option value="">{t("All references")}</option>
          <option value="live">{t("Live reference")}</option>
          <option value="snapshot">{t("Pinned snapshot")}</option>
        </select>
        <button className="primary" onClick={() => open("new")}>
          + {t("New dataset")}
        </button>
      </div>
      {(error || failure) && <p role="alert">{t(error || failure)}</p>}
      {catalog.error && <p role="alert">{t(catalog.error)}</p>}
      {builtins.error && <p role="alert">{t(builtins.error)}</p>}
      {!rows.length && !sampleRows.length ? (
        (connection ? !catalog.data && !catalog.error : examples && !builtins.items && !builtins.error) ? (
          <p role="status">{t("Loading…")}</p>
        ) : (
          <div className="connections-empty">
            <h3>{t(items.length || samples.length ? "No matching datasets." : "No datasets yet.")}</h3>
            <p>{t("Choose a connection, define the columns and reuse the dataset in your runs.")}</p>
          </div>
        )
      ) : (
        <table className="record-table ds-list">
          <thead>
            <tr>
              {["Dataset", "Source", "Location", "Features", "Actions"].map((key) => (
                <th key={key}>{t(key)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[...sampleRows, ...rows].map((item) => {
              const custom = "revision" in item;
              const id = custom ? item.revision : builtinId(item);
              const kind = custom ? item.kind : "local";
              const connection = custom ? item.definition.connection : undefined;
              return (
                <tr key={id}>
                  <td>
                    <div className="ds-name">
                      <button className="text-button" onClick={() => open(id)}>
                        {item.name}
                      </button>
                      {examples && (
                        <span className={custom ? "ds-origin" : "ds-origin builtin"}>
                          {t(custom ? "Custom" : "Built-in")}
                        </span>
                      )}
                    </div>
                  </td>
                  <td>
                    <span className={"connection-brand " + kind}>
                      <Icon kind={kind} />
                      {custom ? item.source_name : t("Local Disk")}
                    </span>
                  </td>
                  <td className="ds-location-cell">
                    <DatasetLocation value={item.location} compact />
                    {connection?.snapshot_id && <small>{t("Pinned snapshot")}</small>}
                    {!custom && !item.ready && <small>{t("Download on demand")}</small>}
                  </td>
                  <td data-label={t("Features")}>{custom ? item.definition.features.length : item.features.length}</td>
                  <td>{actions(item, true)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </article>
  );
}

export function roleInput(item: LibraryDataset, spec: TrainingSpec) {
  const d = item.definition;
  const extras = spec.column_mapping === "treatment" ? [d.identity, d.treatment].filter(Boolean) : [];
  return {
    dataset_revision: item.revision,
    features: [...d.features, ...extras],
    ...(spec.labeled && d.label ? { label: d.label } : {}),
    ...(spec.labeled && d.sample_weight ? { sample_weight: d.sample_weight } : {}),
  };
}

export function DatasetSelect({
  items,
  revision,
  change,
  label,
}: {
  items: LibraryDataset[];
  revision?: string;
  change: (item?: LibraryDataset) => void;
  label: string;
}) {
  const { t } = useStudioText();
  return (
    <label>
      {label}
      <select value={revision ?? ""} onChange={(e) => change(items.find((item) => item.revision === e.target.value))}>
        <option value="">{t("Select…")}</option>
        {revision && !items.some((item) => item.revision === revision) && (
          <option value={revision}>
            {t("Previous revision")} · {revision.slice(0, 8)}
          </option>
        )}
        {items.map((item) => (
          <option key={item.revision} value={item.revision}>
            {item.name} · v{item.version} · {item.source_name}
          </option>
        ))}
      </select>
    </label>
  );
}

type ExtraMapping = { identity?: string; treatment?: string };
export function DatasetTraining({
  items,
  spec,
  value,
  change,
  identity,
  treatment,
}: ExtraMapping & {
  items: LibraryDataset[];
  spec: TrainingSpec;
  value: string;
  change: (value: string, extra?: ExtraMapping) => void;
}) {
  const { t } = useStudioText();
  const roles = value && !jsonProblem(value) ? JSON.parse(value) : {};
  function update(name: string, next: object | undefined, extra?: ExtraMapping) {
    change(JSON.stringify({ ...roles, [name]: next }, null, 2), extra);
  }
  return (
    <div className="binding-editor">
      {spec.roles.map((role) => {
        const input = roles[role.name];
        const selected = items.find((d) => d.revision === input?.dataset_revision);
        const columns = selected?.schema.map((col) => col.name) ?? [];
        const causal = spec.column_mapping === "treatment";
        const extras = causal ? [identity, treatment].filter(Boolean) : [];
        const features: string[] = Array.isArray(input?.features)
          ? input.features.filter((n: string) => !extras.includes(n))
          : [];
        function setExtra(extra: ExtraMapping) {
          const values = [extra.identity, extra.treatment].filter(Boolean);
          update(role.name, { ...input, features: [...features.filter((n) => !values.includes(n)), ...values] }, extra);
        }
        return (
          <fieldset key={role.name}>
            <DatasetSelect
              label={t(role.name) + (role.required ? " *" : " · " + t("optional"))}
              items={items}
              revision={input?.dataset_revision}
              change={(item) =>
                update(
                  role.name,
                  item ? roleInput(item, spec) : undefined,
                  causal ? { identity: item?.definition.identity, treatment: item?.definition.treatment } : undefined,
                )
              }
            />
            {selected && (
              <>
                <p className="muted">
                  {selected.definition.connection.resource} ·{" "}
                  {selected.definition.steps.filter((s) => s.enabled).length} {t("Operators")}
                </p>
                {spec.labeled && (
                  <div className="field-grid">
                    <Names
                      names={columns}
                      label="Label"
                      value={input.label}
                      update={(v) =>
                        update(role.name, {
                          ...input,
                          label: v || undefined,
                          features: input.features.filter((n: string) => n !== v),
                        })
                      }
                    />
                    <Names
                      names={columns}
                      label="Sample weight"
                      value={input.sample_weight}
                      update={(v) =>
                        update(role.name, {
                          ...input,
                          sample_weight: v || undefined,
                          features: input.features.filter((n: string) => n !== v),
                        })
                      }
                    />
                    {causal && (
                      <>
                        <Names
                          names={columns}
                          label="Row ID"
                          value={identity}
                          update={(v) => setExtra({ identity: v || undefined, treatment })}
                        />
                        <Names
                          names={columns}
                          label="Treatment"
                          value={treatment}
                          update={(v) => setExtra({ identity, treatment: v || undefined })}
                        />
                      </>
                    )}
                  </div>
                )}
                <h3>{t("Ordered features")}</h3>
                <Columns
                  names={columns.filter((n) => n !== input.label && n !== input.sample_weight && !extras.includes(n))}
                  selected={features}
                  update={(features) => update(role.name, { ...input, features: [...features, ...extras] })}
                />
              </>
            )}
          </fieldset>
        );
      })}
    </div>
  );
}
