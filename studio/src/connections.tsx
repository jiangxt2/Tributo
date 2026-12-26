import { useContext, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { WorkspaceState, useTabState } from "./workspaceState";
import { api, jsonProblem } from "./api";
import { DatasetLocation } from "./datasetLocation";
import { useStudioText } from "./preferences";
import { WorkspaceIcon, WorkspaceTabs } from "./workbench";

const types = [
  ["clickhouse", "ClickHouse", "clickhouse.svg"], ["doris", "Apache Doris", "doris.png"],
  ["postgresql", "PostgreSQL", ""], ["s3", "S3 compatible", ""], ["hdfs", "HDFS", ""],
  ["iceberg", "Apache Iceberg", "iceberg.png"], ["local", "Local disk", ""],
] as const;
type Kind = typeof types[number][0];
type Settings = Record<string, string | number> & { kind: Kind };
export interface Connection {
  last_check?: { passed: boolean; checked_at: string };
  datasets?: { revision: string; version: number; name: string; previous: boolean }[];
  storage?: { name: string; location: string | null; previous: boolean };
  id: string; revision: string; managed?: boolean; name: string; location: string; settings: Settings;
  display_location?: string | null;
}
interface Catalog {
  items: Connection[]; manual: boolean;
  targets: { id: string; kind: Kind; location: string }[];
}
const ports: Record<string, number> = { clickhouse: 8123, doris: 9030, postgresql: 5432 };
const storage = ["local", "s3", "hdfs"];

export function useConnections(generation = 0, token = "", mode: "picker" | "usage" | "inactive" = "picker") {
  const [data, setData] = useState<Catalog>();
  const [error, setError] = useState("");
  useEffect(() => {
    if (mode === "inactive") return;
    const controller = new AbortController();
    const path = "/platform/connections" + (mode === "usage" ? "?include_datasets=true" : "");
    api<Catalog>(token, path, { signal: controller.signal }).then((result) => {
      if (!controller.signal.aborted) {
        setError("");
        setData(result);
      }
    }).catch((err: Error) => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [token, generation, mode]);
  return { data, error };
}

export function Icon({ kind }: { kind: Kind }) {
  const logo = types.find(([id]) => id === kind)?.[2];
  if (logo) return <img src={`/logos/${logo}`} alt="" />;
  if (kind === "postgresql") return <WorkspaceIcon page="data" />;
  const paths = {
    local: "M3 14 6 4h12l3 10v6H3ZM3 14h18M6 17h2m3 0h2",
    s3: "M4 6c0-4 16-4 16 0l-2 13c0 3-12 3-12 0ZM4 6c0 4 16 4 16 0",
    hdfs: "M9 3h6v6H9zM3 15h6v6H3zM15 15h6v6h-6zM12 9v3m-6 3v-3h12v3",
  };
  return <svg className="workspace-icon" viewBox="0 0 24 24" aria-hidden="true">
    <path d={paths[kind as keyof typeof paths]} />
  </svg>;
}

function ConnectionModal({ title, close, busy, children }: {
  title: string; close: () => void; busy?: boolean; children: ReactNode;
}) {
  const { t } = useStudioText();
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  useLayoutEffect(() => {
    const element = dialog.current!;
    if (element.showModal) element.showModal();
    else element.open = true;
    return () => element.close?.();
  }, []);
  return <dialog ref={dialog} className="connection-modal" aria-labelledby={titleId}
    onCancel={(event) => { event.preventDefault(); if (!busy) close(); }}>
    <header>
      <h2 id={titleId}>{t(title)}</h2>
      <button type="button" disabled={busy} aria-label={t("Close")} onClick={close}>
        <svg className="workspace-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="m6 6 12 12M18 6 6 18" /></svg>
      </button>
    </header>
    {children}
  </dialog>;
}

const tabs = ["Basic", "Advanced", "JSON"] as const;
function ConnectionForm({ token, kind, catalog, original, close, saved }: {
  token: string; kind: Kind; catalog: Catalog; original?: Connection;
  close: () => void; saved: (revision: string, check?: "Passed" | "Failed") => void;
}) {
  const { t } = useStudioText();
  const [tab, setTab] = useState<typeof tabs[number]>("Basic");
  const [raw, setRaw] = useState(() => JSON.stringify(original?.settings ??
    { kind, ...(kind === "iceberg" ? { catalog_type: "rest" } : {}) }, null, 2));
  const problem = jsonProblem(raw);
  const values: Settings = problem ? { kind } : JSON.parse(raw);
  const [busy, setBusy] = useState(false);
  const [checkResult, setCheckResult] = useState<"Passed" | "Failed">();
  const ticket = useRef("");
  const scope = useContext(WorkspaceState)?.scope;
  const [error, setError] = useState("");
  const managed = original?.managed || !catalog.manual;
  const id = original?.id;
  const targets = catalog.targets.filter((target) => target.kind === kind);
  function edit(value: string) {
    setRaw(value);
    ticket.current = "";
    setCheckResult(undefined);
    setError("");
  }
  function set(key: string, value: string | number) {
    edit(JSON.stringify({ ...values, [key]: value === "" ? undefined : value }, null, 2));
  }
  function field(key: string, label: string, placeholder = "", optional = false, numeric = false) {
    return <label>{t(label)}{optional ? " · " + t("optional") : " *"}
      <input type={numeric ? "number" : "text"} min={numeric ? 1 : undefined} max={numeric ? 65535 : undefined}
        value={values[key] ?? ""} placeholder={placeholder}
        onChange={(e) => set(key, numeric && e.target.value ? e.target.valueAsNumber : e.target.value)} />
    </label>;
  }
  async function submit(check: boolean) {
    setBusy(true);
    setError("");
    if (check) {
      ticket.current = scope ? crypto.randomUUID() : "";
      setCheckResult(undefined);
    }
    try {
      if (problem || values.kind !== kind) throw new Error(problem || "Connection type cannot change.");
      if (managed && !values.target) throw new Error("Select an authorized source target.");
      const base = "/platform/connections";
      const withTicket = (path: string) => ticket.current
        ? path + (path.includes("?") ? "&" : "?") + "ticket=" + ticket.current : path;
      const body = managed ? JSON.stringify({ target: values.target, name: values.name }) : raw;
      if (check) {
        await api(token, withTicket(base + (managed ? "/managed/check" : "/check")), { method: "POST", body });
        setCheckResult("Passed");
      } else {
        const path = managed ? base + "/managed" + (id ? "?entity=" + id : "") : id ? base + "/" + id : base;
        const result = await api<{ revision: string }>(token, withTicket(path), { method: !managed && id ? "PUT" : "POST", body });
        saved(result.revision, checkResult);
      }
    } catch (err) {
      if (check) setCheckResult("Failed");
      setError((err as Error).message);
    }
    finally { setBusy(false); }
  }
  const linked = catalog.items.find((item) => item.revision === values.storage_revision);
  const name = types.find(([key]) => key === kind)![1];
  return <ConnectionModal title={id ? "Edit connection" : "New connection"} close={close} busy={busy}>
    <div className="connection-body">
      <div className={`connection-brand ${kind}`}><Icon kind={kind} />{t(name)}</div>
      <WorkspaceTabs label="Connection" tabs={tabs} value={tab} change={setTab} />
      <fieldset disabled={busy} className="connection-fields">
        {tab === "JSON" ? <label>{t("Connection JSON")}<textarea rows={16} spellCheck={false} value={raw}
          onChange={(e) => edit(e.target.value)} /></label> : !problem && <>
          {tab === "Basic" && <>
            {field("name", "Connection name", ports[kind] ? "host:" + (values.port || ports[kind]) : t("Use connection address"), true)}
            {managed ? <label>{t("Source target")} *
              <select value={values.target ?? ""} onChange={(e) => set("target", e.target.value)}>
                <option value="">{t("Select…")}</option>
                {targets.map((item) => <option key={item.id} value={item.id}>{item.id} · {item.location}</option>)}
              </select></label> : <>
              {ports[kind] && <>
                <div className="field-grid">{field("host", "Host", "db.example.com")}
                  {field("port", "Port", String(ports[kind]), true, true)}</div>
                {field("database", "Database", kind === "clickhouse" ? "default" : "", true)}
                {field("credential_ref", "Credential reference", t("Runtime credentials"), true)}
              </>}
              {kind === "local" && field("root", "Root directory", "/data/ml")}
              {kind === "hdfs" && field("uri", "NameNode URI", "hdfs://namenode:8020/data")}
              {kind === "s3" && <>
                {field("bucket", "Bucket", "ml-warehouse")}
                {field("prefix", "Prefix", "features/", true)}
                {field("storage_profile", "Storage profile", t("Runtime credentials"), true)}
              </>}
              {kind === "iceberg" && <>
                {field("catalog", "Catalog", "analytics")}
                <label>{t("Catalog type")}<select value={values.catalog_type ?? "rest"} onChange={(e) => set("catalog_type", e.target.value)}>
                  <option value="rest">REST</option><option value="hive">Hive</option><option value="glue">AWS Glue</option>
                </select></label>
                {field("uri", "Catalog URI", values.catalog_type === "hive" ? "thrift://host:9083" : "https://catalog.example.com", values.catalog_type === "glue")}
                <label>{t("Storage connection")} · {t("optional")}
                  <select value={values.storage_revision ?? ""} onChange={(e) => set("storage_revision", e.target.value)}>
                    <option value="">{t("Catalog default")}</option>
                    {values.storage_revision && !linked && <option value={values.storage_revision}>{t("Previous revision")}</option>}
                    {catalog.items.filter((item) => storage.includes(item.settings.kind)).map((item) =>
                      <option key={item.revision} value={item.revision}>{item.name}</option>)}
                  </select>
                </label>
                {linked && <code className="muted">{linked.location}</code>}
              </>}
            </>}
          </>}
          {tab === "Advanced" && <>
            {managed ? <p>{t("Deployment settings")}</p> : <>
              {kind === "s3" && <>{field("endpoint", "Endpoint", "https://s3.example.com", true)}{field("region", "Region", "us-east-1", true)}</>}
              {kind === "doris" && field("http_port", "HTTP port", "8030", true, true)}
              {kind === "postgresql" && field("database_schema", "Schema", "public", true)}
              {kind === "iceberg" && field("warehouse", "Warehouse", t("Catalog default"), true)}
              {["local","hdfs","clickhouse"].includes(kind) && <p>{t("No additional options.")}</p>}
            </>}
          </>}
        </>}
      </fieldset>
      {(problem || error) && <p role="alert">{t(problem || error)}</p>}
      {checkResult === "Passed" && !error && <p role="status" className="success">{t("Server connection succeeded.")}</p>}
    </div>
    <footer><button disabled={busy || !!problem} onClick={() => void submit(true)}>{t("Check connection")}</button>
      <button disabled={busy} onClick={close}>{t("Cancel")}</button>
      <button className="primary" disabled={busy || !!problem} onClick={() => void submit(false)}>{t("Save")}</button>
    </footer>
  </ConnectionModal>;
}

function TypePicker({ catalog, choose, close }: {
  catalog: Catalog; choose: (kind: Kind) => void; close: () => void;
}) {
  const { t } = useStudioText();
  const available = types.filter(([kind]) => catalog.manual || catalog.targets.some((target) => target.kind === kind));
  return <ConnectionModal title="Select a type" close={close}>
    <div className="connection-body connection-choices">
      {available.map(([kind, label]) => <button key={kind} onClick={() => choose(kind)}>
        <span className={`connection-brand ${kind}`}><Icon kind={kind} />{t(label)}</span>
        <span aria-hidden="true">›</span>
      </button>)}
      {!available.length && <p className="muted">{t("No source targets are configured.")}</p>}
    </div>
  </ConnectionModal>;
}

function displayLocation(item: Connection) {
  return item.display_location === undefined ? item.location : item.display_location;
}

function storageFor(item: Connection, items: Connection[]) {
  if (item.storage) return item.storage;
  const linked = items.find(entry => entry.revision === item.settings.storage_revision);
  return linked && { name: linked.name, location: displayLocation(linked), previous: false };
}

function configuration(item: Connection, items: Connection[], t: (key: string) => string) {
  const s = item.settings;
  switch (s.kind) {
    case "clickhouse": return ["HTTP"];
    case "doris": return [t("HTTP port") + " " + (s.http_port ?? 8030)];
    case "postgresql": return [t("Database schema") + " · " + (s.database_schema || "public")];
    case "s3": return [s.endpoint, s.region].filter(Boolean);
    case "iceberg": {
      const linked = storageFor(item, items);
      const storageName = linked?.name ?? t(s.storage_revision ? "Previous revision" : "Catalog default");
      return [[String(s.catalog_type ?? "rest").toUpperCase(), s.catalog].filter(Boolean).join(" · "),
        [s.warehouse, storageName].filter(Boolean).join(" · ")];
    }
    case "local": return [t("Local file system")];
    case "hdfs": return [t("Distributed file system")];
  }
}

function LastCheck({ status, checkedAt }: { status: string; checkedAt?: string }) {
  const { t, locale } = useStudioText();
  return <span className="check-history">
    <span className="connection-state" data-state={status}>{t(status)}</span>
    {checkedAt && status !== "Checking…" &&
      <time dateTime={checkedAt} title={new Date(checkedAt).toLocaleString(locale)}>
        {new Date(checkedAt).toLocaleString(locale, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false })}
      </time>}
  </span>;
}

function ConnectionDetails({ item, items, status, checkedAt, close, edit }: {
  item: Connection; items: Connection[]; status: string; checkedAt?: string; close: () => void; edit: () => void;
}) {
  const { t } = useStudioText();
  const { settings } = item;
  const { kind } = settings;
  const label = types.find(([key]) => key === kind)![1];
  const navigation = useContext(WorkspaceState);
  const linked = storageFor(item, items);
  const fields: [string, ReactNode][] = [["Connection name", item.name],
    [kind === "iceberg" && settings.uri ? "Catalog URI" : kind === "local" ? "Root directory" : kind === "hdfs" ? "NameNode URI" : "Location",
      <DatasetLocation value={displayLocation(item)} />]];
  if (item.managed) {
    fields.push(["Source target", settings.target], ["Default database", settings.database]);
    if (kind === "doris") fields.push(["HTTP port", settings.http_port ?? 8030]);
  } else if (kind === "s3") {
    fields.push(["Bucket", settings.bucket], ["Prefix", settings.prefix], ["Endpoint", settings.endpoint],
      ["Region", settings.region], ["Storage profile", settings.storage_profile]);
  } else if (kind === "iceberg") {
    fields.push(["Catalog", settings.catalog], ["Catalog type", String(settings.catalog_type ?? "rest").toUpperCase()],
      ["Warehouse", settings.warehouse],
      ["Storage connection", linked ? <>{linked.name}{linked.previous && <>{" "}<small>· {t("Previous revision")}</small></>}</>
        : t(settings.storage_revision ? "Previous revision" : "Catalog default")]);
    if (linked) fields.push(["Storage location", <DatasetLocation value={linked.location} />]);
  } else if (kind !== "local" && kind !== "hdfs") {
    fields.push(["Host", settings.host], ["Port", settings.port ?? ports[kind]], ["Default database", settings.database]);
    if (kind === "doris") fields.push(["HTTP port", settings.http_port ?? 8030]);
    if (kind === "postgresql") fields.push(["Database schema", settings.database_schema || "public"]);
    fields.push(["Credential reference", settings.credential_ref]);
  }
  return <ConnectionModal title="Connection details" close={close}>
    <div className="connection-body">
      <div className="connection-brand-row">
        <span className={`connection-brand ${kind}`}><Icon kind={kind} />{t(label)}</span>
        <LastCheck status={status} checkedAt={checkedAt} />
      </div>
      <dl className="connection-facts">{fields.map(([key, value]) =>
        <div key={key}><dt>{t(key)}</dt><dd>{value || "—"}</dd></div>)}</dl>
      <section className="connection-datasets">
        <h3>{t("Linked datasets")} · {item.datasets?.length ?? 0}</h3>
        {item.datasets?.length ? item.datasets.map(dataset =>
          <button key={dataset.revision} type="button" className="text-button" onClick={() => {
            close();
            navigation?.navigate("data", { tab: "Datasets", connection: item.id, dataset: dataset.revision });
          }}>{dataset.name} · v{dataset.version}{dataset.previous && <>{" "}<small>· {t("Previous connection revision")}</small></>}</button>)
          : <p className="muted">{t("No linked datasets.")}</p>}
      </section>
    </div>
    <footer><button className="primary" onClick={edit}>{t("Edit connection")}</button></footer>
  </ConnectionModal>;
}

const actionPaths = {
  Details: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 11v5m0-9v.5",
  "Check connection": "M2 12h5l3-9 4 18 3-9h5",
  Edit: "m14 6 4 4M4 20l4.5-1 11-11a2.8 2.8 0 0 0-4-4l-11 11L4 20Z",
  Remove: "M4 6h16M9 6V3h6v3M6 6l1 14h10l1-14M10 10v6m4-6v6",
};

function RowAction({ action, name, status, onClick }: {
  action: keyof typeof actionPaths; name: string; status?: string; onClick: () => void;
}) {
  const { t } = useStudioText();
  const label = t(action);
  const checking = status === "Checking…";
  return <button type="button" aria-label={label + " · " + name} data-tooltip={label}
    data-state={status} aria-busy={checking || undefined} disabled={checking}
    className={action === "Remove" ? "remove-action" : undefined} onClick={onClick}>
    <svg className="workspace-icon" viewBox="0 0 24 24" aria-hidden="true">
      <path d={checking ? "M21 12a9 9 0 1 1-9-9" : actionPaths[action]} />
    </svg>
  </button>;
}

type Editor = "choose" | { details: Connection } | { kind: Kind; original?: Connection };

export function DataWorkspace({ token }: { token: string }) {
  const { t } = useStudioText();
  const [generation, setGeneration] = useState(0);
  const navigation = useContext(WorkspaceState);
  const scope = navigation?.scope;
  const visible = !navigation || (navigation.route.page === "data" && navigation.route.params.tab !== "Datasets");
  const { data, error } = useConnections(generation, token, visible ? "usage" : "inactive");
  const [filter, setFilter] = useTabState("data.filter", "");
  const [editor, setEditor] = useState<Editor>();
  const [query, setQuery] = useTabState("data.query", "");
  const [checks, setChecks] = useState<Record<string, { status: string; checkedAt?: string }>>({});
  function lastCheck(item: Connection) {
    const saved = item.last_check;
    return checks[item.revision] ?? { status: saved ? (saved.passed ? "Passed" : "Failed") : "Unchecked",
      checkedAt: saved?.checked_at };
  }
  const [failure, setFailure] = useState("");
  if (error) return <p role="alert">{t(error)}</p>;
  if (!data?.items) return <p role="status">{t("Loading data sources…")}</p>;
  const configured = types.filter(([kind]) => data.items.some((item) => item.settings.kind === kind));
  const selected = configured.some(([kind]) => kind === filter) ? filter : "";
  const term = query.trim().toLowerCase();
  const rows = configured.flatMap(([kind, label]) => {
    if (selected && selected !== kind) return [];
    return data.items.filter(item => item.settings.kind === kind).flatMap(item => {
      const info = configuration(item, data.items, t);
      const searchable = [item.name, displayLocation(item), t(label), item.settings.database, ...info];
      return searchable.some(value => String(value ?? "").toLowerCase().includes(term)) ? [{item, kind, label, info}] : [];
    });
  });

  async function operate(item: Connection, remove: boolean) {
    if (remove && !window.confirm(t("Remove connection?") + " " + item.name)) return;
    setFailure("");
    const key = item.revision;
    try {
      if (remove) {
        await api(token, "/platform/connections/" + item.id + "?managed=" + Boolean(item.managed), { method: "DELETE" });
        setGeneration((v) => v + 1);
      } else {
        setChecks((prev) => ({ ...prev, [key]: { status: "Checking…" } }));
        const path = item.managed ? "/platform/sources/" + key + "/check"
          : scope ? "/platform/connections/" + key + "/check" : "/platform/connections/check";
        const result = await api<{ checked_at?: string }>(token, path, { method: "POST",
          body: item.managed || scope ? undefined : JSON.stringify(item.settings) });
        setChecks((prev) => ({ ...prev, [key]: { status: "Passed", checkedAt: result.checked_at } }));
      }
    } catch (err) {
      if (!remove) setChecks((prev) => ({ ...prev, [key]: { status: "Failed", checkedAt: new Date().toISOString() } }));
      setFailure((err as Error).message);
    }
  }
  function refresh(revision: string, check?: "Passed" | "Failed") {
    if (check && !scope) setChecks((prev) => ({ ...prev, [revision]: { status: check } }));
    setEditor(undefined);
    setFilter("");
    setQuery("");
    setFailure("");
    setGeneration((value) => value + 1);
  }

  const add = <button className="primary" onClick={() => setEditor("choose")}>+ {t("New connection")}</button>;
  return <article className="connection-page">
    {data.items.length ? <header className="connection-toolbar">
      <input type="search" aria-label={t("Search connections")} placeholder={t("Search connections")}
        value={query} onChange={(e) => setQuery(e.target.value)} />
      <select value={selected} aria-label={t("Connection type")} onChange={(e) => setFilter(e.target.value)}>
        <option value="">{t("All types")}</option>
        {configured.map(([kind, label]) => <option key={kind} value={kind}>{t(label)}</option>)}
      </select>
      {add}
    </header> : <div className="connections-empty">
      <WorkspaceIcon page="data" /><p>{t("No connections yet.")}</p>{add}
    </div>}
    {failure && <p role="alert">{t(failure)}</p>}
    {!rows.length && data.items.length > 0 && <p className="muted">{t("No matching connections.")}</p>}
    {!!rows.length && <table className="record-table connection-list" aria-label={t("Connections")}>
      <thead><tr>
        {["Connection", "Location", "Configuration", "Datasets", "Last check", "Actions"].map(key =>
          <th key={key} scope="col">{t(key)}</th>)}
      </tr></thead>
      <tbody>{rows.map(({ item, kind, label, info }) => {
        const { status, checkedAt } = lastCheck(item);
        const count = item.datasets?.length ?? 0;
        const name = item.name;
        const showType = ![label, kind, t(label)].some(type => type.toLowerCase() === name.toLowerCase());
        return <tr key={item.id}>
          <td><span className={`connection-brand ${kind}`}><Icon kind={kind} />
            <span>{name}{showType && <small>{t(label)}</small>}</span>
          </span></td>
          <td><DatasetLocation value={displayLocation(item)} compact /></td>
          <td className="connection-config">{info.length ? info.map((value,i) => <span key={i}>{value}</span>) : "—"}</td>
          <td data-label={t("Datasets")}>{count && navigation ?
            <button type="button" className="connection-count" aria-label={t("Datasets") + " · " + name + " · " + count}
              onClick={() => navigation.navigate("data", { tab:"Datasets", connection:item.id })}>{count}</button>
            : <span className="muted">{count}</span>}</td>
          <td><LastCheck status={status} checkedAt={checkedAt} /></td>
          <td>
            <div className="connection-actions">
              <RowAction action="Details" name={name} onClick={() => setEditor({ details: item })} />
              <RowAction action="Check connection" name={name} status={status} onClick={() => void operate(item, false)} />
              <RowAction action="Edit" name={name} onClick={() => setEditor({ kind, original: item })} />
              <RowAction action="Remove" name={name} onClick={() => void operate(item, true)} />
            </div>
          </td>
        </tr>;
      })}</tbody>
    </table>}
    {editor === "choose" ? <TypePicker catalog={data} close={() => setEditor(undefined)}
      choose={(kind) => setEditor({ kind })} /> :
      editor && ("details" in editor
        ? <ConnectionDetails item={editor.details} items={data.items} {...lastCheck(editor.details)}
            close={() => setEditor(undefined)}
            edit={() => setEditor({ kind: editor.details.settings.kind, original: editor.details })} />
        : <ConnectionForm token={token} catalog={data} {...editor} close={() => setEditor(undefined)} saved={refresh} />)}
  </article>;
}
