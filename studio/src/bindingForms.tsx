import { ConnectionPicker } from "./connectionPicker";
import { useState } from "react";
import { applyEdits, findNodeAtLocation, modify, parseTree } from "jsonc-parser";
import { jsonProblem } from "./api";
import type { TrainingSpec } from "./api";
import { useStudioText } from "./preferences";

type Path = (string | number)[];
type Change = [Path, unknown];

function patch(raw: string, ...changes: Change[]) {
  return changes.reduce((text, [path, value]) => applyEdits(text, modify(text, path, value,
    { formattingOptions: { tabSize: 2, insertSpaces: true } })), raw);
}

function Mode({ json, setJson, invalid }: { json: boolean; setJson: (json: boolean) => void; invalid: boolean }) {
  const { t } = useStudioText();
  return <div className="mode" role="group" aria-label={t("Editor mode")}>
    <button type="button" aria-pressed={!json} disabled={invalid} onClick={() => setJson(false)}>{t("Form")}</button>
    <button type="button" aria-pressed={json} onClick={() => setJson(true)}>JSON</button>
  </div>;
}

function Columns({ label, values, change }: { label: string; values?: string[]; change: (value: string[]) => void }) {
  const [text, setText] = useState<string>();
  return <label>{label}<input placeholder="signal, secondary" value={text ?? (Array.isArray(values) ? values.join(", ") : "")}
    onBlur={() => setText(undefined)} onChange={(event) => {
      setText(event.target.value);
      change(event.target.value.split(",").map((value) => value.trim()).filter(Boolean));
    }} /></label>;
}

const formats = { parquet: "Parquet", csv: "CSV", iceberg: "Apache Iceberg",
  postgresql: "PostgreSQL", clickhouse: "ClickHouse", doris: "Apache Doris" };
const defaultPorts: Record<string, number> = { postgresql: 5432, clickhouse: 8123, doris: 9030 };

function emptyRole() {
  return { ingestion: { engine: "tributo.ray_data", source: { type: "parquet", path: "" } }, features: [] };
}

function SourceFields({ raw, role, spec, change }: {
  raw: string; role: string; spec: TrainingSpec; change: (value: string) => void;
}) {
  const { t } = useStudioText();
  const input = JSON.parse(raw)[role];
  const ingestion = input?.ingestion;
  const source = ingestion?.source;
  const root = [role, "ingestion", "source"];
  const format = source?.type === "sql" ? source.dialect : source?.type;
  const path = typeof source?.path === "string" ? source.path : "";
  const storage = path.startsWith("s3://") ? "s3" : path.startsWith("hdfs://") ? "hdfs" : "local";
  const [, host = "", location = ""] = path.match(/^[a-z0-9]+:\/\/([^/]*)(.*)$/i) ?? [];
  const update = (key: string, value: unknown) => change(patch(raw, [[...root, key], value]));
  function snapshot(value: string) {
    if (!value) return update("snapshot_id", undefined);
    if (!/^(0|[1-9][0-9]*)$/.test(value)) return;
    const next = patch(raw, [[...root, "snapshot_id"], 0]);
    const field = findNodeAtLocation(parseTree(next)!, [...root, "snapshot_id"])!;
    change(next.slice(0, field.offset) + value + next.slice(field.offset + field.length));
  }
  const field = (key: string, label: string, numeric = false) => <label>{t(label)}
    <input type={numeric ? "number" : "text"} value={source?.[key] ?? ""} onChange={(event) =>
      update(key, event.target.value ? numeric ? event.target.valueAsNumber : event.target.value : undefined)} />
  </label>;
  const snapshotField = findNodeAtLocation(parseTree(raw)!, [...root, "snapshot_id"]);
  const file = format === "parquet" || format === "csv";
  if (!source || typeof source !== "object" || !Object.hasOwn(formats, format) || source.sql) {
    return <p>{t("Use JSON for this source configuration.")}</p>;
  }
  return <div className="field-grid">
    <label>{t("Data source")}
      <select value={format} onChange={(event) => {
        const next = event.target.value;
        const value = defaultPorts[next] ? { type: "sql", dialect: next, port: defaultPorts[next] }
          : next === "iceberg" ? { type: next } : { type: next, path: file ? path : "", ...(file && source.s3 ? { s3: source.s3 } : {}) };
        const edits: Change[] = [[root, value]];
        if (defaultPorts[next] && ingestion.storage_profile) edits.push([[role, "ingestion", "storage_profile"], undefined]);
        change(patch(raw, ...edits));
      }}>
        {Object.entries(formats).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
      </select>
    </label>
    {file && <>
      <label>{t("Storage")}
        <select value={storage} onChange={(event) => {
          const next = event.target.value;
          const edits: Change[] = [[[...root, "path"], next === "local" ? "" : next + "://"]];
          if (source.s3) edits.push([[...root, "s3"], undefined]);
          if (ingestion.storage_profile) edits.push([[role, "ingestion", "storage_profile"], undefined]);
          change(patch(raw, ...edits));
        }}>
          <option value="local">{t("Local disk")}</option><option value="s3">{t("S3 compatible")}</option><option value="hdfs">HDFS</option>
        </select>
      </label>
      {storage === "local" ? field("path", "File path") : <>
        <label>{storage === "s3" ? "Bucket" : "NameNode"}
          <input value={host} onChange={(e) => update("path", storage + "://" + e.target.value + location)} />
        </label>
        <label>{t(storage === "s3" ? "Object key or prefix" : "File path")}
          <input value={location.replace(/^\//, "")} onChange={(e) => update("path", storage + "://" + host + "/" + e.target.value.replace(/^\//, ""))} />
        </label>
      </>}
    </>}
    {format === "iceberg" && <>
      {field("catalog", "Catalog")}{field("table", "Table")}<label>{t("Snapshot ID")}
        <input inputMode="numeric" value={snapshotField ? raw.slice(snapshotField.offset, snapshotField.offset + snapshotField.length) : ""}
          onChange={(event) => snapshot(event.target.value)} />
      </label>
      {field("row_filter", "Row filter")}
      <label>{t("Catalog URI")}<input value={source.catalog_properties?.uri ?? ""}
        onChange={(e) => change(patch(raw, [[...root, "catalog_properties", "uri"], e.target.value || undefined]))} /></label>
    </>}
    {source.type === "sql" && <>
      {field("host", "Host")}{field("port", "Port", true)}{field("database", "Database")}
      {format === "postgresql" && field("database_schema", "Schema")}{field("table", "Table")}
    </>}
    {(storage === "s3" || format === "iceberg") && <>
      <label>{t("Storage profile")}<input value={ingestion.storage_profile ?? ""}
        onChange={(e) => change(patch(raw, [[role, "ingestion", "storage_profile"], e.target.value || undefined]))} /></label>
      {["region", "endpoint"].map((key) => <label key={key}>{key === "region" ? t("Region") : "Endpoint"}
        <input value={source.s3?.[key] ?? ""} onChange={(e) => change(patch(raw, [[...root, "s3", key], e.target.value || undefined]))} />
      </label>)}
    </>}
    <Columns label={t("Read columns")} values={format === "iceberg" ? source.selected_fields : source.columns}
      change={(values) => update(format === "iceberg" ? "selected_fields" : "columns", values.length ? values : undefined)} />
    <Columns label={t("Ordered features")} values={input.features} change={(values) => change(patch(raw, [[role, "features"], values]))} />
    {spec.labeled && <label>{t("Label column")}<input value={input.label ?? ""}
      onChange={(e) => change(patch(raw, [[role, "label"], e.target.value || undefined]))} /></label>}
    {spec.column_mapping === "treatment" && <p className="muted">{t("Include the row ID and treatment columns in the feature list.")}</p>}
  </div>;
}

export function TrainingSourceEditor({ token, value, spec, change, example }: {
  token: string;
  value: string; spec: TrainingSpec; change: (value: string) => void; example: string;
}) {
  const { t } = useStudioText();
  const [json, setJson] = useState(() => Boolean(value && jsonProblem(value)));
  const raw = value || JSON.stringify(Object.fromEntries(spec.roles.filter((r) => r.required).map((r) => [r.name, emptyRole()])), null, 2);
  const error = jsonProblem(json ? value : raw);
  const inputs = error ? {} : JSON.parse(raw);
  return <div className="binding-editor">
    <Mode json={json} invalid={Boolean(error)} setJson={(next) => {
      if (next && !value) change(raw);
      setJson(next);
    }} />
    {json ? <label>{t("SDK inputs")}<textarea rows={11} spellCheck={false} placeholder={example}
      value={value} onChange={(e) => change(e.target.value)} /></label> :
      spec.roles.map(({ name, required }) => <fieldset key={name}>
        <legend>{t(name)}</legend>
        {!required && <label className="optional-role"><input type="checkbox" checked={Boolean(inputs[name])}
          onChange={(e) => change(patch(raw, [[name], e.target.checked ? emptyRole() : undefined]))} />{t("Include dataset")}</label>}
        {required && !inputs[name] && <button type="button" onClick={() => change(patch(raw, [[name], emptyRole()]))}>{t("Include dataset")}</button>}
        {inputs[name] && <>
          <ConnectionPicker token={token} value={inputs[name].connection} change={(choice) => {
            const input = inputs[name];
            if (choice && input.connection) {
              change(patch(raw, [[name, "connection"], choice]));
              return;
            }
            const fields = { features: input.features ?? [], label: input.label, sample_weight: input.sample_weight };
            change(patch(raw, [[name], choice ? { ...fields, connection: choice } : { ...emptyRole(), ...fields }]));
          }} />
          {inputs[name].connection ? <>
            <Columns label={t("Ordered features")} values={inputs[name].features}
              change={(values) => change(patch(raw, [[name, "features"], values]))} />
            {spec.labeled && <label>{t("Label column")}<input value={inputs[name].label ?? ""}
              onChange={(e) => change(patch(raw, [[name, "label"], e.target.value]))} /></label>}
          </> : <SourceFields raw={raw} role={name} spec={spec} change={change} />}
        </>}
      </fieldset>)}
    {error && <p role="alert">{t(error)}</p>}
  </div>;
}

interface Signature {
  name: string;
  dtype: string;
  shape: (number | string)[];
}

export function PredictionBindings({ input, output, preprocessing, setInput, setOutput, setPreprocessing, automaticPreprocessing = false }: {
  automaticPreprocessing?: boolean;
  input: string; output: string; preprocessing: string;
  setInput: (value: string) => void; setOutput: (value: string) => void; setPreprocessing: (value: string) => void;
}) {
  const { t } = useStudioText();
  const [json, setJson] = useState(() => Boolean(jsonProblem(input) || jsonProblem(output) || (preprocessing && jsonProblem(preprocessing))));
  const error = jsonProblem(input) || jsonProblem(output) || (preprocessing && jsonProblem(preprocessing));
  const prep = !error && preprocessing ? JSON.parse(preprocessing) : {};
  function tensors(raw: string, update: (value: string) => void, isInput: boolean) {
    const data = JSON.parse(raw);
    if (!Array.isArray(data.tensors) || data.tensors.some((row: unknown) => !row || typeof row !== "object")) {
      return <p role="alert">{t("Check the tensor list in JSON.")}</p>;
    }
    return <fieldset>
      <legend>{t(isInput ? "Input binding" : "Output binding")}</legend>
      {data.tensors.map((tensor: Record<string, string>, index: number) => {
        const edit = (field: string, value: unknown) => update(patch(raw, [["tensors", index, field], value]));
        return <div key={index} className="field-grid">
          <label>{t("Tensor name")}<input value={tensor.tensor_name ?? ""} onChange={(e) => edit("tensor_name", e.target.value)} /></label>
          {isInput ? <>
            <Columns label={t("Ordered features")} values={data.tensors[index].columns} change={(values) => edit("columns", values)} />
            <label>{t("Column layout")}<select value={tensor.single_column_mode ?? "vector"}
              onChange={(e) => edit("single_column_mode", e.target.value)}>
              <option value="vector">Vector</option><option value="scalar">Scalar</option>
            </select></label>
          </> : <>
            <label>{t("Result column")}<input value={tensor.column ?? ""} onChange={(e) => edit("column", e.target.value)} /></label>
            <label>{t("Semantic")}<select value={tensor.semantic ?? ""} onChange={(e) => edit("semantic", e.target.value)}>
              {["tensor", "label", "score", "probability", "embedding"].map((v) => <option key={v}>{v}</option>)}
            </select></label>
          </>}
        </div>;
      })}
      {isInput && <Columns label={t("Passthrough columns")} values={data.passthrough_columns}
        change={(values) => update(patch(raw, [["passthrough_columns"], values]))} />}
    </fieldset>;
  }
  return <div className="binding-editor">
    <Mode json={json} setJson={setJson} invalid={Boolean(error)} />
    {json ? <>
      <label>{t("Input binding")}<textarea rows={5} value={input} onChange={(e) => setInput(e.target.value)} /></label>
      <label>{t("Output binding")}<textarea rows={5} value={output} onChange={(e) => setOutput(e.target.value)} /></label>
      {!automaticPreprocessing && <label>{t("Preprocessing JSON (optional)")}<textarea rows={3} value={preprocessing} onChange={(e) => setPreprocessing(e.target.value)} /></label>}
    </> : !error && <>
      {tensors(input, setInput, true)}
      {tensors(output, setOutput, false)}
      {!automaticPreprocessing && <><label>{t("Preprocessing")}<select value={prep.mode ?? ""}
        onChange={(e) => setPreprocessing(e.target.value ? JSON.stringify({ mode: e.target.value }) : "")}>
        <option value="">{t("None")}</option><option value="raw">Raw</option><option value="prepared">Prepared</option>
      </select></label>
      {prep.mode === "raw" && <Columns label={t("Raw columns")} values={prep.raw_columns}
        change={(values) => setPreprocessing(patch(preprocessing, [["raw_columns"], values]))} />}
      {prep.mode === "prepared" && <label>State SHA-256<input value={prep.state_sha256 ?? ""}
        onChange={(e) => setPreprocessing(patch(preprocessing, [["state_sha256"], e.target.value]))} /></label>}</>}
    </>}
    {error && <p role="alert">{t(error)}</p>}
  </div>;
}

export function signatureBindings(inputs: Signature[] = [], outputs: Signature[] = [], columns?: string[], passthrough = columns ? ["row_id"] : []) {
  const features = inputs.length ? inputs : [{ name: "features", shape: [], dtype: undefined }];
  return {
    input: JSON.stringify({ ...(passthrough.length ? { passthrough_columns: passthrough } : {}), tensors: features.map(({ name, dtype, shape }) => ({
      tensor_name: name, columns: columns && features.length === 1 ? columns : [name], dtype, single_column_mode: shape.length === 1 ? "scalar" : "vector",
    })) }, null, 2),
    output: JSON.stringify({ tensors: (outputs.length ? outputs : [{ name: "output" }]).map(({ name }) => ({
      tensor_name: name, column: name, semantic: "tensor",
    })) }, null, 2),
  };
}
