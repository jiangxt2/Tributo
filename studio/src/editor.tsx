import { useTabState } from "./workspaceState";
import { useConnections } from "./connections";
import type { ReactNode } from "react";
import { useStudioText } from "./preferences";
import { applyEdits, findNodeAtLocation, modify, parseTree } from "jsonc-parser";
import type { Node } from "jsonc-parser";
import { useEffect, useId, useRef, useState } from "react";
import { api, isConfigObject, jsonProblem, modelDestinationIssue } from "./api";
import type { AlgorithmDetail, FormSchema, Validation } from "./api";

export interface ConfigurationDraft {
  raw: string;
  lastValidRaw: string;
  validated?: boolean;
}

type ChangeField = (path: string[], value: string | number | (string | number)[] | undefined) => void;

function ArrayInput({ label, type, values, update }: {
  label: string; type: string; values: (string | number)[]; update: (value: (string | number)[] | undefined) => void;
}) {
  const [draft, setDraft] = useState<string>();
  return <label>{label}
    <input value={draft ?? values.join(", ")} onBlur={() => setDraft(undefined)} onChange={(event) => {
      const raw = event.target.value;
      setDraft(raw);
      const parts = raw.split(",").map((part) => part.trim()).filter(Boolean);
      if (type === "strings") update(parts.length ? parts : undefined);
      else update(parts.length ? parts.map((part) => Number.isFinite(Number(part)) ? Number(part) : part) : undefined);
    }} />
  </label>;
}

function Destination({ label, value, change }: { label: string; value: string; change: (value: string) => void }) {
  const { t } = useStudioText();
  const remote = value.startsWith("s3://");
  const scheme = remote ? "s3" : value.includes("://") && !value.startsWith("file://") ? "uri" : "local";
  const [bucket, ...parts] = value.slice(5).split("/");
  return <>
    <label>{t("Storage")}
      <select value={scheme} onChange={(event) => change(event.target.value === "s3" ? "s3://" : "")}>
        <option value="local">{t("Local disk")}</option>
        <option value="s3">{t("S3 compatible")}</option>
        {scheme === "uri" && <option value="uri">URI</option>}
      </select>
    </label>
    {remote ? <>
      <label>Bucket<input value={bucket} onChange={(e) => change("s3://" + e.target.value + "/" + parts.join("/"))} /></label>
      <label>{label}<input value={parts.join("/")} placeholder="project/run"
        onChange={(e) => change("s3://" + bucket + "/" + e.target.value)} /></label>
    </> : <label>{label}<input value={value} onChange={(e) => change(e.target.value)} /></label>}
  </>;
}

function ModelStorage({ token, raw, edit }: { token: string; raw: string; edit: (value: string) => void }) {
  const { t } = useStudioText();
  const { data } = useConnections(0, token);
  const output = JSON.parse(raw).output ?? {};
  const uri = typeof output.bundle_uri === "string" ? output.bundle_uri : "";
  const profile = typeof output.storage_profile === "string" ? output.storage_profile : "";
  const remote = uri.startsWith("s3://");
  const stores = (data?.items ?? []).filter(({ settings }) => ["local", "s3"].includes(settings.kind));
  const selected = stores.filter((item) => uri.startsWith(item.location.replace(/\/$/, "") + "/")
    && (item.settings.storage_profile || "") === profile).sort((a, b) => b.location.length - a.location.length)[0];

  function update(next: string, storage?: string) {
    const path = ["output", "bundle_uri"];
    let result = applyEdits(raw, modify(raw, path, next || undefined, {}));
    if (storage || Object.hasOwn(output, "storage_profile")) {
      result = applyEdits(result, modify(result, ["output", "storage_profile"], storage || undefined, {}));
    }
    edit(result);
  }

  return <>
    <label>{t("Model storage")}
      <select value={selected?.revision ?? (remote ? "s3" : "local")} onChange={(event) => {
        const choice = stores.find((item) => item.revision === event.target.value);
        if (!choice) { update(event.target.value === "s3" ? "s3://" : ""); return; }
        update(choice.location.replace(/\/$/, "") + "/models/" + crypto.randomUUID(), String(choice.settings.storage_profile || ""));
      }}>
        <option value="local">{t("Local or mounted directory")}</option>
        <option value="s3">{t("S3 compatible")}</option>
        {stores.map(({ revision, name, settings }) => <option key={revision} value={revision}
          disabled={!!settings.endpoint && !settings.storage_profile}>
          {name} · {settings.kind}{settings.endpoint && !settings.storage_profile ? " · " + t("Storage profile required") : ""}
        </option>)}
      </select>
    </label>
    <label>{t("Bundle location")}
      <input value={uri} placeholder={remote ? "s3://bucket/models/run" : "/mnt/models/run"}
        onChange={(e) => update(e.target.value, e.target.value.startsWith("s3://") ? profile : undefined)} />
    </label>
    {remote && <label>{t("Storage profile")}
      <input value={profile} placeholder={t("Runtime credentials")} onChange={(e) => update(uri, e.target.value)} />
    </label>}
  </>;
}

function FormFields({ schema, raw, node, path, change, advanced, modelStorage }: {
  modelStorage?: ReactNode;
  schema: FormSchema;
  raw: string;
  node: Node | undefined;
  path: string[];
  change: ChangeField;
  advanced?: boolean;
}) {
  const { t } = useStudioText();
  const id = useId();
  return Object.entries(schema.properties ?? {}).filter(([, field]) =>
    advanced === undefined || Boolean(field.advanced) === advanced).map(([key, field]) => {
    const properties = node?.children?.filter((property) => property.children?.[0]?.value === key) ?? [];
    if (properties.length > 1) return null;
    const current = properties[0]?.children?.[1];
    const fieldPath = [...path, key];
    const label = t(field.title ?? key);
    if (field.type === "object" && (current === undefined || current.type === "object")) {
      return (
        <fieldset key={key}>
          <legend>{label}</legend>
          <FormFields schema={field} raw={raw} node={current} path={fieldPath} change={change} modelStorage={modelStorage} />
        </fieldset>
      );
    }
    if (["strings", "integers", "numbers"].includes(field.type ?? "") && (!current || current.type === "array")) {
      return <ArrayInput key={key} label={label} type={field.type!}
        values={current ? JSON.parse(raw.slice(current.offset, current.offset + current.length)) : []}
        update={(values) => change(fieldPath, values)} />;
    }
    if (field.choices?.length && (!current || current.type === "string")) {
      return <label key={key}>{label}
        <select value={current?.value ?? ""} onChange={(event) => change(fieldPath, event.target.value || undefined)}>
          <option value="">{t("Select…")}</option>
          {current?.value && !field.choices.includes(current.value) && <option>{current.value}</option>}
          {field.choices.map((item) => <option key={item} value={item}>{item}</option>)}
        </select>
      </label>;
    }
    if (field.type === "string" && (current === undefined || current.type === "string")) {
      const value = typeof current?.value === "string" ? current.value : "";
      if (key === "bundle_uri" && modelStorage && path.length === 1 && path[0] === "output") {
        return <div key={key}>{modelStorage}</div>;
      }
      if (key === "bundle_uri" || key === "storage_path") {
        return <Destination key={key} label={label} value={value} change={(next) => change(fieldPath, next || undefined)} />;
      }
      const options = `${id}-${key}`;
      return (
        <label key={key}>{label}
          <input list={field.suggestions ? options : undefined} value={value}
            onChange={(event) => change(fieldPath, event.target.value || undefined)} />
          {field.suggestions && <datalist id={options}>
            {field.suggestions.map((suggestion) => <option key={suggestion} value={suggestion} />)}
          </datalist>}
        </label>
      );
    }
    if (["integer", "number"].includes(field.type ?? "") &&
        (current === undefined || current.type === "number")) {
      return (
        <label key={key}>{label}
          <input type="number" step={field.type === "integer" ? 1 : "any"}
            min={field.minimum} max={field.maximum}
            value={current ? raw.slice(current.offset, current.offset + current.length) : ""}
            onChange={(event) => {
              const next = event.target.valueAsNumber;
              change(fieldPath, Number.isFinite(next) ? next : undefined);
            }} />
        </label>
      );
    }
    return null;
  });
}

function invalidField(schema: FormSchema, object: Node, path: string[] = []): string | undefined {
  for (const [key, field] of Object.entries(schema.properties ?? {})) {
    const node = findNodeAtLocation(object, [key]);
    if (!node || node.type === "null") continue;
    const current = [...path, key];
    if (field.type === "object" && node.type === "object") {
      const nested = invalidField(field, node, current);
      if (nested) return nested;
    } else if (field.type === "integer" || field.type === "number") {
      if (node.type !== "number" || !Number.isFinite(node.value) ||
        (field.type === "integer" && !Number.isInteger(node.value)) ||
        (field.minimum !== undefined && node.value < field.minimum) ||
        (field.maximum !== undefined && node.value > field.maximum)) return current.join(".");
    } else if (field.type === "integers" || field.type === "numbers" || field.type === "strings") {
      if (node.type !== "array" || !node.children?.length || node.children.some((item) =>
        field.type === "strings" ? item.type !== "string" || !item.value.trim() :
          item.type !== "number" || !Number.isFinite(item.value) ||
          (field.type === "integers" && (!Number.isInteger(item.value) || item.value < 1)))) return current.join(".");
    } else if (field.choices?.length && node.type === "string" && !field.choices.includes(node.value)) {
      return current.join(".");
    }
  }
}

export function ConfigEditor({ algorithm, token, validationAvailable, draft, onConfigChange, mappedInput, platformAvailable }: {
  platformAvailable?: boolean;
  algorithm: AlgorithmDetail;
  token: string;
  validationAvailable: boolean;
  draft?: ConfigurationDraft;
  onConfigChange?: (draft: ConfigurationDraft) => void;
  mappedInput?: { features: string; label: string; identity: string; treatment: string };
}) {
  const { t } = useStudioText();
  const [preferredMode, setMode] = useTabState<"form" | "json">("editor." + algorithm.name, "form");
  const mode = algorithm.form_schema && (!draft || isConfigObject(draft.raw)) ? preferredMode : "json";
  const [raw, setRaw] = useState(() => draft?.raw ?? JSON.stringify(algorithm.example, null, 2));
  const [lastValidRaw, setLastValidRaw] = useState(draft?.lastValidRaw ?? raw);
  const [result, setResult] = useState<Validation>();
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const request = useRef<AbortController | null>(null);
  const problem = jsonProblem(raw);
  const invalid = Boolean(problem);
  const destinationIssue = !invalid && modelDestinationIssue(JSON.parse(raw).output?.bundle_uri);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => {
    if (!invalid && !destinationIssue && algorithm.can_validate && validationAvailable) {
      timer.current = window.setTimeout(() => void validate(), 500);
    }
    return () => {
      window.clearTimeout(timer.current);
      request.current?.abort();
    };
  }, [raw, algorithm.name, token, invalid, destinationIssue, algorithm.can_validate, validationAvailable]);

  function clearValidation() {
    window.clearTimeout(timer.current);
    request.current?.abort();
    setPending(false);
    setResult(undefined);
    setError("");
  }

  function editJson(next: string) {
    clearValidation();
    setRaw(next);
    const valid = isConfigObject(next) ? next : lastValidRaw;
    setLastValidRaw(valid);
    onConfigChange?.({ raw: next, lastValidRaw: valid });
  }

  function applyMappedColumns() {
    if (!mappedInput || !isConfigObject(raw)) return;
    const strategy = algorithm.training?.column_mapping;
    const features = mappedInput.features.split(",").map((name) => name.trim()).filter(Boolean);
    if (strategy === "feature_count" || strategy === "input_features") {
      const model = findNodeAtLocation(parseTree(raw)!, ["model"]);
      if (strategy === "input_features" && model && model.type !== "object") {
        setError("Replace model with a JSON object before applying mapped columns.");
        return;
      }
      const path = strategy === "feature_count" ? [strategy] : ["model", strategy];
      editJson(applyEdits(raw, modify(raw, path, features.length, { formattingOptions: { tabSize: 2, insertSpaces: true } })));
      return;
    }
    const tree = parseTree(raw);
    const data = tree && findNodeAtLocation(tree, ["data"]);
    if (data && data.type !== "object") {
      setError("Replace data with a JSON object before applying mapped columns.");
      return;
    }
    const values: Record<string, string | string[]> = {
      feature_columns: features,
      ...(strategy === "treatment" ? {
        outcome_col: mappedInput.label, identity_col: mappedInput.identity, treatment_col: mappedInput.treatment,
      } : { label_col: mappedInput.label }),
    };
    let next = raw;
    for (const [name, value] of Object.entries(values)) {
      if (value.length) next = applyEdits(next, modify(next, ["data", name], value, { formattingOptions: { tabSize: 2, insertSpaces: true } }));
    }
    editJson(next);
  }

  async function validate() {
    clearValidation();
    const field = algorithm.form_schema && invalidField(algorithm.form_schema, parseTree(raw)!);
    if (field) {
      setError("Invalid parameter · " + field);
      onConfigChange?.({ raw, lastValidRaw, validated: false });
      return;
    }
    const controller = new AbortController();
    request.current = controller;
    setPending(true);
    try {
      const validation = await api<Validation>(
        token,
        `/algorithms/${encodeURIComponent(algorithm.name)}/validate`,
        { method: "POST", body: raw, signal: controller.signal },
      );
      if (!controller.signal.aborted) {
        if (!Array.isArray(validation.issues) || typeof validation.valid !== "boolean") {
          throw new Error("Configuration validation is unavailable.");
        }
        setResult(validation);
        onConfigChange?.({ raw, lastValidRaw, validated: validation.valid });
      }
    } catch (failure) {
      if (!controller.signal.aborted) setError((failure as Error).message);
    } finally {
      if (!controller.signal.aborted) setPending(false);
    }
  }

  return (
    <section className="editor" aria-labelledby="config-heading">
      <div className="section-heading">
        <h2 id="config-heading">{t("Algorithm configuration")}</h2>
        {algorithm.form_schema && (
          <div className="mode" aria-label={t("Editor mode")} role="group">
            <button type="button" aria-pressed={mode === "form"} disabled={invalid}
              onClick={() => setMode("form")}>{t("Form")}</button>
            <button type="button" aria-pressed={mode === "json"}
              onClick={() => setMode("json")}>JSON</button>
          </div>
        )}
      </div>
      {!algorithm.form_schema && <p className="muted">{t("This implementation has no form schema. Edit its configuration as JSON.")}</p>}
      {algorithm.name === "pu" && <p className="muted">{t("Class prior is required. Replace the example with your estimated positive fraction.")}</p>}
      {Boolean(algorithm.example.output) && <p className="muted">{t(algorithm.training?.requires_storage
        ? "Replace the example Bundle and checkpoint paths before running."
        : "Replace the example Bundle path before running.")}</p>}
      {mode === "form" && algorithm.form_schema ? (
        <div className="parameter-fields">
          <FormFields schema={algorithm.form_schema} raw={raw} node={parseTree(raw)} path={[]} advanced={false}
            modelStorage={platformAvailable && !invalid && <ModelStorage token={token} raw={raw} edit={editJson} />}
            change={(path, value) => editJson(applyEdits(raw, modify(raw, path, value, {})))} />
          {Object.values(algorithm.form_schema.properties ?? {}).some((field) => field.advanced) &&
            <details className="advanced-parameters">
              <summary>{t("Advanced parameters")}</summary>
              <FormFields schema={algorithm.form_schema} raw={raw} node={parseTree(raw)} path={[]} advanced
                change={(path, value) => editJson(applyEdits(raw, modify(raw, path, value, {})))} />
            </details>}
          <p className="muted">{t("Use JSON to view and edit the remaining fields.")}</p>
        </div>
      ) : (
        <label className="json-label">{t("Configuration JSON")}
          <textarea spellCheck={false} rows={14} value={raw}
            aria-invalid={invalid} onChange={(event) => editJson(event.target.value)} />
        </label>
      )}
      <div className="actions">
        {algorithm.training?.column_mapping && mappedInput?.features && <button type="button" disabled={invalid || pending}
          onClick={applyMappedColumns}>{t("Use mapped columns")}</button>}
        {invalid && <button type="button" onClick={() => editJson(lastValidRaw)}>{t("Restore last valid JSON")}</button>}
        <button type="button" className="primary"
          disabled={invalid || !!destinationIssue || pending || !algorithm.can_validate || !validationAvailable}
          onClick={() => void validate()}>{pending ? t("Validating…") : t("Validate configuration")}</button>
      </div>
      {problem && <p role="alert">{t(problem)}</p>}
      {destinationIssue && <p role="alert">{t(destinationIssue)}</p>}
      {(!algorithm.can_validate || !validationAvailable) && <p className="muted">{t("Configuration validation is unavailable.")}</p>}
      {error && <p role="alert">{t(error)}</p>}
      {result?.valid && <p role="status" className="success">{t("Configuration valid. Runtime environment unchecked.")}</p>}
      {result && !result.valid && (
        <ul role="alert">
          {result.issues.map(({ path, message }) => (
            <li key={JSON.stringify([path, message])}>
              {path.length > 0 && <><code>{path.join(".")}</code>{" "}</>}
              {t(message)}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
