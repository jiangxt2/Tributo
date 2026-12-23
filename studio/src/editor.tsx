import { applyEdits, modify, parseTree } from "jsonc-parser";
import type { Node } from "jsonc-parser";
import { useEffect, useRef, useState } from "react";
import { api, isConfigObject } from "./api";
import type { AlgorithmDetail, FormSchema, Validation } from "./api";

export interface ConfigurationDraft {
  raw: string;
  lastValidRaw: string;
}

type ChangeField = (path: string[], value: string | number | undefined) => void;

function FormFields({ schema, raw, node, path, change }: {
  schema: FormSchema;
  raw: string;
  node: Node | undefined;
  path: string[];
  change: ChangeField;
}) {
  return Object.entries(schema.properties ?? {}).map(([key, field]) => {
    const properties = node?.children?.filter((property) => property.children?.[0]?.value === key) ?? [];
    if (properties.length > 1) return null;
    const current = properties[0]?.children?.[1];
    const fieldPath = [...path, key];
    const label = field.title ?? key;
    if (field.type === "object" && (current === undefined || current.type === "object")) {
      return (
        <fieldset key={key}>
          <legend>{label}</legend>
          <FormFields schema={field} raw={raw} node={current} path={fieldPath} change={change} />
        </fieldset>
      );
    }
    if (field.type === "string" && (current === undefined || current.type === "string")) {
      const value = typeof current?.value === "string" ? current.value : "";
      return (
        <label key={key}>{label}
          <input value={value} onChange={(event) => change(fieldPath, event.target.value)} />
        </label>
      );
    }
    if (["integer", "number"].includes(field.type ?? "") &&
        (current === undefined || current.type === "number")) {
      return (
        <label key={key}>{label}
          <input type="number" step={field.type === "integer" ? 1 : "any"}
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

export function ConfigEditor({ algorithm, token, validationAvailable, draft, onConfigChange }: {
  algorithm: AlgorithmDetail;
  token: string;
  validationAvailable: boolean;
  draft?: ConfigurationDraft;
  onConfigChange?: (draft: ConfigurationDraft) => void;
}) {
  const [mode, setMode] = useState<"form" | "json">(algorithm.form_schema && (!draft || isConfigObject(draft.raw)) ? "form" : "json");
  const [raw, setRaw] = useState(() => draft?.raw ?? JSON.stringify(algorithm.example, null, 2));
  const [lastValidRaw, setLastValidRaw] = useState(draft?.lastValidRaw ?? raw);
  const [result, setResult] = useState<Validation>();
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const request = useRef<AbortController | null>(null);
  const invalid = mode === "json" && !isConfigObject(raw);

  useEffect(() => () => request.current?.abort(), []);

  function clearValidation() {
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

  async function validate() {
    clearValidation();
    const controller = new AbortController();
    request.current = controller;
    setPending(true);
    try {
      const validation = await api<Validation>(
        token,
        `/algorithms/${encodeURIComponent(algorithm.name)}/validate`,
        { method: "POST", body: raw, signal: controller.signal },
      );
      if (!controller.signal.aborted) setResult(validation);
    } catch (failure) {
      if (!controller.signal.aborted) setError((failure as Error).message);
    } finally {
      if (!controller.signal.aborted) setPending(false);
    }
  }

  return (
    <section className="editor" aria-labelledby="config-heading">
      <div className="section-heading">
        <h2 id="config-heading">Algorithm configuration</h2>
        {algorithm.form_schema && (
          <div className="mode" aria-label="Editor mode" role="group">
            <button type="button" aria-pressed={mode === "form"} disabled={invalid}
              onClick={() => setMode("form")}>Form</button>
            <button type="button" aria-pressed={mode === "json"}
              onClick={() => setMode("json")}>JSON</button>
          </div>
        )}
      </div>
      {!algorithm.form_schema && <p className="muted">This implementation has no form schema. Edit its configuration as JSON.</p>}
      {algorithm.name === "xgboost" && (
        <p className="muted"><code>output.bundle_uri</code> and <code>ray.storage_path</code> in JSON are validation examples.</p>
      )}
      {mode === "form" && algorithm.form_schema ? (
        <>
          <FormFields schema={algorithm.form_schema} raw={raw} node={parseTree(raw)} path={[]}
            change={(path, value) => editJson(applyEdits(raw, modify(raw, path, value, {})))} />
          <p className="muted">Use JSON to view and edit the remaining fields.</p>
        </>
      ) : (
        <label className="json-label">Configuration JSON
          <textarea spellCheck={false} rows={14} value={raw}
            aria-invalid={invalid} onChange={(event) => editJson(event.target.value)} />
        </label>
      )}
      <div className="actions">
        {invalid && <button type="button" onClick={() => editJson(lastValidRaw)}>Restore last valid JSON</button>}
        <button type="button" className="primary"
          disabled={invalid || pending || !algorithm.can_validate || !validationAvailable}
          onClick={() => void validate()}>{pending ? "Validating…" : "Validate configuration"}</button>
      </div>
      {invalid && <p role="alert">Enter a valid JSON object to continue.</p>}
      {(!algorithm.can_validate || !validationAvailable) && <p className="muted">Configuration validation is unavailable.</p>}
      {error && <p role="alert">{error}</p>}
      {result?.valid && <p role="status" className="success">Configuration valid. Runtime environment unchecked.</p>}
      {result && !result.valid && (
        <ul role="alert">
          {result.issues.map(({ path, message }) => (
            <li key={JSON.stringify([path, message])}>
              {path.length > 0 && <><code>{path.join(".")}</code>{" "}</>}
              {message}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
