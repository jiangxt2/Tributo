import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { AlgorithmDetail, FormSchema, Json, JsonObject, Validation } from "./api";

function isObject(value: Json | undefined): value is JsonObject {
  return value != null && typeof value === "object" && !Array.isArray(value);
}

function parseConfig(raw: string): JsonObject | null {
  try {
    const value = JSON.parse(raw) as Json;
    return isObject(value) ? value : null;
  } catch {
    return null;
  }
}

function formatConfig(value: JsonObject): string {
  return JSON.stringify(value, null, 2);
}

function FormFields({ schema, value, change }: {
  schema: FormSchema;
  value: JsonObject;
  change: (value: JsonObject) => void;
}) {
  return Object.entries(schema.properties ?? {}).map(([key, field]) => {
    const current = Object.hasOwn(value, key) ? value[key] : undefined;
    const label = field.title ?? key;
    const update = (next: Json | undefined) => {
      const result = { ...value, [key]: next };
      if (next === undefined) delete result[key];
      change(result as JsonObject);
    };
    if (field.type === "object" && (current === undefined || isObject(current))) {
      return (
        <fieldset key={key}>
          <legend>{label}</legend>
          <FormFields schema={field} value={current ?? {}} change={update} />
        </fieldset>
      );
    }
    if (field.type === "string" && (current === undefined || typeof current === "string")) {
      return (
        <label key={key}>{label}
          <input value={current ?? ""} onChange={(event) => update(event.target.value)} />
        </label>
      );
    }
    if (["integer", "number"].includes(field.type ?? "") &&
        (current === undefined || typeof current === "number")) {
      return (
        <label key={key}>{label}
          <input type="number" step={field.type === "integer" ? 1 : "any"}
            value={current ?? ""}
            onChange={(event) => {
              const next = event.target.valueAsNumber;
              update(Number.isFinite(next) ? next : undefined);
            }} />
        </label>
      );
    }
    return null;
  });
}

export function ConfigEditor({ algorithm, token, validationAvailable }: {
  algorithm: AlgorithmDetail;
  token: string;
  validationAvailable: boolean;
}) {
  const [mode, setMode] = useState<"form" | "json">(algorithm.form_schema ? "form" : "json");
  const [config, setConfig] = useState(algorithm.example);
  const [raw, setRaw] = useState(() => formatConfig(algorithm.example));
  const [result, setResult] = useState<Validation>();
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const request = useRef<AbortController | null>(null);
  const invalid = mode === "json" && parseConfig(raw) === null;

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
    const parsed = parseConfig(next);
    if (parsed !== null) setConfig(parsed);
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
          <FormFields schema={algorithm.form_schema} value={config} change={(next) => {
            clearValidation();
            setConfig(next);
            setRaw(formatConfig(next));
          }} />
          <p className="muted">Use JSON to view and edit the remaining fields.</p>
        </>
      ) : (
        <label className="json-label">Configuration JSON
          <textarea spellCheck={false} rows={14} value={raw}
            aria-invalid={invalid} onChange={(event) => editJson(event.target.value)} />
        </label>
      )}
      <div className="actions">
        {invalid && <button type="button" onClick={() => editJson(formatConfig(config))}>Restore last valid JSON</button>}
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
