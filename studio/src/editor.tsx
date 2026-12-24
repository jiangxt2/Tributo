import { useStudioText } from "./preferences";
import { applyEdits, findNodeAtLocation, modify, parseTree } from "jsonc-parser";
import type { Node } from "jsonc-parser";
import { useEffect, useId, useRef, useState } from "react";
import { api, isConfigObject } from "./api";
import type { AlgorithmDetail, FormSchema, Validation } from "./api";

export interface ConfigurationDraft {
  raw: string;
  lastValidRaw: string;
  validated?: boolean;
}

type ChangeField = (path: string[], value: string | number | undefined) => void;

function FormFields({ schema, raw, node, path, change, advanced }: {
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
          <FormFields schema={field} raw={raw} node={current} path={fieldPath} change={change} />
        </fieldset>
      );
    }
    if (field.type === "string" && (current === undefined || current.type === "string")) {
      const value = typeof current?.value === "string" ? current.value : "";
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

export function ConfigEditor({ algorithm, token, validationAvailable, draft, onConfigChange, mappedInput }: {
  algorithm: AlgorithmDetail;
  token: string;
  validationAvailable: boolean;
  draft?: ConfigurationDraft;
  onConfigChange?: (draft: ConfigurationDraft) => void;
  mappedInput?: { features: string; label: string; identity: string; treatment: string };
}) {
  const { t } = useStudioText();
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

  function applyMappedColumns() {
    if (!mappedInput || !isConfigObject(raw)) return;
    const tree = parseTree(raw);
    const data = tree && findNodeAtLocation(tree, ["data"]);
    if (data && data.type !== "object") {
      setError("Replace data with a JSON object before applying mapped columns.");
      return;
    }
    const values: Record<string, string | string[]> = {
      feature_columns: mappedInput.features.split(",").map((name) => name.trim()).filter(Boolean),
      ...(algorithm.name === "x_learner" ? {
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
      {algorithm.name === "xgboost" && <p className="muted">{t("Replace the example Bundle and checkpoint paths before running.")}</p>}
      {mode === "form" && algorithm.form_schema ? (
        <>
          <FormFields schema={algorithm.form_schema} raw={raw} node={parseTree(raw)} path={[]} advanced={false}
            change={(path, value) => editJson(applyEdits(raw, modify(raw, path, value, {})))} />
          {Object.values(algorithm.form_schema.properties ?? {}).some((field) => field.advanced) &&
            <details className="advanced-parameters">
              <summary>{t("Advanced parameters")}</summary>
              <FormFields schema={algorithm.form_schema} raw={raw} node={parseTree(raw)} path={[]} advanced
                change={(path, value) => editJson(applyEdits(raw, modify(raw, path, value, {})))} />
            </details>}
          <p className="muted">{t("Use JSON to view and edit the remaining fields.")}</p>
        </>
      ) : (
        <label className="json-label">{t("Configuration JSON")}
          <textarea spellCheck={false} rows={14} value={raw}
            aria-invalid={invalid} onChange={(event) => editJson(event.target.value)} />
        </label>
      )}
      <div className="actions">
        {mappedInput?.features && <button type="button" disabled={invalid || pending}
          onClick={applyMappedColumns}>{t("Use mapped columns")}</button>}
        {invalid && <button type="button" onClick={() => editJson(lastValidRaw)}>{t("Restore last valid JSON")}</button>}
        <button type="button" className="primary"
          disabled={invalid || pending || !algorithm.can_validate || !validationAvailable}
          onClick={() => void validate()}>{pending ? t("Validating…") : t("Validate configuration")}</button>
      </div>
      {invalid && <p role="alert">{t("Enter a valid JSON object to continue.")}</p>}
      {(!algorithm.can_validate || !validationAvailable) && <p className="muted">{t("Configuration validation is unavailable.")}</p>}
      {error && <p role="alert">{t(error)}</p>}
      {result?.valid && <p role="status" className="success">{t("Configuration valid. Runtime environment unchecked.")}</p>}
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
