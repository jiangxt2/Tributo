import { useState } from "react";
import { api } from "./api";
import { useStudioText } from "./preferences";

export type Split = { source: string; role: string; revisions: Record<string, string>; rows: number; spec: {seed: number} };

export function SplitPanel({ token, revision, split, open }: {
  token: string; revision: string; split?: Split; open: (id: string) => void;
}) {
  const { t } = useStudioText();
  const [spec, set] = useState({ train: 70, validation: 10, test: 20, seed: 42 });
  const [busy, pending] = useState(false);
  const [error, fail] = useState("");
  if (split) return <section className="ds-stats">
    <strong>{t(split.role)} · {split.rows.toLocaleString()} {t("rows")} · {t("Seed")} {split.spec.seed}</strong>
    {Object.entries(split.revisions).map(([role, id]) =>
      <button key={id} disabled={id === revision} onClick={() => open(id)}>{t(role)}</button>)}
    <button onClick={() => open(split.source)}>{t("Source")}</button>
  </section>;
  const valid = spec.train > 0 && spec.validation >= 0 && spec.test > 0 &&
    spec.train + spec.validation + spec.test === 100 && spec.seed >= 0 && spec.seed <= 2147483647 &&
    Object.values(spec).every(Number.isInteger);
  async function prepare() {
    pending(true);
    fail("");
    try {
      const result = await api<Pick<Split, "revisions">>(token, "/platform/dataset-library/" + revision + "/split",
        { method: "POST", body: JSON.stringify(spec) });
      open(result.revisions.train);
    } catch (e) { fail((e as Error).message); } finally { pending(false); }
  }
  return <details>
    <summary>{t("Split dataset")}</summary>
    <p>{t("Save independent Parquet inputs. Percentages are targets. Only training rows fit preprocessing.")}</p>
    <div className="ds-stats">
      {(["train", "validation", "test", "seed"] as const).map(key =>
        <label key={key}>{key === "seed" ? t("Seed") : t(key) + " %"}
          <input type="number" min={0} max={key === "seed" ? 2147483647 : 100}
            value={spec[key]} onChange={e => set({ ...spec, [key]: e.currentTarget.valueAsNumber })} />
        </label>)}
    </div>
    {!valid && <p role="alert">{t("Use whole percentages totaling 100 with nonempty train and test sets.")}</p>}
    <button disabled={!valid || busy} onClick={() => void prepare()}>{t(busy ? "Preparing inputs…" : "Save splits")}</button>
    {error && <p role="alert">{t(error)}</p>}
  </details>;
}

export function ExportTools({ token, kind, run, attempt, columns, extra = [] }: {
  token: string; kind: "runs" | "predictions"; run: string; attempt: string; columns?: string[]; extra?: string[];
}) {
  const { t } = useStudioText();
  const [selected, select] = useState(columns ?? []);
  const [busy, pending] = useState(false);
  const [error, fail] = useState("");
  const base = "/api/platform/" + kind + "/" + encodeURIComponent(run) + "/attempts/" + encodeURIComponent(attempt);
  async function download(format: string) {
    const query = new URLSearchParams({ format });
    selected.forEach(key => query.append("column", key));
    const url = base + (format === "json" ? "/configuration.json" : "/export?" + query);
    const anchor = document.createElement("a");
    anchor.download = kind + "-" + attempt + "." + format;
    pending(true); fail("");
    try {
      const picker = (window as Window & {showSaveFilePicker?: (options: {suggestedName:string}) =>
        Promise<{createWritable: () => Promise<WritableStream<Uint8Array>>}>}).showSaveFilePicker;
      if (!token && format !== "json" && !picker) {
        anchor.href = url;
        anchor.click();
        return;
      }
      const file = format !== "json" && picker ? await picker({ suggestedName: anchor.download }) : undefined;
      const response = await fetch(url, { headers: token ? { Authorization: "Bearer " + token } : {}, cache: "no-store" });
      if (!response.ok) throw new Error((await response.json()).detail);
      if (file && response.body) {
        await response.body.pipeTo(await file.createWritable());
      } else {
        if (format !== "json" && response.body) {
          const reader = response.body.getReader();
          const chunks: ArrayBuffer[] = [];
          let size = 0;
          while (true) {
            const {done, value} = await reader.read();
            if (done) break;
            if ((size += value.byteLength) > 32 * 1024 * 1024) {
              await reader.cancel();
              throw new Error(t("For large results use a browser with streaming file downloads."));
            }
            chunks.push(value.slice().buffer);
          }
          anchor.href = URL.createObjectURL(new Blob(chunks));
        } else {
          anchor.href = URL.createObjectURL(await response.blob());
        }
        const objectURL = anchor.href;
        try { anchor.click(); }
        finally { setTimeout(() => URL.revokeObjectURL(objectURL), 30000); }
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError") fail((e as Error).message);
    } finally { pending(false); }
  }
  return <details>
    <summary>{t("Export")}</summary>
    <button disabled={busy} onClick={() => void download("json")}>{t("Configuration JSON")}</button>
    <code>tributo {kind === "runs" ? "algo run" : "infer"} --master local --config {kind}-{attempt}.json</code>
    {columns && <>
      <p>{t("Choose exported columns. Check identifiers before sharing.")}</p>
      <div className="ds-stats">{[...columns, ...extra].map(col =>
        <label key={col}><input type="checkbox" checked={selected.includes(col)}
          onChange={e => select(e.target.checked ? [...selected, col] : selected.filter(c => c !== col))} />{col}</label>)}</div>
      {["csv","parquet"].map(f => <button key={f} disabled={busy || !selected.length} onClick={() => void download(f)}>{f.toUpperCase()}</button>)}
    </>}
    {error && <p role="alert">{t(error)}</p>}
  </details>;
}
