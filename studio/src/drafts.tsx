import { useEffect, useState } from "react";
import { api } from "./api";
import { useStudioText } from "./preferences";
import { safeDraft } from "./workspaceState";

type Kind = "training" | "prediction";
interface Summary { id: string; revision: string; name: string; updated_at: string }
export interface SavedDraft<T> extends Summary { content: T }

export async function saveDraft(token: string, kind: Kind, name: string, content: object, id?: string) {
  if (!safeDraft(content)) throw new Error("Use valid JSON and remove credentials before saving.");
  return api<{ id: string; revision: string }>(token, "/platform/drafts" + (id ? "?entity=" + encodeURIComponent(id) : ""),
    { method: "POST", body: JSON.stringify({ kind, name, content }) });
}

export function DraftPicker<T>({ token, kind, restore, generation = 0 }: {
  token: string; kind: Kind; restore: (draft: SavedDraft<T>) => void; generation?: number;
}) {
  const { t, locale } = useStudioText();
  const [items, setItems] = useState<Summary[]>([]);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    api<Summary[]>(token, "/platform/drafts?kind=" + kind, { signal: controller.signal })
      .then((list) => { if (!controller.signal.aborted) setItems(list); })
      .catch((err: Error) => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [token, kind, generation]);
  async function load() {
    setError("");
    try {
      const result = await api<SavedDraft<T>>(token, "/platform/drafts/" + encodeURIComponent(revision) + "?kind=" + kind);
      restore(result);
      setRevision("");
    } catch (err) { setError((err as Error).message); }
  }
  if (!items.length && !error) return null;
  return <div className="actions draft-picker">
    <select aria-label={t("Saved drafts")} value={revision} onChange={(event) => setRevision(event.target.value)}>
      <option value="">{t("Saved drafts")}</option>
      {items.map((item) => <option key={item.revision} value={item.revision}>
        {item.name} · {new Date(item.updated_at).toLocaleString(locale)} · {item.id.slice(0, 6)}
      </option>)}
    </select>
    <button type="button" disabled={!revision} onClick={() => void load()}>{t("Resume draft")}</button>
    {error && <p role="alert">{t(error)}</p>}
  </div>;
}
