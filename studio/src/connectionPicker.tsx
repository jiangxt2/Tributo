import { useConnections } from "./connections";
import { useStudioText } from "./preferences";

export type Choice = {
  revision: string;
  managed?: boolean;
  resource: string;
  format?: string;
  snapshot_id?: string;
}

export function ConnectionPicker({ token, value, change }: {
  token: string; value?: Choice; change: (value?: Choice) => void;
}) {
  const { t } = useStudioText();
  const { data, error } = useConnections(0, token);
  const items = data?.items ?? [];
  const selected = items.find((item) => item.revision === value?.revision);
  const kind = selected?.settings.kind;
  const file = kind && ["s3", "local", "hdfs"].includes(kind);
  if (error) return <p role="alert">{t(error)}</p>;
  if (!items.length && !value) return null;
  return <>
    <label>{t("Connection")}
      <select value={value?.revision ?? ""} onChange={(event) => {
        const item = items.find((entry) => entry.revision === event.target.value);
        change(item ? { revision: item.revision, managed: Boolean(item.managed), resource: "" } : undefined);
      }}>
        <option value="">{t("Manual input")}</option>
        {value && !selected && <option value={value.revision}>{t("Previous revision")}</option>}
        {items.map((item) => <option key={item.revision} value={item.revision}>
          {item.name} · {item.settings.kind}
        </option>)}
      </select>
    </label>
    {value && <>
      {selected && <code className="muted">{selected.location}</code>}
      {file && <label>{t("File format")}<select value={value.format ?? "parquet"}
        onChange={(e) => change({ ...value, format: e.target.value })}>
        <option value="parquet">Parquet</option><option value="csv">CSV</option>
      </select></label>}
      <label>{t(file ? "Relative file path" : "Table")}
        <input required value={value.resource ?? ""} placeholder={file ? "events/part-01.parquet" : "events"}
          onChange={(e) => change({ ...value, resource: e.target.value })} />
      </label>
      {kind === "iceberg" && <label>{t("Snapshot ID")} · {t("optional")}
        <input inputMode="numeric" value={value.snapshot_id ?? ""}
          onChange={(e) => change({ ...value, snapshot_id: e.target.value || undefined })} />
      </label>}
    </>}
  </>;
}
