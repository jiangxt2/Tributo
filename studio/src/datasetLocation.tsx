import { useEffect, useState } from "react";
import { api } from "./api";
import { useStudioText } from "./preferences";

export function DatasetLocation({ value, compact = false }: { value?: string | null; compact?: boolean }) {
  const { t } = useStudioText();
  const [feedback, setFeedback] = useState("");
  useEffect(() => {
    if (!feedback) return;
    const timer = window.setTimeout(() => setFeedback(""), 2000);
    return () => window.clearTimeout(timer);
  }, [feedback]);

  if (!value) return <span className="muted">{t("Unavailable")}</span>;
  const location = value;
  async function copy() {
    try {
      await navigator.clipboard.writeText(location);
      setFeedback("Copied");
    } catch {
      setFeedback("Copy failed");
    }
  }

  // Let the leading span shrink first, preserving the file or table name.
  const tail = Math.min(23, Math.floor(location.length * 0.45));
  const split = location.length - tail;
  return (
    <span className="dataset-location">
      <code title={location} className={compact ? "ds-short-path" : undefined}>
        {compact ? (
          <>
            <span>{location.slice(0, split)}</span>
            <span>
              <bdi dir="ltr">{location.slice(split)}</bdi>
            </span>
          </>
        ) : (
          location
        )}
      </code>
      <button
        type="button"
        aria-label={t("Copy location") + " · " + location}
        title={t("Copy location")}
        onClick={copy}
      >
        <svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5">
          <rect x="7" y="7" width="10" height="10" rx="2" />
          <path d="M4.5 13H4a1.5 1.5 0 0 1-1.5-1.5V4A1.5 1.5 0 0 1 4 2.5h7.5A1.5 1.5 0 0 1 13 4v.5" />
        </svg>
      </button>
      {feedback && <span role="status">{t(feedback)}</span>}
    </span>
  );
}

type IcebergMetadata = { storage_location: string | null; snapshot: string | null };

export function IcebergLocations({
  token,
  revision,
  catalog,
  pinned,
}: {
  token: string;
  revision: string;
  catalog?: string | null;
  pinned?: string;
}) {
  const { t } = useStudioText();
  const [info, setInfo] = useState<IcebergMetadata>();
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    api<IcebergMetadata>(token, "/platform/dataset-library/" + encodeURIComponent(revision) + "/iceberg", {
      signal: controller.signal,
    })
      .then((result) => {
        if (!controller.signal.aborted) setInfo(result);
      })
      .catch(() => {
        if (!controller.signal.aborted) setError("Unable to load Iceberg table metadata.");
      });
    return () => controller.abort();
  }, [token, revision]);
  const loading = !info && !error;
  return (
    <>
      <dt>{t("Catalog URI")}</dt>
      <dd>
        <DatasetLocation value={catalog} />
      </dd>
      <dt>{t("Storage location")}</dt>
      <dd>
        {loading ? t("Loading…") : <DatasetLocation value={info?.storage_location} />}
        {error && <span role="alert">{t(error)}</span>}
      </dd>
      <dt>{t("Snapshot ID")}</dt>
      <dd>
        <code>{pinned ?? info?.snapshot ?? t(loading ? "Loading…" : error ? "Unavailable" : "None")}</code>
        {" · "}
        {t(pinned ? "Pinned snapshot" : "Live reference")}
      </dd>
    </>
  );
}
