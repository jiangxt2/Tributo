import { createContext, useContext, useEffect, useState } from "react";
import type { Capabilities } from "./api";

const paths = {
  overview: "overview", algorithms: "algorithms", data: "data", runs: "train",
  "new-run": "train/new", models: "models", predictions: "inference",
};
export type Workspace = keyof typeof paths;
const fields = ["algorithm", "tab", "attempt", "run", "model", "draft", "dataset", "section", "connection", "evaluation"] as const;
type Params = Partial<Record<typeof fields[number], string>>;
export type Route = { page: Workspace; params: Params };
export function readRoute(capabilities: Capabilities): Route {
  const { pathname, search, hash } = window.location;
  // Older bookmarks put both the page and the query inside the fragment.
  const [path, queryString] = hash.startsWith("#/")
    ? hash.slice(2).split("?")
    : [pathname.slice(1), search];
  const page = (Object.keys(paths) as Workspace[]).find((key) => paths[key] === path || (key === "predictions" && path === "inference/new"));
  const fallback = capabilities.platform_metadata ? "overview" : "algorithms";
  if (!page || (!capabilities.platform_metadata && page !== "algorithms") ||
      ((page === "runs" || page === "new-run") && !capabilities.submit) ||
      (page === "predictions" && !capabilities.batch_prediction)) return { page: fallback, params: {} };
  const query = new URLSearchParams(queryString);
  const params: Params = {};
  for (const key of fields) {
    const value = query.get(key);
    if (value && /^[a-zA-Z0-9_.-]{1,128}$/.test(value)) params[key] = value;
  }
  if (path === "inference/new") params.section = "new";
  if (params.draft) {
    const training = page === "new-run" && (params.draft === "example." + params.algorithm ||
      (params.algorithm === "x_learner" && params.draft === "example.x_learner.covertype") ||
      /^(saved|copy)\.[a-f0-9-]{36}$/.test(params.draft));
    const prediction = path === "inference/new" && /^copy\.[a-f0-9-]{36}$/.test(params.draft);
    if (!training && !prediction) delete params.draft;
  }
  return { page, params };
}

export function routeUrl({ page, params }: Route) {
  const search = new URLSearchParams();
  const create = page === "predictions" && !params.run && (params.section === "new" || params.model || params.dataset);
  for (const key of fields) if (params[key] && !(create && key === "section")) search.set(key, params[key]!);
  return "/" + (create ? "inference/new" : paths[page]) + (search.size ? "?" + search : "");
}

export const WorkspaceState = createContext<{
  scope?: string; route: Route; navigate: (page: Workspace, params?: Params, replace?: boolean) => void;
} | null>(null);

export function useRouteField<T extends string>(key: keyof Params, initial: T, values?: readonly T[]): [T, (next: T) => void] {
  const context = useContext(WorkspaceState);
  const [local, setLocal] = useState(initial);
  if (!context) return [local, setLocal];
  const { route, navigate } = context;
  const value = route.params[key] as T | undefined;
  return [value && (!values || values.includes(value)) ? value : initial,
    (next) => navigate(route.page, { ...route.params, [key]: next })];
}

// Scope only to this project and tab. Never include credentials or raw configuration in a URL.
const prefix = (scope: string) => "tributo.studio." + scope + ".";
export function readTab<T>(scope: string | undefined, key: string, fallback: T): T {
  if (!scope) return fallback;
  try {
    const raw = sessionStorage.getItem(prefix(scope) + key);
    if (raw === null) return fallback;
    const value = JSON.parse(raw);
    if (!safeDraft(value)) return fallback;
    if (fallback !== undefined && (typeof value !== typeof fallback || value === null ||
        Array.isArray(value) !== Array.isArray(fallback))) return fallback;
    return value;
  } catch { return fallback; }
}

const credential = /(?:password|passwd|secret(?:[._-]?key)?|access[._-]?key(?:[._-]?id)?|credentials?|token|authorization|signature|api[._-]?key|private[._-]?key)["']?\s*[:=]|:\/\/[^\s/]+@|\bBearer\s+\S+/i;
export function safeDraft(value: unknown): boolean {
  if (typeof value === "string") {
    if (credential.test(value)) return false;
    if (/^\s*[\[{]/.test(value)) {
      try { return safeDraft(JSON.parse(value)); } catch { return false; }
    }
  }
  if (value && typeof value === "object") {
    return Object.entries(value).every(([key, item]) => !credential.test(key + ":") && safeDraft(item));
  }
  return true;
}

export function writeTab(scope: string | undefined, key: string, value: unknown) {
  if (!scope) return;
  try {
    const full = prefix(scope) + key;
    if (value === undefined || !safeDraft(value)) sessionStorage.removeItem(full);
    else sessionStorage.setItem(full, JSON.stringify(value));
  } catch { /* Private browsing and full storage still allow in-memory editing. */ }
}

export function clearTab(scope?: string) {
  if (!scope) return;
  try {
    for (const key of Object.keys(sessionStorage)) if (key.startsWith(prefix(scope))) sessionStorage.removeItem(key);
  } catch { /* Storage may be unavailable. */ }
}

export function useTabState<T>(name: string, initial: T) {
  const scope = useContext(WorkspaceState)?.scope;
  const [value, set] = useState<T>(() => readTab(scope, name, initial));
  useEffect(() => { writeTab(scope, name, value); }, [scope, name, value]);
  return [value, set] as const;
}

export async function submissionKey(scope: string | undefined, payload: string, requests: Map<string,string>) {
  let slot = "";
  if (scope && crypto.subtle) {
    const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(payload));
    slot = "pending." + Array.from(new Uint8Array(hash), (n) => n.toString(16).padStart(2, "0")).join("");
  }
  const saved = requests.get(payload) ?? (slot && readTab(scope, slot, ""));
  return { slot, key: saved || crypto.randomUUID(), pending: !!saved };
}
