import { parseTree } from "jsonc-parser";
import type { Node } from "jsonc-parser";

export type Json = null | boolean | number | string | Json[] | JsonObject;
export type JsonObject = { [key: string]: Json };

export interface FormSchema {
  type?: string;
  title?: string;
  description?: string;
  properties?: Record<string, FormSchema>;
  suggestions?: string[];
  choices?: string[];
  minimum?: number;
  maximum?: number;
  advanced?: boolean;
}

export interface TrainingSpec {
  roles: { name: string; required: boolean }[];
  labeled: boolean;
  column_mapping: "data" | "treatment" | "feature_count" | "input_features" | null;
  requires_storage: boolean;
  min_workers: number;
  max_workers: number;
  min_cpus: number;
}

export interface Algorithm {
  missing_dependencies?: string[] | null;
  training?: TrainingSpec | null;
  execution_profiles?: string[];
  name: string;
  registered: boolean;
  implementations: string[];
  input_views: string[];
  problem_types: string[];
  model_family: string | null;
  capabilities: string[];
  stability: string;
  supported: boolean;
  validated_profiles: string[];
  limitations: string[];
}

export interface AlgorithmDetail extends Algorithm {
  fit_implementation: string | null;
  input_roles: { name: string; required: boolean }[] | null;
  can_validate: boolean;
  form_schema: FormSchema | null;
  example: JsonObject;
}

export interface Capabilities {
  model_serving?: boolean;
  batch_prediction?: boolean;
  demo_charts?: boolean;
  local_examples?: boolean;
  catalog: boolean;
  config_validation: boolean;
  submit: boolean;
  runtime: "unchecked";
  platform_metadata?: boolean;
  task_monitoring?: boolean;
  workspace_scope?: string;
  managed_source_types?: string[];
  preferences_storage?: "project" | "browser";
}

export interface Validation {
  valid: boolean;
  issues: { path: (string | number)[]; message: string }[];
}

export async function api<T>(token: string, path: string, options: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      cache: "no-store",
    });
  } catch {
    throw new Error("Studio could not reach the Server. Try again.");
  }
  if (response.status === 401) throw new Error("The access token was rejected.");
  if (!response.ok) {
    const failure: { detail?: unknown; path?: string } = await response.json().catch(() => ({}));
    if (failure.path) throw new Error("Invalid parameter · " + failure.path);
    throw new Error(typeof failure.detail === "string" ? failure.detail : "The Server could not complete this request.");
  }
  return response.json() as Promise<T>;
}

function duplicateKey(node: Node, path: string[]): string | undefined {
  const seen = new Set<string>();
  for (const [index, child] of (node.children ?? []).entries()) {
    const property = child.type === "property";
    const key = property ? String(child.children![0].value) : String(index);
    if (seen.has(key)) return [...path, key].join(".");
    seen.add(key);
    const nested = duplicateKey(property ? child.children![1] : child, [...path, key]);
    if (nested !== undefined) return nested;
  }
}

export function jsonProblem(raw: string): string | undefined {
  try {
    const value = JSON.parse(raw);
    if (value !== null && typeof value === "object" && !Array.isArray(value)) {
      const key = duplicateKey(parseTree(raw)!, []);
      return key === undefined ? undefined : "Duplicate key · " + key;
    }
  } catch {
    // The draft is kept intact so the user can finish editing it.
  }
  return "Enter a valid JSON object to continue.";
}

// The algorithm contract alone does not check the Studio storage destination.
export function modelDestinationIssue(location: unknown): string | undefined {
  if (typeof location !== "string" || !/^s3:/i.test(location.trim())) return;
  const match = /^s3:\/\/[a-zA-Z0-9][a-zA-Z0-9.-]{1,62}\/([^@?#]+)$/.exec(location);
  if (!match || !match[1].replaceAll("/", "").trim() ||
      match[1].split("/").some((part) => part.replace(/%2e/gi, ".") === "..")) {
    return "Use an absolute model directory or s3://bucket/prefix.";
  }
}

export function isConfigObject(raw: string): boolean {
  return jsonProblem(raw) === undefined;
}

// The native parser checks shape only. Keep the original numeric tokens.
export function jsonWithObject(fields: JsonObject, key: string, raw: string): string {
  return jsonWithObjects(fields, { [key]: raw });
}

export function jsonWithObjects(fields: JsonObject, objects: Record<string, string>): string {
  const entries = [
    ...Object.entries(fields).map(([key, value]) => `${JSON.stringify(key)}:${JSON.stringify(value)}`),
    ...Object.entries(objects).map(([key, raw]) => `${JSON.stringify(key)}:${raw}`),
  ];
  return `{${entries.join(",")}}`;
}
