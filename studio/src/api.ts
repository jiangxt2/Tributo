export type Json = null | boolean | number | string | Json[] | JsonObject;
export type JsonObject = { [key: string]: Json };

export interface FormSchema {
  type?: string;
  title?: string;
  description?: string;
  properties?: Record<string, FormSchema>;
  suggestions?: string[];
  minimum?: number;
  maximum?: number;
  advanced?: boolean;
}

export interface Algorithm {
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
  batch_prediction?: boolean;
  catalog: boolean;
  config_validation: boolean;
  submit: boolean;
  runtime: "unchecked";
  platform_metadata?: boolean;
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
    const failure: { detail?: unknown } = await response.json().catch(() => ({}));
    throw new Error(typeof failure.detail === "string" ? failure.detail : "The Server could not complete this request.");
  }
  return response.json() as Promise<T>;
}

export function isConfigObject(raw: string): boolean {
  try {
    const value: unknown = JSON.parse(raw);
    return value !== null && typeof value === "object" && !Array.isArray(value);
  } catch {
    return false;
  }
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
