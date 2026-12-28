import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { Studio } from "./main";
import { clearTab, readTab, safeDraft, submissionKey, writeTab } from "./workspaceState";

const caps = { workspace_scope: "test", catalog: true, submit: true, platform_metadata: true, batch_prediction: true };
const algo = { name: "xgboost", registered: true, capabilities: [], limitations: [], validated_profiles: [],
  problem_types: [], input_views: [], example: { output: { bundle_uri: "/tmp/example" } },
  training: { roles: [{ name: "train", required: true }], min_workers: 1, max_workers: 3, min_cpus: 1, labeled: true } };
const datasets = [{ id: "d", revision: "disk", name: "Disk", location: "/workspace", settings: { kind: "local" },
  last_check: { passed: true, checked_at: "2026-12-20T12:00:00Z" } }];
function backend() {
  const fetch = vi.fn(async (url: string, options?: RequestInit) => {
    if (url.endsWith("/session")) return Response.json({ local_preview: true });
    if (url.endsWith("/capabilities")) return Response.json(caps);
    if (url.endsWith("/algorithms")) return Response.json([algo]);
    if (url.endsWith("/algorithms/xgboost")) return Response.json(algo);
    if (url.endsWith("/connections?include_datasets=true")) return Response.json({ items: datasets, manual: true, targets: [] });
    if (url.endsWith("/profiles")) return Response.json([{ revision: "r1", kind: "local", name: "CPU" }]);
    if (url.endsWith("/models")) return Response.json({ aliases: {}, versions: [{ id: "version-1", algorithm: "xgboost", batch_supported: true }] });
    if (url.endsWith("/runs/a")) return Response.json({ attempts: [
      { id: "attempt-a", state: "succeeded", number: 1, stages: [] },
    ] });
    if (url.endsWith("/runs/a/draft?attempt_id=attempt-a")) return Response.json({
      algorithm: "xgboost", configuration_json: '{"model":{"max_depth":4}}', workers: 1, cpus_per_worker: 1,
      profile_revision: "r1", roles: {}, sdk_inputs_json: "{}", example: true, tune: true, grid: ["model.max_depth",[2,3,4]],
    });
    if (url.endsWith("/runs")) return Response.json([{ id: "a", state: "succeeded", algorithm: "xgboost", created_at: "2026-12-20T12:00:00Z" }]);
    if (url.endsWith("/logs")) return Response.json({ log_level: "INFO", lines: ["INFO Epoch 1"] });
    if (url.endsWith("/overview") || url.includes("/overview?")) return Response.json([]);
    if (options?.method === "POST") throw new Error("Unexpected write");
    return Response.json([]);
  });
  vi.stubGlobal("fetch", fetch);
  return fetch;
}
afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
  window.sessionStorage.clear();
  vi.unstubAllGlobals();
});

test("converts legacy algorithm bookmarks without adding a history entry", async () => {
  backend();
  window.history.replaceState(null, "", "/#/algorithms?algorithm=xgboost");
  const length = history.length;
  render(<Studio />);
  await screen.findByRole("link", { name: "Algorithms", current: "page" });
  expect(location.pathname + location.search).toBe("/algorithms?algorithm=xgboost");
  expect(location.hash).toBe("");
  expect(history.length).toBe(length);
});

test("workspace links leave modified clicks to the browser and restore the last route on plain clicks", async () => {
  backend();
  window.history.replaceState(null, "", "/train?run=a&tab=Logs");
  render(<Studio />);
  const data = await screen.findByRole("link", { name: "Data" });
  expect(data.getAttribute("href")).toBe("/data");
  const initial = location.pathname + location.search;
  expect(initial).toBe("/train?tab=Logs&run=a");
  for (const options of [{ metaKey: true }, { ctrlKey: true }, { shiftKey: true }, { altKey: true }, { button: 1 }]) {
    // Observe React's decision, then suppress jsdom's own navigation.
    let cancelled: boolean | undefined;
    document.addEventListener("click", event => {
      cancelled = event.defaultPrevented;
      event.preventDefault();
    }, { once: true });
    fireEvent.click(data, options);
    expect(cancelled).toBe(false);
    expect(location.pathname + location.search).toBe(initial);
  }
  expect(fireEvent.click(data)).toBe(false);
  await screen.findByText("Passed");
  const train = screen.getByRole("link", { name: "Train" });
  const href = train.getAttribute("href");
  expect(href).toBe(initial);
  fireEvent.click(train);
  expect(location.pathname + location.search).toBe(href);
  window.history.back();
  await screen.findByRole("link", { name: "Data", current: "page" });
  window.history.forward();
  await screen.findByRole("link", { name: "Train", current: "page" });
  expect(location.pathname + location.search).toBe(href);
});

test("reload restores Data filters and recorded check time without running a check", async () => {
  const fetch = backend();
  const first = render(<Studio />);
  fireEvent.click(await screen.findByRole("link", { name: "Data" }));
  await screen.findByText("Passed");
  fireEvent.change(screen.getByLabelText("Search connections"), { target: { value: "Disk" } });
  expect(location.pathname + location.search).toBe("/data");
  first.unmount();
  render(<Studio />);
  await screen.findByText("Passed");
  expect((screen.getByLabelText("Search connections") as HTMLInputElement).value).toBe("Disk");
  expect(document.querySelector("time")?.dateTime).toBe("2026-12-20T12:00:00Z");
  expect(fetch.mock.calls.every(([, options]) => !options?.method)).toBe(true);
});

test("restores a legacy section link and log filters and responds to browser navigation", async () => {
  backend();
  window.history.replaceState(null, "", "/#/train?run=a&tab=Logs");
  const first = render(<Studio />);
  fireEvent.change(await screen.findByLabelText("Search logs"), { target: { value: "Epoch" } });
  first.unmount();
  render(<Studio />);
  expect((await screen.findByLabelText("Search logs") as HTMLInputElement).value).toBe("Epoch");
  expect(location.pathname + location.search).toContain("tab=Logs");
  fireEvent.click(screen.getByRole("button", { name: "Configuration" }));
  expect(location.pathname + location.search).toContain("tab=Configuration");
  fireEvent.click(screen.getByRole("button", { name: "Close" }));
  expect(screen.queryByRole("dialog")).toBeNull();
  act(() => { window.history.replaceState(null, "", "/data"); window.dispatchEvent(new PopStateEvent("popstate")); });
  await screen.findByText("Passed");
  expect(screen.getByRole("link", { name: "Data", current: "page" })).toBeTruthy();
});

test("keeps inference model, resources and input across refresh without submission", async () => {
  const fetch = backend();
  window.history.replaceState(null, "", "/inference/new");
  const first = render(<Studio />);
  await screen.findByRole("option", { name: /xgboost/ });
  fireEvent.change(screen.getByLabelText("Model or alias"), { target: { value: "version-1" } });
  fireEvent.change(screen.getByLabelText("Local test Parquet path"), { target: { value: "/test.parquet" } });
  fireEvent.change(screen.getByLabelText("Concurrency"), { target: { value: "4" } });
  fireEvent.change(screen.getByLabelText("Log level"), { target: { value: "WARNING" } });
  first.unmount();
  render(<Studio />);
  await screen.findByRole("option", { name: /xgboost/ });
  for (const [name, value] of [["Model or alias","version-1"],["Concurrency","4"],["Log level","WARNING"],["Local test Parquet path","/test.parquet"]]) {
    expect((screen.getByLabelText(name) as HTMLInputElement).value).toBe(value);
  }
  expect(location.pathname + location.search).not.toContain("parquet");
  expect(fetch.mock.calls.every(([, options]) => !options?.method)).toBe(true);
});

test("a copy restores tuning without replacing the working algorithm draft", async () => {
  backend();
  const raw = '{"model":{"seed":9007199254740993}}';
  writeTab("test", "training.drafts", { xgboost: { configuration: { raw, lastValidRaw: raw } } });
  window.history.replaceState(null, "", "/train?run=a&tab=Metrics");
  render(<Studio />);
  fireEvent.click(await screen.findByRole("button", { name: "Duplicate run" }));
  expect((await screen.findByLabelText("Hyperparameter tuning") as HTMLInputElement).checked).toBe(true);
  expect(location.pathname + location.search).toContain("draft=copy.");
  expect(readTab("test", "training.drafts", { xgboost: { configuration: { raw: "" } } }).xgboost.configuration.raw).toBe(raw);
});

test("rejects sensitive temporary state and reuses only a matching uncertain submission", async () => {
  expect(safeDraft({ sdkInputs: '{"source":{"password":"bad"}}' })).toBe(false);
  expect(safeDraft({ path: "https://name:pass@example.com" })).toBe(false);
  expect(safeDraft({ sdkInputs: '{"source":{"secret_key":"invalid"}}' })).toBe(false);
  expect(safeDraft({ sdkInputs: '{"source":{"credential_ref":"DORIS"}}' })).toBe(true);
  writeTab("test","form",{ raw: '{"token":"invalid"}' });
  expect(readTab("test","form",null)).toBeNull();
  if (!crypto.subtle) {
    const { webcrypto } = await vi.importActual<{ webcrypto: Crypto }>("node:crypto");
    vi.stubGlobal("crypto", webcrypto);
  }
  const original = await submissionKey("test", "training:sample", new Map());
  writeTab("test", original.slot, original.key);
  expect((await submissionKey("test", "training:sample", new Map())).key).toBe(original.key);
  expect((await submissionKey("test", "training:other", new Map())).key).not.toBe(original.key);
  expect((await submissionKey("other", "training:sample", new Map())).key).not.toBe(original.key);
  clearTab("test");
  expect(readTab("test", original.slot, "")).toBe("");
});

test("saves a training draft explicitly and resumes it without tab storage", async () => {
  const fetch = backend();
  const normal = fetch.getMockImplementation()!;
  let saved: Record<string, unknown> | undefined;
  const id = crypto.randomUUID();
  const revision = crypto.randomUUID();
  fetch.mockImplementation(async (url, options) => {
    if (url.endsWith("/drafts") && options?.method === "POST") {
      saved = { ...JSON.parse(String(options.body)), id, revision, updated_at: new Date().toISOString() };
      return Response.json({ id, revision });
    }
    if (url.endsWith("/drafts?kind=training")) return Response.json(saved ? [saved] : []);
    if (url.endsWith("/drafts/" + revision + "?kind=training")) return Response.json(saved);
    return normal(url, options);
  });
  window.history.replaceState(null, "", "/train?run=a&tab=Metrics");
  const first = render(<Studio />);
  fireEvent.click(await screen.findByRole("button", { name: "Duplicate run" }));
  await screen.findByLabelText("Hyperparameter tuning");
  fireEvent.click(screen.getByRole("button", { name: "Save draft" }));
  await screen.findByLabelText("Saved drafts");
  expect(location.pathname + location.search).toBe("/train");
  first.unmount();
  sessionStorage.clear();
  render(<Studio />);
  fireEvent.change(await screen.findByLabelText("Saved drafts"), { target: { value: revision } });
  fireEvent.click(screen.getByRole("button", { name: "Resume draft" }));
  expect((await screen.findByLabelText("Hyperparameter tuning") as HTMLInputElement).checked).toBe(true);
  expect(location.pathname + location.search).toContain("draft=saved." + id);
  expect(location.pathname + location.search).not.toContain("max_depth");
});

test("recovers a Doris submission after remount without rechecking the now populated table", async () => {
  const fetch = backend();
  const normal = fetch.getMockImplementation()!;
  const keys: string[] = [];
  if (!crypto.subtle) {
    const { webcrypto } = await vi.importActual<{ webcrypto: Crypto }>("node:crypto");
    vi.stubGlobal("crypto", webcrypto);
  }
  fetch.mockImplementation(async (url, options) => {
    if (url.endsWith("/connections")) return Response.json({manual:true, items:[
      {name:"Doris",revision:"doris-output",settings:{kind:"doris"}}
    ]});
    if (url.endsWith("/predictions/validate")) {
      expect(JSON.parse(String(options?.body)).destination).toEqual({ revision: "doris-output", resource: "predictions" });
      return Response.json({ valid: keys.length === 0 });
    }
    if (url.endsWith("/predictions") && options?.method === "POST") {
      keys.push(JSON.parse(String(options.body)).request_key);
      if (keys.length === 1) throw new Error("Lost response");
      return Response.json({ id: "a" });
    }
    if (url.endsWith("/predictions/a")) return Response.json({ model_version: "version-1", attempts: [] });
    return normal(url, options);
  });
  window.history.replaceState(null, "", "/inference?model=version-1");
  const first = render(<Studio />);
  await screen.findByRole("option", { name: /xgboost/ });
  fireEvent.change(screen.getByLabelText("Local test Parquet path"), { target: { value: "/test.parquet" } });
  fireEvent.change(await screen.findByLabelText("Output destination"), { target: { value: "doris-output" } });
  fireEvent.change(await screen.findByLabelText("Output table"), { target: { value: "predictions" } });
  const submit = () => screen.getByRole<HTMLButtonElement>("button", { name: "Submit prediction" });
  await waitFor(() => expect(submit().disabled).toBe(false));
  fireEvent.click(submit());
  await screen.findByRole("alert");
  expect(keys).toHaveLength(1);
  first.unmount();
  render(<Studio />);
  await waitFor(() => expect(submit().disabled).toBe(false));
  expect(keys).toHaveLength(1);
  fireEvent.click(submit());
  await waitFor(() => expect(location.pathname + location.search).toContain("run=a"));
  expect(keys).toEqual([keys[0], keys[0]]);
  expect(fetch.mock.calls.filter(([url]) => url.endsWith("/predictions/validate"))).toHaveLength(1);
  expect(Object.keys(sessionStorage).some((key) => key.includes(".pending."))).toBe(false);
});

test.each([undefined, "shared"])("selects a deployment-approved Doris output on %s storage", async (storage) => {
  const fetch = backend();
  const normal = fetch.getMockImplementation()!;
  fetch.mockImplementation(async (url, options) => {
    if (url.endsWith("/profiles")) return Response.json([{
      revision: "r1", kind: storage ? "ray_cluster" : "local", name: "CPU",
      prediction_available: true, prediction_storage: storage, doris_outputs: ["scores"],
    }]);
    return normal(url, options);
  });
  window.history.replaceState(null, "", "/inference?model=version-1");
  render(<Studio />);
  if (storage) {
    await screen.findByRole("option", {name: /CPU · Ray Cluster/});
    fireEvent.change(screen.getByLabelText("Runtime profile"), {target: {value: "r1"}});
  }
  const select = await screen.findByLabelText("Output destination");
  fireEvent.change(select, {target: {value: "direct:scores"}});
  await screen.findByText(/Direct Doris writes have no Parquet/);
  expect(screen.queryByLabelText("Output table")).toBeNull();
  fireEvent.change(select, {target: {value: ""}});
  expect(screen.queryByText(/Direct Doris writes have no Parquet/)).toBeNull();
});
