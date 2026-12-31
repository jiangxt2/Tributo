import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { TaskDatasets, PredictionWorkspace, RuntimeContext, TrainingInputs, TrainingRuns } from "./platform";
import { Studio } from "./main";
import { DataWorkspace } from "./connections";
import type { TrainingSpec } from "./api";

const xgboostSpec: TrainingSpec = {
  roles: [{ name: "train", required: true }, { name: "validation", required: false }],
  labeled: true, column_mapping: "data", requires_storage: true,
  min_workers: 1, max_workers: 1024, min_cpus: 1,
};

afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
  window.sessionStorage.clear();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

test("shows a slow prediction result without restarting the detail request", async () => {
  const submitted: unknown[] = [];
  let details = 0;
  let detailSignal: AbortSignal | null | undefined;
  let finishDetail!: (response: Response) => void;
  const pendingDetail = new Promise<Response>((resolve) => { finishDetail = resolve; });
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit) => {
    if (path.endsWith("/models")) return Response.json({
      versions: [{ id: "version-1", algorithm: "xgboost", batch_supported: true }],
      aliases: { current: "version-1" },
    });
    if (path.endsWith("/profiles")) return Response.json([
      { id: "local", kind: "local", revision: "profile-1", name: "Local", prediction_available: true },
      { id: "remote", revision: "profile-2", name: "Remote", prediction_available: false },
    ]);
    if (path.endsWith("/predictions/validate")) return Response.json({ valid: true });
    if (path.endsWith("/predictions") && options.method === "POST") {
      submitted.push(JSON.parse(String(options.body)));
      return Response.json({ id: "run-1" });
    }
    if (path.endsWith("/predictions/run-1")) {
      details++;
      detailSignal = options.signal;
      if (details > 1) return pendingDetail;
      return Response.json({
        model_version: "version-1",
        attempts: [{ id: "attempt-1", number: 1, submission_id: "submission-1", state: "running" }],
      });
    }
    return Response.json([]);
  }));
  render(<RuntimeContext.Provider value={{ defaultId: "remote", generation: 0 }}>
    <PredictionWorkspace token="test-token" session={{ requests: new Map(), abort: new AbortController() }} />
  </RuntimeContext.Provider>);
  await screen.findByRole("option", { name: "Alias · current" });
  await screen.findByRole("option", { name: "Local · Local" });
  expect(screen.queryByRole("option", { name: "Remote" })).toBeNull();
  fireEvent.change(screen.getByLabelText("Model or alias"), { target: { value: "current" } });
  expect((screen.getByLabelText("Runtime profile") as HTMLSelectElement).value).toBe("profile-1");
  fireEvent.change(screen.getByLabelText("Concurrency"), { target: { value: "3" } });
  expect((screen.getByLabelText("Log level") as HTMLSelectElement).value).toBe("INFO");
  fireEvent.change(screen.getByLabelText("Log level"), { target: { value: "DEBUG" } });
  fireEvent.change(screen.getByLabelText("Local test Parquet path"), { target: { value: "/tmp/test.parquet" } });
  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  fireEvent.change(screen.getByLabelText("Input binding"), { target: { value: '{"tensors":[]}' } });
  fireEvent.change(screen.getByLabelText("Output binding"), { target: { value: '{"tensors":[]}' } });
  vi.useFakeTimers();
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Submit prediction" })); });
  await act(async () => { await vi.dynamicImportSettled(); });
  expect(screen.getByRole("heading", { name: "Inference run run-1" })).toBeTruthy();
  expect(screen.getByText("running")).toBeTruthy();
  expect(screen.queryByLabelText("Attempt")).toBeNull();
  await act(async () => { await vi.advanceTimersByTimeAsync(4000); });
  expect(details).toBe(2);
  const slowRequest = detailSignal;
  await act(async () => { await vi.advanceTimersByTimeAsync(8000); });
  expect(slowRequest?.aborted).toBe(false);
  expect(details).toBe(2);
  await act(async () => {
    finishDetail(Response.json({
      model_version: "version-1",
      attempts: [{ id: "attempt-1", number: 1, submission_id: "submission-1", state: "succeeded",
        result: { directory: "/tmp/result", fragments: ["part.parquet"], rows: 2 } }],
    }));
  });
  expect(screen.getByText("succeeded")).toBeTruthy();
  expect(screen.queryByRole("tab",{name:"Results"})).toBeNull();
  expect(screen.getByText("part.parquet")).toBeTruthy();
  await act(async () => { await vi.advanceTimersByTimeAsync(8000); });
  expect(details).toBe(2);
  expect(submitted).toEqual([expect.objectContaining({
    alias: "current", profile_revision: "profile-1", input_path: "/tmp/test.parquet", log_level: "DEBUG",
    resources: { concurrency: 3, num_cpus_per_actor: 1, num_gpus_per_actor: 0 },
  })]);
});

test("reuses an accepted prediction key after reopening the page and reformatting the input", async () => {
  const keys: string[] = [];
  const bodies: string[] = [];
  const runs = new Map<string, string>();
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit) => {
    if (path.endsWith("/capabilities")) return Response.json({ platform_metadata: true, batch_prediction: true });
    if (path.endsWith("/models")) return Response.json({
      versions: [{ id: "version-1", algorithm: "xgboost", batch_supported: true }],
      aliases: {},
    });
    if (path.endsWith("/profiles")) return Response.json([{ revision: "profile-1", name: "Local" }]);
    if (path.endsWith("/predictions/validate")) return Response.json({ valid: true });
    if (path.endsWith("/predictions") && options.method === "POST") {
      const raw = String(options.body);
      const { request_key: key } = JSON.parse(raw);
      bodies.push(raw);
      keys.push(key);
      if (!runs.has(key)) runs.set(key, `run-${runs.size + 1}`);
      if (keys.length === 1) throw new TypeError("Response lost");
      return Response.json({ id: runs.get(key) });
    }
    if (path.endsWith("/predictions/run-1")) return Response.json({
      model_version: "version-1", attempts: [],
    });
    return Response.json([]);
  }));

  render(<Studio />);
  fireEvent.change(await screen.findByLabelText("Local access token"), { target: { value: "test-token" } });
  fireEvent.click(screen.getByRole("button", { name: "Connect" }));

  async function submitPrediction(input: string) {
    fireEvent.click(await screen.findByRole("link", { name: "Inference" }));
    if (location.pathname + location.search==="/inference") fireEvent.click(await screen.findByRole("button",{name:"New inference"}));
    await screen.findByRole("option", { name: /xgboost/ });
    await screen.findByRole("option", { name: "Local" });
    fireEvent.change(screen.getByLabelText("Model or alias"), { target: { value: "version-1" } });
    fireEvent.change(screen.getByLabelText("Runtime profile"), { target: { value: "profile-1" } });
    fireEvent.change(screen.getByLabelText("Local test Parquet path"), { target: { value: "/tmp/test.parquet" } });
    fireEvent.click(screen.getByRole("button", { name: "JSON" }));
    fireEvent.change(screen.getByLabelText("Input binding"), { target: { value: input } });
    fireEvent.change(screen.getByLabelText("Output binding"), { target: { value: '{"tensors":[]}' } });
    fireEvent.click(screen.getByRole("button", { name: "Submit prediction" }));
  }

  const original = '{"tensors":[{"tensor_name":"features","columns":["signal"]}]}';
  const reformatted = '{ "tensors": [{ "columns": ["signal"], "tensor_name": "features" }] }';
  await submitPrediction(original);
  await screen.findByRole("alert");
  fireEvent.click(screen.getByRole("link", { name: "Overview" }));
  expect(screen.queryByRole("heading", { name: "Prediction configuration" })).toBeNull();
  await submitPrediction(reformatted);
  await screen.findByText("version-1");
  expect(keys).toHaveLength(2);
  expect(keys[1]).toBe(keys[0]);
  expect(bodies[0]).toContain(original);
  expect(bodies[1]).toContain(reformatted);
  expect([...runs.values()]).toEqual(["run-1"]);
});

test("submits SDK input and output paths with the original JSON numbers", async () => {
  const config = '{"output":{"bundle_uri":"/demo/bundle"},"ray":{"storage_path":"/demo/train"},"model":{"seed":9007199254740993}}';
  const inputs = '{"train":{"ingestion":{"source":{"type":"parquet","path":"/demo/train.parquet"},"engine":"tributo.ray_data"},"features":["signal"],"label":"label"}}';
  const openRun = vi.fn();
  const bodies: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit) => {
    if (path.endsWith("/profiles")) return Response.json([
      { id: "cpu", revision: "cpu-v1", name: "CPU", instance: "local", environment: "host" },
    ]);
    if (path.endsWith("/runs/validate")) return Response.json({ valid: true });
    if (path.endsWith("/runs") && options.method === "POST") {
      bodies.push(String(options.body));
      return Response.json({ id: "run-1" });
    }
    return Response.json([]);
  }));
  render(<TrainingInputs token="test-token" workflow="xgboost" spec={xgboostSpec} configuration={config} openRun={openRun} />);
  fireEvent.change(await screen.findByLabelText("Runtime profile"), { target: { value: "cpu-v1" } });
  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  fireEvent.change(screen.getByLabelText("SDK inputs"), { target: { value: inputs } });
  fireEvent.click(screen.getByRole("button", { name: "Submit training" }));
  await waitFor(() => expect(openRun).toHaveBeenCalledWith("run-1"));
  expect(bodies[0]).toContain(`"config":${config}`);
  expect(bodies[0]).toContain(`"sdk_inputs":${inputs}`);
});

test("loaded binding must match the visible mapping before submission", async () => {
  const saved = ["a", "b"].map((revision) => ({
    revision: `binding-${revision}`,
    roles: { train: { revision, features: ["signal"], label: "label" } },
  }));
  const submitted: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit) => {
    if (path.endsWith("/profiles")) return Response.json([
      { revision: "profile", name: "CPU", instance: "local", environment: "host" },
    ]);
    if (path.endsWith("/datasets")) return Response.json(["a", "b"].map((revision) => ({
      revision, name: revision, columns: ["signal", "label"],
    })));
    if (path.endsWith("/binding-a")) return Response.json(saved[0]);
    if (path.endsWith("/binding-b")) return Response.json(saved[1]);
    if (path.endsWith("/bindings") && options.method === "POST") return Response.json(saved[1]);
    if (path.endsWith("/runs/validate")) return Response.json({ valid: true });
    if (path.endsWith("/runs")) {
      submitted.push(JSON.parse(String(options.body)).binding_revision);
      return Response.json({ id: "run-b" });
    }
    return Response.json(saved);
  }));
  render(<TrainingInputs token="test-token" workflow="xgboost" spec={xgboostSpec} configuration="{}" openRun={vi.fn()} />);
  fireEvent.change(await screen.findByLabelText("Runtime profile"), { target: { value: "profile" } });
  fireEvent.change(screen.getByLabelText("Training input"), { target: { value: "binding" } });
  const submit = () => screen.getByRole<HTMLButtonElement>("button", { name: "Submit training" });
  const selector = await screen.findByLabelText("Saved input binding");
  fireEvent.change(selector, { target: { value: "binding-a" } });
  expect(submit().disabled).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "Load input binding" }));
  await waitFor(() => expect(submit().disabled).toBe(false));
  fireEvent.change(screen.getByLabelText("train dataset"), { target: { value: "b" } });
  expect(submit().disabled).toBe(true);
  expect(submitted).toEqual([]);
  fireEvent.change(screen.getByLabelText(/^Ordered features/), { target: { value: "signal" } });
  fireEvent.change(screen.getByLabelText("train label"), { target: { value: "label" } });
  fireEvent.click(screen.getByRole("button", { name: "Save input binding" }));
  await waitFor(() => expect(submit().disabled).toBe(false));
  fireEvent.click(submit());
  await waitFor(() => expect(submitted).toEqual(["binding-b"]));
  fireEvent.change(selector, { target: { value: "binding-a" } });
  expect(submit().disabled).toBe(true);
});

test("reuses a pending submission key after remounting inside the same session", async () => {
  const session = { requests: new Map<string, string>(), abort: new AbortController() };
  const keys: string[] = [];
  const openRun = vi.fn();
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit) => {
    if (path.endsWith("/profiles")) return Response.json([
      { revision: "profile", name: "CPU", instance: "local", environment: "host" },
    ]);
    if (path.endsWith("/runs/validate")) return Response.json({ valid: true });
    if (path.endsWith("/runs")) {
      keys.push(JSON.parse(String(options.body)).request_key);
      if (keys.length === 1) throw new Error("Response lost");
      return Response.json({ id: "run-1" });
    }
    return Response.json([]);
  }));
  const panel = () => (
    <TrainingInputs token="test-token" workflow="xgboost" spec={xgboostSpec} configuration="{}" openRun={openRun}
      session={session} sdkDraft='{"train":{"fixture":true}}' />
  );
  const first = render(panel());
  fireEvent.change(await screen.findByLabelText("Runtime profile"), { target: { value: "profile" } });
  fireEvent.click(screen.getByRole("button", { name: "Submit training" }));
  await screen.findByRole("alert");
  first.unmount();
  render(panel());
  fireEvent.change(await screen.findByLabelText("Runtime profile"), { target: { value: "profile" } });
  fireEvent.click(screen.getByRole("button", { name: "Submit training" }));
  await waitFor(() => expect(openRun).toHaveBeenCalledWith("run-1"));
  expect(keys).toEqual([keys[0], keys[0]]);
});

test("saves a dataset with the selected source revision and authorized projection", async () => {
  const calls: [string, RequestInit][] = [];
  const saved = { id: "signals", revision: "signals-v1", name: "Signals",
    source_revision: "source-v1", table: "events", columns: ["signal"] };
  const responses = {
    "/api/platform/targets": { sources: ["doris"], clusters: [] },
    "/api/platform/sources": [{ id: "source", revision: "source-v1", name: "Events", target: "doris" }],
    "/api/platform/sources/source-v1/tables?prefix=": ["events"],
    "/api/platform/sources/source-v1/tables/events/columns?prefix=": [{ name: "signal", type: "Int64" }],
    "/api/platform/datasets": [],
    "/api/platform/datasets/signals-v1": saved,
    "/api/platform/datasets/signals-v1/revisions": ["signals-v1"],
    "/api/platform/bindings?workflow=prediction": [],
  };
  vi.stubGlobal("fetch", vi.fn(async (path: keyof typeof responses, options: RequestInit) => {
    calls.push([path, options]);
    return new Response(JSON.stringify(options.method === "POST" ? saved : responses[path]), { status: 200 });
  }));
  render(<TaskDatasets token="test-token" />);
  fireEvent.change(await screen.findByLabelText("Dataset name"), { target: { value: "Signals" } });
  fireEvent.change(screen.getByLabelText("Connection"), { target: { value: "source-v1" } });
  await screen.findByRole("option", { name: "events" });
  fireEvent.change(screen.getByLabelText("Source table"), { target: { value: "events" } });
  fireEvent.click(await screen.findByRole("checkbox", { name: "signal · Int64" }));
  const filters = '{"version":1,"steps":[{"type":"filter_eq","column":"signal","value":9007199254740993}]}';
  fireEvent.change(screen.getByLabelText("Filters"), { target: { value: filters } });
  fireEvent.click(screen.getByRole("button", { name: "Save dataset revision" }));
  await screen.findByText("Dataset revision saved.");
  expect(calls.find(([path, options]) => path.endsWith("/datasets") && options.method === "POST")?.[1].body)
    .toBe(`{"name":"Signals","source_revision":"source-v1","table":"events","columns":["signal"],"filters":${filters}}`);
});

test("removes a Worker result when the selected Ray profile changes", async () => {
  const profiles = [
    { id: "one", revision: "one-v1", name: "Old", target: "old", instance: "ray-a", environment: "cpu-a" },
    { id: "two", revision: "two-v1", name: "New", target: "new", instance: "ray-a", environment: "cpu-b" },
  ];
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
    const payload = path.endsWith("/profiles") ? profiles
      : path.includes("/bindings") ? []
      : path.endsWith("/datasets") ? [{ revision: "dataset-v1", name: "Events" }]
      : { resources: "sufficient_capacity", evidence: {
        read: true, reason: "Worker read completed.", algorithm_dependency: "verified", packages: {},
      } };
    return new Response(JSON.stringify(payload), { status: 200 });
  }));
  render(<RuntimeContext.Provider value={{ defaultId: "one", generation: 0 }}>
    <TrainingInputs token="test-token" workflow="xgboost" spec={xgboostSpec} configuration="{}" />
  </RuntimeContext.Provider>);
  const profile = await screen.findByLabelText("Runtime profile") as HTMLSelectElement;
  expect(profile.value).toBe("one-v1");
  fireEvent.change(screen.getByLabelText("Probe dataset"), { target: { value: "dataset-v1" } });
  fireEvent.click(screen.getByRole("button", { name: "Check Worker read" }));
  await screen.findAllByText(/verified/i);
  fireEvent.change(profile, { target: { value: "two-v1" } });
  await waitFor(() => expect(screen.queryByText("sufficient capacity")).toBeNull());
  expect(screen.getByText("ray-a · cpu-b")).toBeTruthy();
});

test("refines wide metadata and resaves a fetched filter without rounding", async () => {
  const filter = '{"version":1,"steps":[{"type":"filter_eq","column":"row_id","value":{"kind":"int","value":9007199254740993}}]}';
  const requests: string[] = [];
  const bodies: string[] = [];
  const dataset = {
    id: "data", revision: "data-v1", name: "Existing", source_revision: "source-v1",
    table: "events", columns: ["row_id"], filters_json: filter,
  };
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit) => {
    requests.push(path);
    if (options.method === "PUT") {
      bodies.push(String(options.body));
      return Response.json(dataset);
    }
    if (path.endsWith("/targets")) return Response.json({ sources: ["doris"], clusters: [] });
    if (path.endsWith("/sources")) return Response.json([{ id: "source", revision: "source-v1", name: "Source", target: "doris" }]);
    if (path.endsWith("/datasets")) return Response.json([dataset]);
    if (path.endsWith("/datasets/data-v1")) return Response.json(dataset);
    if (path.endsWith("/datasets/data-v1/revisions")) return Response.json(["data-v1"]);
    if (path.includes("/bindings")) return Response.json([]);
    if (path.endsWith("/tables?prefix=ev")) return Response.json(["events"]);
    if (path.endsWith("/columns?prefix=row")) return Response.json([{ name: "row_id", type: "Int64" }]);
    return Response.json({ detail: "Too many results. Narrow the search by name." }, { status: 409 });
  }));
  render(<TaskDatasets token="test-token" />);
  fireEvent.click(await screen.findByRole("button", { name: "Existing" }));
  fireEvent.click(screen.getByRole("button", { name: "Edit dataset" }));
  await screen.findAllByText("Too many results. Narrow the search by name.");
  fireEvent.change(screen.getByLabelText("Table name prefix"), { target: { value: "ev" } });
  fireEvent.change(screen.getByLabelText("Column name prefix"), { target: { value: "row" } });
  expect((await screen.findByRole("checkbox", { name: "row_id · Int64" }) as HTMLInputElement).checked).toBe(true);
  expect((screen.getByLabelText("Filters") as HTMLTextAreaElement).value).toBe(filter);
  fireEvent.click(screen.getByRole("button", { name: "Save dataset revision" }));
  await screen.findByText("Dataset revision saved.");
  expect(requests).toContain("/api/platform/sources/source-v1/tables?prefix=ev");
  expect(bodies[0]).toContain(`"filters":${filter}`);
});

test("reloads a saved input binding and submits configuration with original number tokens", async () => {
  const configuration = '{"training":{"num_rounds":2.0},"model":{"seed":9007199254740993}}';
  const binding = { revision: "binding-v1", roles: {
    train: { revision: "dataset-v1", features: ["second", "first"], label: "label" },
  } };
  const bodies: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit) => {
    if (options.method === "POST") {
      bodies.push(String(options.body));
      return Response.json(binding);
    }
    if (path.endsWith("/datasets")) return Response.json([{
      revision: "dataset-v1", name: "Events", columns: ["first", "second", "label"],
    }]);
    if (path.endsWith("/profiles")) return Response.json([]);
    if (path.endsWith("/binding-v1")) return Response.json(binding);
    return Response.json([binding]);
  }));
  render(<TrainingInputs token="test-token" workflow="xgboost" spec={xgboostSpec} configuration={configuration} />);
  fireEvent.change(await screen.findByLabelText("Saved input binding"), { target: { value: "binding-v1" } });
  fireEvent.click(screen.getByRole("button", { name: "Load input binding" }));
  await screen.findByDisplayValue("second, first");
  expect((screen.getByLabelText("train label") as HTMLSelectElement).value).toBe("label");
  fireEvent.click(screen.getByRole("button", { name: "Save input binding" }));
  await screen.findByText("Dataset binding saved.");
  expect(bodies[0]).toContain(`"configuration":${configuration}`);
  expect(JSON.parse(bodies[0]).roles.train.features).toEqual(["second", "first"]);
});

test("lists saved connections immediately and offers empty types only when adding", async () => {
  const items = [
    { id: "disk", revision: "disk-v1", name: "Local Disk", location: "/workspace", settings: { kind: "local" } },
    { id: "ch", revision: "ch-v1", name: "Events", location: "ch.example:8123", settings: { kind: "clickhouse" } },
  ];
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ items, manual: true, targets: [] })));
  render(<DataWorkspace token="" />);
  await screen.findByTitle("/workspace");
  expect(screen.getByTitle("ch.example:8123")).toBeTruthy();
  expect(screen.getAllByRole("table")).toHaveLength(1);
  expect(screen.getAllByRole("columnheader").map(header => header.textContent)).toEqual([
    "Connection", "Location", "Configuration", "Datasets", "Last check", "Actions",
  ]);
  expect(screen.getByText("Local file system")).toBeTruthy();
  expect(screen.queryByText("Apache Doris")).toBeNull();
  fireEvent.change(screen.getByLabelText("Connection type"), { target: { value: "local" } });
  expect(screen.queryByTitle("ch.example:8123")).toBeNull();
  fireEvent.change(screen.getByLabelText("Search connections"), { target: { value: "missing" } });
  expect(screen.getByText("No matching connections.")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: /New connection/ }));
  const picker = screen.getByRole("dialog", { name: "Select a type" });
  fireEvent.click(within(picker).getByRole("button", { name: "Apache Doris" }));
  const form = screen.getByRole("dialog", { name: "New connection" });
  expect(within(form).getByRole("tab", { name: "Basic", selected: true })).toBeTruthy();
  fireEvent.click(within(form).getByRole("button", { name: "Cancel" }));
  expect(screen.queryByRole("dialog")).toBeNull();
});

test("cluster inference only offers authorized targets and exposes the primary storage", async () => {
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
    if (path.endsWith("/capabilities")) return Response.json({platform_metadata:true, batch_prediction:true});
    if (path.endsWith("/profiles")) return Response.json([
      {id:"a",name:"No storage",revision:"r1",kind:"ray_cluster",prediction_available:false},
      {id:"b",name:"Shared data",revision:"r2",kind:"ray_cluster",prediction_available:true,prediction_storage:"s3"},
    ]);
    if (path.endsWith("/models")) return Response.json({versions:[],aliases:{}});
    return Response.json([]);
  }));
  render(<Studio/>);
  fireEvent.change(await screen.findByLabelText("Local access token"),{target:{value:"fixture"}});
  fireEvent.click(screen.getByRole("button",{name:"Connect"}));
  fireEvent.click(await screen.findByRole("link",{name:"Inference"}));
  fireEvent.click(await screen.findByRole("button",{name:"New inference"}));
  const field = await screen.findByLabelText("Runtime profile") as HTMLSelectElement;
  await waitFor(()=>expect(field.textContent).toContain("Shared data"));
  fireEvent.change(field,{ target: {value:"r2"} });
  expect(field.value).toBe("r2");
  expect(field.textContent).not.toContain("No storage");
  expect(screen.getByText(/Use an approved cluster input and model/).textContent).toContain("Cluster S3");
  expect(screen.getByText("Cluster S3").tagName).toBe("DD");
  expect(screen.getByLabelText("Shared Parquet path")).toBeTruthy();
});

test("saves a default from Settings and applies it only to tasks without an override", async () => {
  const patches: unknown[] = [];
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit = {}) => {
    if (path.endsWith("/capabilities")) return Response.json({
      platform_metadata: true, preferences_storage: "project", batch_prediction: true,
    });
    if (path.endsWith("/preferences")) {
      const preferences = JSON.parse(String(options.body ?? "{}"));
      if (options.method === "PATCH") patches.push(preferences);
      return Response.json({ preferences });
    }
    if (path.endsWith("/models")) return Response.json({ versions: [], aliases: {} });
    if (path.endsWith("/targets")) return Response.json({ clusters: ["local"] });
    if (path.endsWith("/profiles")) return Response.json([
      { id: "a", name: "A", revision: "a1", kind: "local", target: "local" },
      { id: "b", name: "B", revision: "b1", kind: "local", target: "local" },
    ]);
    return Response.json([]);
  }));
  render(<Studio />);
  fireEvent.change(await screen.findByLabelText("Local access token"), { target: { value: "test-token" } });
  fireEvent.click(screen.getByRole("button", { name: "Connect" }));
  fireEvent.click(await screen.findByRole("link", { name: "Inference" }));
  fireEvent.click(await screen.findByRole("button",{name:"New inference"}));
  const field = await screen.findByLabelText("Runtime profile") as HTMLSelectElement;
  await waitFor(() => expect(field.value).toBe("a1"));
  fireEvent.click(screen.getByRole("button", { name: "Settings" }));
  fireEvent.change(await screen.findByLabelText("Project default"), { target: { value: "b" } });
  fireEvent.click(screen.getByRole("button", { name: "Close" }));
  await waitFor(() => expect(field.value).toBe("b1"));
  fireEvent.change(field, { target: { value: "a1" } });
  expect(field.value).toBe("a1");
  expect(patches).toEqual([{ default_profile_id: "b" }]);
});

test("keeps algorithm JSON across workspaces and clears it on disconnect", async () => {
  const algorithm = {
    name: "xgboost", registered: true, training: xgboostSpec, stability: "stable", capabilities: [], input_views: [],
    problem_types: [], validated_profiles: [], limitations: [], can_validate: true,
    example: { training: { num_rounds: 3 } },
  };
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
    if (path.split("?")[0].endsWith("/connections")) return Response.json({ items: [], targets: [], manual: true });
    if (path.endsWith("/capabilities")) return Response.json({ catalog: true, config_validation: true, platform_metadata: true });
    if (path.endsWith("/algorithms")) return Response.json([algorithm]);
    if (path.endsWith("/algorithms/xgboost")) return Response.json(algorithm);
    if (path.endsWith("/targets")) return Response.json({ sources: [], clusters: [] });
    return Response.json([]);
  }));
  render(<Studio />);
  function connect() {
    fireEvent.change(screen.getByLabelText("Local access token"), { target: { value: "local-token" } });
    fireEvent.click(screen.getByRole("button", { name: "Connect" }));
  }
  const raw = '{"training":{"num_rounds":2.0},"model":{"seed":9007199254740993}}';
  await screen.findByLabelText("Local access token");
  connect();
  await screen.findByRole("main", { name: "Overview" });
  fireEvent.click(screen.getByRole("link", { name: "Algorithms" }));
  await screen.findByText("Registered", { exact: true });
  fireEvent.click(screen.getByRole("button", { name: "Configure" }));
  fireEvent.change(await screen.findByLabelText("Configuration JSON"), { target: { value: raw } });
  expect(screen.queryByRole("button", { name: "Runtime" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Settings" }));
  expect(await screen.findByLabelText("Project default")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Close" }));
  fireEvent.click(screen.getByRole("link", { name: "Data" }));
  fireEvent.click(await screen.findByRole("button", { name: /New connection/ }));
  fireEvent.click(screen.getByRole("button", { name: /ClickHouse/ }));
  fireEvent.change(screen.getByLabelText(/^Connection name/), { target: { value: "Local events" } });
  fireEvent.click(screen.getByRole("link", { name: "Algorithms" }));
  fireEvent.click(await screen.findByRole("button", { name: "Configure" }));
  expect((await screen.findByLabelText("Configuration JSON") as HTMLTextAreaElement).value).toBe(raw);
  fireEvent.click(screen.getByRole("link", { name: "Data" }));
  expect((screen.getByLabelText(/^Connection name/) as HTMLInputElement).value).toBe("Local events");
  fireEvent.click(screen.getByRole("button", { name: "End session" }));
  connect();
  await screen.findByRole("main", { name: "Overview" });
  fireEvent.click(screen.getByRole("link", { name: "Algorithms" }));
  fireEvent.click(await screen.findByRole("button", { name: "Configure" }));
  expect(JSON.parse((await screen.findByLabelText("Configuration JSON") as HTMLTextAreaElement).value))
    .toEqual(algorithm.example);
});

test("opens a training run from Train and filters loaded runs by status and ID", async () => {
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
    if (path.endsWith("/capabilities")) return Response.json({ platform_metadata: true, submit: true });
    if (path.endsWith("/runs")) return Response.json([
      { id: "finished-1", state: "succeeded", created_at: "2026-12-22T10:00:00Z" },
      { id: "running-2", state: "running", created_at: "2026-12-21T10:00:00Z" },
    ]);
    if (path.endsWith("/runs/finished-1")) return Response.json({ attempts: [] });
    throw new Error(`Unexpected request ${path}`);
  }));
  render(<Studio />);
  fireEvent.change(await screen.findByLabelText("Local access token"), { target: { value: "local-token" } });
  fireEvent.click(screen.getByRole("button", { name: "Connect" }));
  fireEvent.click(await screen.findByRole("link", { name: "Train" }));
  fireEvent.click(await screen.findByRole("button", { name: "Open run finished-1" }));
  await screen.findByRole("heading", { name: "Training run finished" });
  fireEvent.click(screen.getByRole("button", { name: "Back to runs" }));
  fireEvent.change(await screen.findByLabelText("Run status"), { target: { value: "running" } });
  expect(screen.queryByRole("button", { name: "Open run finished-1" })).toBeNull();
  expect(screen.getByRole("button", { name: "Open run running-2" })).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Search loaded runs"), { target: { value: "other" } });
  expect(screen.getByText("No matching runs.")).toBeTruthy();
});

test("loads only selected completed runs and compares their recorded parameters and metrics", async () => {
  const requests: string[] = [];
  const finished = ["first-run", "second-run"];
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
    const created_at = "2026-12-23T10:00:00Z";
    if (path.endsWith("/runs")) return Response.json([
      ...finished.map((id) => ({ id, state: "succeeded", created_at })),
      { id: "running-run", state: "running", created_at },
    ]);
    requests.push(path);
    const rounds = path.endsWith("first-run") ? 3 : 5;
    return Response.json({ attempts: [{
      state: "succeeded",
      comparison: { algorithm: "xgboost", objective: "binary:logistic", rounds, workers: 1,
        cpus_per_worker: 1, input_revisions: { train: "dataset-v1" } },
      receipt: { metrics: { "train-logloss": rounds / 10 } },
    }] });
  }));
  render(<TrainingRuns token="test-token" run="" select={() => {}} />);
  const first = await screen.findByRole("checkbox", { name: "Select run first-run" });
  expect(screen.queryByRole("button", { name: "Compare" })).toBeNull();
  fireEvent.click(first);
  expect(screen.queryByRole("button", { name: "Compare" })).toBeNull();
  expect(screen.queryByRole("checkbox", { name: "Select run running-run" })).toBeNull();
  expect(requests).toEqual([]);
  fireEvent.click(screen.getByRole("checkbox", { name: "Select run second-run" }));
  const compare = screen.getByRole("button", { name: "Compare" });
  const search = screen.getByLabelText("Search loaded runs");
  fireEvent.change(search, { target: { value: "second" } });
  expect(screen.getByText("Selected 2/4")).toBeTruthy();
  fireEvent.click(compare);
  await screen.findByRole("heading", { name: "Comparison results" });
  expect(screen.getByRole("row", { name: "train-logloss 0.3 0.5" })).toBeTruthy();
  expect(requests).toEqual(["/api/platform/runs/first-run", "/api/platform/runs/second-run"]);
  fireEvent.click(screen.getByRole("button", { name: "Close comparison" }));
  expect(document.activeElement).toBe(compare);
  fireEvent.change(search, { target: { value: "" } });
  fireEvent.click(compare);
  await screen.findByRole("heading", { name: "Comparison results" });
  fireEvent.click(screen.getByRole("checkbox", { name: "Select run first-run" }));
  expect(screen.queryByRole("heading", { name: "Comparison results" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Compare" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Clear selection" }));
  expect(screen.queryByRole("button", { name: "Copy selected IDs" })).toBeNull();
});

test("carries a selected dataset into training and a fixed model version into prediction", async () => {
  const dataset = {
    id: "dataset", revision: "dataset-v1", name: "Dataset", source_revision: "source-v1",
    table: "events", columns: ["signal", "label"],
  };
  const algorithm = {
    name: "xgboost", registered: true, training: xgboostSpec, capabilities: [], input_views: [],
    problem_types: [], validated_profiles: [], limitations: [], example: {},
  };
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
    if (path.endsWith("/session")) return Response.json({ local_preview: true });
    if (path.endsWith("/capabilities")) return Response.json({
      catalog: true, platform_metadata: true, submit: true, batch_prediction: true,
    });
    if (path.endsWith("/algorithms")) return Response.json([algorithm]);
    if (path.endsWith("/algorithms/xgboost")) return Response.json(algorithm);
    if (path.endsWith("/targets")) return Response.json({ sources: [], clusters: [] });
    if (path.endsWith("/datasets")) return Response.json([dataset]);
    if (path.endsWith("/datasets/dataset-v1")) return Response.json(dataset);
    if (path.endsWith("/datasets/dataset-v1/revisions")) return Response.json([dataset.revision]);
    const model = {
      algorithm: "xgboost", batch_supported: true, flavor: "onnx-runtime-v1",
      bundle: { bundle_id: "demo", canonical_uri: "/tmp/example", manifest_sha256: "digest" },
      metrics: { "train-logloss": 0.25 }, run_id: "run-1", attempt_id: "attempt-1",
      number: 1, created_at: "2026-01-01T00:00:00Z",
    };
    if (path.includes("/models/assets?")) return Response.json({
      items: [{ ...model, version_id: "version-1", aliases: [] }, {
        ...model, version_id: null, aliases: [], attempt_id: "attempt-2", flavor: null,
        bundle: { ...model.bundle, bundle_id: "second", canonical_uri: "/tmp/second" },
      }], has_more: false,
    });
    if (path.endsWith("/models")) return Response.json({ versions: [{ ...model, id: "version-1" }], aliases: {} });
    return Response.json([]);
  }));
  render(<Studio />);
  fireEvent.click(await screen.findByRole("link", { name: "Train" }));
  expect(screen.queryByRole("tab", { name: "Run comparison" })).toBeNull();
  expect(screen.getByRole("link", { name: "Train", current: "page" })).toBeTruthy();
  expect(screen.queryByRole("tab", { name: "Runs" })).toBeNull();
  fireEvent.click(await screen.findByRole("button", { name: "New run" }));
  fireEvent.change(await screen.findByLabelText("Training input"), { target: { value: "binding" } });
  fireEvent.click(screen.getByText("Datasets"));
  fireEvent.click(await screen.findByRole("button", { name: "Dataset" }));
  fireEvent.click(screen.getByRole("button", { name: "Train with this dataset" }));
  expect((await screen.findByLabelText("train dataset") as HTMLSelectElement).value).toBe("dataset-v1");
  fireEvent.click(screen.getByRole("link", { name: "Models" }));
  await screen.findByText("/tmp/second");
  fireEvent.click(screen.getByRole("button", { name: /XGBoost.*second/ }));
  expect(screen.getByRole("button", { name: "Register model" })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: /Back to models/ }));
  fireEvent.click(screen.getByRole("button", { name: /XGBoost.*demo/ }));
  expect(screen.getByText(/Log loss penalizes/)).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Run inference" }));
  expect(screen.getByRole("main", { name: "Inference" })).toBeTruthy();
  await screen.findByRole("option", { name: "xgboost · version-" });
  expect((screen.getByLabelText("Model or alias") as HTMLSelectElement).value).toBe("version-1");
});

test("probes the historical revision and the selected X-Learner dependencies", async () => {
  const historical = { revision: "a1111111-dataset", name: "Events", columns: ["first", "label"] };
  const current = { ...historical, revision: "b2222222-dataset" };
  const binding = { revision: "binding-v1", roles: {
    train: { revision: historical.revision, features: ["first"], label: "label" },
  } };
  const bodies: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit) => {
    if (path.endsWith("/profiles")) return Response.json([{
      revision: "profile-v1", name: "Training", instance: "ray-a", environment: "worker-v1",
    }]);
    if (path.endsWith("/datasets")) return Response.json([current]);
    if (path.endsWith(`/datasets/${historical.revision}`)) return Response.json(historical);
    if (path.endsWith("/binding-v1")) return Response.json(binding);
    if (path.includes("/bindings?")) return Response.json([binding]);
    if (path.endsWith("/check")) {
      bodies.push(String(options.body));
      return Response.json({ resources: "sufficient_capacity", evidence: {
        read: true, reason: "Worker read completed.", algorithm_dependency: "verified", packages: {},
      } });
    }
    throw new Error(`Unexpected request ${path}`);
  }));

  render(<TrainingInputs token="test-token" workflow="x_learner" spec={{ ...xgboostSpec, column_mapping: "treatment", roles: [{ name: "train", required: true }] }} configuration="{}" />);
  fireEvent.change(await screen.findByLabelText("Saved input binding"), { target: { value: binding.revision } });
  fireEvent.click(screen.getByRole("button", { name: "Load input binding" }));
  await screen.findByDisplayValue("first");
  fireEvent.change(screen.getByLabelText("Runtime profile"), { target: { value: "profile-v1" } });

  expect(screen.getByRole("option", { name: "Events · a1111111" })).toBeTruthy();
  expect(screen.getByRole("option", { name: "Events · b2222222" })).toBeTruthy();
  expect((screen.getByLabelText("Probe dataset") as HTMLSelectElement).value).toBe(historical.revision);
  fireEvent.click(screen.getByRole("button", { name: "Check Worker read" }));
  await screen.findByText("Worker read completed.");
  expect(JSON.parse(bodies[0]).dataset_revision).toBe(historical.revision);
  expect(JSON.parse(bodies[0]).algorithm).toBe("x_learner");
  expect(screen.getByText("X-Learner dependency")).toBeTruthy();
});

test("offers runs from SDK training metadata and changes mappings with the algorithm", async () => {
  const train = { name: "train", required: true };
  const kmeans = {
    name: "kmeans", registered: true, capabilities: [], input_views: [], problem_types: [],
    validated_profiles: [], limitations: [], example: { output: { bundle_uri: "/tmp/model" } },
    training: { ...xgboostSpec, roles: [train], labeled: false, requires_storage: false, column_mapping: "feature_count" },
  };
  const dnn = { ...kmeans, name: "dnn", training: { ...kmeans.training, labeled: true, column_mapping: "input_features",
    min_workers: 2, roles: [train, { name: "val", required: false }, { name: "test", required: false }] } };
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
    if (path.endsWith("/session")) return Response.json({ local_preview: true });
    if (path.endsWith("/capabilities")) return Response.json({ platform_metadata: true, submit: true, catalog: true });
    if (path.endsWith("/algorithms")) return Response.json([kmeans, dnn, { ...kmeans, name: "read_only", training: null }]);
    if (path.endsWith("/kmeans")) return Response.json(kmeans);
    if (path.endsWith("/dnn")) return Response.json(dnn);
    if (path.endsWith("/datasets")) return Response.json([{ revision: "data", name: "Events", columns: ["x", "label"] }]);
    return Response.json([]);
  }));
  render(<Studio />);
  fireEvent.click(await screen.findByRole("button", { name: "K-Means" }));
  fireEvent.click(await screen.findByRole("button", { name: "New run" }));
  const selector = await screen.findByLabelText("Algorithm");
  expect(screen.getByLabelText("File path")).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Storage"), { target: { value: "s3" } });
  fireEvent.change(screen.getByLabelText("Bucket"), { target: { value: "sample" } });
  fireEvent.change(screen.getByLabelText("Object key or prefix"), { target: { value: "train" } });
  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  const raw = (screen.getByLabelText("SDK inputs") as HTMLTextAreaElement).value;
  expect(JSON.parse(raw).train.ingestion.source.path).toBe("s3://sample/train");
  fireEvent.click(screen.getByRole("button", { name: "Form" }));
  expect((screen.getByLabelText("Bucket") as HTMLInputElement).value).toBe("sample");
  expect(screen.queryByRole("option", { name: "read_only" })).toBeNull();
  fireEvent.change(screen.getByLabelText("Training input"), { target: { value: "binding" } });
  fireEvent.change(await screen.findByLabelText("train dataset"), { target: { value: "data" } });
  expect(screen.queryByLabelText("train label")).toBeNull();
  fireEvent.change(selector, { target: { value: "dnn" } });
  expect(await screen.findByLabelText("train label")).toBeTruthy();
  expect(screen.getByLabelText("val dataset")).toBeTruthy();
  expect(screen.getByLabelText("test dataset")).toBeTruthy();
});

test("opens the local preview automatically without an authorization header", async () => {
  const fetch = vi.fn(async (path: string, options: RequestInit) => {
    if (path.endsWith("/session")) return Response.json({ local_preview: true });
    if (path.endsWith("/capabilities")) return Response.json({ platform_metadata: true, submit: true, catalog: true });
    if (path.startsWith("/api/platform/overview?")) return Response.json([]);
    if (path.endsWith("/algorithms")) return Response.json([
      { name: "xgboost", registered: true }, { name: "kmeans", registered: true },
    ]);
    if (path.endsWith("/algorithms/kmeans")) return Response.json({
      name: "kmeans", registered: true, capabilities: [], input_views: [], problem_types: [],
      validated_profiles: [], limitations: [], example: {},
    });
    throw new Error(`Unexpected request ${path}`);
  });
  vi.stubGlobal("fetch", fetch);
  render(<Studio />);
  await screen.findByRole("main", { name: "Overview" });
  expect(screen.queryByLabelText("Local access token")).toBeNull();
  await screen.findAllByText("No runs in this period.");
  expect(fetch.mock.calls.map(([path]) => path)).toEqual([
    "/api/session", "/api/capabilities", "/api/algorithms", expect.stringMatching(/^\/api\/platform\/overview\?days=7&timezone=/),
  ]);
  fireEvent.click(screen.getByRole("button", { name: "K-Means" }));
  await screen.findByRole("heading", { name: "K-Means" });
  fireEvent.change(screen.getByLabelText("Search algorithms"), { target: { value: "xgboost" } });
  fireEvent.click(screen.getByRole("link", { name: "Overview" }));
  fireEvent.click(screen.getByRole("button", { name: "K-Means" }));
  expect((screen.getByLabelText("Search algorithms") as HTMLInputElement).value).toBe("");
  expect(screen.getByRole("button", { name: "K-Means", current: true })).toBeTruthy();
  for (const [, options] of fetch.mock.calls) {
    expect(new Headers(options.headers).has("Authorization")).toBe(false);
  }
});

test("links activity filters and run status without loading individual runs", async () => {
  const ranges: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
    if (path.endsWith("/session")) return Response.json({ local_preview: true });
    if (path.endsWith("/capabilities")) return Response.json({ platform_metadata: true });
    if (path.startsWith("/api/platform/overview?")) {
      const days = new URL(path, "http://localhost").searchParams.get("days")!;
      ranges.push(days);
      return Response.json(Array.from({ length: Number(days) }, (_, index) => ({
        day: "2026-06-" + String(index + 1).padStart(2, "0"),
        training: index === 0 ? { succeeded: 2, result_unconfirmed: 1 } : {},
        prediction: index === 0 ? { failed: 4 } : {},
      })));
    }
    throw new Error(`Unexpected request ${path}`);
  }));
  render(<Studio />);
  await screen.findByRole("img", { name: /Train 3, Inference 4/ });
  expect(screen.getByRole("heading", { name: "Training success rate" })).toBeTruthy();
  expect(screen.getByText("Unconfirmed")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Filter inference runs" }));
  expect(screen.queryByText("Unconfirmed")).toBeNull();
  expect(screen.getByText("Total runs").previousElementSibling?.textContent).toBe("4");
  expect(ranges).toEqual(["7"]);
  fireEvent.click(screen.getByRole("button", { name: "30D" }));
  await screen.findByRole("img", { name: /Jun 30, Inference 0/ });
  expect(ranges).toEqual(["7", "30"]);
});

test("changes language and theme without losing the draft and serializes project preference writes", async () => {
  const patches: unknown[] = [];
  let saved = { locale: "en", theme: "system", density: "comfortable", navigation: "expanded" };
  let releaseFirst!: () => void;
  const firstResponse = new Promise<void>((resolve) => { releaseFirst = resolve; });
  const algorithm = {
    name: "xgboost", registered: true, training: xgboostSpec, capabilities: [], input_views: [],
    problem_types: [], validated_profiles: [], limitations: [], example: {},
  };
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit) => {
    if (path.endsWith("/session")) return Response.json({ local_preview: true });
    if (path.endsWith("/capabilities")) return Response.json({ catalog: true, preferences_storage: "project" });
    if (path.endsWith("/algorithms")) return Response.json([algorithm]);
    if (path.endsWith("/algorithms/xgboost")) return Response.json(algorithm);
    if (path.endsWith("/preferences")) {
      if (options.method === "PATCH") {
        const patch = JSON.parse(String(options.body));
        patches.push(patch);
        if (patches.length === 1) await firstResponse;
        saved = { ...saved, ...patch };
      }
      return Response.json({ scope: "project", preferences: saved });
    }
    throw new Error(`Unexpected request ${path}`);
  }));
  const first = render(<Studio />);
  const raw = '{"model":{"seed":9007199254740993}}';
  fireEvent.click(await screen.findByRole("button", { name: "Configure" }));
  fireEvent.change(await screen.findByLabelText("Configuration JSON"), { target: { value: raw } });
  const chinese = screen.getByRole("button", { name: "简体中文" }) as HTMLButtonElement;
  await waitFor(() => expect(chinese.disabled).toBe(false));
  fireEvent.click(chinese);
  fireEvent.click(screen.getByRole("button", { name: "使用深色主题" }));
  expect((screen.getByLabelText("配置 JSON") as HTMLTextAreaElement).value).toBe(raw);
  expect(document.documentElement.lang).toBe("zh-CN");
  expect(first.container.querySelector(".studio")?.getAttribute("data-theme")).toBe("dark");
  expect(patches).toEqual([{ locale: "zh-CN" }]);
  await act(async () => { releaseFirst(); });
  await waitFor(() => expect(patches).toEqual([{ locale: "zh-CN" }, { theme: "dark" }]));
  first.unmount();
  const reopened = render(<Studio />);
  fireEvent.click(await screen.findByRole("button", { name: "配置" }));
  await screen.findByLabelText("配置 JSON");
  expect(reopened.container.querySelector(".studio")?.getAttribute("data-theme")).toBe("dark");
});

test("restores catalog preferences from the browser without calling the project preferences API", async () => {
  const key = "tributo.studio.preferences";
  const storage = new Map([[key, JSON.stringify({
    locale: "en", theme: "system", density: "compact", navigation: "collapsed",
  })]]);
  vi.stubGlobal("localStorage", {
    getItem: (name: string) => storage.get(name) ?? null,
    setItem: (name: string, value: string) => storage.set(name, value),
  });
  const fetch = vi.fn(async (path: string) => {
    if (path.endsWith("/session")) return Response.json({ local_preview: true });
    if (path.endsWith("/capabilities")) return Response.json({ preferences_storage: "browser" });
    throw new Error(`Unexpected request ${path}`);
  });
  vi.stubGlobal("fetch", fetch);
  const first = render(<Studio />);
  fireEvent.click(await screen.findByRole("button", { name: "Use light theme" }));
  expect(JSON.parse(storage.get(key) ?? "{}")).toEqual({ locale: "en", theme: "light" });
  first.unmount();
  const reopened = render(<Studio />);
  const light = await screen.findByRole("button", { name: "Use light theme" });
  await waitFor(() => expect(light.getAttribute("aria-pressed")).toBe("true"));
  expect(reopened.container.querySelector(".studio")?.getAttribute("data-theme")).toBe("light");
  expect(fetch.mock.calls.map(([path]) => path)).toEqual([
    "/api/session", "/api/capabilities", "/api/session", "/api/capabilities",
  ]);
});

test("ignores a delayed binding response after disconnecting and reconnecting", async () => {
  const algorithm = {
    name: "xgboost", registered: true, training: xgboostSpec, stability: "stable", capabilities: [], input_views: [],
    problem_types: [], validated_profiles: [], limitations: [], can_validate: true,
    example: {},
  };
  const dataset = { revision: "dataset-v1", name: "Events", columns: ["first", "label"] };
  const binding = { revision: "binding-v1", roles: {
    train: { revision: dataset.revision, features: ["first"], label: "label" },
  } };
  let requestSignal: AbortSignal | null | undefined;
  let resolveBinding!: (response: Response) => void;
  const delayedBinding = new Promise<Response>((resolve) => { resolveBinding = resolve; });
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit) => {
    if (path.split("?")[0].endsWith("/connections")) return Response.json({ items: [], targets: [], manual: true });
    if (path.endsWith("/capabilities")) return Response.json({ catalog: true, config_validation: true, platform_metadata: true });
    if (path.endsWith("/algorithms")) return Response.json([algorithm]);
    if (path.endsWith("/algorithms/xgboost")) return Response.json(algorithm);
    if (path.endsWith("/datasets")) return Response.json([dataset]);
    if (path.endsWith("/profiles")) return Response.json([]);
    if (path.includes("/bindings?")) return Response.json([binding]);
    if (path.endsWith("/binding-v1")) {
      requestSignal = options.signal;
      // Simulate a response that was already in flight when cancellation occurred.
      return delayedBinding;
    }
    throw new Error(`Unexpected request ${path}`);
  }));

  render(<Studio />);
  function connect(token: string) {
    fireEvent.change(screen.getByLabelText("Local access token"), { target: { value: token } });
    fireEvent.click(screen.getByRole("button", { name: "Connect" }));
  }

  await screen.findByLabelText("Local access token");
  connect("first-token");
  fireEvent.click(await screen.findByRole("link", { name: "Algorithms" }));
  fireEvent.click(await screen.findByRole("tab", { name: "Inputs" }));
  fireEvent.change(await screen.findByLabelText("Saved input binding"), { target: { value: binding.revision } });
  fireEvent.click(screen.getByRole("button", { name: "Load input binding" }));
  expect(requestSignal?.aborted).toBe(false);
  fireEvent.click(screen.getByRole("button", { name: "End session" }));
  expect(requestSignal?.aborted).toBe(true);

  connect("second-token");
  fireEvent.click(await screen.findByRole("link", { name: "Algorithms" }));
  fireEvent.click(await screen.findByRole("tab", { name: "Inputs" }));
  await screen.findByLabelText("train dataset");
  await act(async () => { resolveBinding(Response.json(binding)); });
  expect((screen.getByLabelText("train dataset") as HTMLSelectElement).value).toBe("");
  expect(screen.queryByLabelText("Ordered features")).toBeNull();
});

test("reports missing packages and only copies a terminal command", async () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  const algorithm = { name: "xgboost", registered: true, training: xgboostSpec, stability: "stable",
    capabilities: [], input_views: [], problem_types: [], validated_profiles: [], limitations: [],
    example: {}, missing_dependencies: ["xgboost>=2.1"] };
  const fetch = vi.fn(async (path: string, options?: RequestInit) => {
    if (path.endsWith("/session")) return Response.json({ local_preview: true });
    if (path.endsWith("/capabilities")) return Response.json({ catalog: true, submit: true, platform_metadata: true, local_examples: true });
    if (path.endsWith("/algorithms")) return Response.json([algorithm]);
    if (path.endsWith("/algorithms/xgboost")) return Response.json(algorithm);
    return Response.json([]);
  });
  vi.stubGlobal("fetch", fetch);
  window.history.replaceState(null, "", "/algorithms?algorithm=xgboost");
  render(<Studio />);
  await screen.findByText(/does not support installing packages with pip/);
  expect(screen.getByText("xgboost>=2.1")).toBeTruthy();
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Try example" }).disabled).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "Copy command" }));
  await screen.findByText("Copied");
  expect(writeText).toHaveBeenCalledWith("uv run --project server --locked --extra full tributo-server studio --studio-dist studio/dist");
  expect(fetch.mock.calls.every(([, options]) => !options?.method)).toBe(true);
});

test("opens a local example on Review and sends the tuning switch to preflight only", async () => {
  const checked: unknown[] = [];
  const algorithm = { name: "xgboost", registered: true, training: xgboostSpec, stability: "stable",
    capabilities: [], input_views: [], problem_types: [], validated_profiles: [], limitations: [], can_validate: true,
    example: { training: { num_rounds: 3 } } };
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit = {}) => {
    if (path.endsWith("/session")) return Response.json({ local_preview: true });
    if (path.endsWith("/capabilities")) return Response.json({ catalog: true, submit: true, platform_metadata: true, local_examples: true });
    if (path.endsWith("/algorithms")) return Response.json([algorithm]);
    if (path.endsWith("/algorithms/xgboost")) return Response.json(algorithm);
    if (path.endsWith("/profiles")) return Response.json([{ id: "a", name: "CPU", kind: "local", revision: "a1" }]);
    if (path.endsWith("/examples/xgboost")) return Response.json({
      config: { output: { bundle_uri: "/demo/bundle" }, ray: { storage_path: "/demo/checkpoints" } },
      inputs: { train: { ingestion: { source: { type: "parquet", path: "/demo/train.parquet" } }, features: ["a"], label: "label" } },
      grid: ["model.max_depth", [2, 3, 4]],
    });
    if (path.endsWith("/runs/validate")) {
      checked.push(JSON.parse(String(options.body)));
      return Response.json({ valid: true });
    }
    return Response.json([]);
  }));
  render(<Studio />);
  fireEvent.click(await screen.findByRole("link", { name: "Algorithms" }));
  fireEvent.click(await screen.findByRole("button", { name: "Try example" }));
  const tune = await screen.findByLabelText("Hyperparameter tuning") as HTMLInputElement;
  expect(tune.checked).toBe(false);
  expect((screen.getByRole("button", { name: "Submit training" }) as HTMLButtonElement).disabled).toBe(false);
  fireEvent.click(tune);
  const level = screen.getByLabelText("Log level") as HTMLSelectElement;
  expect(level.value).toBe("INFO");
  fireEvent.change(level, { target: { value: "WARNING" } });
  fireEvent.click(screen.getByRole("button", { name: "Check parameters" }));
  await waitFor(() => expect(checked).toEqual([expect.objectContaining({ example: true, tune: true, profile_revision: "a1", log_level: "WARNING" })]));
});

test("prefills the held-out example and ordered prediction columns", async () => {
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
    if (path.endsWith("/models")) return Response.json({ versions: [{
      id: "v1", algorithm: "xgboost", batch_supported: true,
      example: { path: "/demo/inference.parquet", features: ["y", "x"] },
      input_signature: { input_fields: [{ name: "features", shape: ["batch", 2], dtype: "float32" }] },
    }], aliases: {} });
    return Response.json([]);
  }));
  render(<PredictionWorkspace token="" session={{ requests: new Map(), abort: new AbortController() }} initialModel="v1" />);
  await screen.findByText(/Example inference/);
  expect((screen.getByLabelText("Local test Parquet path") as HTMLInputElement).value).toBe("/demo/inference.parquet");
  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  const input = JSON.parse((screen.getByLabelText("Input binding") as HTMLTextAreaElement).value);
  expect(input.tensors[0].columns).toEqual(["y", "x"]);
  expect(input.passthrough_columns).toEqual(["row_id"]);
});

test("recovers an active task, filters its logs and cancels only its current attempt", async () => {
  let cancelled = false;
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit = {}) => {
    if (path.endsWith("/runs/active")) return Response.json([{ id: "run-a", attempt_id: "attempt-b", state: "running",
      algorithm: "dnn", created_at: new Date(Date.now() - 400000).toISOString(), workers: 2, cpus: 1, cancel_requested: cancelled }]);
    if (path.endsWith("/attempts/attempt-b/logs")) return Response.json({ lines: ["INFO Epoch 1/2", "WARNING Retry"], log_level: "INFO" });
    if (path.endsWith("/runs/run-a/cancel?attempt_id=attempt-b") && options.method === "POST") cancelled = true;
    return Response.json([]);
  }));
  render(<TrainingRuns token="" monitoring run="" select={vi.fn()} />);
  await screen.findByText(/Epoch 1/);
  expect(screen.getByText(/No new progress/)).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Filter log level"), { target: { value: "WARNING" } });
  expect(screen.queryByText(/Epoch 1/)).toBeNull();
  expect(screen.getByText(/WARNING Retry/)).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  await screen.findByText("Cancelling");
  expect(cancelled).toBe(true);
});

test("offers inline actions and shows only safe database details with an edit shortcut", async () => {
  const items = [{
    id: "a", revision: "db1", name: "Events", location: "db:19030", display_location: "db:19030/studio",
    settings: { kind: "doris", host: "db", port: 19030, http_port: 18030, database: "studio",
      credential_ref: "DORIS", unknown: "unexpected-field" },
  }];
  const fetch = vi.fn(async (path: string) => Response.json(path.endsWith("/check")
    ? { connected: true } : { items, manual: true, targets: [] }));
  vi.stubGlobal("fetch", fetch);
  render(<DataWorkspace token="" />);
  const row = within((await screen.findByTitle("db:19030/studio")).closest("tr")!);
  expect(row.getByText("HTTP port 18030")).toBeTruthy();
  expect(row.getByRole("button", { name: "Copy location · db:19030/studio" })).toBeTruthy();
  expect(row.getByText("Apache Doris")).toBeTruthy();
  expect(within(row.getAllByRole("cell")[5]).getAllByRole("button").map((button) => button.getAttribute("aria-label"))).toEqual([
    "Details · Events", "Check connection · Events", "Edit · Events", "Remove · Events",
  ]);
  fireEvent.click(row.getByRole("button", { name: "Check connection · Events" }));
  await row.findByText("Passed");
  fireEvent.click(row.getByRole("button", { name: "Details · Events" }));
  const info = within(screen.getByRole("dialog", { name: "Connection details" }));
  for (const text of ["DORIS", "studio", "19030", "18030", "Passed", "db:19030/studio"]) expect(info.getByText(text)).toBeTruthy();
  expect(info.queryByText("unexpected-field")).toBeNull();
  expect(info.queryByRole("textbox")).toBeNull();
  fireEvent.click(info.getByRole("button", { name: "Edit connection" }));
  const editor = within(screen.getByRole("dialog", { name: "Edit connection" }));
  expect((editor.getByLabelText(/^Host/) as HTMLInputElement).value).toBe("db");
  fireEvent.click(editor.getByRole("button", { name: "Cancel" }));
  const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
  fireEvent.click(row.getByRole("button", { name: "Remove · Events" }));
  expect(confirm).toHaveBeenCalledWith("Remove connection? Events");
  expect(fetch.mock.calls.map(([path]) => path)).toEqual(["/api/platform/connections?include_datasets=true", "/api/platform/connections/check"]);
});

test("shows a busy check icon and restores the pulse with each connection result", async () => {
  const items = [{ id: "a", revision: "v1", name: "Disk", location: "/tmp", settings: { kind: "local" } }];
  let finish!: (response: Response) => void;
  vi.stubGlobal("fetch", vi.fn(async (path: string) => path.endsWith("/check")
    ? new Promise<Response>((resolve) => { finish = resolve; })
    : Response.json({ items, manual: true, targets: [] })));
  render(<DataWorkspace token="" />);
  const check = await screen.findByRole<HTMLButtonElement>("button", { name: "Check connection · Disk" });
  const icon = () => check.querySelector("path")!.getAttribute("d");
  const pulse = icon();
  expect(check.dataset.state).toBe("Unchecked");
  for (const state of ["Failed", "Passed"]) {
    fireEvent.click(check);
    expect(check.disabled).toBe(true);
    expect(check.getAttribute("aria-busy")).toBe("true");
    expect(icon()).not.toBe(pulse);
    finish(state === "Passed" ? Response.json({ connected: true }) : Response.json({ detail: "Unavailable" }, { status: 502 }));
    await screen.findByText(state);
    expect(check.disabled).toBe(false);
    expect(check.dataset.state).toBe(state);
    expect(icon()).toBe(pulse);
  }
});

test("shows Iceberg catalog details and the exact linked storage revision", async () => {
  const items = [
    { id: "store", revision: "v2", name: "MinIO", location: "s3://example", settings: { kind: "s3", bucket: "example" } },
    { id: "ice", revision: "v3", name: "Lake", location: "http://catalog/iceberg", settings: {
      kind: "iceberg", catalog: "studio", catalog_type: "rest", warehouse: "default_catalog", storage_revision: "v2" } },
    { id: "old", revision: "v4", name: "Archive", location: "http://catalog/old",
      settings: { kind: "iceberg", catalog: "old", storage_revision: "v1" } },
  ];
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ items, manual: true, targets: [] })));
  render(<DataWorkspace token="" />);
  fireEvent.click(await screen.findByRole("button", { name: "Details · Lake" }));
  const details = within(screen.getByRole("dialog", { name: "Connection details" }));
  for (const text of ["studio", "REST", "default_catalog", "MinIO", "s3://example"]) expect(details.getByText(text)).toBeTruthy();
  fireEvent.click(details.getByRole("button", { name: "Close" }));
  fireEvent.click(screen.getByRole("button", { name: "Details · Archive" }));
  const previous = within(screen.getByRole("dialog", { name: "Connection details" }));
  expect(previous.getByText("Previous revision")).toBeTruthy();
  expect(previous.queryByText("MinIO")).toBeNull();
});

test("searches both S3 settings and shows the historical storage used by Iceberg", async () => {
  const items = [
    { id: "store", revision: "v2", name: "MinIO", location: "s3://new/observations", settings: {
      kind: "s3", bucket: "new", prefix: "observations", region: "us-east-1", endpoint: "http://localhost:19000" } },
    { id: "ice", revision: "v3", name: "Lake", location: "http://localhost:19001/iceberg",
      storage: { name: "Original", location: "s3://original/lake", previous: true },
      settings: { kind: "iceberg", catalog: "studio", catalog_type: "rest", warehouse: "forest", storage_revision: "v1" } },
  ];
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ items, manual: true, targets: [] })));
  render(<DataWorkspace token="" />);
  await screen.findByText("REST · studio");
  expect(screen.getByText("forest · Original")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Details · Lake" }));
  const modal = within(screen.getByRole("dialog"));
  expect(modal.getByTitle("s3://original/lake")).toBeTruthy();
  expect(modal.queryByTitle("s3://new/observations")).toBeNull();
  fireEvent.click(modal.getByRole("button", { name: "Close" }));
  for (const value of ["us-east", "19000", "observations"]) {
    fireEvent.change(screen.getByLabelText("Search connections"), { target: { value } });
    expect(screen.getByText("http://localhost:19000")).toBeTruthy();
    expect(screen.getByText("us-east-1")).toBeTruthy();
    expect(screen.queryByText("REST · studio")).toBeNull();
  }
});

test("only associates the last connection check with the saved, unchanged revision", async () => {
  const saved: Record<string, unknown>[] = [];
  vi.stubGlobal("fetch", vi.fn(async (path: string, options: RequestInit = {}) => {
    if (path.endsWith("/connections/check")) return Response.json({ connected: true });
    if (options.method === "POST" || options.method === "PUT") {
      const settings = JSON.parse(String(options.body));
      const item = { id: "s3", revision: options.method === "POST" ? "v1" : "v2",
        name: settings.bucket, location: "s3://" + settings.bucket, settings };
      saved[0] = item;
      return Response.json(item);
    }
    return Response.json({ manual: true, items: saved, targets: [] });
  }));
  render(<DataWorkspace token="" />);
  fireEvent.click(await screen.findByRole("button", { name: /New connection/ }));
  fireEvent.click(screen.getByRole("button", { name: "S3 compatible" }));
  fireEvent.change(screen.getByLabelText(/Bucket/), { target: { value: "sample" } });
  const check = async () => {
    fireEvent.click(screen.getByRole("button", { name: "Check connection" }));
    await screen.findByText("Server connection succeeded.");
  };
  await check();
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await screen.findByText("Passed");
  fireEvent.click(screen.getByRole("button", { name: "Edit · sample" }));
  await check();
  fireEvent.change(screen.getByLabelText(/Bucket/), { target: { value: "another" } });
  expect(screen.queryByText("Server connection succeeded.")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await screen.findByTitle("s3://another");
  expect(screen.queryByText("Passed")).toBeNull();
  expect(screen.getByText("Unchecked")).toBeTruthy();
});

test("preflight and submission keep the exact search grid numbers", async () => {
  const grid = '{"model.seed":[9007199254740992,9007199254740993]}';
  const rayOptions = '{"train":{"trainer":{"future":9007199254740993}}}';
  const requests: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (path: string, init?: RequestInit) => {
    if (path.endsWith("/profiles")) return Response.json([{ revision: "cpu", kind: "local", name: "CPU" }]);
    if (path.endsWith("/runs/validate") || path.endsWith("/runs")) {
      requests.push(String(init?.body));
      return Response.json(path.endsWith("/validate") ? { valid: true } : { id: "run-1" });
    }
    return Response.json([]);
  }));
  const openRun = vi.fn();
  render(<TrainingInputs token="" workflow="xgboost" spec={xgboostSpec} openRun={openRun}
    sdkDraft='{"train":{"ingestion":{"source":{"type":"parquet","path":"/train.parquet"}},"features":["x"],"label":"target"}}'
    configuration='{"output":{"bundle_uri":"/model"},"ray":{"storage_path":"/checkpoints"}}'
    guided={{ setup: { step: "Review", inputMode: "sdk", workers: "1", cpus: "1", profile: "cpu", binding: "",
      rayOptions, search: {action:"fit", grid, metric:"", mode:"", concurrency:1, seconds:""} },
      configurationValidated: true, updateSetup: vi.fn(), saveDraft: vi.fn(), parameters: null, chooseAlgorithm: null }} />);
  fireEvent.click(await screen.findByRole("button", { name: "Submit training" }));
  await waitFor(() => expect(openRun).toHaveBeenCalledWith("run-1"));
  expect(requests).toHaveLength(2);
  for (const body of requests) {
    expect(body).toContain(`"grid":${grid}`);
    expect(body).toContain(`"ray_options":${rayOptions}`);
  }
});

test("blocks submission after a failed preflight until a fresh check passes", async () => {
  let valid = false;
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
    if (path.endsWith("/profiles")) return Response.json([{ revision: "cpu", kind: "local", name: "CPU" }]);
    if (path.endsWith("/runs/validate")) return valid ? Response.json({ valid }) :
      Response.json({ detail: "Storage unavailable" }, { status: 422 });
    return Response.json([]);
  }));
  const display = (uri: string) => <TrainingInputs token="" workflow="xgboost" spec={xgboostSpec} openRun={vi.fn()}
    sdkDraft='{"train":{"ingestion":{"source":{"type":"parquet","path":"/train.parquet"}},"features":["x"],"label":"target"}}'
    configuration={JSON.stringify({ output: { bundle_uri: uri }, ray: { storage_path: "/checkpoints" } })}
    guided={{ setup: { step: "Review", inputMode: "sdk", workers: "1", cpus: "1", profile: "cpu", binding: "" },
      configurationValidated: true, updateSetup: vi.fn(), saveDraft: vi.fn(), parameters: null, chooseAlgorithm: null }} />;
  const view = render(display("s3://sample/"));
  const submit = await screen.findByRole<HTMLButtonElement>("button", { name: "Submit training" });
  const check = screen.getByRole<HTMLButtonElement>("button", { name: "Check parameters" });
  expect(submit.disabled).toBe(true);
  expect(check.disabled).toBe(true);
  expect(screen.queryByText("Verified")).toBeNull();
  view.rerender(display("s3://sample/models"));
  expect(submit.disabled).toBe(false);
  fireEvent.click(check);
  await screen.findByText("Storage unavailable");
  expect(screen.queryByText("Verified")).toBeNull();
  expect(submit.disabled).toBe(true);
  await waitFor(() => expect(check.disabled).toBe(false));
  valid = true;
  fireEvent.click(check);
  await screen.findByText("Parameters verified.");
  expect(screen.getByText("Verified")).toBeTruthy();
  await waitFor(() => expect(submit.disabled).toBe(false));
});
