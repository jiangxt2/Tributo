import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { DataWorkspace, PredictionWorkspace, RuntimeWorkspace, TrainingInputs, TrainingRuns } from "./platform";
import { Studio } from "./main";

afterEach(() => {
  cleanup();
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
      { revision: "profile-1", name: "Local", prediction_available: true },
      { revision: "profile-2", name: "Remote", prediction_available: false },
    ]);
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
  render(<PredictionWorkspace token="test-token" session={{ requests: new Map(), abort: new AbortController() }} />);
  await screen.findByRole("option", { name: "Alias · current" });
  await screen.findByRole("option", { name: "Local" });
  expect(screen.queryByRole("option", { name: "Remote" })).toBeNull();
  fireEvent.change(screen.getByLabelText("Model or alias"), { target: { value: "current" } });
  fireEvent.change(screen.getByLabelText("Runtime profile"), { target: { value: "profile-1" } });
  fireEvent.change(screen.getByLabelText("Local test Parquet path"), { target: { value: "/tmp/test.parquet" } });
  fireEvent.change(screen.getByLabelText("Input binding"), { target: { value: '{"tensors":[]}' } });
  fireEvent.change(screen.getByLabelText("Output binding"), { target: { value: '{"tensors":[]}' } });
  vi.useFakeTimers();
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Submit prediction" })); });
  expect(screen.getByRole("heading", { name: "Attempt 1 · running" })).toBeTruthy();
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
  expect(screen.getByRole("heading", { name: "Attempt 1 · succeeded" })).toBeTruthy();
  expect(screen.getByText("part.parquet")).toBeTruthy();
  await act(async () => { await vi.advanceTimersByTimeAsync(8000); });
  expect(details).toBe(2);
  expect(submitted).toEqual([expect.objectContaining({
    alias: "current", profile_revision: "profile-1", input_path: "/tmp/test.parquet",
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
    fireEvent.click(await screen.findByRole("button", { name: "Models" }));
    fireEvent.click(await screen.findByRole("tab", { name: "Predictions" }));
    await screen.findByRole("option", { name: /xgboost/ });
    await screen.findByRole("option", { name: "Local" });
    fireEvent.change(screen.getByLabelText("Model or alias"), { target: { value: "version-1" } });
    fireEvent.change(screen.getByLabelText("Runtime profile"), { target: { value: "profile-1" } });
    fireEvent.change(screen.getByLabelText("Local test Parquet path"), { target: { value: "/tmp/test.parquet" } });
    fireEvent.change(screen.getByLabelText("Input binding"), { target: { value: input } });
    fireEvent.change(screen.getByLabelText("Output binding"), { target: { value: '{"tensors":[]}' } });
    fireEvent.click(screen.getByRole("button", { name: "Submit prediction" }));
  }

  const original = '{"tensors":[{"tensor_name":"features","columns":["signal"]}]}';
  const reformatted = '{ "tensors": [{ "columns": ["signal"], "tensor_name": "features" }] }';
  await submitPrediction(original);
  await screen.findByRole("alert");
  fireEvent.click(screen.getByRole("button", { name: "Models" }));
  expect(screen.queryByRole("heading", { name: "Batch predictions" })).toBeNull();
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
    if (path.endsWith("/runs") && options.method === "POST") {
      bodies.push(String(options.body));
      return Response.json({ id: "run-1" });
    }
    return Response.json([]);
  }));
  render(<TrainingInputs token="test-token" workflow="xgboost" configuration={config} openRun={openRun} />);
  fireEvent.change(await screen.findByLabelText("Runtime profile"), { target: { value: "cpu-v1" } });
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
    if (path.endsWith("/runs")) {
      submitted.push(JSON.parse(String(options.body)).binding_revision);
      return Response.json({ id: "run-b" });
    }
    return Response.json(saved);
  }));
  render(<TrainingInputs token="test-token" workflow="xgboost" configuration="{}" openRun={vi.fn()} />);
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
    if (path.endsWith("/runs")) {
      keys.push(JSON.parse(String(options.body)).request_key);
      if (keys.length === 1) throw new Error("Response lost");
      return Response.json({ id: "run-1" });
    }
    return Response.json([]);
  }));
  const panel = () => (
    <TrainingInputs token="test-token" workflow="xgboost" configuration="{}" openRun={openRun}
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
  render(<DataWorkspace token="test-token" />);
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
      : path.endsWith("/targets") ? { sources: [], clusters: ["old", "new"] }
      : path.endsWith("/datasets") ? [{ revision: "dataset-v1", name: "Events" }]
      : { resources: "sufficient_capacity", evidence: {
        read: true, reason: "Worker read completed.", algorithm_dependency: "verified", packages: {},
      } };
    return new Response(JSON.stringify(payload), { status: 200 });
  }));
  render(<RuntimeWorkspace token="test-token" />);
  const profile = await screen.findByLabelText("Existing profile");
  fireEvent.change(profile, { target: { value: "one" } });
  fireEvent.change(screen.getByLabelText("Probe dataset"), { target: { value: "dataset-v1" } });
  fireEvent.click(screen.getByRole("button", { name: "Check Worker read" }));
  await screen.findAllByText(/verified/i);
  fireEvent.change(profile, { target: { value: "two" } });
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
  render(<DataWorkspace token="test-token" />);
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
  render(<TrainingInputs token="test-token" workflow="xgboost" configuration={configuration} />);
  fireEvent.change(await screen.findByLabelText("Saved input binding"), { target: { value: "binding-v1" } });
  fireEvent.click(screen.getByRole("button", { name: "Load input binding" }));
  await screen.findByDisplayValue("second, first");
  expect((screen.getByLabelText("train label") as HTMLSelectElement).value).toBe("label");
  fireEvent.click(screen.getByRole("button", { name: "Save input binding" }));
  await screen.findByText("Dataset binding saved.");
  expect(bodies[0]).toContain(`"configuration":${configuration}`);
  expect(JSON.parse(bodies[0]).roles.train.features).toEqual(["second", "first"]);
});

test("keeps algorithm JSON across workspaces and clears it on disconnect", async () => {
  const algorithm = {
    name: "xgboost", registered: true, stability: "stable", capabilities: [], input_views: [],
    problem_types: [], validated_profiles: [], limitations: [], can_validate: true,
    example: { training: { num_rounds: 3 } },
  };
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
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
  await screen.findByRole("heading", { name: "Workspace" });
  fireEvent.click(screen.getByRole("button", { name: "Algorithms" }));
  await screen.findByText("Registered", { exact: true });
  fireEvent.click(screen.getByRole("button", { name: "Configure" }));
  fireEvent.change(await screen.findByLabelText("Configuration JSON"), { target: { value: raw } });
  fireEvent.click(screen.getByRole("button", { name: "Data" }));
  fireEvent.click(await screen.findByRole("tab", { name: "Sources" }));
  fireEvent.change(screen.getByLabelText("Connection name"), { target: { value: "Local events" } });
  fireEvent.click(screen.getByRole("button", { name: "Algorithms" }));
  fireEvent.click(await screen.findByRole("button", { name: "Configure" }));
  expect((await screen.findByLabelText("Configuration JSON") as HTMLTextAreaElement).value).toBe(raw);
  fireEvent.click(screen.getByRole("button", { name: "Data" }));
  expect((screen.getByLabelText("Connection name") as HTMLInputElement).value).toBe("Local events");
  fireEvent.click(screen.getByRole("button", { name: "End session" }));
  connect();
  await screen.findByRole("heading", { name: "Workspace" });
  fireEvent.click(screen.getByRole("button", { name: "Algorithms" }));
  fireEvent.click(await screen.findByRole("button", { name: "Configure" }));
  expect(JSON.parse((await screen.findByLabelText("Configuration JSON") as HTMLTextAreaElement).value))
    .toEqual(algorithm.example);
});

test("opens a recent run from the overview and filters loaded runs by status and ID", async () => {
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
  fireEvent.click(await screen.findByRole("checkbox", { name: "Select run first-run" }));
  expect(screen.queryByRole("checkbox", { name: "Select run running-run" })).toBeNull();
  expect(requests).toEqual([]);
  fireEvent.click(screen.getByRole("checkbox", { name: "Select run second-run" }));
  fireEvent.click(screen.getByRole("button", { name: "Compare selected runs" }));
  await screen.findByRole("heading", { name: "Run comparison" });
  expect(screen.getByRole("row", { name: "train-logloss 0.3 0.5" })).toBeTruthy();
  expect(requests).toEqual(["/api/platform/runs/first-run", "/api/platform/runs/second-run"]);
});

test("carries a selected dataset into training and a fixed model version into prediction", async () => {
  const dataset = {
    id: "dataset", revision: "dataset-v1", name: "Dataset", source_revision: "source-v1",
    table: "events", columns: ["signal", "label"],
  };
  const algorithm = {
    name: "xgboost", registered: true, capabilities: [], input_views: [],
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
    if (path.endsWith("/models")) return Response.json({ versions: [{
      id: "version-1", algorithm: "xgboost", batch_supported: true,
      bundle: { canonical_uri: "/tmp/example" }, metrics: {},
    }], aliases: {} });
    return Response.json([]);
  }));
  render(<Studio />);
  fireEvent.click(await screen.findByRole("button", { name: "Data" }));
  fireEvent.click(await screen.findByRole("button", { name: "Dataset" }));
  fireEvent.click(screen.getByRole("button", { name: "Train with this dataset" }));
  expect((await screen.findByLabelText("train dataset") as HTMLSelectElement).value).toBe("dataset-v1");
  fireEvent.click(screen.getByRole("button", { name: "Models" }));
  fireEvent.change(await screen.findByLabelText("Model version"), { target: { value: "version-1" } });
  fireEvent.click(screen.getByRole("button", { name: "Predict with this version" }));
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

  render(<TrainingInputs token="test-token" workflow="x_learner" configuration="{}" />);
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

test("opens the local preview automatically without an authorization header", async () => {
  const overviewPaths = ["/api/platform/datasets", "/api/platform/profiles", "/api/platform/sources"];
  const fetch = vi.fn(async (path: string, options: RequestInit) => {
    if (path.endsWith("/session")) return Response.json({ local_preview: true });
    if (path.endsWith("/capabilities")) return Response.json({ platform_metadata: true });
    if (overviewPaths.includes(path)) return Response.json([]);
    throw new Error(`Unexpected request ${path}`);
  });
  vi.stubGlobal("fetch", fetch);
  render(<Studio />);
  await screen.findByRole("heading", { name: "Workspace" });
  expect(screen.queryByLabelText("Local access token")).toBeNull();
  const paths = fetch.mock.calls.map(([path]) => path);
  expect(paths.slice(0, 2)).toEqual(["/api/session", "/api/capabilities"]);
  expect(paths.slice(2).sort()).toEqual(overviewPaths);
  for (const [, options] of fetch.mock.calls) {
    expect(new Headers(options.headers).has("Authorization")).toBe(false);
  }
});

test("changes language and theme without losing the draft and serializes project preference writes", async () => {
  const patches: unknown[] = [];
  let saved = { locale: "en", theme: "system", density: "comfortable", navigation: "expanded" };
  let releaseFirst!: () => void;
  const firstResponse = new Promise<void>((resolve) => { releaseFirst = resolve; });
  const algorithm = {
    name: "xgboost", registered: true, capabilities: [], input_views: [],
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
    name: "xgboost", registered: true, stability: "stable", capabilities: [], input_views: [],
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
  fireEvent.click(await screen.findByRole("button", { name: "Algorithms" }));
  fireEvent.click(await screen.findByRole("tab", { name: "Inputs" }));
  fireEvent.change(await screen.findByLabelText("Saved input binding"), { target: { value: binding.revision } });
  fireEvent.click(screen.getByRole("button", { name: "Load input binding" }));
  expect(requestSignal?.aborted).toBe(false);
  fireEvent.click(screen.getByRole("button", { name: "End session" }));
  expect(requestSignal?.aborted).toBe(true);

  connect("second-token");
  fireEvent.click(await screen.findByRole("button", { name: "Algorithms" }));
  fireEvent.click(await screen.findByRole("tab", { name: "Inputs" }));
  await screen.findByLabelText("train dataset");
  await act(async () => { resolveBinding(Response.json(binding)); });
  expect((screen.getByLabelText("train dataset") as HTMLSelectElement).value).toBe("");
  expect(screen.queryByLabelText("Ordered features")).toBeNull();
});
