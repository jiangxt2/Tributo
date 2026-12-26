import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { Studio } from "./main";
import { TrainingInputs } from "./platform";

const fields = ["row_id", "a", "b", "label"].map((name) => ({ name, type: "int32", nullable: false }));
const spec = {
  column_mapping: null,
  roles: [{ name: "train", required: true }],
  min_workers: 1,
  max_workers: 2,
  min_cpus: 1,
  labeled: true,
  requires_storage: false,
};
const algo = {
  name: "xgboost",
  registered: true,
  capabilities: [],
  limitations: [],
  problem_types: [],
  validated_profiles: [],
  input_views: [],
  training: spec,
  example: { output: { bundle_uri: "/tmp/model" } },
};
const definition = {
  name: "Forest",
  connection: { revision: "disk", resource: "input.parquet" },
  columns: fields.map((f) => f.name),
  features: ["a", "b"],
  label: "label",
  identity: "row_id",
  steps: [],
};
const item = {
  name: definition.name,
  definition,
  source_name: "Disk",
  location: "/test-data/forest/input.parquet",
  kind: "local",
  revision: "revision-1",
  version: 1,
  schema: fields,
  input_schema: fields,
  updated_at: "2026-12-25T00:00:00Z",
};
const sample = {
  schema: fields,
  rows: [[0, 2, 3, 1]],
  stats: fields.map((f) => ({ name: f.name, missing: 0, distinct: 1, distribution: [{ label: "0", count: 1 }] })),
};

const lake = {
  ...item,
  name: "Lake",
  revision: "revision-2",
  kind: "iceberg",
  source_name: "Iceberg",
  location: "studio.forest.train",
  catalog_uri: "https://catalog.example/iceberg",
  definition: {
    ...definition,
    connection: { revision: "catalog", resource: "forest.train", snapshot_id: "5531378077696460688" },
  },
};
const examplePath = "/workspace/studio/examples/covertype-v1";
function backend(examples = true, iceberg: "ready" | "offline" | "absent" = "absent") {
  const writes: { url: string; body: Record<string, unknown> }[] = [];
  const fetch = vi.fn(async (url: string, options?: RequestInit) => {
    if (options?.method === "POST") {
      const body = options.body ? JSON.parse(String(options.body)) : {};
      writes.push({ url, body });
      if (url.endsWith("/examples/x_learner?dataset=criteo"))
        return Response.json({ detail: "Accept the Criteo data license first." }, { status: 422 });
      if (url.endsWith("/examples/kmeans"))
        return Response.json({
          config: { output: { bundle_uri: "/tmp/example" } },
          inputs: {
            train: { ingestion: { source: { type: "parquet", path: "/tmp/example.parquet" } }, features: ["a"] },
          },
          grid: ["seed", [1, 2, 3]],
        });
      if (url.endsWith("/schema")) return Response.json({ columns: fields });
      if (url.endsWith("/preview")) return Response.json({ before: sample, after: sample });
      if (url.endsWith("/dataset-library")) return Response.json(item);
      if (url.endsWith("/validate")) return Response.json({ valid: true });
      throw new Error("Unexpected submission");
    }
    if (url.endsWith("/session")) return Response.json({ local_preview: true });
    if (url.endsWith("/capabilities"))
      return Response.json({
        workspace_scope: "ds",
        local_examples: examples,
        catalog: true,
        submit: true,
        platform_metadata: true,
        batch_prediction: true,
      });
    if (url.endsWith("/examples"))
      return Response.json([
        {
          name: "Covertype",
          location: examplePath,
          ready: true,
          features: ["a"],
          algorithms: ["logistic_regression", "xgboost", "kmeans", "x_learner"],
          preview: [{ row_id: 1, a: 2.125 }],
        },
        {
          name: "Criteo Uplift",
          location: "/workspace/studio/examples/criteo-v1",
          ready: false,
          features: ["f0"],
          algorithms: ["x_learner"],
          preview: [],
        },
      ]);
    if (url.endsWith("/algorithms"))
      return Response.json([
        algo,
        { ...algo, name: "kmeans", training: { ...spec, labeled: false } },
        { ...algo, name: "x_learner" },
        { ...algo, name: "logistic_regression", missing_dependencies: [] },
      ]);
    if (url.endsWith("/algorithms/xgboost")) return Response.json(algo);
    if (url.endsWith("/algorithms/kmeans")) return Response.json({ ...algo, name: "kmeans" });
    if (url.endsWith("/connections?include_datasets=true"))
      return Response.json({
        manual: true,
        targets: [],
        items: [
          {
            id: "root",
            revision: "new-disk",
            name: "Renamed disk",
            location: "/tmp",
            settings: { kind: "local" },
            datasets: [{ name: item.name, revision: item.revision, version: item.version, previous: true }],
          },
          {
            id: "second",
            revision: "another",
            name: "Second disk",
            location: "/other",
            settings: { kind: "local" },
            datasets: [],
          },
        ],
      });
    if (url.endsWith("/connections"))
      return Response.json({
        manual: true,
        targets: [],
        items: [{ id: "root", revision: "disk", name: "Disk", location: "/tmp", settings: { kind: "local" } }],
      });
    if (url.endsWith("/dataset-library")) return Response.json(iceberg === "absent" ? [item] : [item, lake]);
    if (url.endsWith("/dataset-library/revision-2")) return Response.json({ ...lake, history: [lake], runs: [] });
    if (url.endsWith("/dataset-library/revision-2/iceberg"))
      return iceberg === "offline"
        ? Response.json({ detail: "unreachable" }, { status: 422 })
        : Response.json({ storage_location: "s3://demo/warehouse/forest/train-123", snapshot: "5531378077696460688" });
    if (url.endsWith("/dataset-library/revision-1")) return Response.json({ ...item, history: [item], runs: [] });
    if (url.endsWith("/models"))
      return Response.json({
        aliases: { latest: "m1", demo: "cover" },
        versions: [
          {
            id: "cover",
            algorithm: "kmeans",
            batch_supported: true,
            example: { path: "/tmp/covertype-v1/inference.parquet", features: ["a"] },
            input_signature: { input_fields: [{ name: "features", dtype: "float32", shape: ["N", 1] }] },
            output_signature: { output_fields: [{ name: "result", dtype: "float32", shape: ["N"] }] },
          },
          {
            id: "other",
            algorithm: "x_learner",
            batch_supported: true,
            example: { path: "/tmp/criteo-v1/inference.parquet", features: ["f0"] },
          },
          {
            id: "m1",
            algorithm: "xgboost",
            batch_supported: true,
            dataset: { features: ["a", "b"] },
            fitted: { raw: ["a", "b"], output: ["scaled_a", "scaled_b"], requires_trust: true },
            input_signature: { input_fields: [{ name: "x", dtype: "float32", shape: ["N", 2] }] },
            output_signature: { output_fields: [{ name: "output", shape: ["N"] }] },
          },
        ],
      });
    if (url.endsWith("/profiles"))
      return Response.json([{ revision: "cpu", name: "CPU", kind: "local", prediction_available: true }]);
    return Response.json([]);
  });
  vi.stubGlobal("fetch", fetch);
  return writes;
}
afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
  sessionStorage.clear();
  vi.unstubAllGlobals();
});
function openData() {
  window.history.replaceState(null, "", "/data?tab=Datasets");
  return render(<Studio />);
}

test("follows a connection across revisions and reloads the scoped list without stale filters", async () => {
  const writes = backend(true, "ready");
  const view = openData();
  await screen.findByRole("button", { name: "Lake" });
  fireEvent.change(screen.getByLabelText("Search datasets"), { target: { value: "Lake" } });
  fireEvent.click(screen.getByRole("tab", { name: "Connections" }));
  const count = await screen.findByRole("button", { name: "Datasets · Renamed disk · 1" });
  expect(screen.queryByRole("button", { name: /Datasets · Second disk/ })).toBeNull();
  fireEvent.click(count);
  await screen.findByRole("button", { name: "Forest" });
  expect(location.pathname + location.search).toContain("connection=root");
  expect(screen.queryByRole("button", { name: "Lake" })).toBeNull();
  expect(screen.queryByText("Covertype")).toBeNull();
  view.unmount();
  render(<Studio />);
  await screen.findByRole("button", { name: "Forest" });
  expect(screen.queryByText("Lake")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Clear connection filter" }));
  await screen.findByRole("button", { name: "Lake" });
  expect((screen.getByLabelText("Search datasets") as HTMLInputElement).value).toBe("Lake");
  expect(writes).toHaveLength(0);
});

test("navigates from connection details to the exact linked dataset", async () => {
  backend();
  window.history.replaceState(null, "", "/data");
  render(<Studio />);
  fireEvent.click(await screen.findByRole("button", { name: "Details · Renamed disk" }));
  const info = within(screen.getByRole("dialog"));
  fireEvent.click(info.getByRole("button", { name: /Forest · v1 · Previous connection revision/ }));
  expect(screen.queryByRole("dialog")).toBeNull();
  await screen.findByRole("heading", { name: "Forest · v1" });
  fireEvent.click(screen.getByRole("button", { name: /Back to datasets/ }));
  await screen.findByRole("button", { name: "Forest" });
  expect(screen.getByRole("button", { name: "Clear connection filter" })).toBeTruthy();
});

test("combines read-only examples with custom datasets and keeps old links usable", async () => {
  const writes = backend();
  window.history.replaceState(null, "", "/data?tab=Examples");
  const view = render(<Studio />);
  const builtin = (await screen.findByRole("button", { name: "Covertype" })).closest("tr")!;
  expect(location.pathname + location.search).toBe("/data?tab=Datasets");
  const custom = await screen.findByRole("button", { name: "Forest" });
  expect(builtin.closest("table")).toBe(custom.closest("table"));
  const table = within(builtin.closest("table")!);
  expect(table.getAllByRole("columnheader").map((th) => th.textContent)).toEqual([
    "Dataset",
    "Source",
    "Location",
    "Features",
    "Actions",
  ]);
  expect(table.queryByRole("combobox")).toBeNull();
  expect(
    within(builtin)
      .getAllByRole("cell")
      .slice(1, 4)
      .map((td) => td.textContent),
  ).toEqual(["Local Disk", examplePath, "1"]);
  const customRow = custom.closest("tr")!;
  expect(within(customRow).getAllByRole("cell")[3].textContent).toBe("2");
  const actions = (row: HTMLElement) =>
    within(within(row).getAllByRole("cell")[4])
      .getAllByRole("button")
      .map((b) => b.textContent);
  expect(actions(builtin)).toEqual(["Details", "Train", "Inference"]);
  expect(actions(customRow)).toEqual(["Details", "Train", "Inference", "Edit", "Remove"]);
  expect(within(builtin).getByText("Built-in")).toBeTruthy();
  expect(within(builtin).queryByRole("button", { name: /Edit|Remove/ })).toBeNull();
  const origin = screen.getByRole("combobox", { name: "Dataset origin" });
  fireEvent.change(origin, { target: { value: "custom" } });
  expect(screen.queryByText("Covertype")).toBeNull();
  expect(screen.getByText("Forest")).toBeTruthy();
  fireEvent.change(origin, { target: { value: "builtin" } });
  expect(screen.queryByText("Forest")).toBeNull();
  fireEvent.change(screen.getByLabelText("Search datasets"), { target: { value: "UCI" } });
  expect(screen.queryByText("Criteo Uplift")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Covertype" }));
  await screen.findByText("2.125");
  expect(screen.getByText(examplePath)).toBeTruthy();
  view.unmount();
  render(<Studio />);
  await screen.findByRole("heading", { name: "Covertype" });
  expect(screen.getByText("20,000")).toBeTruthy();
  expect(screen.queryByRole("button", { name: /Edit|Remove/ })).toBeNull();
  expect(writes).toHaveLength(0);
  expect(vi.mocked(fetch).mock.calls.some(([path]) => String(path).includes("dataset-library/builtin-"))).toBe(false);
});

test("searches the full location and copies it even when the list abbreviates it", async () => {
  const writes = backend();
  const writeText = vi.fn().mockResolvedValueOnce(undefined).mockRejectedValueOnce(new Error("denied"));
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  openData();
  await screen.findByTitle(examplePath);
  fireEvent.change(screen.getByLabelText("Search datasets"), { target: { value: "/test-data/" } });
  const location = await screen.findByTitle(item.location);
  expect(location.textContent).toBe(item.location);
  expect(screen.queryByTitle(examplePath)).toBeNull();
  const copy = screen.getByRole("button", { name: "Copy location · " + item.location });
  fireEvent.click(copy);
  await screen.findByText("Copied");
  expect(writeText).toHaveBeenCalledWith(item.location);
  fireEvent.click(copy);
  await screen.findByText("Copy failed");
  expect(writes).toHaveLength(0);
});

test.each(["ready", "offline"] as const)(
  "Iceberg drilldown preserves the pinned ID when the catalog is %s",
  async (state) => {
    backend(true, state);
    openData();
    await screen.findByTitle(lake.location);
    expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).endsWith("/iceberg"))).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Lake" }));
    await screen.findByText(lake.catalog_uri);
    if (state === "ready") {
      await screen.findByText("s3://demo/warehouse/forest/train-123");
    } else {
      await screen.findByText("Unable to load Iceberg table metadata.");
      expect(screen.queryByRole("button", { name: /Copy location · s3:/ })).toBeNull();
    }
    expect(screen.getByText(lake.location)).toBeTruthy();
    expect(screen.getByText("5531378077696460688")).toBeTruthy();
  },
);

test("keeps operator counts and version history in the custom details", async () => {
  const writes = backend();
  openData();
  const row = (await screen.findByRole("button", { name: "Forest" })).closest("tr")!;
  fireEvent.click(within(row).getByRole("button", { name: "Details" }));
  await screen.findByRole("heading", { name: "Forest · v1" });
  expect(screen.getByText(item.location)).toBeTruthy();
  expect(screen.getByText("Operators")).toBeTruthy();
  expect(screen.getByRole("tab", { name: "Versions" })).toBeTruthy();
  expect(writes).toHaveLength(0);
});

test("launches the selected example on review without submitting a run", async () => {
  const writes = backend();
  const view = openData();
  const row = (await screen.findByRole("button", { name: "Covertype" })).closest("tr")!;
  fireEvent.click(within(row).getByRole("button", { name: "Train" }));
  expect(location.pathname + location.search).toBe("/train/new?dataset=builtin-covertype");
  const algorithm = await screen.findByRole("combobox", { name: "Algorithm" });
  expect(
    within(algorithm)
      .getAllByRole("option")
      .map((option) => option.textContent),
  ).toEqual(["Logistic Regression", "XGBoost", "K-Means", "X-Learner"]);
  expect((algorithm as HTMLSelectElement).value).toBe("logistic_regression");
  expect(screen.getByText("Local dependencies ready")).toBeTruthy();
  fireEvent.change(algorithm, {target:{value:"x_learner"}});
  expect(screen.getByText(/simulated treatment/)).toBeTruthy();
  expect(writes).toHaveLength(0);
  fireEvent.change(algorithm, { target: { value: "kmeans" } });
  view.unmount();
  render(<Studio />);
  expect((await screen.findByRole<HTMLSelectElement>("combobox", { name: "Algorithm" })).value).toBe("kmeans");
  fireEvent.click(screen.getByRole("button", { name: "Next · Review" }));
  expect((await screen.findByLabelText<HTMLInputElement>("Hyperparameter tuning")).checked).toBe(false);
  expect(writes.map((w) => w.url)).toEqual(["/api/examples/kmeans"]);
});

test("shows the license before downloading Criteo and respects cancellation", async () => {
  const writes = backend();
  const confirm = vi.fn(() => false);
  vi.stubGlobal("confirm", confirm);
  openData();
  fireEvent.click(await screen.findByRole("button", { name: "Criteo Uplift" }));
  await screen.findByText(/Non-commercial only/);
  expect(writes).toHaveLength(0);
  fireEvent.click(within(screen.getByRole("main")).getByRole("button", { name: "Train" }));
  expect((await screen.findByRole<HTMLSelectElement>("combobox", { name: "Algorithm" })).value).toBe("x_learner");
  expect(writes).toHaveLength(0);
  fireEvent.click(screen.getByRole("button", { name: "Next · Review" }));
  await waitFor(() => expect(confirm).toHaveBeenCalledWith(expect.stringContaining("CC BY-NC-SA")));
  expect(writes.map((w) => w.url)).toEqual(["/api/examples/x_learner?dataset=criteo"]);
});

test("uses the selected example model's held-out file without sending a library revision", async () => {
  const writes = backend();
  const view = openData();
  const row = (await screen.findByRole("button", { name: "Covertype" })).closest("tr")!;
  fireEvent.click(within(row).getByRole("button", { name: "Inference" }));
  await screen.findByRole("option", { name: "Alias · demo" });
  expect(screen.queryByRole("option", { name: /other|latest|m1/ })).toBeNull();
  fireEvent.change(screen.getByRole("combobox", { name: "Model or alias" }), { target: { value: "demo" } });
  await screen.findByText("/tmp/covertype-v1/inference.parquet");
  view.unmount();
  render(<Studio />);
  await screen.findByText("/tmp/covertype-v1/inference.parquet");
  expect(screen.queryByLabelText("Local test Parquet path")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Check parameters" }));
  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0]).toMatchObject({
    url: "/api/platform/predictions/validate",
    body: {
      input_path: "/tmp/covertype-v1/inference.parquet",
      model_version: "cover",
      input_binding: { passthrough_columns: ["row_id"], tensors: [{ columns: ["a"] }] },
    },
  });
  expect(writes[0].body).not.toHaveProperty("dataset_revision");
  fireEvent.click(await screen.findByRole("button", { name: "Manual input" }));
  await screen.findByLabelText("Local test Parquet path");
  expect(screen.queryByText("/tmp/covertype-v1/inference.parquet")).toBeNull();
  expect(location.pathname + location.search).toBe("/inference/new");
  expect(vi.mocked(fetch).mock.calls.some(([path]) => String(path).includes("dataset-library/builtin-"))).toBe(false);
});

test("an unavailable built-in input never falls back to another dataset or downloads without consent", async () => {
  const writes = backend();
  openData();
  const row = (await screen.findByRole("button", { name: "Criteo Uplift" })).closest("tr")!;
  fireEvent.click(within(row).getByRole("button", { name: "Inference" }));
  await screen.findByText("Train and register a model for this dataset before inference.");
  expect(screen.queryByRole("button", { name: "Submit prediction" })).toBeNull();
  fireEvent.click(within(screen.getByRole("main")).getByRole("button", { name: "Train" }));
  await screen.findByRole("option", { name: "X-Learner" });
  expect(writes).toHaveLength(0);
});

test("keeps installations without local examples on the custom library", async () => {
  backend(false);
  openData();
  await screen.findByRole("button", { name: "Forest" });
  expect(screen.queryByLabelText("Dataset origin")).toBeNull();
  expect(vi.mocked(fetch).mock.calls.some(([path]) => String(path).endsWith("/examples"))).toBe(false);
});

test("builds a dataset, previews on demand, saves the plan and restores its tab", async () => {
  const writes = backend();
  const view = openData();
  fireEvent.click(await screen.findByRole("button", { name: /New dataset/ }));
  expect(screen.getByRole("tab", { name: "Connections" })).toBeTruthy();
  expect(screen.queryByRole("tab", { name: "Examples" })).toBeNull();
  fireEvent.change(screen.getByLabelText("Dataset name"), { target: { value: "Forest" } });
  await screen.findByRole("option", { name: "Disk · local" });
  fireEvent.change(screen.getByRole("combobox", { name: "Connection" }), { target: { value: "disk" } });
  fireEvent.change(screen.getByLabelText("Relative file path"), { target: { value: "input.parquet" } });
  fireEvent.click(screen.getByRole("button", { name: "Load schema" }));
  await screen.findByText("Read columns");
  fireEvent.click(screen.getByRole("button", { name: /Next · Filters/ }));
  fireEvent.click(screen.getByRole("button", { name: /Add filter/ }));
  fireEvent.change(screen.getByLabelText("Value"), { target: { value: "0" } });
  fireEvent.click(screen.getByRole("button", { name: /Next · Features/ }));
  fireEvent.change(screen.getByRole("combobox", { name: "Operator" }), { target: { value: "rename" } });
  fireEvent.click(screen.getByRole("button", { name: /Add operator/ }));
  fireEvent.change(screen.getByLabelText("New name"), { target: { value: "index_id" } });
  expect((screen.getByRole("combobox", { name: "Row ID" }) as HTMLSelectElement).value).toBe("index_id");
  fireEvent.click(screen.getByRole("button", { name: /Next · Preview/ }));
  expect(writes).toHaveLength(1);
  fireEvent.click(screen.getByRole("button", { name: "Preview data" }));
  await screen.findByText("0.0%");
  fireEvent.click(screen.getByRole("button", { name: /Next · Review/ }));
  fireEvent.click(screen.getByRole("button", { name: "Save dataset" }));
  await screen.findByRole("heading", { name: /Forest · v1/ });
  expect(writes[2].body).toMatchObject({
    identity: "index_id",
    features: ["a", "b"],
    steps: [
      { op: "eq", value: "0" },
      { op: "rename", value: "index_id" },
    ],
  });
  fireEvent.click(screen.getByRole("tab", { name: "Related runs" }));
  view.unmount();
  render(<Studio />);
  await screen.findByText("No related runs.");
  expect(writes).toHaveLength(3);
});

test("opens a version in Train and preserves it when switching algorithms", async () => {
  backend();
  openData();
  const row = (await screen.findByRole("button", { name: "Forest" })).closest("tr")!;
  fireEvent.click(within(row).getByRole("button", { name: "Train" }));
  await screen.findByRole("option", { name: "Forest · v1 · Disk" });
  fireEvent.change(screen.getByRole("combobox", { name: "Algorithm" }), { target: { value: "kmeans" } });
  await waitFor(() => expect(location.pathname + location.search).toContain("algorithm=kmeans"));
  expect((await screen.findByRole<HTMLOptionElement>("option", { name: "Forest · v1 · Disk" })).selected).toBe(true);
  expect((screen.getByRole("button", { name: /Next · Algorithm/ }) as HTMLButtonElement).disabled).toBe(false);
});

test("training preflight sends the pinned version and ordered roles", async () => {
  const writes = backend();
  const train = { dataset_revision: item.revision, features: ["b", "a"], label: "label" };
  render(
    <TrainingInputs
      token=""
      workflow="xgboost"
      spec={spec}
      configuration={JSON.stringify(algo.example)}
      session={{ scope: "ds", requests: new Map(), abort: new AbortController() }}
      openRun={vi.fn()}
      guided={{
        setup: {
          step: "Review",
          inputMode: "dataset",
          datasetInputs: JSON.stringify({ train }),
          workers: "1",
          cpus: "1",
          profile: "cpu",
          binding: "",
        },
        configurationValidated: true,
        updateSetup: vi.fn(),
        saveDraft: vi.fn(),
        parameters: null,
        chooseAlgorithm: null,
      }}
    />,
  );
  fireEvent.click(await screen.findByRole("button", { name: "Check parameters" }));
  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0]).toMatchObject({ url: "/api/platform/runs/validate", body: { sdk_inputs: { train } } });
});

test("inference binds the model outputs and requires fresh consent for pinned executable state", async () => {
  const writes = backend();
  const view = openData();
  const row = (await screen.findByRole("button", { name: "Forest" })).closest("tr")!;
  fireEvent.click(within(row).getByRole("button", { name: "Inference" }));
  await screen.findByRole("option", { name: "Alias · latest" });
  fireEvent.change(screen.getByRole("combobox", { name: "Model or alias" }), { target: { value: "m1" } });
  expect(screen.queryByLabelText("Local test Parquet path")).toBeNull();
  const trust = await screen.findByRole("checkbox", { name: /I trust/ });
  fireEvent.click(trust);
  fireEvent.click(screen.getByRole("button", { name: "Check parameters" }));
  await waitFor(() => expect(writes).toHaveLength(1));
  expect(writes[0]).toMatchObject({
    url: "/api/platform/predictions/validate",
    body: {
      dataset_revision: "revision-1",
      model_version: "m1",
      trust_preprocessing: true,
      input_binding: { passthrough_columns: ["row_id"], tensors: [{ columns: ["scaled_a", "scaled_b"] }] },
    },
  });
  expect(writes[0].body).not.toHaveProperty("input_path");
  expect(writes[0].body).not.toHaveProperty("preprocessing");
  view.unmount();
  render(<Studio />);
  expect((await screen.findByRole<HTMLInputElement>("checkbox", { name: /I trust/ })).checked).toBe(false);
});
