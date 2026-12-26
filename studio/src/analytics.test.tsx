import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { trainingPlots } from "./analytics";
import { Studio } from "./main";

test("summarizes recorded steps in the correct direction without inventing a baseline", () => {
  const { trends } = trainingPlots({}, {}, key => key, {
    loss: [[2, 4], [5, 1], [7, 2]],
    val_auc: [[1, 0], [3, .8]],
    learning_rate: [[1, .1], [3, .01]],
  });
  expect(trends).toEqual([
    {name: "loss", steps: 3, best: 1, round: 5, improvement: .75},
    {name: "val_auc", steps: 2, best: .8, round: 3, improvement: undefined},
  ]);
});

const registries = ["one", "two"];
const assets = registries.map((id, i) => ({
  attempt_id: id,
  number: 1,
  run_id: "run-" + id,
  version_id: "v" + i,
  algorithm: "dnn",
  created_at: "2026-12-20T10:20:00Z",
  metrics: { train_loss: 0.68, accuracy: 0.58, val_accuracy: 0.67, val_loss: 0.63 },
  aliases: [],
  batch_supported: true,
  dataset_name: "Covertype",
  example: true,
  bundle: { bundle_id: "bundle-" + id, canonical_uri: "/models/" + id },
}));
const search = {
  metric: "val_loss",
  mode: "min",
  parameters: { rate: 2 },
  trials: [
    { parameter: 1, score: 0.8 },
    { parameter: 2, score: 0.6 },
    { parameter: 3, score: null },
  ],
};
const rows = registries.map((id, i) => ({
  id,
  number: 1,
  run_id: "infer-" + id,
  state: "succeeded",
  dataset_name: "Covertype",
  example: true,
  benchmark: "Covertype-v1/binary/label/100",
  has_evaluation: true,
  metrics: { AUC: 0.8 + i * 0.1 },
  created_at: "2026-12-21T02:00:00Z",
  seconds: 2 + i,
  throughput: 40 + i,
}));
function openPage(page: string) {
  const fetch = vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method) throw Error("unexpected write");
    if (url.endsWith("/session")) return Response.json({ local_preview: true });
    if (url.endsWith("/capabilities"))
      return Response.json({
        workspace_scope: "reports",
        platform_metadata: true,
        submit: true,
        batch_prediction: true,
      });
    if (url.includes("/analytics/training?") || url.includes("/analytics/models?"))
      return Response.json({
        totals: { total: 3, succeeded: 2, failed: 1, timed: 1, seconds: 29, registered: 2, batch: 2 },
        algorithms: { dnn: 2, logistic_regression: 1 },
        storage: { "Local / mounted": 3 },
        days: [{ date: "2026-12-20", total: 3, succeeded: 2, failed: 1, timed: 1, seconds: 29 }],
      });
    if (url.endsWith("/runs"))
      return Response.json([{ ...assets[0], id: "run-one", state: "succeeded", has_model: true, duration: 29 }]);
    if (url.endsWith("/runs/run-one"))
      return Response.json({
        attempts: [
          {
            id: "one",
            number: 1,
            state: "succeeded",
            stages: ["running", "succeeded"],
            receipt: { metrics: assets[0].metrics, tuning: search },
            dataset_name: "Covertype",
            profile: { name: "Local" },
            configuration_json: '{"model":{"width":8}}',
          },
        ],
      });
    if (url.includes("/models/assets?")) return Response.json({ items: assets, has_more: false });
    if (url.includes("/evaluations/"))
      return Response.json({
        metrics: { AUC: 0.9 },
        seconds: 4,
        throughput: 25,
        evaluated: 100,
        confusion: [30, 10, 5, 55],
        roc: [
          [0, 0],
          [1, 1],
        ],
        pr: [
          [0, 1],
          [1, 0.6],
        ],
        residuals: { counts: [3, 4], edges: [1, 2, 3] },
      });
    if (url.includes("/analytics/models/")) {
      const id = url.split("/").pop()!;
      return Response.json({
        ...assets.find((x) => x.attempt_id === id),
        bundle_id: "bundle-" + id,
        features: [{ name: "slope", type: "float32" }],
        steps: [],
        predictions: [rows[id === "one" ? 0 : 1], { ...rows[1], id: "other", run_id: "other" }],
        parameters: { training: { epochs: 1 } },
      });
    }
    return Response.json([]);
  });
  vi.stubGlobal("fetch", fetch);
  window.history.replaceState(null, "", "/" + page);
  render(<Studio />);
  return fetch;
}
afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
  sessionStorage.clear();
  vi.unstubAllGlobals();
});

test("shows real attempt metrics, period controls and tuning details without starting jobs", async () => {
  const fetch = openPage("train");
  await screen.findByText("66.7%");
  expect(screen.getByRole("img", { name: "Run status by day" })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "90 days" }));
  await waitFor(() => expect(fetch.mock.calls.some(([url]) => url.includes("training?days=90"))).toBe(true));
  expect((await screen.findByRole("row", { name: /Covertype/ })).textContent).toContain("67.00%");
  fireEvent.click(screen.getByRole("button", { name: "Open run run-one" }));
  expect(screen.queryByRole("tab", { name: "Metrics" })).toBeNull();
  await screen.findByRole("img", { name: "Accuracy" });
  expect(screen.getByText("Artifacts")).toBeTruthy();
  for (const title of ["Best score so far", "Parameter impact", "Trial ranking"])
    expect(screen.getByRole("img", { name: title })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Configuration" }));
  await screen.findByRole("dialog", {name:"Configuration"});
  expect(screen.getByText("width")).toBeTruthy();
  expect(fetch.mock.calls.every(([, opts]) => !opts?.method)).toBe(true);
});

test("drills into the model's own evaluation, features, parameters and linked attempts", async () => {
  const fetch = openPage("models");
  const row = await screen.findByRole("row", { name: /bundle-one/ });
  fireEvent.click(within(row).getByRole("button", { name: "Details" }));
  fireEvent.click(await screen.findByRole("tab", { name: "Features" }));
  await screen.findByText("slope");
  fireEvent.click(screen.getByRole("tab", { name: "Parameters" }));
  expect(screen.getByText(/epochs/)).toBeTruthy();
  fireEvent.click(screen.getByRole("tab", { name: "Evaluation" }));
  await screen.findByRole("img", { name: "Precision–recall" });
  for (const name of ["Confusion matrix", "ROC", "Rows / second", "Residuals · actual − predicted"])
    expect(screen.getByRole("img", { name })).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Prediction run"), { target: { value: "other" } });
  await waitFor(() => expect(fetch.mock.calls.some(([url]) => url.endsWith("one/evaluations/other"))).toBe(true));
  expect(location.pathname + location.search).toContain("evaluation=other");
  fireEvent.click(screen.getByRole("tab", { name: "Lineage" }));
  expect(screen.getByText(/infer-on/)).toBeTruthy();
  expect(fetch.mock.calls.every(([, opts]) => !opts?.method)).toBe(true);
});

test("compares explicitly selected models and highlights only a common benchmark", async () => {
  openPage("models");
  fireEvent.click(await screen.findByRole("checkbox", { name: "Select model bundle-one" }));
  expect(screen.queryByRole("button", { name: "Compare" })).toBeNull();
  fireEvent.click(screen.getByRole("checkbox", { name: "Select model bundle-two" }));
  fireEvent.click(screen.getByRole("button", { name: "Compare" }));
  const best = await screen.findByText("Best");
  expect(best.closest("td")?.textContent).toContain("0.9");
  expect(screen.getByRole("img", { name: "AUC" })).toBeTruthy();
});
