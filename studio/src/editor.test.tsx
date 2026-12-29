import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import type { AlgorithmDetail } from "./api";
import { useAlgorithmGuide } from "./algorithmGuide";
import { ConfigEditor } from "./editor";

const algorithm: AlgorithmDetail = {
  name: "xgboost",
  registered: true,
  implementations: [],
  input_views: [],
  problem_types: [],
  model_family: null,
  capabilities: [],
  stability: "beta",
  supported: true,
  validated_profiles: [],
  limitations: [],
  fit_implementation: "test",
  input_roles: null,
  can_validate: true,
  form_schema: {
    properties: {
      data: {
        type: "object",
        properties: { label_col: { type: "string", title: "Label column" } },
      },
      training: {
        type: "object",
        properties: { num_rounds: { type: "integer", title: "Boosting rounds" } },
      },
    },
  },
  example: {
    training: { num_rounds: 2, checkpoint_interval_rounds: 1 },
    output: { bundle_uri: "/example/bundle" },
    ray: { storage_path: "/example/ray" },
  },
};

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function setup(detail = algorithm) {
  render(<ConfigEditor algorithm={detail} token="test" validationAvailable />);
}

function jsonEditor(): HTMLTextAreaElement {
  return screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Configuration JSON" });
}

it.each(["linear_regression", "logistic_regression", "kmeans"])("edits the %s round limit as a top-level integer", async (name) => {
  const limit = name === "kmeans" ? 100 : 200;
  const fetch = vi.fn().mockResolvedValue(Response.json({ valid: true, issues: [] }));
  vi.stubGlobal("fetch", fetch);
  function GuideLimit() {
    const parameter = useAlgorithmGuide(name)?.parameters.find((entry) => entry.key === "max_iter");
    return <span>{parameter?.value}</span>;
  }
  render(<GuideLimit />);
  expect(screen.getByText(String(limit))).toBeTruthy();
  setup({ ...algorithm, name, example: { max_iter: limit },
    form_schema: { properties: { max_iter: { type: "integer", title: "Max iterations", minimum: 1 } } } });
  const input = screen.getByRole<HTMLInputElement>("spinbutton", { name: "Max iterations" });
  expect(input.value).toBe(String(limit));
  fireEvent.change(input, { target: { value: "250" } });
  fireEvent.click(screen.getByRole("button", { name: "Validate configuration" }));
  await vi.waitFor(() => expect(fetch).toHaveBeenCalled());
  expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({ max_iter: 250 });
});

it("preserves extra fields and the last valid object across editing modes", () => {
  setup();
  fireEvent.change(screen.getByRole("spinbutton", { name: "Boosting rounds" }), { target: { value: "3" } });
  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  const updated = { ...algorithm.example, training: { num_rounds: 3, checkpoint_interval_rounds: 1 } };
  expect(JSON.parse(jsonEditor().value)).toEqual(updated);
  fireEvent.change(jsonEditor(), { target: { value: "{" } });
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Form" }).disabled).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "Restore last valid JSON" }));
  expect(JSON.parse(jsonEditor().value)).toEqual(updated);
  fireEvent.click(screen.getByRole("button", { name: "Form" }));
  expect(screen.getByRole<HTMLInputElement>("spinbutton").value).toBe("3");
});

it("allows JSON editing without a form schema and keeps it after a request failure", async () => {
  const fetch = vi.fn().mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce(
    Response.json({ valid: true, issues: [] }),
  );
  vi.stubGlobal("fetch", fetch);
  setup({ ...algorithm, form_schema: null });
  const draft = '{"example":true}';
  fireEvent.change(jsonEditor(), { target: { value: draft } });
  fireEvent.click(screen.getByRole("button", { name: "Validate configuration" }));
  expect((await screen.findByRole("alert")).textContent).toContain("could not reach the Server");
  expect(jsonEditor().value).toBe(draft);
  fireEvent.click(screen.getByRole("button", { name: "Validate configuration" }));
  expect((await screen.findByRole("status")).textContent).toContain("Runtime environment unchecked");
  expect(fetch.mock.calls[1][1].body).toBe(draft);
});

it("renders field and configuration errors from the API", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({
    valid: false,
    issues: [
      { path: ["training", "num_rounds"], message: "Enter a positive integer." },
      { path: [], message: "The SDK rejected this configuration." },
    ],
  })));
  setup();
  fireEvent.click(screen.getByRole("button", { name: "Validate configuration" }));
  const errors = await screen.findByRole("alert");
  expect(errors.textContent).toContain("training.num_rounds");
  expect(errors.textContent).toContain("The SDK rejected this configuration.");
});

it("sends the JSON draft without changing SDK-significant number syntax", async () => {
  const fetch = vi.fn().mockResolvedValue(Response.json({
    valid: false,
    issues: [{ path: ["training", "num_rounds"], message: "Enter a positive integer." }],
  }));
  vi.stubGlobal("fetch", fetch);
  setup();
  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  const draft = JSON.stringify(algorithm.example).replace('"num_rounds":2', '"num_rounds":2.0');
  fireEvent.change(jsonEditor(), { target: { value: draft } });
  fireEvent.click(screen.getByRole("button", { name: "Validate configuration" }));
  expect((await screen.findByRole("alert")).textContent).toContain("training.num_rounds");
  expect(fetch.mock.calls[0][1].body).toBe(draft);
});

it("preserves unedited number tokens when restoring JSON and editing a form field", async () => {
  const fetch = vi.fn().mockResolvedValue(Response.json({ valid: false, issues: [] }));
  vi.stubGlobal("fetch", fetch);
  setup();
  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  const draft = '{"data":{"label_col":"label"},"training":{"num_rounds":10,"checkpoint_interval_rounds":2.0},"model":{"seed":9007199254740993}}';
  fireEvent.change(jsonEditor(), { target: { value: draft } });

  fireEvent.click(screen.getByRole("button", { name: "Form" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Label column" }), {
    target: { value: "outcome" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Validate configuration" }));
  await screen.findByRole("alert");
  const edited = draft.replace('"label"', '"outcome"');
  expect(fetch.mock.calls[0][1].body).toBe(edited);

  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  fireEvent.change(jsonEditor(), { target: { value: "{" } });
  fireEvent.click(screen.getByRole("button", { name: "Restore last valid JSON" }));
  expect(jsonEditor().value).toBe(edited);
});

it("reports nested duplicate JSON keys before contacting the server", () => {
  const fetch = vi.fn();
  vi.stubGlobal("fetch", fetch);
  setup();
  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  fireEvent.change(jsonEditor(), { target: { value: '{"model":{"seed":1,"seed":2}}' } });
  expect(screen.getByRole("alert").textContent).toContain("model.seed");
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Validate configuration" }).disabled).toBe(true);
  expect(fetch).not.toHaveBeenCalled();
});

it("applies saved storage profiles to the Bundle only, clearing them for mounted paths", async () => {
  const items = [
    { name: "MinIO", revision: "s3-v1", location: "s3://tributo-studio", settings: { kind: "s3", storage_profile: "MINIO" } },
    { name: "NAS", revision: "nas-v1", location: "/mnt/shared", settings: { kind: "local" } },
  ];
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ items })));
  render(<ConfigEditor token="" validationAvailable={false} platformAvailable algorithm={{ ...algorithm,
    form_schema: { properties: { output: { type: "object", properties: { bundle_uri: { type: "string" } } } } } }} />);
  await screen.findByRole("option", { name: "MinIO · s3" });
  fireEvent.change(screen.getByLabelText("Model storage"), { target: { value: "s3-v1" } });
  expect((screen.getByLabelText("Storage profile") as HTMLInputElement).value).toBe("MINIO");
  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  const cloud = JSON.parse(jsonEditor().value);
  expect(cloud.output.bundle_uri).toMatch(/^s3:\/\/tributo-studio\/models\//);
  expect(cloud.output.storage_profile).toBe("MINIO");
  expect(cloud.ray).toEqual(algorithm.example.ray);
  fireEvent.click(screen.getByRole("button", { name: "Form" }));
  await screen.findByRole("option", { name: "NAS · local" });
  fireEvent.change(screen.getByLabelText("Model storage"), { target: { value: "nas-v1" } });
  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  const mounted = JSON.parse(jsonEditor().value);
  expect(mounted.output.bundle_uri).toMatch(/^\/mnt\/shared\/models\//);
  expect(mounted.output.storage_profile).toBeUndefined();
});

it("rejects incomplete S3 model locations in JSON and re-enables validation after correction", async () => {
  const fetch = vi.fn(async () => Response.json({ valid: true, issues: [] }));
  vi.stubGlobal("fetch", fetch);
  setup();
  fireEvent.click(screen.getByRole("button", { name: "JSON" }));
  const validate = screen.getByRole<HTMLButtonElement>("button", { name: "Validate configuration" });
  for (const uri of ["s3://", "s3://bucket", "s3://bucket/", "s3://bucket//", "s3://bucket/../model"]) {
    fireEvent.change(jsonEditor(), { target: { value: JSON.stringify({ output: { bundle_uri: uri } }) } });
    expect(screen.getByRole("alert").textContent).toContain("s3://bucket/prefix");
    expect(validate.disabled).toBe(true);
  }
  expect(fetch).not.toHaveBeenCalled();
  fireEvent.change(jsonEditor(), { target: { value: '{"output":{"bundle_uri":"s3://bucket/models/run"}}' } });
  expect(screen.queryByRole("alert")).toBeNull();
  fireEvent.click(validate);
  expect((await screen.findByRole("status")).textContent).toContain("Configuration valid");
});
