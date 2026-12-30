import { cleanup, fireEvent, render, screen, within, waitFor } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { Studio } from "./main";
import { JobLogs } from "./runConsole";

const timestamp = "2026-12-26T05:00:00Z";
const version = "model-01";
const result = {
  rows: 20,
  fragments: ["verified.parquet"],
  directory: "/tmp/verified",
  evaluation: {
    seconds: 2,
    throughput: 10,
    metrics: { AUC: 0.88 },
    roc: [
      [0, 0],
      [1, 1],
    ],
  },
};
const attempt = {
  id: "first",
  number: 1,
  state: "succeeded",
  algorithm: "dnn",
  profile: "Local",
  dataset_name: "Forest",
  submission_id: "sdk",
  stages: ["running", "succeeded"],
  result,
};
const config = {
  model_version: version,
  profile_revision: "local",
  input_path: "/tmp/example.parquet",
  input_binding: { tensors: [{ tensor_name: "features", columns: ["a"] }] },
  output_binding: { tensors: [{ tensor_name: "output", column: "result", semantic: "tensor" }] },
  resources: { concurrency: 2 },
  log_level: "WARNING",
};
const summary = {
  id: "prediction-1",
  model_version: version,
  algorithm: "dnn",
  attempt_id: "first",
  state: "succeeded",
  dataset_name: "Forest",
  rows: 20,
  throughput: 10,
  seconds: 2,
  created_at: timestamp,
};
const log = (id: number, message: string, phase: string) => ({
  id,
  message,
  phase,
  component: "SDK",
  level: "INFO",
  at: timestamp,
});
function backend(rayOptions?: object) {
  const fetch = vi.fn(async (path: string, options: RequestInit = {}) => {
    if (options.method === "POST" && path.endsWith("/predictions/validate")) return Response.json({ valid: true });
    if (options.method === "POST" && path.endsWith("/predictions")) return Response.json({ id: summary.id });
    if (options.method) throw new Error("Unexpected write");
    if (path.endsWith("/session")) return Response.json({ local_preview: true });
    if (path.endsWith("/capabilities"))
      return Response.json({
        batch_prediction: true,
        workspace_scope: "scope",
        platform_metadata: true,
        task_monitoring: true,
        submit: true,
      });
    if (path.includes("/analytics/"))
      return Response.json({
        totals: { total: 1, succeeded: 1, rows: 20, timed_rows: 20, processing_seconds: 2 },
        days: [{ date: "2026-12-26", succeeded: 1, rows: 20, timed_rows: 20, processing_seconds: 2 }],
      });
    if (path.endsWith("/models"))
      return Response.json({ versions: [{ id: version, algorithm: "dnn", batch_supported: true }], aliases: {} });
    if (path.endsWith("/profiles")) return Response.json([{ revision: "local", kind: "local", name: "Local" }]);
    if (path.endsWith("/predictions")) return Response.json([summary]);
    if (path.endsWith("/predictions/prediction-1"))
      return Response.json({
        created_at: timestamp,
        model_version: version,
        configuration: { ...config, resources: { ...config.resources, ray_options: rayOptions } },
        attempts: [attempt],
      });
    if (path.endsWith("/preview")) return Response.json({ columns: ["result"], rows: [[0.825]] });
    if (path.endsWith("/runs/train-1"))
      return Response.json({
        created_at: timestamp,
        attempts: [
          {
            ...attempt,
            comparison: { algorithm: "logistic_regression", workers: 1 },
            profile: { name: "Local" },
            receipt: { metrics: { gradient_norm: 9.288948575660244e-7, loss: 0.61, row_count: 123456, accuracy: 0.875, auc: 0.93, f1: 0.82 } },
          },
        ],
      });
    if (path.endsWith("/logs"))
      return Response.json({
        entries: [log(1, "Input ready", "loading"), log(2, "Training complete", "training")],
        cursor: 2,
        more: true,
        log_level: "INFO",
      });
    if (path.endsWith("/logs?after=2"))
      return Response.json({
        entries: [{ ...log(3, "Output verified", "succeeded"), component: "Server" }],
        cursor: 3,
        more: false,
      });
    return Response.json([]);
  });
  vi.stubGlobal("fetch", fetch);
  return fetch;
}
function open(route: string) {
  window.history.replaceState(null, "", "/" + route);
  return render(<Studio />);
}
afterEach(() => {
  cleanup();
  sessionStorage.clear();
  window.history.replaceState(null, "", "/");
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

test("separates inference history, evaluation and verified output preview", async () => {
  const fetch = backend();
  open("inference");
  await screen.findByRole("img", { name: "Throughput by day" });
  expect(screen.queryByText("Prediction configuration")).toBeNull();
  expect(screen.getByRole("button", { name: "New inference" })).toBeTruthy();
  const row = await screen.findByRole("row", { name: /Forest/ });
  fireEvent.click(within(row).getByRole("button", { name: "Details" }));
  await screen.findByText("Output verified");
  expect(screen.queryByLabelText("Attempt")).toBeNull();
  expect(screen.queryByRole("tab", { name: "Metrics" })).toBeNull();
  expect(screen.getByRole("img", { name: "ROC" })).toBeTruthy();
  expect(screen.queryByRole("tab", { name: "Results" })).toBeNull();
  expect(screen.getByText("verified.parquet")).toBeTruthy();
  expect(fetch.mock.calls.some(([url]) => url.endsWith("/preview"))).toBe(false);
  fireEvent.click(screen.getByRole("button", { name: "Preview results" }));
  await screen.findByText("0.825");
  expect(fetch.mock.calls.every(([, o]) => !o?.method)).toBe(true);
});

test.each([undefined, { map_batches: { batch_size: 128, zero_copy_batch: false } }])(
  "preserves Ray options when duplicating and resubmitting a pinned inference (%j)", async (rayOptions) => {
    const fetch = backend(rayOptions);
    open("inference");
    fireEvent.click(await screen.findByRole("button", { name: "Duplicate run" }));
    await screen.findByRole("option", { name: /dnn/ });
    expect(location.pathname + location.search).toContain("/inference/new?model=model-01");
    expect((screen.getByLabelText("Local test Parquet path") as HTMLInputElement).value).toBe(config.input_path);
    expect((screen.getByLabelText("Concurrency") as HTMLInputElement).value).toBe("2");
    expect((screen.getByLabelText("Log level") as HTMLSelectElement).value).toBe("WARNING");
    expect(fetch.mock.calls.every(([, o]) => !o?.method)).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Submit prediction" }));
    const posts = () => fetch.mock.calls.filter(([, options]) => options?.method === "POST");
    await waitFor(() => expect(posts()).toHaveLength(2));
    expect(posts().map(([url]) => url.split("/").at(-1))).toEqual(["validate", "predictions"]);
    for (const [, options] of posts()) {
      const resources = JSON.parse(String(options?.body)).resources;
      expect(resources.ray_options).toEqual(rayOptions);
      expect(resources.concurrency).toBe(2);
    }
  },
);

test("training overview streams all pages, omits missing facts and shows tiny metrics legibly", async () => {
  backend();
  open("train?run=train-1");
  await screen.findByText("Output verified");
  const writeText = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("navigator", {clipboard: {writeText}});
  const gradient = screen.getByText("9.2889 × 10⁻⁷");
  for (const text of ["123,456", "87.50%", "0.93", "0.82"]) expect(screen.getByText(text)).toBeTruthy();
  expect(gradient.title).toContain("9.288948575660244e-7");
  fireEvent.click(gradient);
  await waitFor(() => expect(writeText).toHaveBeenCalledWith("9.288948575660244e-7"));
  expect(screen.queryByText("Training rounds")).toBeNull();
  expect(screen.queryByText("Execution duration")).toBeNull();
  expect(screen.queryByText("Recorded stages")).toBeNull();
  expect(screen.getByRole("navigation", { name: "Execution timeline" })).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Component"), { target: { value: "Server" } });
  expect(screen.queryByText("Input ready")).toBeNull();
  expect(screen.getByText("Output verified")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Full screen" }));
  fireEvent.keyDown(window, { key: "Escape" });
  expect(screen.getByRole("button", { name: "Full screen" })).toBeTruthy();
});

test("the log viewer switches attempts without leaking responses from the old attempt", async () => {
  let finish!: (response: Response) => void;
  const first = new Promise<Response>((resolve) => {
    finish = resolve;
  });
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) =>
      url.includes("/old/") ? first : Response.json({ entries: [log(1, "Current run", "running")], cursor: 1 }),
    ),
  );
  const display = (attempt: string) => (
    <JobLogs key={attempt} token="" run="run" kind="runs" attempt={attempt} live={false} />
  );
  const view = render(display("old"));
  view.rerender(display("new"));
  await screen.findByText("Current run");
  finish(Response.json({ entries: [log(2, "Old run", "failed")] }));
  await waitFor(() => expect(screen.queryByText("Old run")).toBeNull());
});
test("uses xterm for ANSI and literal search while copying the unmodified log", async () => {
  vi.stubGlobal("matchMedia",()=>({matches:false,addListener:vi.fn(),removeListener:vi.fn(),addEventListener:vi.fn(),removeEventListener:vi.fn()}));
  vi.spyOn(HTMLCanvasElement.prototype,"getContext").mockReturnValue(null);
  // jsdom has no font metrics or layout. Exercise the real FitAddon with measured cell dimensions.
  vi.spyOn(HTMLElement.prototype,"offsetWidth","get").mockImplementation(function(this:HTMLElement){
    return this.classList.contains("xterm-char-measure-element") ? 8*(this.textContent?.length??0) : 0;
  });
  vi.spyOn(HTMLElement.prototype,"offsetHeight","get").mockReturnValue(16);
  let resize=()=>{};
  vi.stubGlobal("ResizeObserver",class {
    constructor(private callback:()=>void){}
    observe(element:HTMLElement){if(element.classList.contains("log-terminal")) resize=this.callback;}
    disconnect(){}
  });
  const writeText=vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("navigator",{clipboard:{writeText}, userAgent:"test", platform:"test"});
  const first="   unclassified text (Worker  \n";
  const last="\n(worker pid=3) INFO  \x1b[32mRow\x1b[0m\tcount\n";
  vi.stubGlobal("fetch",vi.fn(async(url:string)=>url.includes("after=3")
    ? Response.json({entries:[log(4,"appended line\n","raw")],cursor:4})
    : Response.json({
    entries:[log(1,"Training","training"),log(2,first,"raw"),{...log(3,last,"raw"),level:"WARNING"}],cursor:3
  })));
  const view=render(<JobLogs token="" kind="predictions" run="test" attempt="a1" live/>);
  await screen.findByRole("button",{name:"Events"});
  const region=screen.getByRole("region",{name:"Execution logs"});
  await waitFor(()=>expect(region.querySelector(".xterm-rows")?.textContent).toContain("Row"));
  expect(region.textContent).not.toContain("[32m");
  const host=region.querySelector<HTMLElement>(".log-terminal")!;
  const screenElement=host.querySelector<HTMLElement>(".xterm-screen")!;
  host.style.cssText="height:320px;width:800px";
  resize();
  const wide=parseFloat(screenElement.style.width);
  expect(wide).toBeGreaterThan(0);
  host.style.width="420px";
  resize();
  expect(parseFloat(screenElement.style.width)).toBeLessThan(wide);
  const search=screen.getByLabelText("Search logs");
  fireEvent.change(search,{target:{value:"(worker"}});
  await screen.findByText("1 / 2");
  fireEvent.click(screen.getByLabelText("Next match"));
  await screen.findByText("2 / 2",{selector:"small[aria-live]"});
  fireEvent.keyDown(search,{key:"Enter",shiftKey:true});
  await screen.findByText("1 / 2");
  fireEvent.click(screen.getByLabelText("Match case"));
  await screen.findByText("1 / 1");
  fireEvent.click(screen.getByRole("button",{name:"Copy logs"}));
  expect(writeText).toHaveBeenCalledWith(first+last);
  fireEvent.change(screen.getByLabelText("Filter log level"),{target:{value:"WARNING"}});
  await waitFor(()=>expect(region.textContent).not.toContain("unclassified"));
  await waitFor(()=>expect(region.textContent).toContain("Row"));
  fireEvent.click(screen.getByRole("button",{name:"Clear filters"}));
  await waitFor(()=>expect(region.textContent).toContain("unclassified"));
  fireEvent.click(screen.getByRole("button",{name:"Wrap lines"}));
  const terminal=region.querySelector(".xterm");
  view.rerender(<JobLogs token="" kind="predictions" run="test" attempt="a1" live={false}/>);
  await waitFor(()=>expect(region.textContent).toContain("appended"));
  expect(region.querySelector(".xterm")).toBe(terminal);
  expect(region.textContent?.match(/unclassified/g)).toHaveLength(1);
  fireEvent.click(screen.getByRole("button",{name:"Events"}));
  expect(region.textContent).toContain("Training");
  expect(region.textContent).not.toContain("unclassified");
});

test("direct Doris receipts show the target without file or evaluation controls", async () => {
  const fetch = backend();
  const normal = fetch.getMockImplementation()!;
  fetch.mockImplementation(async (path, options) => {
    if (path.endsWith("/predictions/prediction-1")) return Response.json({
      model_version: version, configuration: {...config, doris_output: "scores"},
      attempts: [{...attempt, result: {doris_output: "scores", rows: 20}}],
    });
    return normal(path, options);
  });
  open("inference");
  fireEvent.click(within(await screen.findByRole("row", {name: /Forest/})).getByRole("button", {name: "Details"}));
  await screen.findByText(/scores · Doris Stream Load/);
  expect(screen.queryByRole("button", {name: "Preview results"})).toBeNull();
  expect(screen.queryByText("Parquet files")).toBeNull();
  expect(screen.queryByRole("img", {name: "ROC"})).toBeNull();
});
