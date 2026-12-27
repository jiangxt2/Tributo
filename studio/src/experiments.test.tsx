import {cleanup, fireEvent,render,screen, waitFor} from "@testing-library/react";
import {expect,test,vi,afterEach} from "vitest";
import {Experiments,SearchSettings,searchBody,restoreSearch} from "./experiments";
import {atThreshold} from "./analytics";
import {TrialResults} from "./examples";

afterEach(()=>{cleanup();vi.unstubAllGlobals();});
test("completed search shows and copies exact integers and marks only the winner after sorting", () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("navigator", {clipboard: {writeText}, userAgent: "test", platform: "test"});
  const seeds = ["9007199254740992", "9007199254740993"];
  const trials = seeds.map((seed, i) => ({
    parameter: Number(seed), parameters: {seed: Number(seed)},
    parameters_json: `{"seed":${seed}}`, score: i ? 0.1 : 0.2,
  }));
  const result = {metric: "inertia", mode: "min", best_index: 1, trials,
    parameters: trials[1].parameters, parameters_json: trials[1].parameters_json};
  render(<TrialResults result={result} />);
  expect(screen.getByText("seed = 9007199254740993")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", {name: "Copy best parameters"}));
  expect(writeText).toHaveBeenCalledWith('{"seed":9007199254740993}');
  const rows = screen.getAllByRole("row").slice(1);
  expect(rows[0].textContent).toContain("9007199254740993 ✓");
  expect(rows[1].textContent).toContain("9007199254740992");
  expect(rows[1].textContent).not.toContain("✓");
  expect(screen.queryByRole("img", {name: "Parameter impact"})).toBeNull();
  expect(screen.getByRole("img", {name: "Trial ranking"})).toBeTruthy();
});

test("threshold exploration changes only the selected confusion counts",()=>{
  const data={seconds:1,throughput:4,metrics:{AUC:0.75,Recall:1},threshold_counts:[[1,1,0,2],[2,0,1,1]]};
  expect(atThreshold(data,0).metrics?.Precision).toBeCloseTo(2/3);
  expect(atThreshold(data,1).metrics).toMatchObject({AUC:0.75,Recall:0.5,Precision:1});
  expect(data.metrics.Recall).toEqual(1);
});
test("search mode is explicit and only numeric grids are offered",()=>{
  const change=vi.fn();
  render(<SearchSettings algorithm="xgboost" change={change}/>);
  fireEvent.change(screen.getByLabelText("Search workflow"),{target:{value:"search"}});
  expect(JSON.parse(searchBody(change.mock.calls[0][0]))).toMatchObject({action:"search",grid:{"model.max_depth":[2,3]},concurrency:1});
});
test("experiments load on demand and keep their run identity",async()=>{
  const filter=vi.fn();
  vi.stubGlobal("fetch",vi.fn().mockResolvedValue(Response.json([{id:"g",name:"Rates",runs:["1"],tags:["a"]}])));
  render(<Experiments token="" selected={[]} filter={filter}/>);
  expect(fetch).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText("Experiments"));
  await screen.findByText("Rates · 1");
  fireEvent.change(screen.getByLabelText("Experiment"),{target:{value:"g"}});
  await waitFor(()=>expect(filter).toHaveBeenCalledWith(["1"]));
});

test("reopening a changed experiment never saves stale edits with the new revision",async()=>{
  const first={id:"g",revision:"old",name:"Rates",runs:["1"],tags:["a"]};
  const fetcher=vi.fn().mockResolvedValueOnce(Response.json([first])).mockResolvedValueOnce(Response.json([{...first,revision:"new",name:"Remote",runs:["2"]}]));
  vi.stubGlobal("fetch",fetcher);
  const filter=vi.fn();
  render(<Experiments token="" selected={[]} filter={filter}/>);
  const summary=screen.getByText("Experiments");
  fireEvent.click(summary);
  await screen.findByText("Rates · 1");
  fireEvent.change(screen.getByLabelText("Experiment"),{target:{value:"g"}});
  fireEvent.change(screen.getByLabelText("Tags"),{target:{value:"edited"}});
  fireEvent.click(summary);
  await new Promise(resolve=>setTimeout(resolve,10));
  fireEvent.click(summary);
  const reload=await screen.findByText(/Reload latest revision/);
  expect((screen.getByText(/Save and add selected runs/) as HTMLButtonElement).disabled).toBe(true);
  expect(screen.getByDisplayValue("edited")).toBeTruthy();
  fireEvent.click(reload);
  expect(screen.getByDisplayValue("Remote")).toBeTruthy();
  expect(filter).toHaveBeenLastCalledWith(["2"]);
});
test("copying an unfinished search preserves the budget and action",()=>{
  const config={action:"search" as const,grid:{"model.max_depth":[2,3]},metric:"validation-logloss",mode:"min",concurrency:1,time_budget_s:60};
  expect(JSON.parse(searchBody(restoreSearch(config)!))).toEqual(config);
  expect(restoreSearch(null)).toBeUndefined();
});
test("restoring a grid uses the original integers even when the parsed values coincide",()=>{
  const grid_json='{"seed":[9007199254740992,9007199254740993]}';
  const saved={action:"search" as const,grid:JSON.parse(grid_json),grid_json,concurrency:1};
  expect(restoreSearch(saved)?.grid).toBe(grid_json);
});
