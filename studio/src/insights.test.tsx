import {render,screen,fireEvent,cleanup,waitFor} from "@testing-library/react";
import {afterEach,expect,test,vi} from "vitest";
import {setTreeShap,ExplanationCharts,ExplainPanel} from "./insights";
import { EvaluationCharts } from "./analytics";
import { StudioLocale } from "./preferences";
import type {ModelAnalysis} from "./modelAnalytics";

afterEach(()=>{cleanup();vi.unstubAllGlobals()});

test("PU recall describes labeled positives while precision, F1 and AUC use the prior", () => {
  const metrics = { pu_recall: 0.8, pu_precision: 0.6, pu_f1: 0.69, pu_auc: 0.73 };
  const pu = { observed: 0.2, prior: 0.4, independent_truth: false };
  const result = { seconds: 1, throughput: 20, pu, metrics };
  const view = render(<EvaluationCharts result={result} />);
  expect(screen.getByText("Recall on labeled positives")).toBeTruthy();
  for (const label of ["Estimated PU precision", "Estimated PU F1", "Estimated PU AUC"]) {
    expect(screen.getByText(label)).toBeTruthy();
  }
  expect(screen.getByText(/PU precision, F1 and AUC depend on/)).toBeTruthy();
  expect(screen.getByText(/No independent labels/)).toBeTruthy();
  expect(screen.queryByText("AUC")).toBeNull();

  view.rerender(
    <StudioLocale.Provider value="zh-CN">
      <EvaluationCharts result={{
        ...result, pu: { ...pu, independent_truth: true }, metrics: { ...metrics, AUC: 0.9 },
      }} />
    </StudioLocale.Provider>,
  );
  expect(screen.getByText("已标记正例召回率")).toBeTruthy();
  expect(screen.getByText(/有独立标签/)).toBeTruthy();
  expect(screen.getByText(/PU 精确率、F1 和 AUC/)).toBeTruthy();
  expect(screen.getByText("PU AUC 估计值")).toBeTruthy();
  expect(screen.getAllByText("AUC").length).toBeGreaterThan(0);
});

test("explains an output without inventing unavailable feature values",()=>{
  const report={state:"succeeded",rows:1,target:"model_output",exactness:"exact",backend:"tree",
    feature_view:"raw",outputs:{score:{importance:{usage:0.2},samples:{abc:{
      base:0.1,prediction:0.3,features:[{name:"usage",contribution:0.2,value:null}]}}}}};
  render(<ExplanationCharts report={report}/>);
  expect(screen.getByRole("img",{name:"Contribution waterfall"})).toBeTruthy();
  expect(screen.getByRole("img",{name:"SHAP beeswarm"})).toBeTruthy();
  expect(screen.getByText(/Numeric feature values/)).toBeTruthy();
  expect(screen.getByLabelText("Sample ID").textContent).toContain("abc");
});

test("explicit explanation uses project IDs only and defaults to hidden values",async()=>{
  const requests:unknown[]=[];
  vi.stubGlobal("fetch",vi.fn(async(_:string,init:RequestInit)=>{
    if(init.method==="POST"){
      requests.push(JSON.parse(String(init.body)));
      return Response.json({detail:"Not available"},{status:422});
    }
    return Response.json([]);
  }));
  render(<ExplainPanel token="" analysis={{version:"v", predictions:[
    {id:"x",run_id:"retry",number:2,state:"failed"},
    {id:"a",run_id:"r",number:1,state:"succeeded"}]} as ModelAnalysis}/>);
  fireEvent.click(screen.getByText("Run SHAP"));
  await waitFor(()=>expect(requests).toEqual([{request_key:expect.any(String),model_version:"v",attempt_id:"a",run_id:"r",rows:100,feature_values:false}]));
  expect(await screen.findByRole("alert")).toHaveProperty("textContent","Not available");
});

test("SHAP toggles only the output field and preserves numeric tokens",()=>{
  const raw='{"model":{"seed":9007199254740993},"training":{"num_rounds":2.0},"output":{"explainability":{"enabled":false,"backend":"tree"}}}';
  const enabled=setTreeShap(raw,true);
  expect(enabled).toBe(raw.replace("false","true"));
  expect(setTreeShap(enabled,false)).toBe(raw);
  expect(setTreeShap(enabled,true)).toBe(enabled);
  expect(JSON.parse(setTreeShap("{}",true)).output.explainability.enabled).toBe(true);
});
