import {useState, useEffect, useRef} from "react";
import {api} from "./api";
import {applyEdits, modify} from "jsonc-parser";
import {Plot} from "./analytics";
import type { ModelAnalysis } from "./modelAnalytics";
import {useStudioText} from "./preferences";

export function setTreeShap(raw:string,enabled:boolean) {
  return applyEdits(raw,modify(raw,["output","explainability","enabled"],enabled,{}));
}

interface Feature {name:string; contribution:number; value:number|string|null}
interface Sample {base:number|null; prediction:number|null; features:Feature[]}
type Group={importance:Record<string,number>; samples:Record<string,Sample>};
type Report={state:string;rows:number;target:string;exactness:string;backend:string;feature_view:string;outputs:Record<string,Group>};
type Operation={notice?:string;revision:string;run:string;operation:string;attempt:string};

function Waterfall({sample}:{sample:Sample}){
  const {t}=useStudioText();
  if(sample.base===null) return <p>{t("Base value unavailable")}</p>;
  let cursor=sample.base;
  const steps=[...sample.features].sort((a,b)=>Math.abs(b.contribution)-Math.abs(a.contribution)).map(f=>{
    const from=cursor;
    cursor+=f.contribution;
    return {...f,from,to:cursor};
  });
  const limits=[sample.base,...steps.map(x=>x.to)];
  const low=Math.min(...limits),high=Math.max(...limits);
  const x=(value:number)=>185+360*(value-low)/(high-low||1);
  return <div className="dashboard-panel">
    <h3>{t("Contribution waterfall")}</h3>
    <p>{t("Base value")} {sample.base.toPrecision(5)} → {t("Sum")} {cursor.toPrecision(5)}
      {sample.prediction!==null && " · "+t("Model output")+" "+sample.prediction.toPrecision(5)}</p>
    <svg role="img" aria-label={t("Contribution waterfall")} viewBox={"0 0 680 "+steps.length*30} width="100%">
      {steps.map((s,i)=><g key={s.name} transform={"translate(0,"+i*30+")"}>
        <title>{s.name} · {s.contribution}</title>
        <text x="4" y="17" fontSize="13" fill="currentColor">{s.name.slice(0,21)}</text>
        <rect x={x(Math.min(s.from,s.to))} y="4" width={Math.max(1,Math.abs(x(s.to)-x(s.from)))} height="18"
          fill={s.contribution<0?"#367dea":"#d24b6d"} rx="2"/>
        {i<steps.length-1 && <path d={"M"+x(s.to)+" 22v12"} stroke="currentColor" strokeDasharray="2 2"/>}
        <text x="565" y="17" fontSize="13" fill="currentColor">{s.contribution>0?"+":""}{s.contribution.toPrecision(4)}</text>
      </g>)}
    </svg>
  </div>;
}

export function ExplanationCharts({report}:{report:Report}) {
  const {t}=useStudioText();
  const [output,selectOutput]=useState("");
  const [feature,selectFeature]=useState("");
  const [sample,selectSample]=useState("");
  const key=output || Object.keys(report.outputs)[0];
  const group=report.outputs[key];
  if (!group) return <p>{t("No contributions available.")}</p>;
  const names=Object.keys(group.importance).sort((a,b)=>group.importance[b]-group.importance[a]);
  const samples=Object.entries(group.samples);
  const selected=names.includes(feature)?feature:names[0];
  const row=samples.find(([id])=>id===sample)??samples[0];
  const pairs = samples.flatMap(([,s])=>s.features.filter(f=>f.name===selected));
  const xy = pairs.flatMap(f=>typeof f.value==="number"?[[f.value,f.contribution]]:[]);
  const width=Math.max(1e-10,...pairs.map(f=>Math.abs(f.contribution)));
  const stacks=new Map<number,number>();
  return <>
    <p>{report.rows} {t("rows")} · {report.target} · {report.backend} · {report.exactness} · {report.feature_view}</p>
    <div className="field-grid">
      <label>{t("Output")}<select value={key} onChange={e=>selectOutput(e.target.value)}>
        {Object.keys(report.outputs).map(k=><option key={k}>{k}</option>)}</select></label>
      <label>{t("Feature")}<select value={selected} onChange={e=>selectFeature(e.target.value)}>
        {names.map(n=><option key={n}>{n}</option>)}</select></label>
      <label>{t("Sample ID")}<select value={row?.[0]??""} onChange={e=>selectSample(e.target.value)}>
        {samples.map(([id])=><option key={id}>{id}</option>)}</select></label>
    </div>
    <p className="muted">{t("Displayed samples")} · {samples.length} / {report.rows}</p>
    <div className="explanation-grid">
      <Plot type="bar" horizontal title={t("Global importance")} labels={names}
        series={[{name:"Mean |SHAP|",data:names.map(n=>group.importance[n])}]}/>
      {row && <Waterfall sample={row[1]}/>}
      <div className="dashboard-panel">
        <h3>{t("SHAP beeswarm")} · {selected}</h3>
        <svg role="img" aria-label={t("SHAP beeswarm")} viewBox="0 0 440 308" width="100%" height="265">
          <line x1="220" x2="220" y1="0" y2="282" stroke="currentColor" opacity=".4"/>
          {pairs.map((f,i)=>{
            const x=220+190*f.contribution/width;
            const bin=Math.round(x/7);
            const n=stacks.get(bin)??0; stacks.set(bin,n+1);
            const direction=n%2?1:-1;
            return <circle key={i} cx={x} cy={140+direction*Math.ceil(n/2)*Math.min(7,260/pairs.length)}
              r="3" opacity=".75" fill={f.contribution<0?"#367dea":"#d24b6d"}>
              <title>{f.name} · {f.contribution}</title></circle>;
          })}
          {[-1,0,1].map(n=><text key={n} x={220+n*173} y="301" fill="currentColor" textAnchor="middle" fontSize="12">{(n*width).toPrecision(3)}</text>)}
        </svg>
      </div>
      {xy.length ? <Plot type="scatter" title={t("Feature dependence")} axes={[selected,"SHAP"]} series={[{name:selected,data:xy}]}/> :
        <p>{t("Numeric feature values are required for the dependence plot.")}</p>}
    </div>
  </>;
}

export function ExplainPanel({token,analysis}:{token:string;analysis:ModelAnalysis}) {
  const {t}=useStudioText();
  const [history,setHistory]=useState<Operation[]>([]);
  const [job,select]=useState("");
  const [attempt,choose]=useState("");
  const [rows,setRows]=useState("100");
  const [values,consent]=useState(false);
  const [busy,pending]=useState(false);
  const [error,fail]=useState("");
  const [result,show]=useState<Report>();
  const [generation,reload]=useState(0);
  const request=useRef<{body:string;key:string}|null>(null);
  const path="/platform/explanations";
  const available=analysis.predictions.filter(p=>p.state==="succeeded");
  const picked=available.find(p=>p.id===attempt)??available[0];
  useEffect(()=>{
    const controller=new AbortController();
    api<Operation[]>(token,path+"?model="+analysis.version,{signal:controller.signal})
      .then(items=>{if(!controller.signal.aborted)setHistory(items);})
      .catch(e=>{if(!controller.signal.aborted)fail(e.message);});
    return ()=>controller.abort();
  },[token,analysis.version,generation]);
  useEffect(()=>{
    show(undefined);
    if(!job)return;
    const controller=new AbortController();
    let timer:number;
    async function poll(){
      try{
        const r=await api<Report>(token,path+"/"+job,{signal:controller.signal});
        if(controller.signal.aborted)return;
        show(r);
        if(["pending","running"].includes(r.state))timer=window.setTimeout(poll,3000);
      }catch(e){if(!controller.signal.aborted)fail((e as Error).message);}
    }
    void poll();
    return ()=>{controller.abort();window.clearTimeout(timer);};
  },[token,job,generation]);
  async function act(cancel:boolean,retry=false){
    pending(true); fail("");
    try{
      if(cancel) await api(token,path+"/"+job+"/cancel",{method:"POST"});
      else if(retry) {
        const entry=await api<Operation>(token,path+"/"+job+"/retry",{method:"POST"});
        if(entry.notice)fail(entry.notice);
      }else if(picked) {
        const payload={
          run_id:picked.run_id,attempt_id:picked.id,model_version:analysis.version,rows:Number(rows),feature_values:values
        };
        const body=JSON.stringify(payload);
        if(request.current?.body!==body)request.current={body,key:crypto.randomUUID()};
        const entry=await api<Operation>(token,path,{method:"POST",body:JSON.stringify({...payload,request_key:request.current.key})});
        if(entry.notice)fail(entry.notice);
        else request.current=null;
        select(entry.revision);
      }
      reload(x=>x+1);
    }catch(e){fail((e as Error).message);}finally{pending(false);}
  }
  return <section className="dashboard-panel">
    <h2>{t("Explain predictions")}</h2>
    <p>{t("Reads the selected input again. Use a fixed file with unique row IDs.")}</p>
    {picked && <>
      <div className="field-grid">
        <label>{t("Prediction run")}<select value={picked.id} onChange={e=>choose(e.target.value)}>
          {available.map(p=><option key={p.id} value={p.id}>{p.dataset_name??p.run_id.slice(0,8)} · #{p.number}</option>)}
        </select></label>
        <label>{t("Rows to explain")}<input type="number" min="1" max="1000" value={rows} onChange={e=>setRows(e.target.value)}/></label>
      </div>
      <label><input type="checkbox" checked={values} onChange={e=>consent(e.target.checked)}/>{t("Save feature values for the dependence plot")}</label>
      <button className="primary" disabled={busy || !(Number(rows)>=1 && Number(rows)<=1000)} onClick={()=>void act(false)}>{t("Run SHAP")}</button>
    </>}
    {!picked && <p>{t("Run batch prediction with a row ID first.")}</p>}
    <label>{t("Explanation history")}<select value={job} onChange={e=>{select(e.target.value);fail("");}}>
      <option value="">—</option>{history.map(item=><option key={item.revision} value={item.revision}>{item.operation.slice(0,8)} · {item.run.slice(0,8)}</option>)}
    </select></label>
    {error && <p role="alert">{t(error)}</p>}
    {job && <button onClick={()=>reload(x=>x+1)}>{t("Refresh")}</button>}
    {result && <strong role="status">{t(result.state)}</strong>}
    {result && ["pending","running"].includes(result.state)&&<button disabled={busy} onClick={()=>void act(true)}>{t("Cancel")}</button>}
    {result?.state==="missing" && <button disabled={busy} onClick={()=>void act(false,true)}>{t("Retry submission")}</button>}
    {result?.state==="succeeded" && <ExplanationCharts key={job} report={result}/>}
  </section>;
}
