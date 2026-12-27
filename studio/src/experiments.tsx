import { useEffect, useState } from "react";
import { api, isConfigObject, jsonWithObject } from "./api";
import { useStudioText } from "./preferences";

type Group = {id:string; revision:string; name:string; runs:string[]; tags:string[]};
export function Experiments({token, selected, filter}:{
  token:string; selected:string[]; filter:(ids:string[]|null)=>void;
}) {
  const {t} = useStudioText();
  const [groups, setGroups] = useState<Group[]>([]);
  const [group, select] = useState<Group>();
  const [name,setName] = useState("");
  const [tags,setTags] = useState("");
  const [busy,pending] = useState(false);
  const [error,fail] = useState("");
  const path = "/platform/runs/experiments";
  const [expanded, expand] = useState(false);
  useEffect(() => () => filter(null), [filter]);
  const stale = !!group && groups.some(item=>item.id===group.id && item.revision!==group.revision);
  useEffect(()=>{
    if (!expanded) return;
    const controller = new AbortController();
    api<Group[]>(token,path,{signal:controller.signal})
      .then(items=>{if(!controller.signal.aborted && Array.isArray(items)) setGroups(items);})
      .catch(err=>{if(!controller.signal.aborted)fail(err.message);});
    return ()=>controller.abort();
  },[token,expanded]);
  function change(item?:Group) {
    select(item);
    filter(item?.runs ?? null);
    setName(item?.name ?? "");
    setTags(item?.tags.join(", ") ?? "");
    fail("");
  }
  async function save(remove:boolean){
    pending(true); fail("");
    const existing = group?.runs ?? [];
    const body = {base:group?.revision, name:name.trim(),
      tags:Array.from(new Set(tags.split(",").map(s=>s.trim()).filter(Boolean))),
      runs:remove ? existing.filter(id=>!selected.includes(id)) : Array.from(new Set([...existing,...selected]))};
    try {
      const result = await api<Group>(token,path,{method:"POST",body:JSON.stringify(body)});
      setGroups(list=>[result,...list.filter(x=>x.id!==result.id)]);
      change(result);
    } catch (e) {fail((e as Error).message);} finally {pending(false);}
  }
  return <details className="dashboard-panel" onToggle={e=>expand(e.currentTarget.open)}>
    <summary>{t("Experiments")} {group && "· "+group.name}</summary>
    <div className="field-grid">
      <label>{t("Experiment")}<select value={group?.id ?? ""} onChange={e=>change(groups.find(g=>g.id===e.target.value))}>
        <option value="">{t("All runs")}</option>
        {groups.map(item=><option key={item.id} value={item.id}>{item.name} · {item.runs.length}</option>)}
      </select></label>
      <label>{t("Experiment name")}<input maxLength={128} value={name} onChange={e=>setName(e.target.value)}/></label>
      <label>{t("Tags")}<input value={tags} placeholder={t("Comma-separated tags")} onChange={e=>setTags(e.target.value)}/></label>
    </div>
    <div className="actions">
      {stale && <button disabled={busy} onClick={()=>change(groups.find(item=>item.id===group?.id))}>{t("Experiment changed. Reload latest revision")}</button>}
      <button disabled={busy || stale || !name.trim()} onClick={()=>void save(false)}>
        {t(group ? "Save and add selected runs" : "Create from selection")} · {selected.length}
      </button>
      {group && <button disabled={busy || stale || !selected.length} onClick={()=>void save(true)}>{t("Remove selected from experiment")}</button>}
      {group && <button onClick={()=>change()}>{t("All runs")}</button>}
    </div>
    {error && <p role="alert">{t(error)}</p>}
  </details>;
}

export type SearchDraft = {action:"fit"|"search"; grid:string; metric:string; mode:string; concurrency:number; seconds:string};
export type SearchConfig = {action:SearchDraft["action"]; grid:Record<string,number[]>; grid_json?:string; metric?:string|null; mode?:string|null; concurrency:number; time_budget_s?:number|null};
export function restoreSearch(s?:SearchConfig|null): SearchDraft|undefined {
  if (!s) return undefined;
  return {action:s.action,grid:s.grid_json??JSON.stringify(s.grid),metric:s.metric??"",mode:s.mode??"",
    concurrency:s.concurrency,seconds:s.time_budget_s?.toString()??""};
}
export function searchBody(s:SearchDraft): string {
  if(!isConfigObject(s.grid)) throw new Error("Enter a numeric grid as JSON.");
  return jsonWithObject({
    action:s.action, metric:s.metric.trim()||null, mode:s.mode||null,
    concurrency:s.concurrency, time_budget_s:s.seconds ? Number(s.seconds) : null,
  }, "grid", s.grid);
}
export function SearchSettings({value,change,algorithm}:{
  value?:SearchDraft;change:(value?:SearchDraft)=>void;algorithm:string;
}){
  const {t}=useStudioText();
  const path:Record<string,string> = {xgboost:"model.max_depth", lightgbm:"model.num_leaves",
    random_forest:"n_estimators", kmeans:"n_clusters", dnn:"optimizer.learning_rate",pu:"optimizer.learning_rate",
    x_learner:"training.num_rounds"};
  const key = path[algorithm] ?? "learning_rate";
  const defaults:SearchDraft={action:"search",grid:JSON.stringify({[key]:key.endsWith("learning_rate")?[0.01,0.05]:[2,3]}),
    metric:"",mode:"",concurrency:1,seconds:""};
  const combinations = value && isConfigObject(value.grid) ?
    Object.values(JSON.parse(value.grid) as Record<string,unknown>).reduce<number>((n,v)=>n*(Array.isArray(v)?v.length:0),1) : 0;
  return <section className="dashboard-panel">
    <label>{t("Search workflow")}<select value={value?.action??""} onChange={event=>{
      const action=event.target.value;
      change(action==="fit" || action==="search" ? {...(value??defaults),action} : undefined);
    }}>
      <option value="">{t("Train once")}</option>
      <option value="search">{t("Search only")}</option>
      <option value="fit">{t("Search and train")}</option>
    </select></label>
    {value && <>
      <label>{t("Parameter grid")}<textarea rows={3} value={value.grid} onChange={e=>change({...value,grid:e.target.value})}/></label>
      <p>{combinations} {t("trials")} · {t(value.action==="fit"?"One final fit":"No model will be registered")}</p>
      <div className="field-grid">
        <label>{t("Objective metric")}<input value={value.metric} placeholder={t("Algorithm default")} onChange={e=>change({...value,metric:e.target.value})}/></label>
        <label>{t("Direction")}<select value={value.mode} onChange={e=>change({...value,mode:e.target.value})}>
          <option value="">{t("Algorithm default")}</option><option value="min">Min</option><option value="max">Max</option>
        </select></label>
        <label>{t("Concurrency")}<input type="number" min={1} max={128} value={value.concurrency} onChange={e=>change({...value,concurrency:Number(e.target.value)})}/></label>
        <label>{t("Time budget (seconds)")}<input type="number" min={1} value={value.seconds} onChange={e=>change({...value,seconds:e.target.value})}/></label>
      </div>
    </>}
  </section>;
}
