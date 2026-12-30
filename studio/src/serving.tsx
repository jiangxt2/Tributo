import {useEffect, useState} from "react";
import {api,isConfigObject,jsonWithObjects} from "./api";
import {useStudioText} from "./preferences";

interface Service {
  id:string; name:string; target:string; app:string; revision:string; state:string;
  route:string; port:number; model_version:string; bundle_id:string;
  action:string; replicas:number; updated:string; notice?:string;
}
type Directory = {targets:string[]; services:Service[]};
type Check = {bundle_id:string;predictions:unknown[];inference_time_ms:number};
const path="/platform/services";

export function ServingPanel({token,version,width}:{token:string;version:string;width?:number|string}) {
  const {t,locale}=useStudioText();
  const [list,setList]=useState<Directory>({targets:[],services:[]});
  const [selected,select]=useState("");
  const [history,versions]=useState<Service[]>([]);
  const [name,setName]=useState("");
  const [target,setTarget]=useState("");
  const [replicas,scale]=useState("1");
  const [native,setNative]=useState("");
  const [busy,pending]=useState(false);
  const [error,fail]=useState("");
  const [generation,reload]=useState(0);
  const [sample,setSample]=useState(JSON.stringify({features:[Array(typeof width==="number"&&width>0&&width<=256?width:2).fill(0)]}));
  const [result,show]=useState<Check>();
  const active=list.services.find(s=>s.id===selected);
  const currentTarget=active?.target||target||list.targets[0];
  const refresh=()=>reload(n=>n+1);
  useEffect(()=>{
    const ctrl=new AbortController();
    api<Directory>(token,path,{signal:ctrl.signal}).then(data=>{
      if(!ctrl.signal.aborted)setList(data);
    }).catch(e=>{if(!ctrl.signal.aborted)fail(e.message);});
    return ()=>ctrl.abort();
  },[token,generation]);
  useEffect(()=>{
    versions([]);
    if(!active)return;
    const ctrl=new AbortController();
    api<Service[]>(token,path+"/"+active.id+"/history",{signal:ctrl.signal})
      .then(data=>{if(!ctrl.signal.aborted)versions(data);})
      .catch(e=>{if(!ctrl.signal.aborted)fail(e.message);});
    return ()=>ctrl.abort();
  },[token,selected,active?.revision]);
  useEffect(()=>{
    if(!active||active.state!=="submitted"||busy || error)return;
    const id=active.id;
    const ctrl=new AbortController();
    const timer=window.setTimeout(()=>{
      api<Service>(token,path+"/"+id+"/refresh",{method:"POST",signal:ctrl.signal})
        .then(next=>{if(!ctrl.signal.aborted)setList(old=>({...old,services:old.services.map(s=>s.id===id?next:s)}));})
        .catch(e=>{if(!ctrl.signal.aborted)fail(e.message);});
    },3000);
    return ()=>{ctrl.abort();window.clearTimeout(timer);};
  },[token,active,busy,error]);
  async function action(kind:"deploy"|"restore"|"stop"|"refresh"|"test"|"recover",revision?:string) {
    pending(true);fail("");show(undefined);
    try{
      if(kind==="test"&&active){
        const response=await api<Check>(token,path+"/"+active.id+"/test",{method:"POST",body:sample});
        show(response);
      }else if(kind==="recover"&&active){
        const next=await api<Service>(token,path+"/"+active.id+"/recover?base="+active.revision,{method:"POST"});
        if(next.notice)fail(next.notice);
      }else if(kind==="refresh"&&active){
        await api(token,path+"/"+active.id+"/refresh",{method:"POST"});
      }else{
        const body={target:currentTarget,name:active?.name||name,base:active?.revision,request_key:crypto.randomUUID(),
          ...(kind==="stop"?{stop:true}:kind==="restore"?{restore:revision}:{model_version:version,replicas:Number(replicas)})};
        const raw=kind==="deploy"?native.trim():"";
        if(raw&&!isConfigObject(raw))throw new Error("Enter Ray options as a JSON object.");
        const payload=raw?jsonWithObjects(JSON.parse(JSON.stringify(body)),{ray_options:raw}):JSON.stringify(body);
        const response=await api<Service>(token,path,{method:"POST",body:payload});
        select(response.id);
        if(response.notice)fail(response.notice);
      }
      refresh();
    }catch(e){ fail((e as Error).message); }finally{pending(false);}
  }
  const valid=!!currentTarget && (!!active || /^[A-Za-z_][A-Za-z0-9_]{0,127}$/.test(name)) &&
    Number.isInteger(Number(replicas)) && Number(replicas)>=1 && Number(replicas)<=32;
  const locked=busy||["submitted","missing","unknown"].includes(active?.state??"");
  return <section className="dashboard-panel">
    <h2>{t("Online services")}</h2>
    <p className="muted">{t("Selected model version")} · <code>{version}</code></p>
    <div className="field-grid">
      <label>{t("Service")}<select value={selected} disabled={busy} onChange={e=>{
        select(e.target.value);show(undefined);fail("");
        setNative("");
        scale(String(list.services.find(s=>s.id===e.target.value)?.replicas??1));
      }}>
        <option value="">{t("New service")}</option>
        {list.services.map(s=><option key={s.id} value={s.id}>{s.target} / {s.name} · {t(s.state)}</option>)}
      </select></label>
      {!active && <>
        <label>{t("Serve target")}<select value={currentTarget??""} onChange={e=>setTarget(e.target.value)}>
          {list.targets.map(key=><option key={key}>{key}</option>)}
        </select></label>
        <label>{t("Service name")}<input value={name} maxLength={128} placeholder="churn" onChange={e=>setName(e.target.value)}/></label>
      </>}
      <details><summary>Ray options</summary><label>Deployment options (JSON)
        <textarea rows={4} value={native} spellCheck={false} placeholder='{"deployment":{}}' onChange={e=>setNative(e.target.value)}/>
      </label></details>
      <label>{t("Replicas")}<input type="number" min="1" max="32" value={replicas} onChange={e=>scale(e.target.value)}/></label>
    </div>
    {active&&<div>
      <p><strong role="status">{t(active.state)}</strong> · {new Date(active.updated).toLocaleString(locale)}</p>
      <p><code>http://127.0.0.1:{active.port}{active.route}</code> · {t("Server host")}</p>
      <p>{t("Requested Bundle")} · <code>{active.bundle_id}</code></p>
    </div>}
    <div className="actions">
      <button className="primary" disabled={!valid || locked || (!!selected && !active)} onClick={()=>void action("deploy")}>
        {t(active?"Deploy selected version":"Start service")}
      </button>
      {active && <>
        {active.state==="missing" && <button disabled={busy} onClick={()=>void action("recover")}>{t("Recover missing job")}</button>}
        {active.state==="unknown" && <p role="alert">{t("Check ownership on the original cluster before continuing.")}</p>}
        <button disabled={busy} onClick={()=>void action("refresh")}>{t("Refresh")}</button>
        <button disabled={locked||active.state==="stopped"} onClick={()=>{
          if(window.confirm(t("Stop this service?")+" "+active.name))void action("stop");
        }}>{t("Stop service")}</button>
      </>}
    </div>
    {error&&<p role="alert">{t(error)}</p>}
    {active && ["ready","verified"].includes(active.state) &&
      <section>
        <label>{t("Test request")}<textarea rows={4} spellCheck={false} maxLength={65536}
          value={sample} onChange={e=>{setSample(e.target.value);show(undefined);}}/></label>
        <p className="muted">{t("Only use non-sensitive samples. A successful request verifies the Bundle ID.")}</p>
        <button disabled={busy} onClick={()=>void action("test")}>{t("Test HTTP prediction")}</button>
        {result&&<pre>{JSON.stringify(result,null,2)}</pre>}
      </section>}
    {history.length>0 && <details><summary>{t("Service history")}</summary>
      <table className="record-table"><thead><tr><th>{t("Updated")}</th><th>Bundle</th><th>{t("Status")}</th><th>{t("Actions")}</th></tr></thead>
        <tbody>{history.map(item=><tr key={item.revision}><td>{new Date(item.updated).toLocaleString(locale)}</td>
          <td><code>{item.bundle_id}</code></td><td>{t(item.action)} · {t(item.state)}</td>
          <td>{item.state==="verified" && item.revision!==active?.revision &&
            <button disabled={locked} onClick={()=>void action("restore",item.revision)}>{t("Restore version")}</button>}</td></tr>)}</tbody>
      </table>
    </details>}
  </section>;
}
