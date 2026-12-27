import {cleanup,fireEvent,render,screen,waitFor} from "@testing-library/react";
import {afterEach,expect,test,vi} from "vitest";
import {ServingPanel} from "./serving";
afterEach(()=>{cleanup();vi.unstubAllGlobals();});
test("submits only an approved target and a fixed version",async()=>{
  const requests:Record<string,unknown>[]=[];
  vi.stubGlobal("fetch",vi.fn(async(_:string,options:RequestInit)=>{
    if(options.method==="POST"){
      requests.push(JSON.parse(String(options.body)));
      return Response.json({detail:"Service changed."},{status:409});
    }
    return Response.json({targets:["safe"],services:[]});
  }));
  render(<ServingPanel version="v1" token="test" width={3}/>);
  await screen.findByText("safe");
  const start=screen.getByText("Start service") as HTMLButtonElement;
  expect(start.disabled).toBe(true);
  const name=screen.getByLabelText("Service name");
  fireEvent.change(name,{target:{value:"/another"}});
  expect(start.disabled).toBe(true);
  fireEvent.change(name,{target:{value:"churn"}});
  fireEvent.click(start);
  await waitFor(()=>expect(requests[0]).toEqual({target:"safe",name:"churn",replicas:1,model_version:"v1",request_key:expect.any(String)}));
  expect(await screen.findByRole("alert")).toHaveProperty("textContent","Service changed.");
});

test("only an explicit missing job offers recovery with its revision",async()=>{
  const service={name:"abc",id:"a",state:"missing",target:"safe",revision:"v2",updated:new Date().toISOString(),replicas:1};
  const calls:string[]=[];
  vi.stubGlobal("fetch",vi.fn(async(path:string,options:RequestInit)=>{
    if(options.method==="POST"){calls.push(path);return Response.json({...service,state:"submitted"});}
    return Response.json(path.endsWith("/history")?[]:{targets:["safe"],services:[service]});
  }));
  render(<ServingPanel version="v1" token="test"/>);
  await screen.findByText(/safe \/ abc/);
  fireEvent.change(screen.getByLabelText("Service"),{target:{value:"a"}});
  expect((screen.getByText("Deploy selected version") as HTMLButtonElement).disabled).toBe(true);
  fireEvent.click(screen.getByText("Recover missing job"));
  await waitFor(()=>expect(calls).toEqual(["/api/platform/services/a/recover?base=v2"]));
});
