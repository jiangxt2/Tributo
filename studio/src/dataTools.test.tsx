import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { ExportTools, SplitPanel } from "./dataTools";

afterEach(() => { vi.restoreAllMocks(); cleanup(); vi.unstubAllGlobals(); });
test("split percentages validate before submitting and open the train revision", async () => {
  const open = vi.fn();
  const fetcher = vi.fn().mockResolvedValue(new Response(JSON.stringify({revisions:{train:"ready"}})));
  vi.stubGlobal("fetch", fetcher);
  render(<SplitPanel token="" revision="abc" open={open}/>);
  fireEvent.click(screen.getByText("Split dataset"));
  const train = screen.getAllByRole("spinbutton")[0];
  const button = screen.getByText("Save splits") as HTMLButtonElement;
  fireEvent.change(train, {target: {value: "65"}});
  expect(button.disabled).toBe(true);
  fireEvent.change(train, {target: {value: "70"}});
  fireEvent.click(button);
  await waitFor(() => expect(open).toHaveBeenCalledWith("ready"));
  expect(JSON.parse(fetcher.mock.calls[0][1].body)).toEqual({train:70,validation:10,test:20,seed:42});
});
test("a passthrough column requires explicit opt-in", async () => {
  const fetcher = vi.fn().mockResolvedValue(new Response(JSON.stringify({detail:"Missing fragment"}),{status:422}));
  vi.stubGlobal("fetch",fetcher);
  render(<ExportTools token="xyz" run="a" attempt="b" kind="predictions" columns={["score"]} extra={["id"]}/>);
  fireEvent.click(screen.getByText("Export"));
  expect((screen.getByLabelText("id") as HTMLInputElement).checked).toBe(false);
  fireEvent.click(screen.getByText("CSV"));
  expect(await screen.findByRole("alert")).toHaveProperty("textContent","Missing fragment");
  expect(fetcher.mock.calls[0][0]).toBe("/api/platform/predictions/a/attempts/b/export?format=csv&column=score");
});

test.each(["Configuration JSON","CSV","PARQUET"])("downloads %s from a one-use authenticated response", async label=>{
  const response = new Response("result");
  vi.stubGlobal("fetch",vi.fn().mockResolvedValue(response));
  const click = vi.spyOn(HTMLAnchorElement.prototype,"click").mockImplementation(()=>{});
  const create = vi.fn(()=>"blob:download");
  class DownloadURL extends URL { static createObjectURL = create; }
  vi.stubGlobal("URL",DownloadURL);
  render(<ExportTools token="token" run="r" attempt="a" kind="predictions" columns={["score"]}/>);
  fireEvent.click(screen.getByText(label));
  await waitFor(()=>expect(click).toHaveBeenCalledOnce());
  expect(create).toHaveBeenCalledOnce();
  expect(response.bodyUsed).toBe(true);
  expect(screen.queryByRole("alert")).toBeNull();
});

test("streams the result into the selected file", async()=>{
  const write=vi.fn();
  const close=vi.fn();
  vi.stubGlobal("showSaveFilePicker",async()=>({createWritable:async()=>new WritableStream({write,close})}));
  vi.stubGlobal("fetch",vi.fn().mockResolvedValue(new Response("data")));
  render(<ExportTools token="token" run="r" attempt="a" kind="predictions" columns={["score"]}/>);
  fireEvent.click(screen.getByText("CSV"));
  await waitFor(()=>expect(close).toHaveBeenCalledOnce());
  expect(new TextDecoder().decode(write.mock.calls[0][0])).toBe("data");
});
