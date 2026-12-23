import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { DataWorkspace, RuntimeWorkspace } from "./platform";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("saves a dataset with the selected source revision and authorized projection", async () => {
  const calls: [string, RequestInit][] = [];
  const responses = {
    "/api/platform/targets": { sources: ["doris"], clusters: [] },
    "/api/platform/sources": [{ id: "source", revision: "source-v1", name: "Events", target: "doris" }],
    "/api/platform/sources/source-v1/tables": ["events"],
    "/api/platform/sources/source-v1/tables/events/columns": [{ name: "signal", type: "Int64" }],
    "/api/platform/datasets": [],
  };
  vi.stubGlobal("fetch", vi.fn(async (path: keyof typeof responses, options: RequestInit) => {
    calls.push([path, options]);
    return new Response(JSON.stringify(options.method === "POST" ? {} : responses[path]), { status: 200 });
  }));
  render(<DataWorkspace token="test-token" />);
  fireEvent.change(await screen.findByLabelText("Dataset name"), { target: { value: "Signals" } });
  fireEvent.change(screen.getByLabelText("Connection"), { target: { value: "source-v1" } });
  await screen.findByRole("option", { name: "events" });
  fireEvent.change(screen.getByLabelText("Source table"), { target: { value: "events" } });
  fireEvent.click(await screen.findByRole("checkbox", { name: "signal · Int64" }));
  fireEvent.click(screen.getByRole("button", { name: "Save dataset revision" }));
  await screen.findByText("Dataset revision saved.");
  expect(calls.find(([path, options]) => path.endsWith("/datasets") && options.method === "POST")?.[1].body)
    .toBe(JSON.stringify({
      name: "Signals", source_revision: "source-v1", table: "events",
      columns: ["signal"], filters: { version: 1, steps: [] },
    }));
});

test("removes a Worker result when the selected Ray profile changes", async () => {
  const profiles = [
    { id: "one", revision: "one-v1", name: "Old", target: "old", instance: "ray-a", environment: "cpu-a" },
    { id: "two", revision: "two-v1", name: "New", target: "new", instance: "ray-a", environment: "cpu-b" },
  ];
  vi.stubGlobal("fetch", vi.fn(async (path: string) => {
    const payload = path.endsWith("/profiles") ? profiles
      : path.endsWith("/targets") ? { sources: [], clusters: ["old", "new"] }
      : path.endsWith("/datasets") ? [{ revision: "dataset-v1", name: "Events" }]
      : { resources: "sufficient_capacity", evidence: {
        read: true, reason: "Worker read completed.", algorithm_dependency: "verified", packages: {},
      } };
    return new Response(JSON.stringify(payload), { status: 200 });
  }));
  render(<RuntimeWorkspace token="test-token" />);
  const profile = await screen.findByLabelText("Existing profile");
  fireEvent.change(profile, { target: { value: "one" } });
  fireEvent.change(screen.getByLabelText("Probe dataset"), { target: { value: "dataset-v1" } });
  fireEvent.click(screen.getByRole("button", { name: "Check Worker read" }));
  await screen.findAllByText(/verified/i);
  fireEvent.change(profile, { target: { value: "two" } });
  await waitFor(() => expect(screen.queryByText("sufficient capacity")).toBeNull());
  expect(screen.getByText("ray-a · cpu-b")).toBeTruthy();
});
