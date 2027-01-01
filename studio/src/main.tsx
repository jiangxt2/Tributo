import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { api, isConfigObject } from "./api";
import type { Algorithm, AlgorithmDetail, Capabilities } from "./api";
import { restoreSearch } from "./experiments";
import { ConfigEditor } from "./editor";
import type { ConfigurationDraft } from "./editor";
import { DatasetLibrary, roleInput, type LibraryDataset } from "./datasetLibrary";
import { DataWorkspace } from "./connections";
import { ModelWorkspace, PredictionWorkspace, RuntimeContext, RuntimeSettings, TrainingInputs, TrainingRuns } from "./platform";
import type { BindingDraft, RunDraft, TrainingSession, TrainingSetup } from "./platform";
import { PreferencesControls, StudioLocale, studioText, usePreferences, useStudioText } from "./preferences";
import { AlgorithmIcon, AlgorithmIdentity, orderedAlgorithms, TributoMark, WorkspaceIcon, WorkspaceDiscovery, WorkspaceTabs, algorithmName } from "./workbench";
import { AlgorithmOverview, InputFacts, useAlgorithmGuide } from "./algorithmGuide";
import { BuiltinTraining, DependencyStatus, simulatedUplift, type Example } from "./examples";
import { OverviewCharts } from "./overviewCharts";
import { WorkspaceState, clearTab, readRoute, readTab, routeUrl, safeDraft, useRouteField, writeTab, type Route, type Workspace } from "./workspaceState";
import { DraftPicker, saveDraft, type SavedDraft } from "./drafts";
import "./styles.css";

interface AlgorithmDraft {
  savedId?: string;
  configuration?: ConfigurationDraft;
  binding?: BindingDraft;
  sdkInputs?: string;
  setup?: TrainingSetup;
}

const workspacePages = [
  ["overview", "Overview"],
  ["algorithms", "Algorithms"],
  ["data", "Data"],
  ["runs", "Train"],
  ["models", "Models"],
  ["predictions", "Inference"],
] as const;
const algorithmTabs = ["Overview", "Inputs", "Parameters"] as const;

function trainingRoute(route: Route, capabilities: Capabilities, algorithms: Algorithm[]): Route {
  if (route.page !== "new-run") return route;
  const builtin = capabilities.local_examples && route.params.dataset?.startsWith("builtin-");
  return builtin || algorithms.some(item => item.name === route.params.algorithm && item.training)
    ? route : { page: "runs", params: {} };
}

function datasetMapping(setup: TrainingSetup) {
  if (!setup.datasetInputs || !isConfigObject(setup.datasetInputs)) return;
  const input = JSON.parse(setup.datasetInputs).train;
  if (!Array.isArray(input?.features)) return;
  const identity = setup.identity ?? "", treatment = setup.treatment ?? "";
  return { features: input.features.filter((name: string) => name !== identity && name !== treatment).join(", "),
    label: input.label ?? "", identity, treatment };
}

function AlgorithmPanel({ name, token, validationAvailable, platformAvailable, draft, editDraft, openRun,
  trainingSession, startTraining, tryExample, parametersOnly }: {
  name: string;
  token: string;
  validationAvailable: boolean;
  platformAvailable?: boolean;
  draft?: AlgorithmDraft;
  editDraft: (update: AlgorithmDraft) => void;
  openRun?: (id: string) => void;
  trainingSession?: TrainingSession;
  startTraining?: () => void;
  tryExample?: () => void;
  parametersOnly?: boolean;
}) {
  const { t } = useStudioText();
  const guide = useAlgorithmGuide(name);
  const [detail, setDetail] = useState<AlgorithmDetail>();
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [tab, setTab] = useRouteField<typeof algorithmTabs[number]>("tab", "Overview", algorithmTabs);
  useEffect(() => {
    const controller = new AbortController();
    api<AlgorithmDetail>(token, `/algorithms/${encodeURIComponent(name)}`, { signal: controller.signal })
      .then((result) => { if (!controller.signal.aborted) setDetail(result); })
      .catch((failure: Error) => { if (!controller.signal.aborted) setError(failure.message); });
    return () => controller.abort();
  }, [name, token, attempt]);
  useEffect(() => {
    if (!parametersOnly || !detail || draft?.configuration) return;
    const raw = JSON.stringify(detail.example, null, 2);
    editDraft({ configuration: { raw, lastValidRaw: raw } });
  }, [detail, draft?.configuration, editDraft, parametersOnly]);

  if (error) return (
    <div><p role="alert">{error}</p>
      <button onClick={() => { setError(""); setAttempt(attempt + 1); }}>{t("Retry")}</button>
    </div>
  );
  if (!detail) return <p role="status">{t("Loading algorithm…")}</p>;
  if (parametersOnly) return <ConfigEditor platformAvailable={platformAvailable} algorithm={detail} token={token} validationAvailable={validationAvailable}
    draft={draft?.configuration} onConfigChange={(configuration) => editDraft({ configuration })}
    mappedInput={draft?.setup?.inputMode === "binding" ? draft.binding?.train :
      draft?.setup?.inputMode === "dataset" && draft.setup.datasetInputs ? datasetMapping(draft.setup) : undefined} />;
  return (
    <article className="algorithm-detail">
      <header className="section-heading algorithm-heading">
        <div className="algorithm-title">
          <AlgorithmIcon name={name} />
          <div>
            <h2>{algorithmName(detail.name)}</h2>
            <p className="muted">{guide?.summary ?? [detail.model_family, ...detail.problem_types]
              .filter(Boolean).map((value) => value?.replaceAll("_", " ")).join(" · ")}</p>
          </div>
        </div>
        <div className="actions">
          <button onClick={() => setTab("Parameters")}>{t("Configure")}</button>
          {tryExample && <button disabled={!!detail.missing_dependencies?.length} onClick={tryExample}>{t("Try example")}</button>}
          {startTraining && detail.registered && detail.training && <button className="primary" onClick={startTraining}>{t("New run")}</button>}
        </div>
      </header>
      <DependencyStatus missing={detail.missing_dependencies} />
      {tryExample && name === "x_learner" && <small>{t(simulatedUplift)}</small>}
      <WorkspaceTabs label="Algorithm details" tabs={algorithmTabs} value={tab} change={setTab} />
      <section role="tabpanel" aria-label={t(tab)}>
        {tab === "Overview" && <AlgorithmOverview detail={detail} />}
        {tab === "Inputs" && <>
          <section className="guide-card">
            <h3>{t("Data requirements")}</h3>
            <InputFacts detail={detail} />
          </section>
          {platformAvailable && detail.training &&
            <TrainingInputs token={token} workflow={detail.name} spec={detail.training} configuration={draft?.configuration?.raw ?? JSON.stringify(detail.example)}
              draft={draft?.binding} onDraftChange={(binding) => editDraft({ binding })} openRun={openRun}
              session={trainingSession} sdkDraft={draft?.sdkInputs} onSdkDraftChange={(sdkInputs) => editDraft({ sdkInputs })} />}
        </>}
        {tab === "Parameters" && guide && <section className="guide-card">
          <h3>{t("Key parameters")}</h3>
          <div className="table-scroll">
            <table className="record-table">
              <thead><tr><th>{t("Parameter")}</th><th>{t("Description")}</th><th>{t("SDK default")}</th></tr></thead>
              <tbody>{guide.parameters.map(({ key, description, value }) => <tr key={key}>
                <td><code>{key}</code></td><td>{description}</td><td>{value ? t(value) : t("Undeclared")}</td>
              </tr>)}</tbody>
            </table>
          </div>
        </section>}
        {tab === "Parameters" && <ConfigEditor platformAvailable={platformAvailable} algorithm={detail} token={token}
          validationAvailable={validationAvailable} draft={draft?.configuration}
          onConfigChange={(configuration) => editDraft({ configuration })} />}
      </section>
    </article>
  );
}

export function Studio() {
  const [token, setToken] = useState("");
  const [localPreview, setLocalPreview] = useState<boolean>();
  const [session, setSession] = useState<{ capabilities: Capabilities; algorithms: Algorithm[]; training: TrainingSession }>();
  const [route, setRoute] = useState<Route>({ page: "algorithms", params: {} });
  const workspace = route.page;
  const run = workspace === "runs" ? route.params.run ?? "" : "";
  const wizardAlgorithm = workspace === "new-run" ? route.params.algorithm ?? "" : "";
  const scope = session?.capabilities.workspace_scope;
  const navigation = useRef(0);
  const [dataset, setDataset] = useState("");
  const visited = useRef<Partial<Record<Workspace, Route>>>({});
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [profileGeneration, refreshProfiles] = useState(0);
  const [selected, setSelected] = useState("");
  const [algorithmQuery, setAlgorithmQuery] = useState("");
  const [dataVisited, setDataVisited] = useState(false);
  const [runsVisited, setRunsVisited] = useState(false);
  const [saving, setSaving] = useState(false);
  const [sampleGeneration, refreshSamples] = useState(0);
  const [preparing, setPreparing] = useState(false);
  const [exampleError, setExampleError] = useState("");
  const [drafts, setDrafts] = useState<Record<string, AlgorithmDraft>>({});
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const preferences = usePreferences(session?.capabilities.preferences_storage, session ? token : "");
  const { locale, theme } = preferences.values;
  const t = (message: string) => studioText(locale, message);

  async function connect(accessToken: string, signal?: AbortSignal) {
    setPending(true);
    setError("");
    try {
      const capabilities = await api<Capabilities>(accessToken, "/capabilities", { signal });
      const algorithms = capabilities.catalog ? await api<Algorithm[]>(accessToken, "/algorithms", { signal }) : [];
      if (signal?.aborted) return;
      const initial = algorithms.find(({ name }) => name === "xgboost") ?? algorithms[0];
      const scope = capabilities.workspace_scope;
      setDrafts(readTab(scope, "training.drafts", {}));
      setAlgorithmQuery(readTab(scope, "algorithms.query", ""));
      const preferred = readTab(scope, "algorithms.selected", "");
      setSelected(algorithms.find((item) => item.name === preferred)?.name ?? initial?.name ?? "");
      const next = trainingRoute(readRoute(capabilities), capabilities, algorithms);
      applyRoute(next, algorithms);
      setSession({ capabilities, algorithms, training: { scope, requests: new Map(), abort: new AbortController() } });
    } catch (failure) {
      if (!signal?.aborted) setError((failure as Error).message);
    } finally {
      if (!signal?.aborted) setPending(false);
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    api<{ local_preview: boolean }>("", "/session", { signal })
      .then((result) => result.local_preview === true, () => false)
      .then((preview) => {
        if (signal.aborted) return;
        setLocalPreview(preview);
        if (preview) void connect("", signal);
      });
    return () => controller.abort();
  }, []);

  function applyRoute(next: Route, algorithms: Algorithm[]) {
    if (next.page === "data" && next.params.tab === "Examples") {
      next.params.tab = "Datasets";
    }
    const url = routeUrl(next);
    if (window.location.pathname + window.location.search !== url || window.location.hash.startsWith("#/")) {
      window.history.replaceState(null, "", url);
    }
    navigation.current++;
    if (next.page === "data") setDataVisited(true);
    if (next.page === "runs") setRunsVisited(true);
    if (next.params.algorithm && algorithms.some((item) => item.name === next.params.algorithm)) {
      setSelected(next.params.algorithm);
    }
    setSettingsOpen(false);
    setExampleError("");
    visited.current[next.page === "new-run" ? "runs" : next.page] = next;
    setRoute(next);
  }

  useEffect(() => {
    if (!session) return;
    const restore = () => {
      const next = trainingRoute(readRoute(session.capabilities), session.capabilities, session.algorithms);
      applyRoute(next, session.algorithms);
    };
    window.addEventListener("popstate", restore);
    const restoreLegacy = () => {
      if (window.location.hash.startsWith("#/")) restore();
    };
    window.addEventListener("hashchange", restoreLegacy);
    return () => {
      window.removeEventListener("popstate", restore);
      window.removeEventListener("hashchange", restoreLegacy);
    };
  }, [session]);

  useEffect(() => {
    writeTab(scope, "algorithms.query", algorithmQuery);
    writeTab(scope, "algorithms.selected", selected);
  }, [scope, algorithmQuery, selected]);
  useEffect(() => {
    const persistent = Object.fromEntries(Object.entries(drafts).filter(([, draft]) => safeDraft(draft)).map(([key, draft]) => [
      key, { ...draft, configuration: draft.configuration && { raw: draft.configuration.raw, lastValidRaw: draft.configuration.raw } },
    ]));
    writeTab(scope, "training.drafts", persistent);
  }, [scope, drafts]);

  function navigate(page: Workspace, params: Route["params"] = {}, replace = false) {
    if (!session) return;
    const next = { page, params };
    const url = routeUrl(next);
    if (window.location.pathname + window.location.search !== url) {
      if (replace) window.history.replaceState(null, "", url);
      else window.history.pushState(null, "", url);
    }
    applyRoute(next, session.algorithms);
  }

  function workspaceDestination(page: Workspace): Route {
    const previous = visited.current[page];
    if (previous && activePage !== page) return previous;
    return { page, params: page === "algorithms" ? { algorithm: selected } : {} };
  }

  function openRun(id: string, attempt?:string) {
    navigate("runs", { run: id, attempt });
  }

  function editAlgorithm(name: string, update: AlgorithmDraft) {
    setDrafts((current) => ({ ...current, [name]: { ...current[name], ...update } }));
  }

  const trainable = session?.capabilities.submit
    ? session.algorithms.filter((algorithm) => algorithm.registered && algorithm.training)
    : [];
  const selectedTraining = trainable.find(({ name }) => name === selected);
  const trainingAlgorithm = selectedTraining ?? trainable[0];
  const builtinTraining = workspace === "new-run" && session?.capabilities.local_examples && route.params.dataset?.startsWith("builtin-")
    ? route.params.dataset : undefined;
  const wizardSpec = trainable.find(({ name }) => name === wizardAlgorithm)?.training;

  const draftKey = route.params.draft || wizardAlgorithm;
  const exampleMode = !!drafts[draftKey]?.setup?.grid;
  function resumeTraining(saved: SavedDraft<AlgorithmDraft>) {
    if (!trainable.some(({ name }) => name === saved.name)) throw new Error("This algorithm is unavailable for training.");
    const key = "saved." + saved.id;
    const raw = saved.content.configuration?.raw;
    setDrafts((current) => ({ ...current, [key]: { ...saved.content, savedId: saved.id,
      configuration: raw ? { raw, lastValidRaw: raw } : undefined } }));
    navigate("new-run", { algorithm: saved.name, draft: key });
  }

  async function persistTraining() {
    const draft = drafts[draftKey];
    if (!session || !draft || saving) return;
    const currentPage = navigation.current;
    setSaving(true);
    setExampleError("");
    try {
      const raw = draft.configuration?.raw;
      const saved = await saveDraft(token, "training", wizardAlgorithm,
        { binding: draft.binding, sdkInputs: draft.sdkInputs, setup: draft.setup, configuration: raw ? { raw } : undefined },
        draft.savedId);
      if (session.training.abort.signal.aborted) return;
      editAlgorithm(draftKey, { savedId: saved.id });
      if (navigation.current === currentPage) navigate("runs");
    } catch (err) { if (navigation.current === currentPage) setExampleError((err as Error).message); }
    finally { setSaving(false); }
  }
  async function tryExample(name: string, criteo = false) {
    const spec = trainable.find((item) => item.name === name)?.training;
    if (!session || !spec || preparing) return;
    const signal = session.training.abort.signal;
    const key = name === "x_learner" && !criteo ? "example.x_learner.covertype" : "example." + name;
    const currentPage = navigation.current;
    function show() {
      if (currentPage === navigation.current) navigate("new-run", { algorithm: name, draft: key });
    }
    setExampleError("");
    if (drafts[key]) { show(); return; }
    setPreparing(true);
    try {
      const load = (suffix = "") => api<Example>(token, "/examples/" + encodeURIComponent(name) + suffix,
        { method: "POST", signal });
      let sample: Example;
      try { sample = await load(criteo ? "?dataset=criteo" : ""); } catch (failure) {
        if ((failure as Error).message !== "Accept the Criteo data license first.") throw failure;
        if (!window.confirm(t("Download 8 MiB of Criteo Uplift for non-commercial use under CC BY-NC-SA 4.0?") +
          "\nhttps://creativecommons.org/licenses/by-nc-sa/4.0/")) return;
        sample = await load("?dataset=criteo&accept_license=true");
        refreshSamples((value) => value + 1);
      }
      if (signal.aborted) return;
      const raw = JSON.stringify(sample.config, null, 2);
      editAlgorithm(key, { configuration: { raw, lastValidRaw: raw }, sdkInputs: JSON.stringify(sample.inputs, null, 2),
        setup: { profile: "", inputMode: "sdk", binding: "", workers: String(spec.min_workers), cpus: String(spec.min_cpus),
          step: "Review", grid: sample.grid } });
      show();
    } catch (failure) {
      if (!signal.aborted) setExampleError((failure as Error).message);
    } finally { setPreparing(false); }
  }

  function startTraining(revision?: string, name = trainingAlgorithm?.name) {
    const spec = trainable.find((algorithm) => algorithm.name === name)?.training;
    if (!name || !spec) return;
    if (revision) {
      setDataset(revision);
      setDrafts((current) => {
        const previous = current[name] ?? {};
        const train = previous.binding?.train;
        const changed = train?.revision !== revision;
        return { ...current, [name]: {
          ...previous,
          setup: { profile: "", workers: String(spec.min_workers), cpus: String(spec.min_cpus), ...previous.setup,
            inputMode: "binding", binding: changed ? "" : (previous.setup?.binding ?? ""),
            step: changed ? "Data" : previous.setup?.step },
          binding: { ...previous.binding, train: changed ? {
            revision, features: "", label: "", identity: "", treatment: "",
          } : train },
        } };
      });
    }
    navigate("new-run", { algorithm: name });
  }

  function duplicateTraining(draft: RunDraft) {
    if (!trainable.some(({ name }) => name === draft.algorithm)) {
      throw new Error("This algorithm is unavailable for training.");
    }
    const key = "copy." + crypto.randomUUID();
    const libraryInput = draft.sdk_inputs_json && JSON.parse(draft.sdk_inputs_json)?.train?.dataset_revision;
    editAlgorithm(key, {
      configuration: { raw: draft.configuration_json, lastValidRaw: draft.configuration_json },
      sdkInputs: libraryInput ? "" : draft.sdk_inputs_json ?? "",
      binding: Object.fromEntries(Object.entries(draft.roles).map(([role, mapping]) => [role, {
        revision: mapping.revision, features: mapping.features.join(", "), label: mapping.label ?? "",
        identity: mapping.identity ?? "", treatment: mapping.treatment ?? "",
      }])),
      setup: { rayOptions: draft.ray_options_json, search: restoreSearch(draft.search), grid: draft.grid ?? undefined, tune: draft.tune, logLevel: draft.log_level, profile: draft.profile_revision, workers: String(draft.workers), cpus: String(draft.cpus_per_worker),
        datasetInputs: libraryInput ? draft.sdk_inputs_json ?? "" : undefined,
        ...(libraryInput && draft.algorithm === "x_learner" ? {
          identity: JSON.parse(draft.configuration_json).data?.identity_col,
          treatment: JSON.parse(draft.configuration_json).data?.treatment_col,
        } : {}),
        inputMode: libraryInput ? "dataset" : draft.sdk_inputs_json ? "sdk" : "binding", binding: draft.binding_revision ?? "" },
    });
    navigate("new-run", { algorithm: draft.algorithm, draft: key });
  }

  function switchTrainingAlgorithm(name: string, datasets: LibraryDataset[]) {
    const setup = drafts[draftKey]?.setup;
    if (setup?.inputMode !== "dataset" || !setup.datasetInputs || !isConfigObject(setup.datasetInputs)) {
      startTraining(drafts[draftKey]?.binding?.train?.revision || dataset || undefined, name);
      return;
    }
    const spec = trainable.find(item => item.name === name)?.training;
    if (!spec) return;
    const inputs = JSON.parse(setup.datasetInputs);
    const key = "copy." + crypto.randomUUID();
    const roles = spec.roles.flatMap(({ name }) => {
      const input = inputs[name];
      if (!input) return [];
      const item = datasets.find(d => d.revision === input.dataset_revision);
      if (!item) return [[name, input]];
      const mapped = roleInput(item, spec);
      const preserve = spec.column_mapping !== "treatment" && wizardSpec?.column_mapping !== "treatment";
      return [[name, { ...mapped, ...(preserve ? { features: input.features } : {}),
        ...(spec.labeled && wizardSpec?.labeled ? { label: input.label, sample_weight: input.sample_weight } : {}) }]];
    });
    const mapping = datasets.find(d => d.revision === inputs.train?.dataset_revision)?.definition;
    editAlgorithm(key, { setup: { ...setup, step: "Data", workers: String(spec.min_workers),
      cpus: String(spec.min_cpus), datasetInputs: JSON.stringify(Object.fromEntries(roles)),
      identity: spec.column_mapping === "treatment" ? mapping?.identity : undefined,
      treatment: spec.column_mapping === "treatment" ? mapping?.treatment : undefined } });
    navigate("new-run", { algorithm: name, draft: key });
  }

  function trainDataset(item: LibraryDataset, name = trainingAlgorithm?.name) {
    const spec = trainable.find(a => a.name === name)?.training;
    if (!name || !spec) return;
    const key = "copy." + crypto.randomUUID();
    editAlgorithm(key, { setup: { profile: "", workers: String(spec.min_workers), cpus: String(spec.min_cpus),
      inputMode: "dataset", identity: spec.column_mapping === "treatment" ? item.definition.identity : undefined,
      treatment: spec.column_mapping === "treatment" ? item.definition.treatment : undefined, binding: "", datasetInputs: JSON.stringify({ train: roleInput(item, spec),
        ...Object.fromEntries(spec.roles.filter(r => ["validation", "val"].includes(r.name) &&
          item.split?.role === "train" && item.split.revisions.validation).map(r =>
          [r.name, {...roleInput(item, spec), dataset_revision: item.split?.revisions.validation}])) }) } });
    navigate("new-run", { algorithm: name, draft: key });
  }
  const dataTabs = ["Connections", "Datasets"];
  const dataTab = workspace === "data" && route.params.tab && dataTabs.includes(route.params.tab) ? route.params.tab : "Connections";
  const activePage = workspace === "new-run" ? "runs" : workspace;
  const pageLabel = workspacePages.find(([page]) => page === activePage)![1];
  const query = algorithmQuery.trim().toLowerCase();
  const visibleAlgorithms = orderedAlgorithms(session?.algorithms.map(({ name }) => name) ?? [])
    .filter((name) => name.toLowerCase().includes(query) || algorithmName(name).toLowerCase().includes(query));

  return (
    <StudioLocale.Provider value={locale}>
      <div className={session ? "studio studio-shell" : "studio"} data-theme={theme}>
        <header className="studio-header">
          <div className="masthead">
            <div className="workspace-brand" aria-label="Tributo Studio">
              <TributoMark animated={workspace === "overview"} /><strong>Tributo <span>Studio</span></strong>
            </div>
            {session?.capabilities.platform_metadata && <nav aria-label={t("Workspace")} className="workspace-nav">
              {workspacePages.filter(([page]) => (
                (page !== "runs" || session.capabilities.submit) &&
                (page !== "predictions" || session.capabilities.batch_prediction)
              )).map(([page, label]) => {
                const destination = workspaceDestination(page);
                return <a key={page} href={routeUrl(destination)} aria-current={activePage === page ? "page" : undefined}
                  onClick={event => {
                    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey ||
                        event.shiftKey || event.altKey) return;
                    event.preventDefault();
                    navigate(destination.page, destination.params);
                  }}>
                  <WorkspaceIcon page={page} /><span>{t(label)}</span>
                </a>;
              })}
            </nav>}
            {session && <div className="workspace-controls">
              <PreferencesControls {...preferences} />
              {session.capabilities.platform_metadata && <button className="settings-button" aria-haspopup="dialog"
                aria-label={t("Settings")} title={t("Settings")} onClick={() => setSettingsOpen(true)}>
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M10 2h4l.6 2.6 1.8 1 2.6-.8 2 3.5-2 1.9v3.6l2 1.9-2 3.5-2.6-.8-1.8 1L14 22h-4l-.6-2.6-1.8-1-2.6.8-2-3.5 2-1.9v-3.6l-2-1.9 2-3.5 2.6.8 1.8-1Z" />
                  <circle cx="12" cy="12" r="3.4" />
                </svg>
              </button>}
              {localPreview === false && <button className="session-end" aria-label={t("End session")}
                title={t("End session")} onClick={() => {
                  session.training.abort.abort();
                  session.training.requests.clear();
                  visited.current = {};
                  clearTab(scope);
                  window.history.replaceState(null, "", "/");
                  setSession(undefined); setToken(""); setRoute({ page: "algorithms", params: {} }); setDrafts({});
                  setDataVisited(false); setAlgorithmQuery("");
                  setDataset(""); setSettingsOpen(false);
                  setRunsVisited(false);
                }}>
                <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11 4H5v16h6M9 12h11m-4-4 4 4-4 4" /></svg>
              </button>}
            </div>}
          </div>
        </header>
        {session ? (
          <WorkspaceState.Provider value={{ scope, route, navigate }}>
          <RuntimeContext.Provider value={{ defaultId: preferences.values.default_profile_id, generation: profileGeneration }}>
          <main className="workbench" aria-label={t(pageLabel)}>
            {preparing && <p role="status">{t("Preparing example data…")}</p>}
            {exampleError && <p role="alert">{t(exampleError)}</p>}
            {dataVisited && <div hidden={workspace !== "data"}>
              {workspace === "data" && <WorkspaceTabs label="Data" tabs={dataTabs} value={dataTab} change={tab => navigate("data", { tab })} />}
              <div hidden={dataTab !== "Connections"}><DataWorkspace token={token} /></div>
              {dataTab === "Datasets" && <DatasetLibrary key={route.params.connection} token={token} train={trainingAlgorithm ? trainDataset : undefined}
                examples={session.capabilities.local_examples ? { generation: sampleGeneration } : undefined}
                predict={session.capabilities.batch_prediction ? item => navigate("predictions", { dataset: item.revision }) : undefined} />}
            </div>}
            {workspace === "overview" && <>
              <WorkspaceDiscovery
                algorithms={session.algorithms.filter(({ registered }) => registered).map(({ name }) => name)}
                openAlgorithm={(name) => {
                  setAlgorithmQuery("");
                  navigate("algorithms", { algorithm: name });
                }} />
              <OverviewCharts token={token} demoEnabled={session.capabilities.demo_charts} />
            </>}
            {runsVisited && <div hidden={workspace !== "runs"}>
              {scope && workspace === "runs" && !run && <DraftPicker<AlgorithmDraft> token={token} kind="training" restore={resumeTraining} />}
              <TrainingRuns monitoring={session.capabilities.task_monitoring} token={token} run={run} select={openRun}
                duplicate={trainingAlgorithm ? duplicateTraining : undefined} visible={workspace === "runs"}
                start={trainingAlgorithm ? () => startTraining() : undefined} />
            </div>}
            {builtinTraining && <BuiltinTraining key={builtinTraining} token={token} dataset={builtinTraining}
              available={trainable} busy={preparing} launch={name => tryExample(name, builtinTraining === "builtin-criteo-uplift")}
              back={() => navigate("data", { tab: "Datasets" })} />}
            {workspace === "new-run" && !builtinTraining && wizardSpec && <TrainingInputs key={draftKey} token={token}
              workflow={wizardAlgorithm} spec={wizardSpec} configuration={drafts[draftKey]?.configuration?.raw ?? "{}"}
              draft={drafts[draftKey]?.binding} onDraftChange={(binding) => editAlgorithm(draftKey, { binding })}
              openRun={(id) => {
                setDrafts((current) => Object.fromEntries(Object.entries(current).filter(([name]) => name !== draftKey)));
                openRun(id);
              }} session={session.training} sdkDraft={drafts[draftKey]?.sdkInputs}
              onSdkDraftChange={(sdkInputs) => editAlgorithm(draftKey, { sdkInputs })}
              guided={{
                setup: drafts[draftKey]?.setup,
                configurationValidated: drafts[draftKey]?.configuration?.validated,
                updateSetup: (setup) => editAlgorithm(draftKey, { setup }),
                saving: saving || !drafts[draftKey], saveDraft: () => void persistTraining(),
                chooseAlgorithm: datasets => exampleMode ? <h3>{algorithmName(wizardAlgorithm)}</h3> : <label>{t("Algorithm")}
                  <select value={wizardAlgorithm} onChange={event => switchTrainingAlgorithm(event.target.value, datasets)}>
                    {trainable.map(({ name }) =>
                      <option key={name} value={name}>{algorithmName(name)}</option>)}
                  </select>
                </label>,
                parameters: <AlgorithmPanel key={wizardAlgorithm} name={wizardAlgorithm} token={token} platformAvailable parametersOnly
                  validationAvailable={session.capabilities.config_validation} draft={drafts[draftKey]}
                  editDraft={(update) => editAlgorithm(draftKey, update)} />,
              }} />}
            {workspace === "models" && <ModelWorkspace token={token} serving={session.capabilities.model_serving} openRun={session.capabilities.submit ? openRun : undefined}
              predict={session.capabilities.batch_prediction ? (version) => {
                navigate("predictions", { model: version });
              } : undefined} />}
            {workspace === "predictions" && <PredictionWorkspace monitoring={session.capabilities.task_monitoring} token={token} session={session.training}
              localExamples={session.capabilities.local_examples} initialModel={route.params.model} initialDataset={route.params.dataset} />}
            {workspace === "algorithms" && <article className="algorithm-workspace">
              <div className="algorithm-layout">
                <nav aria-label={t("Algorithms")} className="algorithm-catalog">
                  {session.algorithms.length > 0 && <div className="algorithm-search">
                    <input type="search" aria-label={t("Search algorithms")} placeholder={t("Search algorithms")}
                      value={algorithmQuery} onChange={(event) => setAlgorithmQuery(event.target.value)} />
                  </div>}
                  {visibleAlgorithms.map((name) => (
                    <button key={name} aria-current={name === selected ? "true" : undefined}
                      aria-label={algorithmName(name)} onClick={() => navigate("algorithms", { algorithm: name })}>
                      <AlgorithmIdentity name={name} />
                    </button>
                  ))}
                  {session.algorithms.length === 0 && <p>{t("No algorithms available.")}</p>}
                  {session.algorithms.length > 0 && visibleAlgorithms.length === 0 && <p>{t("No matching algorithms.")}</p>}
                </nav>
                <section aria-label={t("Algorithm details")}>
                  {selected && <AlgorithmPanel key={selected} name={selected} token={token}
                    validationAvailable={session.capabilities.config_validation} platformAvailable={session.capabilities.platform_metadata}
                    trainingSession={session.training}
                    openRun={session.capabilities.submit ? openRun : undefined}
                    tryExample={session.capabilities.local_examples && selectedTraining ? () => tryExample(selected) : undefined}
                    startTraining={selectedTraining
                      ? () => startTraining(undefined, selected) : undefined}
                    draft={drafts[selected]} editDraft={(update) => editAlgorithm(selected, update)} />}
                </section>
              </div>
            </article>}
          </main>
          {settingsOpen && <RuntimeSettings token={token} close={() => setSettingsOpen(false)}
            saved={() => refreshProfiles((current) => current + 1)}
            disabled={preferences.status === "loading" || preferences.status === "load-error"}
            setDefault={(id) => preferences.update({ default_profile_id: id })} />}
          </RuntimeContext.Provider>
          </WorkspaceState.Provider>
        ) : (
          <main className="connect">
            <h1>{t("Connect to Tributo Studio")}</h1>
            {localPreview === undefined ? <p role="status">{t("Checking connection…")}</p> : <form onSubmit={(event) => {
              event.preventDefault();
              void connect(token);
            }}>
              {!localPreview && <label>{t("Local access token")}
                <input type="password" autoComplete="off" value={token} required disabled={pending}
                  onChange={(event) => setToken(event.target.value)} />
              </label>}
              <button className="primary" disabled={pending}>{t(pending ? "Connecting…" : "Connect")}</button>
            </form>}
            {error && <p role="alert">{error}</p>}
          </main>
        )}
      </div>
    </StudioLocale.Provider>
  );
}

const root = document.getElementById("root");
if (root) createRoot(root).render(<Studio />);
