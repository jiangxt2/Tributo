import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { api } from "./api";
import type { Algorithm, AlgorithmDetail, Capabilities } from "./api";
import { ConfigEditor } from "./editor";
import type { ConfigurationDraft } from "./editor";
import { DataWorkspace, ModelWorkspace, OverviewWorkspace, PredictionWorkspace, RuntimeWorkspace, TrainingInputs, TrainingRuns } from "./platform";
import type { BindingDraft, RunDraft, TrainingSession, TrainingSetup } from "./platform";
import { PreferencesControls, StudioLocale, studioText, usePreferences, useStudioText } from "./preferences";
import { AlgorithmIcon, AlgorithmIdentity, orderedAlgorithms, TributoMark, WorkspaceIcon, WorkspaceTabs, algorithmName } from "./workbench";
import { AlgorithmOverview, InputFacts, useAlgorithmGuide } from "./algorithmGuide";
import "./styles.css";

interface AlgorithmDraft {
  configuration?: ConfigurationDraft;
  binding?: BindingDraft;
  sdkInputs?: string;
  setup?: TrainingSetup;
  needsOutput?: boolean;
}

const workspacePages = [
  ["overview", "Overview"],
  ["algorithms", "Algorithms"],
  ["data", "Data"],
  ["runtime", "Runtime"],
  ["runs", "Runs"],
  ["comparison", "Run comparison"],
  ["models", "Models"],
] as const;
type Workspace = typeof workspacePages[number][0] | "new-run" | "predictions";
const modelTabs = ["Model versions", "Predictions"] as const;
const algorithmTabs = ["Overview", "Inputs", "Parameters"] as const;

function AlgorithmPanel({ name, token, validationAvailable, platformAvailable, draft, editDraft, openRun,
  trainingSession, startTraining, parametersOnly }: {
  name: string;
  token: string;
  validationAvailable: boolean;
  platformAvailable?: boolean;
  draft?: AlgorithmDraft;
  editDraft: (update: AlgorithmDraft) => void;
  openRun?: (id: string) => void;
  trainingSession?: TrainingSession;
  startTraining?: () => void;
  parametersOnly?: boolean;
}) {
  const { t } = useStudioText();
  const guide = useAlgorithmGuide(name);
  const [detail, setDetail] = useState<AlgorithmDetail>();
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [tab, setTab] = useState<typeof algorithmTabs[number]>("Overview");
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
  if (parametersOnly) return <ConfigEditor algorithm={detail} token={token} validationAvailable={validationAvailable}
    draft={draft?.configuration} onConfigChange={(configuration) => editDraft({ configuration })}
    mappedInput={draft?.setup?.inputMode === "binding" ? draft.binding?.train : undefined} />;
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
          {startTraining && detail.registered && <button className="primary" onClick={startTraining}>{t("New run")}</button>}
        </div>
      </header>
      <WorkspaceTabs label="Algorithm details" tabs={algorithmTabs} value={tab} change={setTab} />
      <section role="tabpanel" aria-label={t(tab)}>
        {tab === "Overview" && <AlgorithmOverview detail={detail} />}
        {tab === "Inputs" && <>
          <section className="guide-card">
            <h3>{t("Data requirements")}</h3>
            <InputFacts detail={detail} />
          </section>
          {platformAvailable && ["xgboost", "x_learner"].includes(detail.name) &&
            <TrainingInputs token={token} workflow={detail.name} configuration={draft?.configuration?.raw ?? JSON.stringify(detail.example)}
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
        {tab === "Parameters" && <ConfigEditor algorithm={detail} token={token}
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
  const [workspace, setWorkspace] = useState<Workspace>("algorithms");
  const [run, setRun] = useState("");
  const [predictionModel, setPredictionModel] = useState("");
  const [predictionBinding, setPredictionBinding] = useState("");
  const [wizardAlgorithm, setWizardAlgorithm] = useState("");
  const [dataset, setDataset] = useState("");
  const [runtime, setRuntime] = useState("");
  const [recentDatasets, setRecentDatasets] = useState<string[]>([]);
  const [selected, setSelected] = useState("");
  const [algorithmQuery, setAlgorithmQuery] = useState("");
  const [dataVisited, setDataVisited] = useState(false);
  const [runsVisited, setRunsVisited] = useState(false);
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
      setSelected(initial?.name ?? "");
      setWorkspace(capabilities.platform_metadata ? "overview" : "algorithms");
      setSession({ capabilities, algorithms, training: { requests: new Map(), abort: new AbortController() } });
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

  function navigate(page: Workspace) {
    if (page === "data") setDataVisited(true);
    if (page === "runs" || page === "comparison") setRunsVisited(true);
    if (page === "comparison") setRun("");
    setWorkspace(page);
  }

  function openRun(id: string) {
    setRun(id);
    navigate("runs");
  }

  function selectDataset(revision: string) {
    setDataset(revision);
    if (revision) setRecentDatasets((recent) => [revision, ...recent.filter((id) => id !== revision)].slice(0, 8));
  }

  function openData(revision?: string) {
    if (revision) selectDataset(revision);
    navigate("data");
  }

  function editAlgorithm(name: string, update: AlgorithmDraft) {
    setDrafts((current) => ({ ...current, [name]: { ...current[name], ...update } }));
  }

  const trainingAlgorithm = session?.capabilities.submit
    ? session.algorithms.find(({ name }) => name === selected && ["xgboost", "x_learner"].includes(name))?.name ??
      session.algorithms.find(({ name }) => name === "xgboost")?.name ??
      session.algorithms.find(({ name }) => name === "x_learner")?.name
    : undefined;

  function startTraining(revision?: string, name = trainingAlgorithm) {
    if (!name) return;
    setSelected(name);
    setWizardAlgorithm(name);
    if (revision) {
      selectDataset(revision);
      setDrafts((current) => {
        const previous = current[name] ?? {};
        const train = previous.binding?.train;
        const changed = train?.revision !== revision;
        return { ...current, [name]: {
          ...previous,
          setup: { profile: runtime, workers: "1", cpus: "1", ...previous.setup,
            inputMode: "binding", binding: changed ? "" : (previous.setup?.binding ?? ""),
            step: changed ? "Data" : previous.setup?.step },
          binding: { ...previous.binding, train: changed ? {
            revision, features: "", label: "", identity: "", treatment: "",
          } : train },
        } };
      });
    }
    navigate("new-run");
  }

  function duplicateTraining(draft: RunDraft) {
    setSelected(draft.algorithm);
    setWizardAlgorithm(draft.algorithm);
    editAlgorithm(draft.algorithm, {
      configuration: { raw: draft.configuration_json, lastValidRaw: draft.configuration_json },
      sdkInputs: draft.sdk_inputs_json ?? "",
      binding: Object.fromEntries(Object.entries(draft.roles).map(([role, mapping]) => [role, {
        revision: mapping.revision, features: mapping.features.join(", "), label: mapping.label ?? "",
        identity: mapping.identity ?? "", treatment: mapping.treatment ?? "",
      }])),
      setup: { profile: draft.profile_revision, workers: String(draft.workers), cpus: String(draft.cpus_per_worker),
        inputMode: draft.sdk_inputs_json ? "sdk" : "binding", binding: draft.binding_revision ?? "" },
      needsOutput: true,
    });
    navigate("new-run");
  }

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
                (page !== "runs" && page !== "comparison") || session.capabilities.submit
              )).map(([page, label]) => <button key={page} aria-pressed={workspace === page ||
                  (page === "runs" && workspace === "new-run") || (page === "models" && workspace === "predictions")}
                onClick={() => navigate(page)}><WorkspaceIcon page={page} /><span>{t(label)}</span></button>)}
            </nav>}
            {session && <div className="workspace-controls">
              <PreferencesControls {...preferences} />
              {localPreview === false && <button className="session-end" aria-label={t("End session")}
                title={t("End session")} onClick={() => {
                  session.training.abort.abort();
                  session.training.requests.clear();
                  setSession(undefined); setToken(""); setRun(""); setWorkspace("algorithms"); setDrafts({});
                  setDataVisited(false); setAlgorithmQuery("");
                  setPredictionModel("");
                  setPredictionBinding(""); setWizardAlgorithm(""); setDataset(""); setRuntime("");
                  setRecentDatasets([]); setRunsVisited(false);
                }}>
                <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11 4H5v16h6M9 12h11m-4-4 4 4-4 4" /></svg>
              </button>}
            </div>}
          </div>
        </header>
        {session ? (
          <main className="workbench">
            {dataVisited && <div hidden={workspace !== "data"}>
              <DataWorkspace token={token} train={trainingAlgorithm ? startTraining : undefined}
                dataset={dataset} selectDataset={selectDataset} openRun={session.capabilities.submit ? openRun : undefined}
                runtime={runtime}
                canPredict={session.capabilities.batch_prediction} predict={(binding) => {
                  setPredictionBinding(binding);
                  setPredictionModel("");
                  navigate("predictions");
                }} />
            </div>}
            {workspace === "overview" && <OverviewWorkspace token={token} canSubmit={session.capabilities.submit}
              openRun={openRun} openData={openData}
              openRuntime={() => navigate("runtime")} openRuns={() => { setRun(""); navigate("runs"); }}
              start={trainingAlgorithm ? startTraining : undefined} dataset={dataset} runtime={runtime}
              recentDatasets={recentDatasets}
              sourceTypes={session.capabilities.managed_source_types ?? []}
              catalog={session.algorithms.filter(({ registered }) => registered).map(({ name }) => name)} />}
            {workspace === "runtime" && <RuntimeWorkspace token={token} initialProfile={runtime} selectProfile={setRuntime} />}
            {runsVisited && <div hidden={workspace !== "runs" && workspace !== "comparison"}><TrainingRuns token={token} run={run}
              select={openRun} comparisonView={workspace === "comparison"}
              duplicate={trainingAlgorithm ? duplicateTraining : undefined} visible={workspace === "runs" || workspace === "comparison"}
              start={trainingAlgorithm ? () => startTraining() : undefined} /></div>}
            {workspace === "new-run" && wizardAlgorithm && <TrainingInputs key={wizardAlgorithm} token={token}
              workflow={wizardAlgorithm} configuration={drafts[wizardAlgorithm]?.configuration?.raw ?? "{}"}
              draft={drafts[wizardAlgorithm]?.binding} onDraftChange={(binding) => editAlgorithm(wizardAlgorithm, { binding })}
              openRun={(id) => {
                setDrafts((current) => Object.fromEntries(Object.entries(current).filter(([name]) => name !== wizardAlgorithm)));
                openRun(id);
              }} session={session.training} sdkDraft={drafts[wizardAlgorithm]?.sdkInputs}
              onSdkDraftChange={(sdkInputs) => editAlgorithm(wizardAlgorithm, { sdkInputs })}
              guided={{
                setup: drafts[wizardAlgorithm]?.setup, defaultProfile: runtime,
                needsOutput: drafts[wizardAlgorithm]?.needsOutput,
                configurationValidated: drafts[wizardAlgorithm]?.configuration?.validated,
                updateSetup: (setup) => { setRuntime(setup.profile); editAlgorithm(wizardAlgorithm, { setup }); },
                saveDraft: () => { setRun(""); navigate("runs"); },
                chooseAlgorithm: <label>{t("Algorithm")}
                  <select value={wizardAlgorithm} onChange={(event) => startTraining(
                    drafts[wizardAlgorithm]?.binding?.train?.revision || dataset || undefined, event.target.value,
                  )}>
                    {session.algorithms.filter(({ name }) => ["xgboost", "x_learner"].includes(name)).map(({ name }) =>
                      <option key={name} value={name}>{name}</option>)}
                  </select>
                </label>,
                parameters: <AlgorithmPanel key={wizardAlgorithm} name={wizardAlgorithm} token={token} parametersOnly
                  validationAvailable={session.capabilities.config_validation} draft={drafts[wizardAlgorithm]}
                  editDraft={(update) => editAlgorithm(wizardAlgorithm, update)} />,
              }} />}
            {(workspace === "models" || workspace === "predictions") && session.capabilities.batch_prediction &&
              <WorkspaceTabs label="Models" tabs={modelTabs} value={workspace === "models" ? "Model versions" : "Predictions"}
                change={(tab) => navigate(tab === "Model versions" ? "models" : "predictions")} />}
            {workspace === "models" && <ModelWorkspace token={token} openRun={openRun}
              predict={session.capabilities.batch_prediction ? (version) => {
                setPredictionModel(version);
                setPredictionBinding("");
                navigate("predictions");
              } : undefined} />}
            {workspace === "predictions" && <PredictionWorkspace token={token} session={session.training}
              initialModel={predictionModel} initialBinding={predictionBinding} />}
            {workspace === "algorithms" && <article className="algorithm-workspace">
              <header className="section-heading page-heading">
                <h1>{t("Algorithm library")}</h1>
              </header>
              <div className="algorithm-layout">
                <nav aria-label={t("Algorithms")} className="algorithm-catalog">
                  {session.algorithms.length > 0 && <div className="algorithm-search">
                    <input type="search" aria-label={t("Search algorithms")} placeholder={t("Search algorithms")}
                      value={algorithmQuery} onChange={(event) => setAlgorithmQuery(event.target.value)} />
                  </div>}
                  {visibleAlgorithms.map((name) => (
                    <button key={name} aria-current={name === selected ? "true" : undefined}
                      aria-label={algorithmName(name)} onClick={() => setSelected(name)}>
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
                    startTraining={session.capabilities.submit && ["xgboost", "x_learner"].includes(selected)
                      ? () => startTraining(undefined, selected) : undefined}
                    draft={drafts[selected]} editDraft={(update) => editAlgorithm(selected, update)} />}
                </section>
              </div>
            </article>}
          </main>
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
