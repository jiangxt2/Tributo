import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { createRoot } from "react-dom/client";
import { api } from "./api";
import type { Algorithm, AlgorithmDetail, Capabilities } from "./api";
import { ConfigEditor } from "./editor";
import type { ConfigurationDraft } from "./editor";
import { DataWorkspace, ModelWorkspace, PredictionWorkspace, RuntimeWorkspace, TrainingInputs, TrainingRuns } from "./platform";
import type { BindingDraft, TrainingSession } from "./platform";
import "./styles.css";

interface AlgorithmDraft {
  configuration?: ConfigurationDraft;
  binding?: BindingDraft;
  sdkInputs?: string;
}

function AlgorithmPanel({ name, token, validationAvailable, platformAvailable, draft, editDraft, openRun,
  trainingSession }: {
  name: string;
  token: string;
  validationAvailable: boolean;
  platformAvailable?: boolean;
  draft?: AlgorithmDraft;
  editDraft: (update: AlgorithmDraft) => void;
  openRun?: (id: string) => void;
  trainingSession: TrainingSession;
}) {
  const [detail, setDetail] = useState<AlgorithmDetail>();
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    api<AlgorithmDetail>(token, `/algorithms/${encodeURIComponent(name)}`, { signal: controller.signal })
      .then((result) => { if (!controller.signal.aborted) setDetail(result); })
      .catch((failure: Error) => { if (!controller.signal.aborted) setError(failure.message); });
    return () => controller.abort();
  }, [name, token, attempt]);

  if (error) return (
    <div><p role="alert">{error}</p>
      <button onClick={() => { setError(""); setAttempt(attempt + 1); }}>Retry</button>
    </div>
  );
  if (!detail) return <p role="status">Loading algorithm…</p>;
  return (
    <article>
      <header className="algorithm-heading">
        <h1>{detail.name}</h1>
        <p className="muted">{[detail.model_family, ...detail.problem_types]
          .filter((value) => value).map((value) => value?.replaceAll("_", " ")).join(" · ")}</p>
      </header>
      <dl className="facts">
        <div><dt>Registration</dt><dd>{detail.registered ? "Registered" : "Unavailable"} · {detail.stability}</dd></div>
        <div><dt>Default FIT implementation</dt><dd>{detail.fit_implementation ?? "Unavailable"}</dd></div>
        <div><dt>Capabilities</dt><dd>{detail.capabilities.join(", ") || "Undeclared"}</dd></div>
        <div><dt>Input views</dt><dd>{detail.input_views.join(", ") || "Undeclared"}</dd></div>
        <div><dt>Input roles</dt><dd>{detail.input_roles?.map(({ name, required }) =>
          `${name} (${required ? "required" : "optional"})`).join(", ") || "Undeclared"}</dd></div>
        <div><dt>Validated SDK profiles</dt><dd>{detail.validated_profiles.join(", ") || "Undeclared"}</dd></div>
      </dl>
      {detail.limitations.length > 0 && <ul>{detail.limitations.map((item) => <li key={item}>{item}</li>)}</ul>}
      <ConfigEditor algorithm={detail} token={token} validationAvailable={validationAvailable} draft={draft?.configuration} onConfigChange={(configuration) => editDraft({ configuration })} />
      {platformAvailable && ["xgboost", "x_learner"].includes(detail.name) &&
        <TrainingInputs token={token} workflow={detail.name} configuration={draft?.configuration?.raw ?? JSON.stringify(detail.example)}
          draft={draft?.binding} onDraftChange={(binding) => editDraft({ binding })} openRun={openRun}
          session={trainingSession} sdkDraft={draft?.sdkInputs} onSdkDraftChange={(sdkInputs) => editDraft({ sdkInputs })} />}
    </article>
  );
}

export function Studio() {
  const [token, setToken] = useState("");
  const [session, setSession] = useState<{ capabilities: Capabilities; algorithms: Algorithm[]; training: TrainingSession }>();
  const [workspace, setWorkspace] = useState<"algorithms" | "data" | "runtime" | "runs" | "models" | "predictions">("algorithms");
  const [run, setRun] = useState("");
  const [selected, setSelected] = useState("");
  const [drafts, setDrafts] = useState<Record<string, AlgorithmDraft>>({});
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");

  async function connect(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setPending(true);
    setError("");
    try {
      const capabilities = await api<Capabilities>(token, "/capabilities");
      const algorithms = capabilities.catalog ? await api<Algorithm[]>(token, "/algorithms") : [];
      const initial = algorithms.find(({ name }) => name === "xgboost") ?? algorithms[0];
      setSelected(initial?.name ?? "");
      setSession({ capabilities, algorithms, training: { requests: new Map(), abort: new AbortController() } });
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setPending(false);
    }
  }

  return (
    <>
      <header className="masthead">
        <strong>Tributo <span>Studio</span></strong>
        {session && (
          <div>
            {session.capabilities.platform_metadata ? <nav aria-label="Workspace" className="workspace-nav">
              <button aria-pressed={workspace === "algorithms"} onClick={() => setWorkspace("algorithms")}>Algorithms</button>
              <button aria-pressed={workspace === "data"} onClick={() => setWorkspace("data")}>Data</button>
              <button aria-pressed={workspace === "runtime"} onClick={() => setWorkspace("runtime")}>Runtime</button>
              {session.capabilities.submit && <button aria-pressed={workspace === "runs"} onClick={() => setWorkspace("runs")}>Runs</button>}
              <button aria-pressed={workspace === "models"} onClick={() => setWorkspace("models")}>Models</button>
              {session.capabilities.batch_prediction && <button aria-pressed={workspace === "predictions"} onClick={() => setWorkspace("predictions")}>Predictions</button>}
            </nav> : <span className="muted">Runtime unchecked</span>}
            <button onClick={() => {
              session.training.abort.abort();
              session.training.requests.clear();
              setSession(undefined); setToken(""); setRun(""); setWorkspace("algorithms"); setDrafts({});
            }}>Disconnect</button>
          </div>
        )}
      </header>
      {session && workspace !== "algorithms" ? (
        <main className="details">
          {workspace === "data" && <DataWorkspace token={token} />}
          {workspace === "runtime" && <RuntimeWorkspace token={token} />}
          {workspace === "runs" && <TrainingRuns token={token} run={run} select={setRun} />}
          {workspace === "models" && <ModelWorkspace token={token} openRun={(id) => {
            setRun(id); setWorkspace("runs");
          }} />}
          {workspace === "predictions" && <PredictionWorkspace token={token} session={session.training} />}
        </main>
      ) : session ? (
        <main className="workspace">
          <nav aria-label="Algorithms">
            <h2>Algorithms</h2>
            {session.algorithms.map(({ name }) => (
              <button key={name} aria-current={name === selected ? "true" : undefined}
                onClick={() => setSelected(name)}>{name}</button>
            ))}
            {session.algorithms.length === 0 && <p>No algorithms available.</p>}
          </nav>
          <section className="details" aria-label="Algorithm details">
            {selected && <AlgorithmPanel key={selected} name={selected} token={token}
              validationAvailable={session.capabilities.config_validation} platformAvailable={session.capabilities.platform_metadata}
              trainingSession={session.training}
              openRun={session.capabilities.submit ? (id) => { setRun(id); setWorkspace("runs"); } : undefined}
              draft={drafts[selected]} editDraft={(update) => setDrafts((current) => ({
                ...current, [selected]: { ...current[selected], ...update },
              }))} />}
          </section>
        </main>
      ) : (
        <main className="connect">
          <h1>Connect to Tributo Studio</h1>
          <form onSubmit={(event) => void connect(event)}>
            <label>Local access token
              <input type="password" autoComplete="off" value={token} required disabled={pending}
                onChange={(event) => setToken(event.target.value)} />
            </label>
            <button className="primary" disabled={pending}>{pending ? "Connecting…" : "Connect"}</button>
          </form>
          {error && <p role="alert">{error}</p>}
        </main>
      )}
    </>
  );
}

const root = document.getElementById("root");
if (root) createRoot(root).render(<Studio />);
