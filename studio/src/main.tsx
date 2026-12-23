import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { createRoot } from "react-dom/client";
import { api } from "./api";
import type { Algorithm, AlgorithmDetail, Capabilities } from "./api";
import { ConfigEditor } from "./editor";
import "./styles.css";

function AlgorithmPanel({ name, token, validationAvailable }: {
  name: string;
  token: string;
  validationAvailable: boolean;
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
      <ConfigEditor algorithm={detail} token={token} validationAvailable={validationAvailable} />
    </article>
  );
}

function Studio() {
  const [token, setToken] = useState("");
  const [session, setSession] = useState<{ capabilities: Capabilities; algorithms: Algorithm[] }>();
  const [selected, setSelected] = useState("");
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
      setSession({ capabilities, algorithms });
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
            <span className="muted">Runtime unchecked</span>
            <button onClick={() => { setSession(undefined); setToken(""); }}>Disconnect</button>
          </div>
        )}
      </header>
      {session ? (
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
              validationAvailable={session.capabilities.config_validation} />}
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

createRoot(document.getElementById("root")!).render(<Studio />);
