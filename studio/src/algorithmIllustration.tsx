import { useEffect, useState } from "react";
import { useStudioText } from "./preferences";

const colors = ["var(--accent)", "var(--success)", "var(--diagram-purple)"];
const duration = 4200;
// Persist across workspace and tab changes, but reset on a full page load.
const viewedAlgorithms = new Set<string>();

function Tree({ progress, leafWise = false }: { progress: number; leafWise?: boolean }) {
  const upper = Math.min(1, progress * 2);
  const lower = Math.max(0, progress * 2 - 1);
  return <>
    <g opacity={upper}>
      <path d="M52 48L90 12L128 48" />
      <circle className="hollow" cx="52" cy="48" r="6" />
      <circle className={leafWise ? "" : "hollow"} cx="128" cy="48" r="6" />
    </g>
    <circle cx="90" cy="12" r="7" />
    <g opacity={lower}>
      <path d="M32 84L52 48L72 84" />
      <circle cx="32" cy="84" r="6" /><circle cx="72" cy="84" r="6" />
      <circle className="hollow" cx="52" cy="48" r="6" />
      {!leafWise && <>
        <path d="M108 84L128 48L148 84" />
        <circle cx="108" cy="84" r="6" /><circle cx="148" cy="84" r="6" />
        <circle className="hollow" cx="128" cy="48" r="6" />
      </>}
    </g>
  </>;
}

function Clusters({ step, progress }: { step: number; progress: number }) {
  return <>{[[90, 30, -34, -13], [46, 83, -28, 16], [134, 83, 30, 16]].map(([x, y, dx, dy], group) => {
    const remaining = step === 0 ? 1 : step === 1 ? 1 - progress * .75 : 0;
    return <g key={group} color={colors[group]}>
      {Array.from({ length: 22 }, (_, i) => {
        const angle = i * 2.4;
        const distance = Math.sqrt(i + 1) * 4.7;
        return <circle key={i} cx={x + Math.cos(angle) * distance}
          cy={y + Math.sin(angle) * distance} r="2.3" opacity=".78" />;
      })}
      {step === 1 && <path d={`M${x + dx} ${y + dy}L${x} ${y}`} strokeDasharray="3 3" />}
      <path transform={`translate(${x + dx * remaining} ${y + dy * remaining})`} d="M-7 0H7M0-7V7" strokeWidth="3.5" />
    </g>;
  })}</>;
}

function Regression({ logistic, step, progress }: { logistic: boolean; step: number; progress: number }) {
  const slope = step === 0 ? 0 : step === 1 ? progress : 1;
  return <>
    <path d="M14 10V104H171" className="diagram-axis" />
    {Array.from({ length: 16 }, (_, i) => {
      const x = 22 + i * 9;
      const y = logistic ? (i < 8 ? 94 : 19) : 97 - i * 5 + Math.sin(i * 4) * 8;
      return <circle key={i} cx={x} cy={y} r="3" color={logistic && i < 8 ? colors[2] : colors[0]} />;
    })}
    {logistic ? <>
      {step > 0 && <path d="M18 95C110 95 68 18 166 18" pathLength="1" strokeDasharray="1"
        strokeDashoffset={1 - slope} strokeWidth="2.5" />}
      {step === 2 && <path d="M14 56H165M91 56V104" strokeDasharray="4 4" color={colors[2]} />}
    </> : <path d={`M18 ${59 + 39 * slope}L165 ${59 - 39 * slope}`} strokeWidth="2.5" />}
  </>;
}

function Diagram({ name, step, progress }: { name: string; step: number; progress: number }) {
  switch (name) {
    case "xgboost":
      return <Tree progress={progress} />;
    case "lightgbm":
      return <g transform="translate(0 2) scale(1 .95)">
        <Tree leafWise progress={step === 2 ? .5 + progress / 2 : .5} />
        {step === 1 && <circle cx="52" cy="48" r={10 + 4 * progress} fill="none" stroke="currentColor" strokeWidth="2" />}
      </g>;
    case "random_forest":
      if (step === 0) return <>{colors.map((color, i) => <g key={color} color={color}>
        {Array.from({ length: 8 }, (_, j) => <circle key={j} cx={34 + j * 16} cy={30 + 27 * i} r={3 + (i + j) % 3} />)}
      </g>)}</>;
      if (step === 1) return <>{colors.map((color, i) => <g key={color} color={color}
        transform={`translate(${i * 58} 37) scale(.36 .56)`}><Tree progress={progress} /></g>)}</>;
      return <>{[35, 72, 52].map((height, i) => <rect key={i} x={35 + 44 * i} y={100 - height * progress} width="25" height={height * progress} fill={colors[i]} />)}
        <path d={`M20 ${100 - 53 * progress}H160`} strokeDasharray="5 3" color="var(--text)" /></>;
    case "kmeans":
      return <Clusters step={step} progress={progress} />;
    case "linear_regression":
    case "logistic_regression":
      return <Regression logistic={name === "logistic_regression"} step={step} progress={progress} />;
    case "dnn": {
      const layers = [[26, 60, 94], [15, 45, 75, 105], [26, 60, 94], [60]];
      return <>{layers.map((layer, i) => <g key={i} opacity={Math.min(1, Math.max(.25, step + progress + 1 - i))}>
        {layer.map((y) => <g key={y}>
          {layers[i + 1]?.map((next) => <path key={next} d={`M${21 + i * 46} ${y}L${67 + i * 46} ${next}`} opacity=".43" />)}
          <circle cx={21 + i * 46} cy={y} r="6" />
        </g>)}
      </g>)}</>;
    }
    case "pu":
      return <>{Array.from({ length: 28 }, (_, i) => {
        const positive = i % 7 < 2 && i % 3 !== 0;
        const x = 24 + (i % 7) * 22;
        if (!positive && step === 0) return null;
        return <circle key={i} cx={x} cy={25 + Math.floor(i / 7) * 23} r="6"
          className={!positive && step === 1 ? "hollow" : ""}
          opacity={step === 2 ? 1 - progress * (x - 24) / 170 : 1} />;
      })}</>;
    case "x_learner":
      return <>
        <path pathLength="1" strokeDasharray="1" strokeDashoffset={1 - progress} d={["M22 58H55L105 26H154M55 58L105 90H154", "M24 26H54L128 90H156M24 90H54L128 26H156",
          "M24 26H54L107 58H156M24 90H54L107 58"][step]} />
        {[26, 90].map((y, i) => <circle key={y} cx={step === 0 ? 154 : 24} cy={y} r="8" color={colors[i]} />)}
        {step !== 1 ? <circle cx={step === 0 ? 22 : 156} cy="58" r="8" /> :
          <><circle cx="156" cy="26" r="8" /><circle cx="156" cy="90" r="8" /></>}
      </>;
  }
}

export function AlgorithmIllustration({ name, stages, explanation, compact = false }: {
  compact?: boolean;
  name: string; stages: string[]; explanation: string;
}) {
  const { t } = useStudioText();
  const key = compact ? "train/" + name : name;
  const [firstView] = useState(() => !viewedAlgorithms.has(key));
  const [elapsed, setElapsed] = useState(() =>
    firstView && !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? 0 : duration
  );

  useEffect(() => {
    viewedAlgorithms.add(key);
    if (!firstView) return;

    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (reduced?.matches || !window.requestAnimationFrame) {
      setElapsed(duration);
      return;
    }

    const start = performance.now();
    let frame: number;
    function finish() {
      window.cancelAnimationFrame(frame);
      reduced?.removeEventListener("change", finish);
      setElapsed(duration);
    }
    function advance(now: number) {
      const elapsedMs = Math.max(0, now - start);
      if (elapsedMs >= duration) {
        finish();
        return;
      }
      setElapsed(elapsedMs);
      frame = window.requestAnimationFrame(advance);
    }
    reduced?.addEventListener("change", finish);
    frame = window.requestAnimationFrame(advance);
    return () => {
      window.cancelAnimationFrame(frame);
      reduced?.removeEventListener("change", finish);
    };
  }, [firstView, key]);

  if (compact) {
    const step = Math.min(stages.length - 1, Math.floor(elapsed * stages.length / duration));
    const progress = elapsed * stages.length / duration - step;
    return <figure className="training-illustration">
      <div className="diagram-step" style={{ color: colors[step] }}>
        <svg viewBox="0 0 180 120" aria-hidden="true"><Diagram name={name} step={step} progress={progress} /></svg>
      </div>
      <figcaption>{stages[step]} · {explanation}</figcaption>
    </figure>;
  }
  return <figure className="guide-card algorithm-illustration">
    <h3>{t("How it works")}</h3>
    <div className="diagram-steps" aria-hidden="true">
      {stages.map((label, step) => {
        const progress = Math.max(0, Math.min(1, elapsed * stages.length / duration - step));
        return <div key={label} className="diagram-step" style={{ color: colors[step] }}>
          {step > 0 && <span>{name === "xgboost" ? "+" : "→"}</span>}
          <svg viewBox="0 0 180 120" opacity={.48 + .52 * progress}>
            <Diagram name={name} step={step} progress={progress} />
          </svg>
          <strong>{label}</strong>
        </div>;
      })}
    </div>
    <figcaption>{explanation}</figcaption>
  </figure>;
}
