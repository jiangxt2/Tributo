import { useId, useRef } from "react";
import type { ReactNode } from "react";
import { useStudioText } from "./preferences";

export function TributoMark({ animated = false }: { animated?: boolean }) {
  const gradient = useId();
  return <svg className={animated ? "tributo-mark tributo-mark-motion" : "tributo-mark"}
    viewBox="0 0 24 24" fill="none" aria-hidden="true">
    <defs>
      <linearGradient id={gradient} x1="0%" y1="0%" x2="100%" y2="100%">
        <stop stopColor="var(--brand-blue)" />
        <stop offset="100%" stopColor="var(--brand-teal)" />
      </linearGradient>
    </defs>
    <path className="tributo-mark-outline" pathLength={1}
      d="M12 2.2L20.5 7.1V16.9L12 21.8L3.5 16.9V7.1L12 2.2Z"
      stroke={`url(#${gradient})`} strokeWidth="1.8" strokeLinejoin="round" />
    <path className="tributo-mark-letter"
      d="M7.2 8.2H16.8V10.8H13.4V17.4H10.6V10.8H7.2V8.2Z" fill="var(--brand-letter)" />
  </svg>;
}

export function WorkspaceIcon({ page }: { page: string }) {
  const paths: Record<string, string> = {
    overview: "M3 10 12 3l9 7v10H3ZM9 20v-6h6v6",
    algorithms: "M6 4h4v4H6ZM14 16h4v4h-4ZM3 16h4v4H3ZM8 8v4m-3 4v-4h11v4",
    data: "M4 6c0-4 16-4 16 0v12c0 4-16 4-16 0ZM4 6c0 4 16 4 16 0m0 6c0 4-16 4-16 0",
    runtime: "M6 6h12v12H6ZM9 3v3m6-3v3M9 18v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3",
    runs: "m7 4 13 8-13 8Z",
    comparison: "M3 20h18M6 16v-4m6 4V7m6 9V4",
    models: "m12 3 8 4v10l-8 4-8-4V7Zm-8 4 8 5 8-5m-8 5v9",
  };
  return <svg className="workspace-icon" viewBox="0 0 24 24" aria-hidden="true"><path d={paths[page]} /></svg>;
}

const algorithmNames: Record<string, string> = {
  xgboost: "XGBoost", lightgbm: "LightGBM", random_forest: "Random Forest",
  logistic_regression: "Logistic Regression", linear_regression: "Linear Regression",
  kmeans: "K-Means", dnn: "DNN", pu: "PU Learning", x_learner: "X-Learner",
};

export function algorithmName(name: string) {
  return Object.hasOwn(algorithmNames, name) ? algorithmNames[name] : name;
}

const algorithmCategories = new Map([
  ["xgboost", "Boosting"], ["lightgbm", "Boosting"], ["random_forest", "Ensemble"],
  ["linear_regression", "Regression"], ["logistic_regression", "Classification"], ["kmeans", "Clustering"],
  ["dnn", "Deep learning"], ["pu", "Classification"], ["x_learner", "Causal inference"],
]);

export function orderedAlgorithms(names: string[]) {
  const known = [...algorithmCategories.keys()].filter((name) => names.includes(name));
  return [...known, ...names.filter((name) => !algorithmCategories.has(name))];
}

export function AlgorithmIdentity({ name }: { name: string }) {
  const { t } = useStudioText();
  return <>
    <AlgorithmIcon name={name} />
    <span><strong>{algorithmName(name)}</strong><small>{t(algorithmCategories.get(name) ?? "Algorithm")}</small></span>
  </>;
}

export function AlgorithmIcon({ name }: { name: string }) {
  return <span className="algorithm-icon" data-algorithm={name} aria-hidden="true">
    {name === "lightgbm" || name === "xgboost"
      ? <img src={`/logos/${name}.png`} alt="" />
      : <AlgorithmGlyph name={name} />}
  </span>;
}

const builtInSources = [
  ["doris", "Apache Doris", "SDK · SQL", "doris.png"],
  ["clickhouse", "ClickHouse", "SDK · SQL", "clickhouse.svg"],
  ["parquet", "Apache Parquet", "SDK · Local / S3", "parquet.png"],
  ["iceberg", "Apache Iceberg", "SDK · Local / S3", "iceberg.png"],
  ["postgresql", "PostgreSQL", "SDK · SQL", null],
  ["csv", "CSV", "SDK · Local / S3", null],
] as const;

export function WorkspaceDiscovery({ sourceTypes, algorithms }: {
  sourceTypes: string[]; algorithms: string[];
}) {
  const { t } = useStudioText();
  const ordered = orderedAlgorithms(algorithms);
  return <div className="discovery-grid">
    <section className="discovery-panel discovery-sources">
      <h2>{t("Data sources")} <span className="muted">{builtInSources.length}</span></h2>
      <ul className="discovery-items">
        {builtInSources.map(([id, name, caption, logo]) => <li key={id}>
          {logo ? <img src={`/logos/${logo}`} alt="" /> : id === "csv"
            ? <svg viewBox="0 0 24 24" className="workspace-icon" aria-hidden="true">
              <path d="M3 4h18v16H3zM3 9h18M3 14h18M9 9v11M15 9v11" />
            </svg>
            : <WorkspaceIcon page="data" />}
          <span><strong>{name}</strong><small>{t(sourceTypes.includes(id) ? "Studio · Managed" : caption)}</small></span>
        </li>)}
      </ul>
      <div className="connector-note">
        <h3>{t("No built-in connector")}</h3>
        <ul>
          <li><img src="/logos/orc.png" alt="" />Apache ORC</li>
          <li><img src="/logos/delta.svg" alt="" />Delta Lake</li>
          <li><img src="/logos/hive.png" alt="" />Apache Hive</li>
          <li className="muted" aria-hidden="true">…</li>
        </ul>
      </div>
    </section>
    <section className="discovery-panel discovery-algorithms">
      <h2>{t("Algorithm library")} <span className="muted">{ordered.length}</span></h2>
      <ul className="discovery-items">
        {ordered.map((name) => <li key={name}><AlgorithmIdentity name={name} /></li>)}
      </ul>
      {!ordered.length && <p className="muted">{t("No algorithms available.")}</p>}
    </section>
  </div>;
}

function AlgorithmGlyph({ name }: { name: string }) {
  let marks: ReactNode = <path d="M6 26 20 8l16 18M20 8v18m-8 3h16" />;
  if (name === "linear_regression" || name === "logistic_regression") {
    marks = <>
      <path d="M4 4v26h34" />
      <path d={name === "linear_regression" ? "M6 26 36 6" : "M6 26C24 26 18 7 37 7"} />
      <circle cx="11" cy="25" r="2" /><circle cx="20" cy="17" r="2" /><circle cx="30" cy="9" r="2" />
    </>;
  } else if (name === "kmeans") {
    marks = [[10, 22], [22, 9], [34, 22]].map(([x, y], index) => <g key={x} className={`glyph-tone-${index}`}>
      <circle cx={x} cy={y} r="2.2" /><circle cx={x - 3} cy={y - 3} r="1.5" />
      <circle cx={x + 4} cy={y + 4} r="1.5" />
    </g>);
  } else if (name === "x_learner") {
    marks = <path d="M3 17h9c9 0 10-12 19-12h7m-5-4 5 4-5 5M12 17c9 0 10 12 19 12h7m-5-5 5 5-5 4" />;
  } else if (name === "dnn") {
    marks = <>
      <path d="M6 16 21 7l14 9M6 16l15 9 14-9M6 16h29" />
      <circle cx="6" cy="16" r="2.5" /><circle cx="21" cy="7" r="2.5" />
      <circle cx="21" cy="25" r="2.5" /><circle cx="35" cy="16" r="2.5" />
    </>;
  } else if (name === "pu") {
    marks = <><path d="M4 29C8 29 8 8 15 8S22 29 27 29" />
      <path className="glyph-tone-1" d="M14 29C21 29 22 12 29 12S35 29 40 29" /></>;
  } else if (name === "random_forest") {
    marks = <><path d="M20 7 11 17l-6 9m6-9 5 9m4-19 9 10-5 9m5-9 6 9" />
      {[[20, 7], [11, 17], [29, 17], [5, 26], [16, 26], [24, 26], [35, 26]].map(([x, y]) =>
        <circle key={x} cx={x} cy={y} r="2.3" />)}</>;
  }
  return <svg className="algorithm-glyph" viewBox="0 0 42 34" aria-hidden="true">{marks}</svg>;
}

export function WorkspaceTabs<T extends string>({ label, tabs, value, change }: {
  label: string; tabs: readonly T[]; value: T; change: (tab: T) => void;
}) {
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const { t } = useStudioText();
  return <div className="workspace-tabs" role="tablist" aria-label={t(label)}>
    {tabs.map((tab, index) => <button key={tab} ref={(node) => { buttons.current[index] = node; }}
      type="button" role="tab" aria-selected={tab === value} tabIndex={tab === value ? 0 : -1}
      onClick={() => change(tab)}
      onKeyDown={(event) => {
        const offset = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : undefined;
        const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 :
          offset === undefined ? undefined : (index + offset + tabs.length) % tabs.length;
        if (next === undefined) return;
        event.preventDefault();
        change(tabs[next]);
        buttons.current[next]?.focus();
      }}>{t(tab)}</button>)}
  </div>;
}

export function ScientificFigure({ kind = "tree", compact = false, caption = true }: {
  kind?: "tree" | "flow" | "clusters"; compact?: boolean; caption?: boolean;
}) {
  const { t } = useStudioText();
  const marks: ReactNode[] = [];
  if (kind === "clusters") {
    [[66, 39], [147, 60], [232, 34]].forEach(([x, y], group) => {
      for (let index = 0; index < 23; index++) {
        const angle = index * 2.39996;
        const distance = Math.sqrt(index) * 5;
        marks.push(<circle key={`${group}-${index}`} cx={x + Math.cos(angle) * distance}
          cy={y + Math.sin(angle) * distance} r="1.8" className={`figure-tone-${group}`} />);
      }
    });
  } else if (kind === "flow") {
    for (let index = 0; index < 6; index++) {
      const y = 16 + index * 13;
      marks.push(<path key={index} d={`M34 49 C100 ${y}, 200 ${y}, 266 49`} />);
      marks.push(<circle key={`point-${index}`} cx="150" cy={49 + (y - 49) * .75} r="2.5" />);
    }
    marks.push(<rect key="source" x="14" y="36" width="20" height="26" rx="4" />);
    marks.push(<rect key="target" x="266" y="36" width="20" height="26" rx="4" />);
  } else {
    function branch(x: number, y: number, end: number, spread: number, depth: number, key: string) {
      const next = x + (275 - x) * .35;
      marks.push(<path key={key} d={`M${x} ${y} C${x + 13} ${y}, ${next - 14} ${end}, ${next} ${end}`} />);
      if (depth === 0) {
        marks.push(<circle key={`node-${key}`} cx={next} cy={end} r="1.45" />);
        return;
      }
      branch(next, end, end - spread, spread * .53, depth - 1, `${key}a`);
      branch(next, end, end + spread, spread * .53, depth - 1, `${key}b`);
    }
    branch(22, 49, 49, 24, 5, "tree");
  }
  return <div className={`scientific-figure${compact ? " compact-figure" : ""}`}>
    <svg viewBox="0 0 300 100" aria-hidden="true">{marks}</svg>
    {caption && <p className="figure-caption">{t("Illustration")}</p>}
  </div>;
}
