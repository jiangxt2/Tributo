import { useEffect, useId, useState } from "react";
import { useTabState } from "./workspaceState";
import { usePlatformList } from "./platform";
import { AlgorithmIcon, algorithmName } from "./workbench";
import { useStudioText } from "./preferences";

const kinds = ["training", "prediction"] as const;
const labels = { training: "Train", prediction: "Inference" };
const states = [
  ["succeeded", "Succeeded"],
  ["in_progress", "In progress"],
  ["failed", "Failed"],
  ["cancelled", "Cancelled"],
  ["result_unconfirmed", "Unconfirmed"],
] as const;

type Kind = typeof kinds[number];
type Status = typeof states[number][0];
type Counts = Partial<Record<Status, number>>;
interface ActivityDay {
  day: string;
  training: Counts;
  prediction: Counts;
  algorithms?: Record<string, number>;
  rows?: number | null;
}

function count(counts: Counts) {
  return Object.values(counts).reduce((total, value) => total + value, 0);
}

function scaleFor(peak: number) {
  const step = 10 ** Math.floor(Math.log10(Math.max(1, peak / 4)));
  const interval = [1, 2, 5, 10].find((factor) => factor * step * 4 >= peak) ?? 10;
  const unit = interval * step;
  const top = Math.max(1, Math.ceil(peak / unit));
  return { max: top * unit, ticks: Array.from({ length: top + 1 }, (_, index) => (top - index) * unit) };
}

function ActivityBars({ activity, visible }: { activity: ActivityDay[]; visible: readonly Kind[] }) {
  const { t, locale } = useStudioText();
  const days = activity.map((entry) => ({
    date: new Date(entry.day + "T00:00:00Z"),
    training: count(entry.training),
    prediction: count(entry.prediction),
  }));
  const scale = scaleFor(Math.max(...days.flatMap((day) => visible.map((kind) => day[kind]))));
  const dateFormat = new Intl.DateTimeFormat(locale, { month: "short", day: "numeric", timeZone: "UTC" });
  const tickFormat = new Intl.NumberFormat(locale, { notation: "compact", maximumSignificantDigits: 3 });
  const stride = days.length > 7 ? 5 : 1;
  return <div className="activity-plot">
    <div className="activity-axis" aria-hidden="true">
      {scale.ticks.map((tick) => <span key={tick}>{tickFormat.format(tick)}</span>)}
    </div>
    <div className="activity-bars">
      <div className="activity-gridlines" aria-hidden="true">
        {scale.ticks.map((tick) => <span key={tick} />)}
      </div>
      {days.map((day, index) => {
        const date = dateFormat.format(day.date);
        const values = visible.map((kind) => t(labels[kind]) + " " + day[kind].toLocaleString(locale));
        const edge = index < days.length * .25 ? "start" : index >= days.length * .75 ? "end" : "middle";
        return <div key={day.date.getTime()} className="activity-day" data-edge={edge}
          role="img" tabIndex={0} aria-label={[date, ...values].join(", ")}>
          {visible.map((kind) => {
            const height = day[kind] / scale.max * 100;
            return <svg key={kind} className={kind} aria-hidden="true">
              <rect width="100%" y={100 - height + "%"} height={height + "%"} rx="2" />
            </svg>;
          })}
          {(index % stride === 0 || index === days.length - 1) &&
            <span className="activity-date">{date}</span>}
          <span className="activity-tip" aria-hidden="true"><strong>{date}</strong>
            {values.map((value, i) => <span key={value} className={visible[i]}>{value}</span>)}
          </span>
        </div>;
      })}
    </div>
  </div>;
}

function StatusRing({ counts, total }: { counts: Counts; total: number }) {
  const { t, locale } = useStudioText();
  const maskId = useId();
  const [active, setActive] = useState<Status>();
  let offset = 0;
  const segments = states.map(([key, label]) => {
    const value = counts[key] ?? 0;
    const length = value / total * 100;
    const segment = { key, label, value, length, offset };
    offset += length;
    return segment;
  });
  const highlighted = segments.find(({ key }) => key === active);
  return <div className="status-breakdown" onMouseLeave={() => setActive(undefined)}>
    <div className="status-ring">
      <svg viewBox="0 0 120 120" aria-hidden="true">
        <defs>
          <mask id={maskId}>
            <circle className="ring-reveal" cx="60" cy="60" r="48" fill="none" stroke="white"
              strokeWidth="22" pathLength="100" strokeDasharray="100 100" />
          </mask>
        </defs>
        <g transform="rotate(-90 60 60)" fill="none" strokeWidth="18" mask={`url(#${maskId})`}>
          {segments.map(({ key, length, offset }) => length > 0 && <circle key={key} className={key}
            onMouseEnter={() => setActive(key)} onMouseLeave={() => setActive(undefined)}
            opacity={active && active !== key ? .35 : 1}
            cx="60" cy="60" r="48" stroke="currentColor" pathLength="100"
            strokeDasharray={`${length} ${100 - length}`} strokeDashoffset={-offset} />)}
        </g>
      </svg>
      <div>
        <strong>{highlighted ? highlighted.length.toLocaleString(locale, { maximumFractionDigits: 1 }) + "%"
          : total.toLocaleString(locale)}</strong>
        <span>{t(highlighted?.label ?? "Total runs")}</span>
      </div>
    </div>
    <dl>{segments.map(({ key, label, value, length }) =>
      (key !== "result_unconfirmed" || value > 0) && <div key={key}
        onMouseEnter={() => setActive(key)} onMouseLeave={() => setActive(undefined)}
        data-active={active === key} title={length.toFixed(1) + "%"}>
        <dt><i className={key} />{t(label)}</dt><dd>{value.toLocaleString(locale)}</dd>
      </div>)}</dl>
  </div>;
}

function AlgorithmUsage({ activity }: { activity: ActivityDay[] }) {
  const { t, locale } = useStudioText();
  const usage = new Map<string, number>();
  for (const day of activity) {
    for (const [name, value] of Object.entries(day.algorithms ?? {})) {
      usage.set(name, (usage.get(name) ?? 0) + value);
    }
  }
  const ranked = [...usage].sort(([a, x], [b, y]) => y - x || a.localeCompare(b));
  const total = activity.reduce((sum, day) => sum + count(day.training), 0);
  if (!ranked.length) return <div className="chart-message">{t("No training runs yet.")}</div>;
  return <ol className="usage-ranking">
    {ranked.map(([name, value]) => <li key={name}>
      <AlgorithmIcon name={name} /><span>{algorithmName(name)}</span>
      <span className="usage-track"><span style={{ width: value / ranked[0][1] * 100 + "%" }} /></span>
      <strong>{value.toLocaleString(locale)}</strong>
      <small>{(value / total).toLocaleString(locale, { style: "percent", maximumFractionDigits: 1 })}</small>
    </li>)}
  </ol>;
}

function DailyTrend({ activity, training }: { activity: ActivityDay[]; training: boolean }) {
  const { t, locale } = useStudioText();
  const gradient = useId();
  const [hover, setHover] = useState<number>();
  const points = activity.map((item) => {
    const successes = item.training.succeeded ?? 0;
    const finished = successes + (item.training.failed ?? 0);
    const value = training ? (finished ? 100 * successes / finished : null) :
      item.rows ?? (item.prediction.succeeded ? null : 0);
    const day = new Date(item.day + "T00:00:00Z");
    return { value, label: day.toLocaleDateString(locale, { month: "short", day: "numeric", timeZone: "UTC" }) };
  });
  const hasValues = points.some(({ value }) => value !== null);
  const total = activity.reduce((sum, item) => sum + (item.rows ?? 0), 0);
  const succeeded = activity.reduce((sum, item) => sum + (item.training.succeeded ?? 0), 0);
  const failed = activity.reduce((sum, item) => sum + (item.training.failed ?? 0), 0);
  if (!hasValues || (!training && !activity.some((day) => day.rows != null))) {
    return <div className="chart-message">{t("No recorded values in this period.")}</div>;
  }
  const ceiling = training ? 100 : scaleFor(Math.max(...points.map((p) => p.value ?? 0))).max;
  const x = (index: number) => 8 + index * 384 / Math.max(points.length - 1, 1);
  const y = (value: number) => 130 - 120 * value / ceiling;
  const format = (n: number | null) => n == null ? "—" :
    n.toLocaleString(locale, { maximumFractionDigits: 1 }) + (training ? "%" : "");
  const line = points.map(({ value }, index) => {
    if (value === null) return "";
    return (points[index - 1]?.value == null ? "M" : "L") + x(index) + " " + y(value);
  }).join(" ");
  const focused = hover === undefined ? undefined : points[hover];
  return <div className={training ? "daily-trend training" : "daily-trend prediction"}>
    <div className="trend-value">
      <strong>{format(training ? 100 * succeeded / (succeeded + failed) : total)}</strong>
      <span>{training ? t("Succeeded / completed") : t("Rows written")}</span>
    </div>
    <div className="trend-plot">
      <span className="trend-ceiling">{format(ceiling)}</span>
      <svg viewBox="0 0 400 140" preserveAspectRatio="none" aria-hidden="true">
        <defs><linearGradient id={gradient} x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="currentColor" stopOpacity=".32" /><stop offset="100%" stopColor="currentColor" stopOpacity=".02" />
        </linearGradient></defs>
        {[10, 50, 90, 130].map((v) => <path key={v} d={`M8 ${v}H392`} stroke="var(--line-strong)" strokeDasharray="4 4" />)}
        {!training && points.every(({ value }) => value !== null) &&
          <path fill={`url(#${gradient})`} d={line + " L392 130 H8 Z"} />}
        <path className="trend-line" d={line} pathLength="1" stroke="currentColor" fill="none" strokeWidth="2.5" />
        {points.map(({ value }, i) => value !== null && <circle key={i} cx={x(i)} cy={y(value)}
          r={i === hover ? 5 : 3} fill="currentColor" />)}
      </svg>
      <div className="trend-targets" onMouseLeave={() => setHover(undefined)}>
        {points.map((point, index) => <span key={point.label} tabIndex={0} role="img"
          aria-label={point.label + " · " + format(point.value)} onFocus={() => setHover(index)}
          onBlur={() => setHover(undefined)} onMouseEnter={() => setHover(index)} />)}
      </div>
    </div>
    <div className="trend-dates"><span>{points[0].label}</span>
      <strong>{focused ? focused.label + " · " + format(focused.value) : ""}</strong>
      <span>{points[points.length - 1].label}</span></div>
  </div>;
}

let chartsShown = false;

export function OverviewCharts({ token, demoEnabled }: { token: string; demoEnabled?: boolean }) {
  const [useDemo, setDemo] = useTabState("overview.demo", Boolean(demoEnabled));
  const demo = !!demoEnabled && useDemo;
  const { t } = useStudioText();
  const [days, setDays] = useTabState("overview.days", demoEnabled ? 30 : 7);
  const [animate, setAnimate] = useState(() => !chartsShown);
  const [only, setOnly] = useTabState<Kind | undefined>("overview.kind", undefined);
  const [retry, setRetry] = useState(0);
  const zone = Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
  const { items, error } = usePlatformList<ActivityDay[]>(token,
    `overview?days=${days}&timezone=${encodeURIComponent(zone)}${demo ? "&demo=true" : ""}`, retry);
  const visible = only ? [only] : kinds;
  const counts: Counts = {};
  for (const day of items ?? []) {
    for (const kind of visible) {
      for (const [state] of states) counts[state] = (counts[state] ?? 0) + (day[kind][state] ?? 0);
    }
  }
  const total = count(counts);
  useEffect(() => {
    if (total > 0) chartsShown = true;
  }, [total]);
  const message = error ? t("Could not load run activity.") : !items ? t("Loading activity…") : t("No runs in this period.");
  return <div className="overview-charts" data-animate={animate}>
    {demoEnabled && <div className="demo-toggle">
      <div className="display-switch" role="group" aria-label={t("Chart data")}>
        <button aria-pressed={!demo} onClick={() => setDemo(false)}>{t("Project")}</button>
        <button aria-pressed={demo} onClick={() => setDemo(true)}>{t("Demo")}</button>
      </div>
      {demo && <span>{t("Demo data · last 30 days only")}</span>}
    </div>}
    <section className="overview-chart">
      <header>
        <h2>{t("Run activity")}</h2>
        <div className="activity-legend">
          {kinds.map((kind) => <button key={kind} type="button" aria-pressed={visible.includes(kind)}
            aria-label={t(kind === "training" ? "Filter training runs" : "Filter inference runs")}
            onClick={() => { setAnimate(false); setOnly(only === kind ? undefined : kind); }}>
            <i className={kind} />{t(labels[kind])}
          </button>)}
        </div>
        <div className="display-switch" role="group" aria-label={t("Time range")}>
          {[7, 30].map((value) => <button key={value} type="button" aria-pressed={days === value}
            onClick={() => { if (days !== value) { setAnimate(true); setDays(value); } }}>{t(value === 7 ? "7D" : "30D")}</button>)}
        </div>
      </header>
      {items && total > 0 ? <ActivityBars key={days} activity={items} visible={visible} /> :
        <div className="chart-message" role="status">{message}
          {error && <button onClick={() => setRetry((value) => value + 1)}>{t("Retry")}</button>}
        </div>}
    </section>
    <section className="overview-chart">
      <header><h2>{t("Run status")}</h2>
        <span className="muted">{only && t(labels[only]) + " · "}{t(days === 7 ? "Last 7 days" : "Last 30 days")}</span>
      </header>
      {total > 0 ? <StatusRing key={days} counts={counts} total={total} /> :
        <div className="chart-message">{message}</div>}
    </section>
    <div className="overview-extra">
      {(["Algorithm usage", "Training success rate", "Inference volume"] as const).map((title) =>
        <section className="overview-chart" key={title}>
          <header><h2>{t(title)}</h2><span className="muted">{t(days === 7 ? "7D" : "30D")}</span></header>
          {items && !error ? title === "Algorithm usage" ? <AlgorithmUsage activity={items} /> :
            <DailyTrend key={days} activity={items} training={title === "Training success rate"} /> :
            <div className="chart-message">{message}</div>}
        </section>)}
    </div>
  </div>;
}
