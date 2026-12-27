import { useEffect, useRef, useState } from "react";
import type { EChartsCoreOption } from "echarts/core";
import type { JsonObject } from "./api";
import type { SearchResult } from "./examples";
import type { Evaluation } from "./monitoring";
import { useStudioText } from "./preferences";
import { algorithmName } from "./workbench";
import { useTabState } from "./workspaceState";
import { api } from "./api";

type Kind = "bar" | "line" | "scatter" | "pie" | "heatmap";
type Data = (number | null)[] | number[][] | { name: string; value: number }[];
type Series = { name: string; data: Data; type?: Kind; stack?: string; tone?: number };
export interface PlotSpec {
  title: string;
  type: Kind;
  series: Series[];
  labels?: string[];
  axes?: [string, string];
  legend?: boolean;
  log?: boolean;
  unit?: boolean;
  integer?: boolean;
  horizontal?: boolean;
}
type Palette = { text: string; muted: string; line: string; background: string; colors: string[] };
const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const tiny = (value: number) => value !== 0 && Math.abs(value) < 1e-4;
const superscripts = "⁰¹²³⁴⁵⁶⁷⁸⁹";

function display(value: number, locale: string, digits = 5) {
  if (Number.isSafeInteger(value)) return value.toLocaleString(locale);
  if (!tiny(value)) return value.toLocaleString(locale, { maximumSignificantDigits: digits });
  const [mantissa, exponent] = value.toExponential(digits - 1).split("e");
  const power = exponent.replace(/[-0-9]/g, (c) => c === "-" ? "⁻" : superscripts[Number(c)]);
  return Number(mantissa).toLocaleString(locale, { maximumSignificantDigits: digits }) + " × 10" + power;
}

function metricText(name: string, value: number, locale: string) {
  if (/^(accuracy|precision|recall)$/i.test(name.replace(metricPart, "")) && value >= 0 && value <= 1) {
    if (tiny(value)) return display(value * 100, locale) + "%";
    return value.toLocaleString(locale, { style: "percent", minimumFractionDigits: 2 });
  }
  return display(value, locale);
}

export function MetricNumber({ name, value }: { name: string; value: number }) {
  const { t, locale } = useStudioText();
  const [feedback, setFeedback] = useState("");
  useEffect(() => {
    if (!feedback) return;
    const timer = window.setTimeout(() => setFeedback(""), 1500);
    return () => window.clearTimeout(timer);
  }, [feedback]);
  if (!finite(value)) return <>—</>;
  const raw = String(value);
  return (
    <button
      type="button"
      className="metric-number"
      title={raw + " · " + t("Copy exact value")}
      aria-description={t("Copy exact value")}
      onClick={async (event) => {
        event.stopPropagation();
        try {
          await navigator.clipboard.writeText(raw);
          setFeedback("Copied");
        } catch {
          setFeedback("Copy failed");
        }
      }}
    >
      {metricText(name, value, locale)}
      {feedback && <span role="status">{t(feedback)}</span>}
    </button>
  );
}

export function plotOptions(spec: PlotSpec, p: Palette, animate: boolean, locale = "en"): EChartsCoreOption {
  const { type, series, labels, axes, log, horizontal } = spec;
  const pie = type === "pie",
    heat = type === "heatmap",
    scatter = type === "scatter";
  const legend = spec.legend ?? (pie || series.length > 1);
  const zoom = !heat && !pie && (labels?.length ?? series[0]?.data.length ?? 0) > 12;
  const textStyle = { fontFamily: "system-ui, sans-serif", fontSize: 11, color: p.muted };
  const line = { lineStyle: { color: p.line } };
  const categories = {
    type: "category",
    data: labels,
    axisLine: line,
    axisTick: { show: false },
    axisLabel: { ...textStyle, hideOverlap: true, interval: "auto", width: horizontal ? 95 : 84, overflow: "truncate" },
  };
  const tick = (value: number) => display(value, locale, tiny(value) ? 3 : 12);
  const numeric = {
    type: log ? "log" : "value",
    splitNumber: 4,
    minInterval: spec.integer ? 1 : undefined,
    ...(spec.unit ? { min: 0, max: 1 } : {}),
    scale: type === "line" && !spec.unit,
    splitLine: line,
    axisLabel: { ...textStyle, hideOverlap: true, formatter: tick },
  };
  const axis = (options: object, name: string | undefined, isX: boolean) => ({
    ...options,
    name,
    nameLocation: "middle",
    nameGap: isX ? 25 : 42,
    nameTextStyle: textStyle,
  });
  return {
    backgroundColor: p.background,
    color: p.colors,
    textStyle,
    animation: animate,
    animationDuration: 420,
    animationDurationUpdate: 0,
    aria: { enabled: true, description: spec.title },
    tooltip: {
      trigger: pie || heat || scatter ? "item" : "axis",
      confine: true,
      renderMode: "richText",
      backgroundColor: p.background,
      borderColor: p.line,
      textStyle: { ...textStyle, color: p.text, fontSize: 12 },
      valueFormatter: (value: unknown) => value == null ? "—" : String(value),
      axisPointer: {
        type: scatter || type === "line" ? "cross" : "shadow",
        label: { formatter: ({value}: {value: string | number}) => finite(value) ? tick(value) : value },
      },
    },
    legend: {
      show: legend,
      type: "scroll",
      top: 0,
      left: 0,
      right: 0,
      itemHeight: 9,
      itemWidth: 14,
      textStyle,
      pageTextStyle: textStyle,
      pageIconColor: p.muted,
    },
    ...(!pie && {
      grid: {
        top: legend ? 40 : 12,
        right: 14,
        bottom: (axes ? 40 : 18) + (zoom ? 22 : 0),
        left: axes ? 32 : 6,
        containLabel: true,
      },
      xAxis: axis(heat ? categories : horizontal ? numeric : labels ? categories : numeric, axes?.[0], true),
      yAxis: axis(
        heat ? { ...categories, inverse: true } : horizontal ? { ...categories, inverse: true } : numeric,
        axes?.[1],
        false,
      ),
    }),
    ...(heat && {
      visualMap: {
        show: false,
        min: 0,
        max: Math.max(1, ...(series[0].data as number[][]).map((v) => v[2])),
        inRange: { color: [p.background, p.colors[1]] },
      },
    }),
    dataZoom: zoom
      ? [
          { type: "inside", zoomOnMouseWheel: "ctrl", moveOnMouseWheel: false },
          {
            type: "slider",
            height: 12,
            bottom: 1,
            showDetail: false,
            showDataShadow: false,
            borderColor: p.line,
            brushSelect: false,
          },
        ]
      : [],
    series: series.map((s, i) => {
      const style = s.type ?? type;
      const color = p.colors[(s.tone ?? i) % p.colors.length];
      const base = { type: style, name: s.name, data: s.data };
      if (style === "pie")
        return {
          ...base,
          radius: ["42%", "69%"],
          center: ["50%", "57%"],
          avoidLabelOverlap: true,
          minShowLabelAngle: 8,
          label: { color: p.text, fontSize: 11, formatter: "{c}", distanceToLabelLine: 3 },
          labelLine: { length: 8, length2: 5 },
          itemStyle: { borderColor: p.background, borderWidth: 2, borderRadius: 4 },
        };
      if (style === "heatmap")
        return {
          ...base,
          label: { show: true, fontWeight: 600 },
          itemStyle: { borderWidth: 2, borderColor: p.background },
        };
      if (style === "bar")
        return {
          ...base,
          stack: s.stack,
          barMaxWidth: 36,
          itemStyle: { color, borderRadius: s.stack ? 0 : horizontal ? [0, 4, 4, 0] : [4, 4, 0, 0] },
        };
      if (style === "scatter")
        return { ...base, symbolSize: s.data.length > 35 ? 6 : 10, itemStyle: { color, opacity: 0.75 } };
      const count = s.data.filter((v) => v !== null).length;
      return {
        ...base,
        connectNulls: false,
        showSymbol: count <= 16,
        symbol: "circle",
        symbolSize: 6,
        sampling: "lttb",
        itemStyle: { color },
        lineStyle: { color, width: 2.3, type: i === 1 ? "dashed" : "solid" },
        areaStyle: series.length === 1 && !log ? { opacity: 0.07, color } : undefined,
      };
    }),
  };
}

type Chart = ReturnType<typeof import("./chartEngine").createChart>;

export function Plot(spec: PlotSpec) {
  const { t, locale } = useStudioText();
  const ref = useRef<HTMLDivElement>(null);
  const instance = useRef<Chart | undefined>(undefined);
  const [failed, fail] = useState(false);
  const [ready, setReady] = useState(false);
  // Repaint only if values, language or theme change. Keep user zoom between identical polls.
  const signature = JSON.stringify(spec);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    let disposed = false;
    let loading = false;
    const system = window.matchMedia?.("(prefers-color-scheme: dark)");
    const paint = async () => {
      if (!node.clientWidth || !node.clientHeight || disposed || loading) return;
      loading = true;
      try {
        const { createChart } = await import("./chartEngine");
        if (disposed) return;
        const first = !instance.current;
        const chart = (instance.current ??= createChart(node));
        const css = getComputedStyle(node);
        const token = (k: string) => css.getPropertyValue(k).trim();
        const colors = [
          "--plot-train",
          "--plot-validation",
          "--plot-test",
          "--plot-gold",
          "--plot-red",
          "--plot-cyan",
        ].map(token);
        const palette = {
          text: token("--text"),
          muted: token("--muted"),
          line: token("--line"),
          background: token("--surface"),
          colors,
        };
        const animation = first && !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
        chart.setOption(plotOptions(JSON.parse(signature), palette, animation, locale), { notMerge: true });
        fail(false);
        setReady(true);
      } catch {
        if (!disposed) fail(true);
      } finally {
        loading = false;
      }
    };
    const resize = () => {
      if (instance.current) instance.current.resize();
      else void paint();
    };
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(resize) : null;
    observer?.observe(node);
    window.addEventListener("resize", resize);
    const theme = new MutationObserver(() => void paint());
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ["data-studio-theme"] });
    system?.addEventListener?.("change", paint);
    void paint();
    return () => {
      disposed = true;
      observer?.disconnect();
      theme.disconnect();
      window.removeEventListener("resize", resize);
      system?.removeEventListener?.("change", paint);
    };
  }, [signature, locale]);
  useEffect(
    () => () => {
      instance.current?.dispose();
      instance.current = undefined;
    },
    [],
  );
  function download() {
    const chart = instance.current;
    if (!chart) return;
    const link = document.createElement("a");
    link.href = chart.getDataURL({ type: "svg" });
    link.download = spec.title.replace(/[^\p{L}\p{N}_-]+/gu, "-") + ".svg";
    link.click();
  }
  return (
    <figure className="insight-plot">
      <figcaption>
        <span>
          {spec.title}
          {spec.log ? " · log" : ""}
        </span>
        <button
          type="button"
          onClick={download}
          disabled={!ready}
          title={t("Export SVG")}
          aria-label={t("Export SVG") + " · " + spec.title}
        >
          <svg
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            aria-hidden="true"
          >
            <path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5" />
          </svg>
        </button>
      </figcaption>
      <div className="plot-host" ref={ref} role="img" aria-label={spec.title} />
      {failed && <p role="alert">{t("Unable to render chart.")}</p>}
    </figure>
  );
}

type Summary = {
  totals: Record<string, number>;
  days: ({ date: string } & Partial<
    Record<
      | "succeeded"
      | "failed"
      | "active"
      | "cancelled"
      | "result_unconfirmed"
      | "timed"
      | "seconds"
      | "total"
      | "rows"
      | "processing_seconds"
      | "timed_rows",
      number
    >
  >)[];
  algorithms: Record<string, number>;
  storage: Record<string, number>;
};
export function useReport<T>(token: string, path: string, revision = 0) {
  const [snapshot, set] = useState<{ path: string; data?: T; error?: string }>();
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    api<T>(token, "/platform/analytics/" + path, { signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) set({ path, data });
      })
      .catch((e) => {
        if (!controller.signal.aborted) set({ path, error: e.message });
      });
    return () => controller.abort();
  }, [token, path, revision]);
  return snapshot?.path === path ? snapshot : { data: undefined, error: undefined };
}

export function Dashboard({
  area,
  token,
  revision,
}: {
  area: "training" | "models" | "predictions";
  token: string;
  revision: number;
}) {
  const { t, locale } = useStudioText();
  const [days, setDays] = useTabState(area + ".period", 30);
  const models = area === "models";
  const inference = area === "predictions";
  const zone = Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
  const { data, error } = useReport<Summary>(
    token,
    area + "?days=" + days + "&timezone=" + encodeURIComponent(zone),
    revision,
  );
  const counts = data?.totals;
  const total = counts?.total ?? 0,
    success = counts?.succeeded ?? 0,
    failures = counts?.failed ?? 0;
  const timed = counts?.timed ?? 0;
  const successRate =
    success + failures
      ? (success / (success + failures)).toLocaleString(locale, { style: "percent", maximumFractionDigits: 1 })
      : "—";
  const cards: [string, string | number][] = inference
    ? [
        ["Prediction runs", total],
        ["Success rate", successRate],
        ["Rows written", counts?.rows ?? 0],
        [
          "Rows / second",
          counts?.processing_seconds ? display((counts.timed_rows ?? 0) / counts.processing_seconds, locale) : "—",
        ],
        ["In progress", counts?.active ?? 0],
      ]
    : models
      ? [
          ["Models", total],
          ["Registered", counts?.registered ?? 0],
          ["Batch ready", counts?.batch ?? 0],
          ["Algorithms", Object.keys(data?.algorithms ?? {}).length],
        ]
      : [
          ["Training runs", total],
          ["In progress", counts?.active ?? 0],
          [
            "Success rate",
            success + failures
              ? (success / (success + failures)).toLocaleString(locale, { style: "percent", maximumFractionDigits: 1 })
              : "—",
          ],
          ["Mean duration", timed ? display((counts?.seconds ?? 0) / timed, locale) + " s" : "—"],
          ["Failed", failures],
        ];
  const series = data?.days ?? [];
  const labels = series.map((day) => day.date.slice(5));
  const usage = Object.entries(data?.algorithms ?? {}).sort((a, b) => b[1] - a[1]);
  const storage = Object.entries(data?.storage ?? {}).map(([name, value]) => ({ name: t(name), value }));
  const states = ["succeeded", "failed", "active", "cancelled", "result_unconfirmed"] as const;
  const trend = states.flatMap((s, i) =>
    counts?.[s]
      ? [
          {
            name: t(s === "active" ? "In progress" : s.replaceAll("_", " ")),
            tone: [1, 4, 0, 2, 3][i],
            stack: "status",
            data: series.map((day) => day[s] ?? 0),
          },
        ]
      : [],
  );
  return (
    <div className="insights">
      <div className="section-heading">
        <span className="muted">
          {t(
            models
              ? "All models · period applies to production trend"
              : inference
                ? "Inference activity · latest attempt per run"
                : "Training activity · latest attempt per run",
          )}
        </span>
        <div className="display-switch" role="group" aria-label={t("Chart period")}>
          {[7, 30, 90].map((n) => (
            <button key={n} aria-pressed={days === n} onClick={() => setDays(n)}>
              {n} {t("days")}
            </button>
          ))}
        </div>
      </div>
      {error ? (
        <p role="alert">{t(error)}</p>
      ) : (
        counts && (
          <>
            <dl className="insight-stats">
              {cards.map(([name, value], i) => (
                <div
                  key={name}
                  title={
                    name === "Mean duration"
                      ? t("Timed runs") + " · " + timed
                      : name === "Success rate"
                        ? t("Succeeded / (succeeded + failed)")
                        : undefined
                  }
                >
                  <dt>{t(name)}</dt>
                  <dd style={{ color: "var(--plot-" + ["train", "validation", "test", "gold", "red"][i] + ")" }}>
                    {value.toLocaleString(locale)}
                  </dd>
                </div>
              ))}
            </dl>
            {total > 0 && (
              <div className="insight-grid dashboard-plots">
                <Plot
                  title={t(models ? "Models produced" : "Run status by day")}
                  type="bar"
                  labels={labels}
                  integer
                  legend={!models}
                  series={models ? [{ name: t("Models"), data: series.map((d) => d.total ?? 0) }] : trend}
                />
                {inference && (
                  <>
                    <Plot
                      type="bar"
                      integer
                      labels={labels}
                      title={t("Rows written by day")}
                      series={[{ name: t("Rows"), tone: 1, data: series.map((d) => d.rows ?? 0) }]}
                    />
                    <Plot
                      type="line"
                      labels={labels}
                      title={t("Throughput by day")}
                      series={[
                        {
                          name: t("Rows / second"),
                          tone: 2,
                          data: series.map((d) =>
                            d.processing_seconds ? (d.timed_rows ?? 0) / d.processing_seconds : null,
                          ),
                        },
                      ]}
                    />
                  </>
                )}
                {!inference &&
                  !models &&
                  (timed ? (
                    <Plot
                      title={t("Mean duration") + " · s"}
                      type="line"
                      labels={labels}
                      series={[
                        {
                          name: t("Duration"),
                          tone: 1,
                          data: series.map((d) => (d.timed ? (d.seconds ?? 0) / d.timed : null)),
                        },
                      ]}
                    />
                  ) : (
                    <div className="insight-empty">{t("No recorded durations.")}</div>
                  ))}
                {!inference && (
                  <Plot
                    title={t(models ? "Models by algorithm" : "Runs by algorithm")}
                    type="bar"
                    horizontal
                    integer
                    labels={usage.map(([k]) => algorithmName(k))}
                    series={[{ name: t(models ? "Models" : "Training runs"), tone: 2, data: usage.map(([, n]) => n) }]}
                  />
                )}
                {models && (
                  <Plot title={t("Storage distribution")} type="pie" series={[{ name: t("Storage"), data: storage }]} />
                )}
              </div>
            )}
          </>
        )
      )}
    </div>
  );
}

const metricPart = /^(train|val|validation|test)[_-]/i;
const titles: Record<string, string> = {
  auc: "AUC",
  auuc: "AUUC",
  qini: "Qini",
  logloss: "Log loss",
  rmse: "RMSE",
  mae: "MAE",
  mse: "MSE",
  accuracy: "Accuracy",
  loss: "Loss",
  gradient_norm: "Gradient norm",
  inertia: "Inertia",
  center_shift: "Center shift",
  learning_rate: "Learning rate",
  r2: "R²",
  row_count: "Rows",
  precision: "Precision",
  recall: "Recall",
  f1: "F1",
  pu_recall: "Recall on labeled positives",
  pu_precision: "Estimated PU precision",
  pu_f1: "Estimated PU F1",
  pu_auc: "Estimated PU AUC",
};
export function metricLabel(name: string, t: (k: string) => string) {
  const prefix = metricPart.exec(name)?.[1]?.toLowerCase();
  const main = name.replace(metricPart, "");
  const label = t(titles[main.toLowerCase()] ?? main);
  return prefix ? t(prefix === "train" ? "Train" : prefix === "test" ? "Test" : "Validation") + " · " + label : label;
}
export function primaryMetric(metrics: JsonObject = {}) {
  const candidates = Object.entries(metrics ?? {}).flatMap(([key, value]) => {
    const last = Array.isArray(value) ? value.at(-1) : value;
    if (!finite(last) || /row_count|rounds|num_rows|iteration|epoch|worker|elapsed|duration|seconds|count/i.test(key))
      return [];
    const scope = /^(val|validation)[-_]/i.test(key) ? 0 : /^test[-_]/i.test(key) ? 1 : 2;
    const rank = [
      "auc",
      "accuracy",
      "f1",
      "auuc",
      "rmse",
      "mae",
      "logloss",
      "loss",
      "inertia",
      "gradient_norm",
    ].indexOf(key.replace(metricPart, "").toLowerCase());
    return [{ key, last, priority: scope * 100 + (rank === -1 ? 50 : rank) }];
  });
  return candidates.sort((a, b) => a.priority - b.priority || a.key.localeCompare(b.key))[0];
}
export function MetricValue({ metrics }: { metrics?: JsonObject }) {
  const { t } = useStudioText();
  const item = primaryMetric(metrics);
  if (!item) return <>—</>;
  return (
    <span className="insight-primary" title={item.key}>
      <small>{metricLabel(item.key, t)}</small>
      <strong><MetricNumber name={item.key} value={item.last} /></strong>
    </span>
  );
}

export function Scores({ values }: { values: Record<string, number> }) {
  const { t } = useStudioText();
  const valid = Object.entries(values).filter(([, value]) => finite(value));
  if (!valid.length) return null;
  return (
    <div className="score-bars">
      {valid.map(([name, value]) => (
        <div key={name} title={name}>
          <span>{metricLabel(name, t)}</span>
          <strong><MetricNumber name={name} value={value} /></strong>
          {value >= 0 && value <= 1 && /auc|f1|precision|recall|accuracy|r²/i.test(name) && (
            <meter value={value} min={0} max={1} aria-label={name} />
          )}
        </div>
      ))}
    </div>
  );
}

export type MetricPoints = Record<string, [number, number][]>;
export function trainingPlots(
  metrics: JsonObject,
  series: JsonObject,
  t: (key: string) => string,
  points: MetricPoints = {},
) {
  const values: Record<string, number> = Object.create(null);
  const groups = new Map<
    string,
    { legend: string; tone: number; value: number; history: number[]; rounds: number[] }[]
  >();
  const trends: { name: string; steps: number; best: number; round: number; improvement?: number }[] = [];
  const keys = new Set([...Object.keys(metrics), ...Object.keys(series), ...Object.keys(points)]);
  for (const name of keys) {
    const scalar = metrics[name],
      record = series[name] ?? scalar;
    const samples = Object.hasOwn(points, name) ? points[name] : undefined;
    const history =
      samples?.map(([, v]) => v) ?? (Array.isArray(record) && record.every(finite) ? (record as number[]) : []);
    const rounds = samples?.map(([i]) => i) ?? history.map((_, i) => i + 1);
    const last = finite(scalar) ? scalar : history.at(-1);
    if (!finite(last)) continue;
    values[name] = last;
    const metric = name.replace(metricPart, "").toLowerCase();
    const tone = /^test[-_]/i.test(name) ? 2 : /^val(?:idation)?[-_]/i.test(name) ? 1 : 0;
    const minimize = /^(loss|logloss|mae|mse|rmse|inertia|center_shift|gradient_norm)$/.test(metric);
    const maximize = /^(auc|auuc|accuracy|precision|recall|f1|r2|qini)$/.test(metric);
    if ((minimize || maximize) && history.length > 1 && history.every(finite)) {
      const direction = minimize ? -1 : 1;
      const best = history.reduce((idx, value, i) => direction * (value - history[idx]) > 0 ? i : idx, 0);
      const first = history[0];
      trends.push({
        name, steps: history.length, best: history[best], round: rounds[best],
        improvement: first === 0 ? undefined : direction * (history[best] - first) / Math.abs(first),
      });
    }
    const group = groups.get(metric) ?? [];
    group.push({ legend: t(["Train", "Validation", "Test"][tone]), tone, value: last, history, rounds });
    groups.set(metric, group);
  }
  const plots: PlotSpec[] = [];
  for (const [key, group] of groups) {
    const title = t(titles[key] ?? key);
    const histories = group.filter((g) => g.history.length > 1);
    const unit = /^(accuracy|precision|recall|f1|auc)$/.test(key);
    if (histories.length) {
      const rounds = [...new Set(histories.flatMap((g) => g.rounds))].sort((a, b) => a - b);
      plots.push({
        title,
        type: "line",
        unit,
        legend: true,
        labels: rounds.map(String),
        log: key === "gradient_norm" && histories.every((g) => g.history.every((v) => v > 0)),
        series: histories.map((g) => {
          const byRound = new Map(g.rounds.map((step, i) => [step, g.history[i]]));
          return { name: g.legend, tone: g.tone, data: rounds.map((step) => byRound.get(step) ?? null) };
        }),
      });
    } else if (group.length > 1) {
      plots.push({
        title,
        type: "bar",
        unit,
        labels: [title],
        legend: true,
        series: group.map((g) => ({ name: g.legend, tone: g.tone, data: [g.value] })),
      });
    }
  }
  return { values, plots, trends };
}

export function MetricHistory({
  metrics,
  series = {},
  points,
  compact = false,
  progress = false,
}: {
  metrics: JsonObject;
  series?: JsonObject;
  points?: MetricPoints;
  compact?: boolean;
  progress?: boolean;
}) {
  const { t, locale } = useStudioText();
  const { values, plots, trends } = trainingPlots(metrics, series, t, points);
  if (!Object.keys(values).length) return <p className="muted">{t("No training metrics were returned.")}</p>;
  return (
    <>
      <Scores values={values} />
      {progress && trends.length > 0 && (
        <div className="table-scroll trend-summary">
          <table className="record-table">
            <thead><tr>{["Metric","Recorded points","Best step","Best value","Improvement from first to best"].map(
              label => <th key={label}>{t(label)}</th>
            )}</tr></thead>
            <tbody>{trends.map(row => (
              <tr key={row.name}>
                <td>{metricLabel(row.name,t)}</td><td>{row.steps}</td><td>{row.round}</td>
                <td><MetricNumber name={row.name} value={row.best} /></td>
                <td>{row.improvement != null && Number.isFinite(row.improvement)
                  ? Math.abs(row.improvement).toLocaleString(locale,{style:"percent", maximumFractionDigits:3}) : "—"}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      )}
      <div className="insight-grid">
        {plots.slice(0, compact ? 2 : undefined).map((spec) => (
          <Plot key={spec.title} {...spec} />
        ))}
      </div>
    </>
  );
}

export function TrialPlots({ result }: { result: SearchResult }) {
  const { t } = useStudioText();
  const path = Object.keys(result.parameters)[0];
  const list = result.trials.flatMap(({ score, parameter }, i) => (finite(score) ? [{ i, score, parameter }] : []));
  if (!list.length) return null;
  const rank = [...list].sort((a, b) => (a.score - b.score) * (result.mode === "min" ? 1 : -1));
  const trial = (n: number) => t("Trial") + " " + (n + 1);
  let best = result.mode === "min" ? Infinity : -Infinity;
  const progress = list.map(
    ({ score }) => (best = result.mode === "min" ? Math.min(best, score) : Math.max(best, score)),
  );
  // A numeric axis would collapse distinct integers outside the safe range.
  const unsafeAxis = list.some(({ parameter }) => Number.isInteger(parameter) && !Number.isSafeInteger(parameter));
  const points = unsafeAxis ? [] : list.flatMap(({ parameter, score }) => (finite(parameter) ? [[parameter, score]] : []));
  return (
    <div className="insight-grid">
      <Plot
        title={t("Trial ranking")}
        type="bar"
        labels={rank.map((v) => trial(v.i))}
        series={[{ name: result.metric, data: rank.map((v) => v.score) }]}
      />
      {!!points.length && (
        <Plot
          title={t("Parameter impact")}
          type="scatter"
          axes={[path, result.metric]}
          series={[{ name: result.metric, data: points, tone: 2 }]}
        />
      )}
      {list.length > 1 && (
        <Plot
          title={t("Best score so far")}
          type="line"
          labels={list.map((v) => trial(v.i))}
          series={[{ name: result.metric, data: progress, tone: 1 }]}
        />
      )}
    </div>
  );
}

export function atThreshold(original: Evaluation, index: number): Evaluation {
  const counts=original.threshold_counts?.[index];
  if (!counts || counts.length!==4) return original;
  const [tn,fp,fn,tp]=counts;
  const metrics={...original.metrics};
  const ratio=(name:string,a:number,b:number)=>{if(b) metrics[name]=a/b;else delete metrics[name];};
  ratio("Accuracy",tp+tn,tp+tn+fp+fn);
  ratio("Precision",tp,tp+fp); ratio("Recall",tp,tp+fn); ratio("F1",2*tp,2*tp+fp+fn);
  return {...original,metrics,confusion:counts};
}

export function EvaluationCharts({ result: original }: { result: Evaluation }) {
  const [threshold, setThreshold]=useState(50);
  const result=atThreshold(original,threshold);
  const { t, locale } = useStudioText();
  const scores = Object.entries(result.metrics ?? {}).filter(
    ([k, v]) => finite(v) && ["Accuracy", "Precision", "Recall", "F1", "AUC", "Average precision"].includes(k),
  );
  const clusters = Object.entries(result.clusters ?? {});
  const distribution = (bins: Evaluation["distribution"], name: string) =>
    bins &&
    bins.counts.length > 0 && (
      <Plot
        title={t(name)}
        type="bar"
        integer
        labels={bins.counts.map((_, i) => display(bins.edges[i], locale) + " – " + display(bins.edges[i + 1], locale))}
        series={[{ name: t("Rows"), tone: 1, data: bins.counts }]}
      />
    );
  const curves = (points: number[][] | undefined, title: string, axes: [string, string], tone: number, unit = false) =>
    points &&
    points.length > 1 && (
      <Plot title={title} axes={axes} unit={unit} type="line" series={[{ name: title, tone, data: points }]} />
    );
  return (
    <div>
      {original.threshold_counts && <label>{t("Threshold")} · {(threshold/100).toFixed(2)}<input aria-label={t("Threshold")} type="range" min="0" max="100" step="1" value={threshold} onChange={e=>setThreshold(Number(e.target.value))}/></label>}
      <Scores values={{ [t("Seconds")]: result.seconds, [t("Rows / second")]: result.throughput, ...result.metrics }} />
      {result.unavailable && <p>{t("Evaluation unavailable")}</p>}
      {result.evaluation_reason && <p role="status">{t(result.evaluation_reason)}</p>}
      {result.pu && (
        <p>
          {t("Observed positive share")} {(result.pu.observed * 100).toFixed(1)}%
          {" · "}{t("Unlabeled class prior")} {result.pu.prior.toPrecision(3)}
          {" · "}{t(result.pu.independent_truth ? "Independent labels available" : "No independent labels")}
        </p>
      )}
      {result.pu && result.metrics?.pu_precision != null && (
        <p className="muted">{t("PU precision, F1 and AUC depend on the assumed positive rate among unlabeled samples.")}</p>
      )}
      {result.cohorts && <section className="dashboard-panel">
        <h3>{t("Estimated treatment effect by group")}</h3>
        <table className="record-table"><thead><tr>
          <th>{t("Rows")}</th><th>Min CATE</th><th>Max CATE</th><th>{t("Mean CATE")}</th>
        </tr></thead><tbody>{result.cohorts.map(c=><tr key={c.low}>
          <td>{c.count}</td><td>{c.low.toPrecision(4)}</td><td>{c.high.toPrecision(4)}</td><td>{c.mean.toPrecision(4)}</td>
        </tr>)}</tbody></table>
      </section>}
      {result.evaluated != null && (
        <p className="muted">
          {t("Rows analyzed")} · {result.evaluated.toLocaleString(locale)}
          {result.confusion && !original.threshold_counts && " · " + t("Threshold") + " 0.5"}
        </p>
      )}
      <div className="insight-grid">
        {scores.length > 0 && (
          <Plot
            type="bar"
            unit
            horizontal
            title={t("Classification scores")}
            labels={scores.map(([key]) => t(key))}
            series={[{ name: t("Score"), data: scores.map(([, v]) => v) }]}
          />
        )}
        {result.confusion?.length === 4 && (
          <Plot
            type="heatmap"
            title={t("Confusion matrix")}
            labels={["0", "1"]}
            axes={[t("Predicted"), t("Actual")]}
            series={[{ name: t("Rows"), data: result.confusion.map((v, i) => [i % 2, Math.floor(i / 2), v]) }]}
          />
        )}
        {curves(result.lift, "Lift", [t("Coverage"),"Lift"], 2)}
        {curves(result.roc, "ROC", ["FPR", "TPR"], 0, true)}
        {curves(result.pr, t("Precision–recall"), [t("Recall"), t("Precision")], 1, true)}
        {curves(result.uplift, t("Uplift by coverage"), [t("Coverage"), t("Gain")], 2)}
        {!!result.scatter?.length && (
          <Plot
            type="scatter"
            title={t("Actual vs predicted")}
            axes={[t("Actual"), t("Predicted")]}
            series={[{ name: t("Predicted"), data: result.scatter }]}
          />
        )}
        {distribution(result.residuals, "Residuals · actual − predicted")}
        {distribution(result.distribution, result.uplift ? "CATE distribution" : "Prediction distribution")}
        {!!clusters.length && (
          <>
            <Plot
              title={t("Cluster sizes")}
              type="bar"
              labels={clusters.map(([key]) => key)}
              integer
              series={[{ name: t("Rows"), data: clusters.map(([, v]) => v) }]}
            />
            <Plot
              title={t("Cluster share")}
              type="pie"
              series={[{ name: t("Rows"), data: clusters.map(([name, value]) => ({ name, value })) }]}
            />
          </>
        )}
      </div>
    </div>
  );
}
