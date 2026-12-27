// @vitest-environment node
import { init } from "echarts/core";
import { expect, test } from "vitest";
import "./chartEngine";
import { plotOptions, primaryMetric, trainingPlots, type PlotSpec } from "./analytics";
import { winningIndexes } from "./modelAnalytics";

const palette = {
  text: "#222222",
  muted: "#676767",
  line: "#ddd",
  background: "#fff",
  colors: ["#3366d9", "#098478", "#8051cf", "#af6411", "#c44353", "#1588bb"],
};
const t = (key: string) => key;
test("groups final split metrics without generating a one-epoch curve", () => {
  const metrics = { row_count: 100000, train_loss: 0.67, accuracy: 0.58, val_loss: 0.62, val_accuracy: 0.67 };
  const { plots } = trainingPlots(metrics, {}, t);
  expect(plots.map((s) => s.type)).toEqual(["bar", "bar"]);
  expect(plots[1].series.map((s) => s.data)).toEqual([[0.58], [0.67]]);
  expect(primaryMetric(metrics).key).toBe("val_accuracy");
  expect(primaryMetric({ row_count: 10, training_rounds: 6 })).toBeUndefined();
  expect(trainingPlots({ loss: 0.6 }, {}, t).plots).toEqual([]);
  const gaps = trainingPlots({}, {}, t, {
    loss: [
      [5, 0.6],
      [7, 0.2],
    ],
  });
  expect(gaps.plots[0].labels).toEqual(["5", "7"]);
  const history = trainingPlots({ loss: 0.2 }, { loss: [0.9, 0.6, 0.2], gradient_norm: [0.001, 0.0001] }, t);
  expect(history.plots[0].type).toBe("line");
  expect(history.plots[1].log).toBe(true);
  expect(trainingPlots({ gradient_norm: [0.1, 0] }, {}, t).plots[0].log).toBe(false);
});

const curves: PlotSpec[] = [
  ...trainingPlots({ train_loss: [1, 0.6, 0.4], validation_loss: [1, 0.8, 0.7], gradient_norm: [1e-3, 1e-6] }, {}, t)
    .plots,
  {
    title: "Activity",
    type: "bar",
    integer: true,
    labels: Array.from({ length: 30 }, (_, i) => String(i)),
    series: [
      { name: "Success", data: [1, 2, 3], stack: "state" },
      { name: "Failed", data: [2, 0, 1], tone: 4, stack: "state" },
    ],
  },
  {
    title: "Accuracy",
    type: "bar",
    unit: true,
    horizontal: true,
    labels: ["F1", "AUC"],
    series: [{ name: "Scores", data: [0.6, 0.9] }],
  },
  {
    title: "ROC",
    type: "line",
    axes: ["FPR", "TPR"],
    unit: true,
    series: [
      {
        name: "ROC",
        data: [
          [0, 0],
          [0.1, 0.6],
          [1, 1],
        ],
      },
    ],
  },
  {
    title: "Regression",
    type: "scatter",
    axes: ["Actual", "Predicted"],
    series: [
      {
        name: "Example",
        data: [
          [0.4, 0.2],
          [0.7, 0.6],
        ],
      },
    ],
  },
  {
    title: "Storage",
    type: "pie",
    series: [
      {
        name: "Models",
        data: [
          { name: "Local", value: 3 },
          { name: "S3", value: 1 },
        ],
      },
    ],
  },
  {
    title: "Confusion",
    type: "heatmap",
    labels: ["0", "1"],
    axes: ["Predicted", "Actual"],
    series: [
      {
        name: "Rows",
        data: [
          [0, 0, 30],
          [0, 1, 5],
          [1, 0, 6],
          [1, 1, 60],
        ],
      },
    ],
  },
];
test("uses short superscript ticks without rounding the underlying metric", () => {
  const value = 9.288948575660244e-7;
  const spec = trainingPlots({}, { gradient_norm: [0.1, value] }, t).plots[0];
  const options = plotOptions(spec, palette, false) as {
    yAxis: {axisLabel: {formatter: (v: number) => string}};
    tooltip: {valueFormatter: (v: number) => string};
  };
  const tick = options.yAxis.axisLabel.formatter;
  expect(tick(value)).toBe("9.29 × 10⁻⁷");
  expect(tick(-1e-12)).toBe("-1 × 10⁻¹²");
  expect(tick(0)).toBe("0");
  expect(tick(0.0001)).toBe("0.0001");
  expect(options.tooltip.valueFormatter(value)).toBe(String(value));
});

test.each(curves)("renders a real ECharts SVG for $title", (spec) => {
  const chart = init(null, undefined, { renderer: "svg", ssr: true, width: 380, height: 215 });
  try {
    chart.setOption(plotOptions(spec, palette, false));
    const svg = chart.renderToSVGString();
    expect(svg).toContain("<svg");
    expect(svg).toContain("<path");
    expect(svg).not.toMatch(/NaN|Infinity/);
    if (spec.type === "heatmap") {
      expect(svg).toContain("rgb(9,132,120)");
      for (const n of [30, 5, 6, 60]) expect(svg).toContain(">" + n + "</text>");
    } else expect(svg.toLowerCase()).toContain(palette.colors[0]);
  } finally {
    chart.dispose();
  }
});
test("ranks only complete, identical evaluation cohorts with a known metric direction", () => {
  const row = {
    id: "a",
    number: 1,
    run_id: "r",
    created_at: "",
    state: "succeeded",
    example: true,
    has_evaluation: true,
    benchmark: "fixed",
    metrics: { AUC: 0.82, RMSE: 3 },
  };
  const better = { ...row, metrics: { AUC: 0.9, RMSE: 2 } };
  expect(winningIndexes([row, better], "AUC")).toEqual([1]);
  expect(winningIndexes([row, better], "RMSE")).toEqual([1]);
  expect(winningIndexes([row, { ...better, benchmark: "other" }], "AUC")).toEqual([]);
  expect(winningIndexes([row, { ...better, benchmark: undefined }], "AUC")).toEqual([]);
  expect(winningIndexes([row, better], "Unknown")).toEqual([]);
});
