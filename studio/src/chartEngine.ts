// Load only on pages with a chart, and use SVG for crisp exports at any zoom.
import { init, use } from "echarts/core";
import { BarChart, LineChart, PieChart, ScatterChart, HeatmapChart } from "echarts/charts";
import {
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  TooltipComponent,
  VisualMapComponent,
  AriaComponent,
} from "echarts/components";
import { SVGRenderer } from "echarts/renderers";

use([
  SVGRenderer,
  GridComponent,
  LegendComponent,
  TooltipComponent,
  DataZoomComponent,
  VisualMapComponent,
  AriaComponent,
  BarChart,
  LineChart,
  PieChart,
  ScatterChart,
  HeatmapChart,
]);

export function createChart(node: HTMLDivElement) {
  return init(node, undefined, { renderer: "svg" });
}
