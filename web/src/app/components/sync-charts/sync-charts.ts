import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';

import { MODE_COLORS, PLAN_MODES } from '../../models/view.model';
import { CLEARANCE_RADIUS } from '../../scene/obb';
import { PlaybackService } from '../../services/playback.service';
import { ScenarioDataService } from '../../services/scenario-data.service';
import { ChartPoint, Scale, egoSpeedSeries, linePath, linearScale, nearestDistanceSeries, niceMax, planSpeedSeries } from './chart-data';

/** Chart frame (SVG user units): the plot spans x 30..266 and y 6..58. */
const W = 272;
const H = 74;
const X0 = 30;
const X1 = 266;
const Y0 = 58;
const Y1 = 6;
/** Opacity of the planned speeds while the ego is not following the plan (as the 3D layers). */
const FADED = 0.35;
/** Steps shown by the charts: the last 60 s at 10 Hz (the run has no end). */
const WINDOW = 600;

interface Series {
  path: string;
  color: string;
  width: number;
  opacity: number;
}

interface Chart {
  title: string;
  unit: string;
  x: Scale;
  yMax: number;
  series: Series[];
  /** Horizontal reference line, e.g. the 3.5 m clearance. */
  ref?: { y: number; label: string };
  xLabels: [string, string];
}

function frame(title: string, unit: string, x0: number, x1: number, values: number[], minMax: number): Omit<Chart, 'series'> & { y: Scale } {
  const yMax = niceMax(values, minMax);
  return {
    title,
    unit,
    x: linearScale(x0, x1, X0, X1),
    y: linearScale(0, yMax, Y0, Y1),
    yMax,
    xLabels: [`${(x0 / 10).toFixed(1)} s`, `${(x1 / 10).toFixed(1)} s`],
  };
}

const series = (points: ChartPoint[], c: { x: Scale; y: Scale }, color: string, width = 1.5, opacity = 1): Series => ({
  path: linePath(points, c.x, c.y),
  color,
  width,
  opacity,
});

/** Light SVG charts of the run, with a cursor at the current time (a <details> panel). */
@Component({
  selector: 'app-sync-charts',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [DecimalPipe],
  template: `
    <details class="card fold" open>
      <summary>Charts</summary>
      <div class="fold-body">
        @for (chart of charts(); track chart.title) {
          <figure>
            <figcaption>{{ chart.title }} <span class="unit">({{ chart.unit }})</span></figcaption>
            <svg [attr.viewBox]="'0 0 ' + W + ' ' + H" role="img" [attr.aria-label]="chart.title">
              <line class="axis" [attr.x1]="X0" [attr.x2]="X1" [attr.y1]="Y0" [attr.y2]="Y0" />
              <line class="axis" [attr.x1]="X0" [attr.x2]="X0" [attr.y1]="Y1" [attr.y2]="Y0" />
              <text class="label" [attr.x]="X0 - 4" [attr.y]="Y1 + 4" text-anchor="end">{{ chart.yMax | number: '1.0-1' }}</text>
              <text class="label" [attr.x]="X0 - 4" [attr.y]="Y0" text-anchor="end">0</text>
              <text class="label" [attr.x]="X0" [attr.y]="H - 3">{{ chart.xLabels[0] }}</text>
              <text class="label" [attr.x]="X1" [attr.y]="H - 3" text-anchor="end">{{ chart.xLabels[1] }}</text>
              @if (chart.ref; as ref) {
                <line class="ref" [attr.x1]="X0" [attr.x2]="X1" [attr.y1]="ref.y" [attr.y2]="ref.y" />
                <text class="label ref-label" [attr.x]="X1" [attr.y]="ref.y - 2" text-anchor="end">{{ ref.label }}</text>
              }
              @for (s of chart.series; track $index) {
                <path [attr.d]="s.path" fill="none" [style.stroke]="s.color" [attr.stroke-width]="s.width" [attr.stroke-opacity]="s.opacity" />
              }
              @if (cursorX(chart); as cx) {
                <line class="cursor" [attr.x1]="cx" [attr.x2]="cx" [attr.y1]="Y1 - 2" [attr.y2]="Y0" />
              }
            </svg>
          </figure>
        } @empty {
          <p class="empty">The sandbox has not started.</p>
        }
      </div>
    </details>
  `,
  styles: `
    figure {
      margin: 0;
    }
    figcaption {
      font-size: 12px;
      color: var(--text);
      margin-bottom: 2px;
    }
    .unit,
    .empty {
      color: var(--muted);
      font-size: 11px;
    }
    .empty {
      margin: 0;
    }
    svg {
      display: block;
      width: 100%;
      height: auto;
    }
    .axis {
      stroke: var(--muted);
      stroke-opacity: 0.5;
      stroke-width: 1;
    }
    .label {
      fill: var(--muted);
      font-size: 9px;
      font-variant-numeric: tabular-nums;
    }
    .ref {
      stroke: var(--muted);
      stroke-dasharray: 3 3;
      stroke-width: 1;
    }
    .cursor {
      stroke: var(--accent);
      stroke-width: 1.5;
    }
  `,
})
export class SyncCharts {
  protected readonly W = W;
  protected readonly H = H;
  protected readonly X0 = X0;
  protected readonly X1 = X1;
  protected readonly Y0 = Y0;
  protected readonly Y1 = Y1;

  private readonly data = inject(ScenarioDataService);
  private readonly playback = inject(PlaybackService);

  /** The charts of the whole run: only rebuilt when it grows. */
  private readonly scenarioCharts = computed(() => {
    const s = this.data.scenario();
    this.data.revision(); // the sandbox grows the scenario in place
    if (!s) return [];
    const end = Math.max(1, s.numSteps - 1);
    const start = Math.max(0, end - WINDOW);
    const speed = egoSpeedSeries(s, start);
    const c1 = frame('Ego speed', 'm/s', start, Math.max(end, start + 1), speed.map((p) => p.y), 5);
    const dist = nearestDistanceSeries(s, start);
    const c3 = frame('Distance to the nearest agent', 'm', start, Math.max(end, start + 1), dist.map((p) => Math.min(p.y, 60)), 10);
    const clipped = dist.map((p) => ({ x: p.x, y: Math.min(p.y, c3.yMax) }));
    return [
      { ...c1, series: [series(speed, c1, 'var(--text)')] },
      { ...c3, series: [series(clipped, c3, 'var(--text)')], ref: { y: c3.y(CLEARANCE_RADIUS), label: `${CLEARANCE_RADIUS} m` } },
    ] as Chart[];
  });

  /**
   * The planned speeds of the latest decision, in the colour of its prediction; faded while the ego
   * is not following it (the chart stays, so the panel does not jump).
   */
  private readonly planChart = computed<Chart | null>(() => {
    const scene = this.data.activeScene();
    if (!scene) return null;
    const bySeries = planSpeedSeries(scene);
    const all = [...bySeries.values()].flat();
    const c = frame('Planned speed v(t), current plan', 'm/s', scene.step, scene.step + 30, all.map((p) => p.y), 5);
    const opacity = this.data.planFollowed() ? 1 : FADED;
    return {
      ...c,
      series: PLAN_MODES.filter((m) => bySeries.has(m)).map((m) => series(bySeries.get(m)!, c, MODE_COLORS[m], 2.5, opacity)),
    };
  });

  protected readonly charts = computed<Chart[]>(() => {
    const [speed, distance] = this.scenarioCharts();
    const plan = this.planChart();
    return [speed, ...(plan ? [plan] : []), distance].filter((c): c is Chart => !!c);
  });

  /** Cursor position on a chart, or null when the time is outside its range. */
  protected cursorX(chart: Chart): number | null {
    const x = chart.x(this.playback.time());
    return x >= X0 - 0.01 && x <= X1 + 0.01 ? x : null;
  }
}
