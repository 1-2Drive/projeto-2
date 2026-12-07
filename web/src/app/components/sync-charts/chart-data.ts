import { PlanningScene, Scenario } from '../../models/scenario.model';
import { PlanModeId } from '../../models/view.model';
import { speedAt } from '../../scene/track-pose';

/** One point of a chart: x in scenario steps, y in the chart's unit. */
export interface ChartPoint {
  x: number;
  y: number;
}

/** Ego speed (m/s) at every step of the scenario from `from`. */
export function egoSpeedSeries(scenario: Scenario, from = 0): ChartPoint[] {
  const sdc = scenario.sdc;
  const out: ChartPoint[] = [];
  for (let step = Math.max(sdc.firstStep, from); step <= sdc.lastStep; step++) {
    if (sdc.states[step]) out.push({ x: step, y: speedAt(sdc, step) });
  }
  return out;
}

/** Centre-to-centre distance from the ego to the nearest other agent at every step from `from` (m). */
export function nearestDistanceSeries(scenario: Scenario, from = 0): ChartPoint[] {
  const out: ChartPoint[] = [];
  for (let step = from; step < scenario.numSteps; step++) {
    const ego = scenario.sdc.states[step];
    if (!ego) continue;
    let best = Infinity;
    for (const track of scenario.tracks) {
      if (track.isSdc) continue;
      const s = track.states[step];
      if (s) best = Math.min(best, Math.hypot(s.x - ego.x, s.y - ego.y));
    }
    if (Number.isFinite(best)) out.push({ x: step, y: best });
  }
  return out;
}

/** Planned speed of every mode in the scene, against scenario time (scene step + k). */
export function planSpeedSeries(scene: PlanningScene): Map<PlanModeId, ChartPoint[]> {
  const out = new Map<PlanModeId, ChartPoint[]>();
  for (const [mode, plan] of scene.plans) out.set(mode, plan.map((p) => ({ x: scene.step + p.k, y: p.v })));
  return out;
}

/** Linear scale from a data range to a pixel range. */
export type Scale = (v: number) => number;

export function linearScale(d0: number, d1: number, r0: number, r1: number): Scale {
  const span = d1 - d0 || 1;
  return (v: number) => r0 + ((v - d0) / span) * (r1 - r0);
}

/** SVG path through the points. */
export function linePath(points: ChartPoint[], x: Scale, y: Scale): string {
  return points.map((p, i) => `${i ? 'L' : 'M'}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join('');
}

/** A round upper bound for an axis (1, 2, 5 x 10^n), at least `min`. */
export function niceMax(values: number[], min = 1): number {
  const m = Math.max(min, ...values);
  const p = 10 ** Math.floor(Math.log10(m));
  for (const n of [1, 2, 5, 10]) if (n * p >= m) return n * p;
  return 10 * p;
}
