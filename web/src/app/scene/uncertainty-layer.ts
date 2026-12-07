import * as THREE from 'three';

import { ObstacleUncertainty, PlanningScene, Point2 } from '../models/scenario.model';
import { Layer, MODE_COLORS } from '../models/view.model';
import { toV3 } from './coords';
import { FADE } from './planning-layer';
import { SceneRenderer } from './scene-renderer';

/** Horizon steps of the cone (0 to 3 s at 10 Hz). */
const STEPS = 30;
const SEGMENTS = 28;
const LIFT = 0.04; // under the prediction ribbons (0.05)
const FILL_OPACITY = 0.22;
const OUTLINE_OPACITY = 0.9;

export interface ConeEllipse {
  /** Centre in map coordinates. */
  cx: number;
  cy: number;
  /** Semi-axes: along the obstacle's heading and across it (m). */
  a: number;
  b: number;
  heading: number;
}

/** Ellipse of one horizon (1 or 3 s): centre half-way between the bounds, rotated by the heading. */
function horizonEllipse(origin: Point2, heading: number, fwd: [number, number], lat: [number, number]): ConeEllipse {
  const f = (fwd[0] + fwd[1]) / 2;
  const l = (lat[0] + lat[1]) / 2;
  const c = Math.cos(heading);
  const s = Math.sin(heading);
  return {
    cx: origin.x + c * f - s * l,
    cy: origin.y + s * f + c * l,
    a: (fwd[1] - fwd[0]) / 2,
    b: (lat[1] - lat[0]) / 2,
    heading,
  };
}

/**
 * The cone of one obstacle as ellipses at every horizon step k = 0..30: from a point at k = 0
 * growing to the 1 s ellipse, then interpolated to the 3 s one (README_UI_3D.md, B3).
 */
export function coneEllipses(origin: Point2, u: ObstacleUncertainty): ConeEllipse[] {
  const b1 = u.byHorizon.get(1);
  const b3 = u.byHorizon.get(3);
  if (!b1 || !b3) return [];
  const e1 = horizonEllipse(origin, u.heading, b1.fwd, b1.lat);
  const e3 = horizonEllipse(origin, u.heading, b3.fwd, b3.lat);
  const lerp = (p: number, q: number, t: number) => p + (q - p) * t;
  const out: ConeEllipse[] = [];
  for (let k = 0; k <= STEPS; k++) {
    if (k <= 10) {
      const f = k / 10;
      out.push({ cx: lerp(origin.x, e1.cx, f), cy: lerp(origin.y, e1.cy, f), a: e1.a * f, b: e1.b * f, heading: u.heading });
    } else {
      const g = (k - 10) / 20;
      out.push({ cx: lerp(e1.cx, e3.cx, g), cy: lerp(e1.cy, e3.cy, g), a: lerp(e1.a, e3.a, g), b: lerp(e1.b, e3.b, g), heading: u.heading });
    }
  }
  return out;
}

/** Whether a point lies inside an ellipse. */
export function insideEllipse(e: ConeEllipse, p: Point2): boolean {
  const c = Math.cos(e.heading);
  const s = Math.sin(e.heading);
  const dx = p.x - e.cx;
  const dy = p.y - e.cy;
  const u = c * dx + s * dy;
  const v = -s * dx + c * dy;
  if (e.a <= 1e-6 || e.b <= 1e-6) return Math.hypot(u, v) < 1e-6;
  return (u / e.a) ** 2 + (v / e.b) ** 2 <= 1 + 1e-9;
}

function ellipsePoint(e: ConeEllipse, theta: number): Point2 {
  const c = Math.cos(e.heading);
  const s = Math.sin(e.heading);
  const u = e.a * Math.cos(theta);
  const v = e.b * Math.sin(theta);
  return { x: e.cx + c * u - s * v, y: e.cy + s * u + c * v };
}

/**
 * Uncertainty cone of the ML model (uncertainty-layer of README_UI_3D.md, B3), for the obstacles the
 * decision predicted with ML (a CV decision has none):
 * a translucent band swept by the ellipses from 0 to 3 s, with outlines at 1 and 3 s.
 */
export class UncertaintyLayer {
  /** Road height under a point, or null when unknown (set by the viewer from the map layer). */
  roadHeight: (x: number, y: number) => number | null = () => null;

  private readonly group = new THREE.Group();
  // Every ellipse of an obstacle sits at the same height; with depth writes and a strict depth test,
  // overlapping ellipses are drawn once, so the band does not darken where they overlap.
  private readonly fill = new THREE.MeshBasicMaterial({
    color: MODE_COLORS.ml,
    transparent: true,
    opacity: FILL_OPACITY,
    depthFunc: THREE.LessDepth,
    side: THREE.DoubleSide,
  });
  private readonly outline = new THREE.LineBasicMaterial({ color: MODE_COLORS.ml, transparent: true, opacity: OUTLINE_OPACITY });
  private key = '';

  constructor(renderer: SceneRenderer) {
    this.group.name = 'uncertainty';
    renderer.scene.add(this.group);
  }

  /** `faded`: the ego is not following this decision (drawn at FADE of the opacity, as the plan). */
  update(scene: PlanningScene | null, layers: ReadonlySet<Layer>, faded = false): void {
    this.fill.opacity = FILL_OPACITY * (faded ? FADE : 1);
    this.outline.opacity = OUTLINE_OPACITY * (faded ? FADE : 1);
    const visible = !!scene && layers.has('uncertainty');
    const key = visible ? `${scene!.step}|${scene!.uncertainty.size}|${[...scene!.uncertainty.keys()].join(',')}` : '';
    this.group.visible = visible;
    if (!visible || key === this.key) return;
    this.key = key;
    this.clear();

    for (const [trackId, u] of scene!.uncertainty) {
      const origin = scene!.predictions.get(trackId)?.get('ml')?.[0];
      if (!origin) continue;
      const ellipses = coneEllipses(origin, u);
      if (!ellipses.length) continue;
      const h = (this.roadHeight(origin.x, origin.y) ?? 0) + LIFT;

      const pos: number[] = [];
      for (const e of ellipses.slice(1)) {
        const centre = toV3(e.cx, e.cy, h);
        for (let i = 0; i < SEGMENTS; i++) {
          const p = ellipsePoint(e, (i / SEGMENTS) * Math.PI * 2);
          const q = ellipsePoint(e, ((i + 1) / SEGMENTS) * Math.PI * 2);
          pos.push(centre.x, centre.y, centre.z, p.x, h, -p.y, q.x, h, -q.y);
        }
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      const band = new THREE.Mesh(geo, this.fill);
      band.renderOrder = 0;
      this.group.add(band);

      for (const k of [10, 30]) {
        const e = ellipses[k];
        const pts = Array.from({ length: SEGMENTS + 1 }, (_, i) => {
          const p = ellipsePoint(e, (i / SEGMENTS) * Math.PI * 2);
          return new THREE.Vector3(p.x, h + 0.005, -p.y);
        });
        this.group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), this.outline));
      }
    }
  }

  /** Number of obstacles with a cone (for debugging and tests). */
  get coneCount(): number {
    return this.group.children.filter((o) => (o as THREE.Mesh).isMesh).length;
  }

  private clear(): void {
    for (const o of [...this.group.children]) {
      o.removeFromParent();
      (o as THREE.Mesh).geometry?.dispose();
    }
  }

  dispose(): void {
    this.clear();
    this.group.removeFromParent();
    this.fill.dispose();
    this.outline.dispose();
  }
}
