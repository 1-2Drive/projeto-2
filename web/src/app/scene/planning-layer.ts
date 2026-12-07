import * as THREE from 'three';

import { PlanPoint, PlanningScene, Point2, PredictionSource, Scenario, Track } from '../models/scenario.model';
import { Layer, MODE_COLORS } from '../models/view.model';
import { toV3 } from './coords';
import { CLEARANCE_RADIUS, EGO_BOX } from './obb';
import { SceneRenderer } from './scene-renderer';
import { poseAt } from './track-pose';
import { VehicleFactory } from './vehicle-factory';

/** Accent colour of the UI: the prototype's route ribbon. */
export const ACCENT = '#22d3ee';
/** Colours of the prediction sources. */
export const SOURCE_COLORS: Record<PredictionSource, string> = {
  ml: MODE_COLORS.ml,
  cv: MODE_COLORS.cv,
};
const PLAN_HALF_WIDTH = 0.7; // the prototype's route ribbon
const PREDICTION_HALF_WIDTH = 0.25;
const PLAN_LIFT = 0.07;
/** Opacity factor of the whole layer while the ego is not following the decision (the IDM drives). */
export const FADE = 0.35;
const PREDICTION_LIFT = 0.05;

/** Height of the road under a point (m). */
export type HeightFn = (x: number, y: number) => number;

/** Ribbon along a polyline (the prototype's updateRibbon), `lift` metres above the road. */
export function ribbonGeometry(pts: Point2[], halfWidth: number, lift: number, height: HeightFn): THREE.BufferGeometry {
  const pos: number[] = [];
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    const l = Math.hypot(b.x - a.x, b.y - a.y);
    if (l < 1e-3) continue;
    const nx = (-(b.y - a.y) / l) * halfWidth;
    const ny = ((b.x - a.x) / l) * halfWidth;
    const ha = height(a.x, a.y) + lift;
    const hb = height(b.x, b.y) + lift;
    const A1 = [a.x + nx, ha, -(a.y + ny)];
    const A2 = [a.x - nx, ha, -(a.y - ny)];
    const B1 = [b.x + nx, hb, -(b.y + ny)];
    const B2 = [b.x - nx, hb, -(b.y - ny)];
    pos.push(...A2, ...B2, ...B1, ...A2, ...B1, ...A1);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  return g;
}

/** Position on a plan at horizon time k (fractional steps), or null outside the plan. */
export function planPointAt(plan: PlanPoint[], k: number): Point2 | null {
  if (!plan.length || k < 0 || k > plan[plan.length - 1].k) return null;
  const i = Math.min(plan.length - 2, Math.floor(k));
  if (i < 0) return { x: plan[0].x, y: plan[0].y };
  const a = plan[i];
  const b = plan[i + 1];
  const f = Math.min(1, Math.max(0, k - a.k));
  return { x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f };
}

/**
 * Heading of the plan at horizon time k: the direction of the segment under k, or of the nearest
 * segment that moves (ahead first, then behind). `fallback` when the whole plan stands still.
 */
export function planHeadingAt(plan: PlanPoint[], k: number, fallback: number): number {
  if (plan.length < 2) return fallback;
  const i = Math.min(plan.length - 2, Math.max(0, Math.floor(k)));
  const heading = (j: number): number | null => {
    const a = plan[j];
    const b = plan[j + 1];
    return Math.hypot(b.x - a.x, b.y - a.y) > 0.05 ? Math.atan2(b.y - a.y, b.x - a.x) : null;
  };
  for (let j = i; j <= plan.length - 2; j++) {
    const h = heading(j);
    if (h !== null) return h;
  }
  for (let j = i - 1; j >= 0; j--) {
    const h = heading(j);
    if (h !== null) return h;
  }
  return fallback;
}

/** The plan of a scene: each live decision has exactly one, made with the prediction it asked for. */
export function scenePlan(scene: PlanningScene): PlanPoint[] | null {
  return scene.plans.values().next().value ?? null;
}

const groundZ = (track: Track | undefined, step: number, fallback: number) => {
  const s = track?.states[step];
  return s ? s.z - s.height / 2 : fallback;
};

/**
 * Predict-to-Plan overlay of the decision being followed:
 * the plan as the prototype's cyan route ribbon, the reference path, the predicted trajectories
 * (each obstacle with the source the planner used for it), a translucent ghost ego driving the
 * plan, its OBB footprint and 3.5 m clearance circle, and rings under the obstacles.
 */
export class PlanningLayer {
  /** Road height under a point, or null when unknown (set by the viewer from the map layer). */
  roadHeight: (x: number, y: number) => number | null = () => null;
  /** Hides the translucent ego on the plan (in the driver seat it would sit around the camera). */
  hideGhostModel = false;

  private readonly root = new THREE.Group();
  private readonly staticGroup = new THREE.Group();
  private readonly ghost = new THREE.Group();
  private ghostModel: THREE.Object3D | null = null;
  private readonly ghostMat = new THREE.MeshStandardMaterial({ color: ACCENT, transparent: true, opacity: 0.35, depthWrite: false, roughness: 0.4 });
  private readonly footprint = new THREE.Group();
  private readonly rings: THREE.Mesh[] = [];
  private readonly ringGeo = new THREE.RingGeometry(1.7, 1.95, 40).rotateX(-Math.PI / 2);
  private readonly ringMat = new THREE.MeshBasicMaterial({ color: ACCENT, transparent: true, opacity: 0.55, depthWrite: false });
  private readonly materials = new Map<string, THREE.MeshBasicMaterial>();

  private key = '';
  private faded = false;
  private egoHeading = 0;
  private egoZ = 0;
  private ringTracks: Track[] = [];

  constructor(
    renderer: SceneRenderer,
    private readonly factory: VehicleFactory,
  ) {
    this.root.name = 'planning';
    this.root.add(this.staticGroup, this.ghost);
    this.ghost.add(this.footprint);
    this.buildFootprint();
    renderer.scene.add(this.root);
    this.refreshGhost();
  }

  /** Uses the Urus for the ghost once it has loaded (the low-poly car until then). */
  refreshGhost(): void {
    if (this.ghostModel) this.ghost.remove(this.ghostModel);
    this.ghostModel = this.factory.makeGhost(this.ghostMat);
    this.ghost.add(this.ghostModel);
  }

  /**
   * Called every frame with the current state; rebuilds the scene's geometry when it changes.
   * `faded`: the ego is not following this decision, so it is drawn faded (not hidden, or it blinks).
   */
  update(scenario: Scenario | null, scene: PlanningScene | null, layers: ReadonlySet<Layer>, t: number, faded = false): void {
    this.setFaded(faded);
    const key = `${scenario?.id}|${scene?.step}|${[...layers].sort().join(',')}`;
    if (key !== this.key) {
      this.key = key;
      this.rebuild(scenario, scene, layers);
    }
    if (!scene || !scenario) {
      this.root.visible = false;
      return;
    }
    this.root.visible = true;

    // Ghost ego on the plan, synchronised with the clock, facing along the plan (the route turns).
    const plan = scenePlan(scene);
    const at = plan ? planPointAt(plan, t - scene.step) : null;
    this.ghost.visible = at !== null && (layers.has('plans') || layers.has('footprint'));
    if (plan && at) {
      toV3(at.x, at.y, this.height(at.x, at.y), this.ghost.position);
      this.ghost.rotation.y = planHeadingAt(plan, t - scene.step, this.egoHeading);
      if (this.ghostModel) this.ghostModel.visible = layers.has('plans') && !this.hideGhostModel;
      this.footprint.visible = layers.has('footprint');
    }

    // Rings under the obstacles of the active scene, at their current positions.
    this.rings.forEach((ring, i) => {
      const pose = poseAt(this.ringTracks[i], t);
      ring.visible = pose !== null;
      if (pose) toV3(pose.x, pose.y, pose.z - pose.height / 2 + 0.03, ring.position);
    });
  }

  private rebuild(scenario: Scenario | null, scene: PlanningScene | null, layers: ReadonlySet<Layer>): void {
    this.clearStatic();
    if (!scene || !scenario) return;

    // scene.step is fractional (the decision is asked for at 60 Hz): the nearest recorded step.
    const step = Math.round(scene.step);
    this.egoHeading = scene.egoHeading ?? scenario.sdc.states[step]?.heading ?? 0;
    this.egoZ = groundZ(scenario.sdc, step, 0);
    const tracks = new Map(scenario.tracks.map((tr) => [tr.id, tr]));

    // Reference path: a thin pale line under the plans.
    if (layers.has('plans') && scene.egoPath.length > 1) {
      this.addRibbon(scene.egoPath, 0.08, PLAN_LIFT - 0.01, '#e6edf3', 0.6, 1);
    }

    // Predicted trajectories of the obstacles: ML, or constant velocity (stopped cars, pedestrians,
    // or the CV mode), as the planner used them.
    if (layers.has('predictions')) {
      for (const bySource of scene.predictions.values()) {
        for (const [source, pts] of bySource) {
          if (pts.length > 1) this.addRibbon(pts, PREDICTION_HALF_WIDTH, PREDICTION_LIFT, SOURCE_COLORS[source], 0.8, 1);
        }
      }
    }

    // The plan: the prototype's cyan route ribbon.
    const plan = scenePlan(scene);
    if (layers.has('plans') && plan && plan.length > 1) this.addRibbon(plan, PLAN_HALF_WIDTH, PLAN_LIFT, ACCENT, 0.7, 2);

    // Rings under the scene's obstacles.
    this.ringTracks = [...scene.predictions.keys()].flatMap((id) => (tracks.has(id) ? [tracks.get(id)!] : []));
    this.ringTracks.forEach(() => {
      const ring = new THREE.Mesh(this.ringGeo, this.ringMat);
      ring.renderOrder = 1;
      this.rings.push(ring);
      this.staticGroup.add(ring);
    });
  }

  /** Road height under a point; the ego's ground height at the scene start away from the lanes. */
  private height(x: number, y: number): number {
    return this.roadHeight(x, y) ?? this.egoZ;
  }

  private addRibbon(pts: Point2[], halfWidth: number, lift: number, color: string, opacity: number, order: number): void {
    const mesh = new THREE.Mesh(ribbonGeometry(pts, halfWidth, lift, (x, y) => this.height(x, y)), this.material(color, opacity));
    mesh.renderOrder = order;
    this.staticGroup.add(mesh);
  }

  private material(color: string, opacity: number): THREE.MeshBasicMaterial {
    const key = `${color}/${opacity}`;
    let m = this.materials.get(key);
    if (!m) {
      m = new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, side: THREE.DoubleSide });
      m.userData['baseOpacity'] = opacity;
      m.opacity = opacity * (this.faded ? FADE : 1);
      this.materials.set(key, m);
    }
    return m;
  }

  /** Every material of the layer at its own opacity, or at FADE of it. */
  private setFaded(faded: boolean): void {
    if (faded === this.faded) return;
    this.faded = faded;
    const all = new Set<THREE.Material>([...this.materials.values(), this.ghostMat, this.ringMat]);
    this.footprint.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) all.add(mesh.material as THREE.Material);
    });
    for (const m of all) {
      m.userData['baseOpacity'] ??= m.opacity;
      m.opacity = m.userData['baseOpacity'] * (faded ? FADE : 1);
    }
  }

  /** Whether the layer is drawn faded (for debugging and tests). */
  get isFaded(): boolean {
    return this.faded;
  }

  /** Ego OBB (4.88 x 2.02 m) outline and the 3.5 m clearance circle, on the ground. */
  private buildFootprint(): void {
    const line = new THREE.MeshBasicMaterial({ color: '#e6edf3', transparent: true, opacity: 0.85, depthWrite: false, side: THREE.DoubleSide });
    const w = 0.07;
    const { length: L, width: W } = EGO_BOX;
    for (const [cx, cz, sx, sz] of [
      [0, W / 2, L, w], [0, -W / 2, L, w], [L / 2, 0, w, W], [-L / 2, 0, w, W],
    ]) {
      const edge = new THREE.Mesh(new THREE.PlaneGeometry(sx, sz).rotateX(-Math.PI / 2), line);
      edge.position.set(cx, 0.08, cz);
      edge.renderOrder = 3;
      this.footprint.add(edge);
    }
    const circle = new THREE.Mesh(
      new THREE.RingGeometry(CLEARANCE_RADIUS - 0.06, CLEARANCE_RADIUS, 64).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: ACCENT, transparent: true, opacity: 0.6, depthWrite: false, side: THREE.DoubleSide }),
    );
    circle.position.y = 0.08;
    circle.renderOrder = 3;
    this.footprint.add(circle);
  }

  private clearStatic(): void {
    for (const o of [...this.staticGroup.children]) {
      o.removeFromParent();
      if ((o as THREE.Mesh).geometry !== this.ringGeo) (o as THREE.Mesh).geometry?.dispose();
    }
    this.rings.length = 0;
    this.ringTracks = [];
  }

  dispose(): void {
    this.clearStatic();
    this.root.removeFromParent();
    this.footprint.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) {
        mesh.geometry.dispose();
        (mesh.material as THREE.Material).dispose();
      }
    });
    for (const m of this.materials.values()) m.dispose();
    this.ghostMat.dispose();
    this.ringGeo.dispose();
    this.ringMat.dispose();
  }
}
