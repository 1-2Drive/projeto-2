import * as THREE from 'three';

import { PlanPoint, PlanningScene, Point2, PredictionSource, Scenario, Track, TrackState } from '../models/scenario.model';
import { PlanModeId } from '../models/view.model';
import { FADE, PlanningLayer, planHeadingAt, planPointAt, ribbonGeometry } from './planning-layer';
import { SceneRenderer } from './scene-renderer';
import { VehicleFactory } from './vehicle-factory';

describe('planning helpers', () => {
  it('lays ribbons on the road height', () => {
    const g = ribbonGeometry([{ x: 0, y: 0 }, { x: 10, y: 0 }], 0.7, 0.07, (x) => x / 10); // road rising 1 m
    const pos = g.attributes['position'];
    expect(pos.count).toBe(6);
    const heights = Array.from({ length: pos.count }, (_, i) => +pos.getY(i).toFixed(2));
    expect(new Set(heights)).toEqual(new Set([0.07, 1.07]));
    const widths = Array.from({ length: pos.count }, (_, i) => Math.abs(pos.getZ(i)));
    expect(Math.max(...widths)).toBeCloseTo(0.7);
  });

  it('interpolates the ghost on the plan and is null outside it', () => {
    const plan: PlanPoint[] = [0, 1, 2].map((k) => ({ k, s: 2 * k, d: 0, v: 20, a: 0, x: 2 * k, y: k === 2 ? 1 : 0 }));
    expect(planPointAt(plan, 0.5)).toEqual({ x: 1, y: 0 });
    expect(planPointAt(plan, 1.5)).toEqual({ x: 3, y: 0.5 });
    expect(planPointAt(plan, 2)).toEqual({ x: 4, y: 1 });
    expect(planPointAt(plan, -0.1)).toBeNull();
    expect(planPointAt(plan, 2.1)).toBeNull();
  });

  it('heads along the plan, and keeps the last moving direction where the plan stands still', () => {
    // North for two steps, then a left turn to the west, then stopped.
    const pts = [[0, 0], [0, 1], [0, 2], [-1, 2], [-1, 2]];
    const plan: PlanPoint[] = pts.map(([x, y], k) => ({ k, s: k, d: 0, v: 10, a: 0, x, y }));
    expect(planHeadingAt(plan, 0.5, 0)).toBeCloseTo(Math.PI / 2);
    expect(planHeadingAt(plan, 2.5, 0)).toBeCloseTo(Math.PI);
    expect(planHeadingAt(plan, 3.5, 0)).toBeCloseTo(Math.PI); // stopped: the way it came
    const still = pts.map((_, k) => ({ k, s: 0, d: 0, v: 0, a: 0, x: 3, y: 3 }));
    expect(planHeadingAt(still, 1, 0.7)).toBe(0.7); // never moves: the ego's heading
  });
});

describe('PlanningLayer (no WebGL)', () => {
  const st = (x: number, heading = 0): TrackState => ({ x, y: 0, z: 0.8, heading, length: 4.5, width: 1.9, height: 1.6 });
  const track = (id: number, isSdc: boolean, xs: number[]): Track => ({
    id, type: 'VEHICLE', isSdc, states: xs.map((x) => st(x)), firstStep: 0, lastStep: xs.length - 1,
  });
  const plan: PlanPoint[] = Array.from({ length: 31 }, (_, k) => ({ k, s: k, d: 0, v: 10, a: 0, x: k, y: k > 10 ? 1 : 0 }));
  const parked = Array.from({ length: 31 }, () => ({ x: 25, y: 0 }));
  const walking = Array.from({ length: 31 }, (_, k) => ({ x: 10, y: 5 + k / 10 }));
  const scene: PlanningScene = {
    step: 0,
    egoPath: [{ x: 0, y: 0 }, { x: 60, y: 0 }],
    // as the planner used them: ML for the moving car, constant velocity for the pedestrian
    predictions: new Map<number, Map<PredictionSource, Point2[]>>([[7, new Map([['ml', parked]])], [8, new Map([['cv', walking]])]]),
    uncertainty: new Map(),
    plans: new Map<PlanModeId, PlanPoint[]>([['ml', plan]]),
    summary: new Map(),
  };
  const scenario = {
    id: 's',
    numSteps: 31,
    tracks: [track(1, true, Array.from({ length: 31 }, (_, k) => k)), track(7, false, Array(31).fill(25)), track(8, false, Array(31).fill(10))],
    lights: [],
    scenes: [scene],
  } as unknown as Scenario;
  scenario.sdc = scenario.tracks[0];
  const layers = new Set(['plans', 'predictions', 'footprint'] as const);

  function make() {
    const renderer = { scene: new THREE.Scene() } as unknown as SceneRenderer;
    const layer = new PlanningLayer(renderer, new VehicleFactory());
    const root = renderer.scene.getObjectByName('planning')!;
    const ribbons = (order: number) => root.children[0].children.filter((o) => o.renderOrder === order && !(o as THREE.Mesh).geometry.type.startsWith('Ring')).length;
    return { layer, root, ribbons, ghost: (layer as unknown as { ghost: THREE.Group }).ghost };
  }

  it('drives the ghost along the plan of the decision, facing along it, until the plan ends', () => {
    const { layer, ghost } = make();
    layer.update(scenario, scene, layers, 15);
    expect(ghost.visible).toBe(true);
    expect([ghost.position.x, -ghost.position.z]).toEqual([15, 1]);
    expect(ghost.rotation.y).toBeCloseTo(0); // east, along the plan
    layer.update(scenario, scene, layers, 10.5);
    expect(ghost.rotation.y).toBeCloseTo(Math.atan2(1, 1)); // the step from y = 0 to y = 1
    layer.update(scenario, scene, layers, 31);
    expect(ghost.visible).toBe(false); // past the 3 s plan
    layer.dispose();
  });

  it('turns the ghost with a plan that heads north, at a fractional decision step', () => {
    // The live sandbox asks for decisions at 60 Hz: scene.step is not an integer.
    const north: PlanPoint[] = Array.from({ length: 31 }, (_, k) => ({ k, s: k, d: 0, v: 10, a: 0, x: 0, y: k }));
    const s2: PlanningScene = { ...scene, step: 5.166666666666666, egoHeading: Math.PI / 2, plans: new Map([['cv', north]]) };
    const { layer, ghost } = make();
    layer.update(scenario, s2, layers, 10);
    expect(ghost.visible).toBe(true); // a CV decision is drawn too, whichever button is on
    expect(ghost.rotation.y).toBeCloseTo(Math.PI / 2);
    layer.dispose();
  });

  it('fades the decision while the ego is not following it, instead of hiding it (no blinking)', () => {
    const { layer, root } = make();
    const planOpacity = () => (root.children[0].children.find((o) => o.renderOrder === 2) as THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>).material.opacity;
    layer.update(scenario, scene, layers, 5);
    expect(planOpacity()).toBeCloseTo(0.7);
    layer.update(scenario, scene, layers, 5, true); // the IDM drives
    expect(root.visible).toBe(true);
    expect(layer.isFaded).toBe(true);
    expect(planOpacity()).toBeCloseTo(0.7 * FADE);
    layer.update(scenario, scene, layers, 5, false);
    expect(planOpacity()).toBeCloseTo(0.7);
    layer.dispose();
  });

  it('draws the plan, the reference path and every prediction with the source it had', () => {
    const { layer, root, ribbons } = make();
    layer.update(scenario, scene, layers, 5);
    expect(ribbons(2)).toBe(1); // the plan
    expect(ribbons(1)).toBe(3); // the reference path and the two predictions
    layer.update(scenario, scene, new Set(['footprint'] as const), 5);
    expect(ribbons(2) + ribbons(1)).toBe(0);
    layer.update(scenario, null, layers, 5);
    expect(root.visible).toBe(false);
    layer.dispose();
  });
});
