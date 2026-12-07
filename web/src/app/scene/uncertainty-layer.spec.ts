import * as THREE from 'three';

import { ObstacleUncertainty, PlanningScene } from '../models/scenario.model';
import { SceneRenderer } from './scene-renderer';
import { UncertaintyLayer, coneEllipses, insideEllipse } from './uncertainty-layer';

// An obstacle at (10, 5) heading north (+y): forward is +y, left is -x.
const u: ObstacleUncertainty = {
  heading: Math.PI / 2,
  byHorizon: new Map([
    [1, { fwd: [8, 12], lat: [-0.5, 0.5] }],
    [3, { fwd: [20, 40], lat: [-2, 1] }],
  ]),
};
const origin = { x: 10, y: 5 };

describe('ML uncertainty cone', () => {
  const cone = coneEllipses(origin, u);

  it('grows from a point to the 1 s ellipse, then to the 3 s one', () => {
    expect(cone).toHaveLength(31);
    expect(cone[0]).toMatchObject({ cx: 10, cy: 5, a: 0, b: 0 });
    // 1 s: centre 10 m ahead (north), semi-axes 2 m forward and 0.5 m across
    expect(cone[10].cx).toBeCloseTo(10);
    expect(cone[10].cy).toBeCloseTo(15);
    expect([cone[10].a, cone[10].b]).toEqual([2, 0.5]);
    // 3 s: centre 30 m ahead and 0.5 m to the right (lateral midpoint -0.5, left is -x so right is +x)
    expect(cone[30].cx).toBeCloseTo(10.5);
    expect(cone[30].cy).toBeCloseTo(35);
    expect([cone[30].a, cone[30].b]).toEqual([10, 1.5]);
    expect(cone[20].a).toBeCloseTo(6); // half-way between 1 and 3 s
    for (let k = 1; k <= 30; k++) expect(cone[k].a).toBeGreaterThanOrEqual(cone[k - 1].a);
  });

  it('contains the predicted positions near its axis and not those far off', () => {
    expect(insideEllipse(cone[10], { x: 10, y: 16.5 })).toBe(true);
    expect(insideEllipse(cone[10], { x: 10.8, y: 15 })).toBe(false); // 0.8 m across > 0.5 m
    expect(insideEllipse(cone[30], { x: 11.5, y: 35 })).toBe(true);
  });

  it('is shown for the obstacles the decision predicted with ML, with its layer on', () => {
    const renderer = { scene: new THREE.Scene() } as unknown as SceneRenderer;
    const layer = new UncertaintyLayer(renderer);
    const scene = {
      step: 10,
      predictions: new Map([[3, new Map([['ml', [origin]]])]]),
      uncertainty: new Map([[3, u]]),
    } as unknown as PlanningScene;
    const all = new Set(['uncertainty'] as const);
    const group = renderer.scene.getObjectByName('uncertainty')!;
    layer.update(scene, all);
    expect(group.visible).toBe(true);
    expect(layer.coneCount).toBe(1);
    // A CV decision has no intervals: no cone.
    layer.update({ ...scene, step: 15, uncertainty: new Map() } as PlanningScene, all);
    expect(layer.coneCount).toBe(0);
    layer.update(scene, new Set());
    expect(group.visible).toBe(false);
    layer.dispose();
  });
});
