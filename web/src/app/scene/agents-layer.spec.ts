import * as THREE from 'three';

import { Scenario, Track, TrackState } from '../models/scenario.model';
import { AgentsLayer } from './agents-layer';
import { makeCar, poseLowPolyWheels, updateDrive } from './look/vehicle-rig';
import { SceneRenderer } from './scene-renderer';
import { VehicleFactory } from './vehicle-factory';

const state = (x: number, y: number, z: number, heading = 0, height = 1.6): TrackState => ({ x, y, z, heading, length: 4.5, width: 1.9, height });

function track(id: number, type: Track['type'], states: (TrackState | undefined)[], isSdc = false): Track {
  const valid = states.map((s, i) => (s ? i : -1)).filter((i) => i >= 0);
  return { id, type, isSdc, states, firstStep: valid[0], lastStep: valid[valid.length - 1] };
}

describe('updateDrive', () => {
  it('steers by atan(wheelbase * curvature), capped, and adds up the distance driven', () => {
    const s = updateDrive({}, 1 / 10, 5, 0.1, 0.016, 3);
    expect(s.steer).toBeCloseTo(Math.atan(0.3));
    expect(s.dist).toBeCloseTo(0.5);
    updateDrive(s, 10, 5, -0.1, 0.016, 3); // time running backwards
    expect(s.dist).toBeCloseTo(0);
    expect(s.steer).toBeLessThan(0.6); // low-passed towards the 0.6 rad cap
  });

  it('turns the front wheels of the low-poly car and spins all four', () => {
    const car = makeCar(4.5, 1.9, 0);
    poseLowPolyWheels(car, { steer: 0.2, dist: 0.34 });
    const wheels = car.userData['wheels'] as { mesh: THREE.Mesh; front: boolean }[];
    expect(wheels.filter((w) => w.mesh.rotation.y === 0.2).every((w) => w.front)).toBe(true);
    expect(wheels.every((w) => w.mesh.rotation.z === -1)).toBe(true); // 0.34 m / 0.34 m radius
  });
});

describe('AgentsLayer (placeholder models, no WebGL)', () => {
  const renderer = { scene: new THREE.Scene(), focus: new THREE.Group() } as unknown as SceneRenderer;
  const scenario = {
    id: 's',
    numSteps: 3,
    tracks: [
      track(1, 'VEHICLE', [0, 1, 2].map((i) => state(i, 0, 0.8)), true),
      track(2, 'VEHICLE', [state(10, 0, 1.0, 0, 2.0), undefined, state(12, 0, 1.0, 0, 2.0)]),
      track(3, 'PEDESTRIAN', [0, 1, 2].map((i) => state(5, i * 0.1, 0.9, Math.PI / 2, 1.8))),
      track(4, 'CYCLIST', [0, 1, 2].map((i) => state(0, 5 + i * 0.5, 0.8))),
      track(5, 'OTHER', [0, 1, 2].map(() => state(-5, -5, 0.5, 0, 1.0))),
    ],
    map: [],
    lights: [[], [], []],
    scenes: [],
  } as unknown as Scenario;
  scenario.sdc = scenario.tracks[0];

  it('makes one object per track, the ego in the focus group the cameras follow', () => {
    const layer = new AgentsLayer(renderer, new VehicleFactory());
    layer.setScenario(scenario);
    expect(layer.counts()).toMatchObject({ ego: 1, vehicle: 1, cyclist: 1, other: 1, pedestrian: 1, crowd: 0, lowPoly: 2 });
    expect(renderer.focus.children).toHaveLength(1);
    layer.dispose();
  });

  it('stands the agents on the ground (Waymo z is the box centre) and hides them while invalid', () => {
    const layer = new AgentsLayer(renderer, new VehicleFactory());
    layer.setScenario(scenario);
    layer.update(0, 0.016);
    expect(renderer.focus.position.toArray()).toEqual([0, 0, -0]); // z 0.8 - 1.6 / 2
    const objects = renderer.scene.getObjectByName('agents')!.children;
    const truck = objects[0];
    expect(truck.position.y).toBeCloseTo(0); // 1.0 - 2.0 / 2
    layer.update(1, 0.016);
    expect(truck.visible).toBe(false); // state missing at step 1
    expect(renderer.focus.position.x).toBe(1);
    layer.update(2, 0.016);
    expect(truck.visible).toBe(true);
    layer.dispose();
  });

  it('spins the wheels forward with time and back when time runs backwards', () => {
    const layer = new AgentsLayer(renderer, new VehicleFactory());
    layer.setScenario(scenario);
    const ego = renderer.focus.children[0];
    const wheel = () => (ego.userData['wheels'] as { mesh: THREE.Mesh }[])[0].mesh.rotation.z;
    layer.update(0, 0.016);
    layer.update(1, 0.016); // 1 m at 10 m/s
    const forward = wheel();
    expect(forward).toBeLessThan(0);
    layer.update(0, 0.016);
    expect(wheel()).toBeCloseTo(0);
    layer.dispose();
  });
});

describe('AgentsLayer level of detail', () => {
  it('draws vehicles far from the ego as the low-poly car, with the same pose', () => {
    const renderer = { scene: new THREE.Scene(), focus: new THREE.Group() } as unknown as SceneRenderer;
    // A factory whose vehicles are "glTF" (not low-poly), so that they get a far stand-in.
    const factory = new VehicleFactory();
    factory.makeVehicle = () => ({ object: new THREE.Group(), rig: null, wheelbase: 2.6, lowPoly: false });
    const near = track(2, 'VEHICLE', [state(30, 0, 0.8)]);
    const far = track(3, 'VEHICLE', [state(80, 0, 0.8, 1)]);
    const scenario = { id: 'lod', numSteps: 1, tracks: [track(1, 'VEHICLE', [state(0, 0, 0.8)], true), near, far], map: [], lights: [[]], scenes: [] } as unknown as Scenario;
    scenario.sdc = scenario.tracks[0];
    const layer = new AgentsLayer(renderer, factory);
    layer.setScenario(scenario);
    layer.update(0, 0.016);
    const objs = renderer.scene.getObjectByName('agents')!.children; // [near model, near far-stand-in, far model, far stand-in]
    expect(objs.map((o) => o.visible)).toEqual([true, false, false, true]);
    expect(objs[3].position.x).toBe(80);
    expect(objs[3].rotation.y).toBe(1);
    layer.dispose();
  });
});
