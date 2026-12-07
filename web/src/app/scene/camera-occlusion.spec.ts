import * as THREE from 'three';

import { MIN_EYE_DISTANCE, WALL_MARGIN, buildingBoxes, clearEyeDistance } from './camera-occlusion';

describe('clearEyeDistance', () => {
  const target = new THREE.Vector3(0, 0, 0);
  const eye = new THREE.Vector3(30, 10, 0);
  // A 20 m tall building 15 to 20 m east of the target (three.js x = Waymo x).
  const wall = new THREE.Box3(new THREE.Vector3(15, 0, -10), new THREE.Vector3(20, 20, 10));

  it('keeps the distance when nothing is in the way', () => {
    expect(clearEyeDistance(target, eye, [])).toBeCloseTo(eye.length());
    expect(clearEyeDistance(target, new THREE.Vector3(-30, 10, 0), [wall])).toBeCloseTo(Math.hypot(30, 10));
  });

  it('stops in front of the first building between the target and the eye', () => {
    const hitAt = 15 / Math.cos(Math.atan2(10, 30)); // where the line of sight enters the wall
    expect(clearEyeDistance(target, eye, [wall])).toBeCloseTo(hitAt - WALL_MARGIN);
  });

  it('never comes closer than the minimum, and ignores a box around the target', () => {
    const close = new THREE.Box3(new THREE.Vector3(1, 0, -5), new THREE.Vector3(3, 20, 5));
    expect(clearEyeDistance(target, eye, [close])).toBe(MIN_EYE_DISTANCE);
    const around = new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1));
    expect(clearEyeDistance(target, eye, [around])).toBeCloseTo(eye.length());
  });

  it('turns the building tops of architecture.js (Waymo axes) into three.js boxes', () => {
    const [box] = buildingBoxes([{ x: 10, y: 20, hx: 5, hy: 4, top: 30 }]);
    expect(box.min.toArray()).toEqual([5, 0, -24]);
    expect(box.max.toArray()).toEqual([15, 30, -16]);
  });
});
