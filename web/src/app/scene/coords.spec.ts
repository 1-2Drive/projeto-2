import * as THREE from 'three';

import { lerpAngle, toV3 } from './coords';

describe('coordinates', () => {
  it('maps Waymo (x east, y north, z up) to Three.js (x, z, -y)', () => {
    expect(toV3(3, 4, 1).toArray()).toEqual([3, 1, -4]);
    expect(toV3(3, 4).toArray()).toEqual([3, 0, -4]);
  });

  it('turns a heading into rotation.y so that the model faces the heading', () => {
    // A model faces +x in its own frame; heading 90 degrees means facing north (+y in Waymo).
    const obj = new THREE.Object3D();
    obj.rotation.y = Math.PI / 2;
    obj.updateMatrixWorld();
    const forward = new THREE.Vector3(1, 0, 0).applyQuaternion(obj.quaternion);
    const north = toV3(0, 1);
    expect(forward.distanceTo(north)).toBeLessThan(1e-9);
  });

  it('interpolates angles the short way round', () => {
    expect(lerpAngle(0.1, -0.1, 0.5)).toBeCloseTo(0);
    expect(lerpAngle(Math.PI - 0.1, -Math.PI + 0.1, 0.5)).toBeCloseTo(Math.PI);
    expect(lerpAngle(1, 2, 0)).toBe(1);
    expect(lerpAngle(1, 2, 1)).toBeCloseTo(2);
  });
});
