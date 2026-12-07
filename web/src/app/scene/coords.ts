import * as THREE from 'three';

/**
 * Waymo (x east, y north, z up) to Three.js (y up): (x, y, z) -> (x, z, -y).
 * A heading h (counter-clockwise from +x) becomes rotation.y = h. Same as toV3 in the prototype.
 */
export function toV3(x: number, y: number, z = 0, target = new THREE.Vector3()): THREE.Vector3 {
  return target.set(x, z, -y);
}

/** Interpolates between two angles along the shorter way round. */
export function lerpAngle(a: number, b: number, t: number): number {
  return a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * t;
}

export const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
