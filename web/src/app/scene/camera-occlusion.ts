import * as THREE from 'three';

/** How far in front of the first wall the camera stops (m), and the closest it comes to the target. */
export const WALL_MARGIN = 1.0;
export const MIN_EYE_DISTANCE = 4;

const ray = new THREE.Ray();
const hit = new THREE.Vector3();

/**
 * Distance from `target` towards `eye` the camera can be without a box (a building) between them:
 * the full distance when the view is clear, otherwise just in front of the first box hit (but at
 * least MIN_EYE_DISTANCE). Boxes that contain the target do not count.
 */
export function clearEyeDistance(target: THREE.Vector3, eye: THREE.Vector3, boxes: readonly THREE.Box3[]): number {
  const full = target.distanceTo(eye);
  if (full < 1e-6 || boxes.length === 0) return full;
  ray.origin.copy(target);
  ray.direction.subVectors(eye, target).divideScalar(full);
  let nearest = full;
  for (const box of boxes) {
    if (box.containsPoint(target)) continue;
    if (ray.intersectBox(box, hit)) nearest = Math.min(nearest, target.distanceTo(hit));
  }
  return nearest >= full ? full : Math.min(full, Math.max(MIN_EYE_DISTANCE, nearest - WALL_MARGIN));
}

/** Building boxes in Waymo coordinates ({ x, y, hx, hy, top } from architecture.js) as three.js boxes (y up). */
export function buildingBoxes(tops: readonly { x: number; y: number; hx: number; hy: number; top: number }[]): THREE.Box3[] {
  return tops.map(
    (b) => new THREE.Box3(new THREE.Vector3(b.x - b.hx, 0, -(b.y + b.hy)), new THREE.Vector3(b.x + b.hx, b.top, -(b.y - b.hy))),
  );
}
