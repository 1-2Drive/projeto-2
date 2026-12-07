import * as THREE from 'three';

import { SUN_DIR } from './sky';

// Lights of the prototype: the environment map does most of the fill; a weak hemisphere light helps
// rough, dark materials; the sun casts the shadows and follows the ego so its shadow camera
// (140 x 140 m) always covers what is around it.

export interface SceneLights {
  hemi: THREE.HemisphereLight;
  sun: THREE.DirectionalLight;
}

export function createLights(scene: THREE.Scene): SceneLights {
  const hemi = new THREE.HemisphereLight('#dce6f5', '#6b6152', 0.3);
  const sun = new THREE.DirectionalLight('#ffefd6', 3.3);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -70, right: 70, top: 70, bottom: -70, near: 1, far: 800 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.bias = -0.00016;
  scene.add(hemi, sun, sun.target);
  return { hemi, sun };
}

/** Keeps the sun 400 m out along SUN_DIR from `target`, aimed at it. */
export function followWithSun(sun: THREE.DirectionalLight, target: THREE.Vector3): void {
  sun.position.copy(target).addScaledVector(SUN_DIR, 400);
  sun.target.position.copy(target);
}
