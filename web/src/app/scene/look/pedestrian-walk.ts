import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

// Pedestrians of the prototype (public/demo/main.js), with the Man In Suit model. It has no
// skeleton, so the walk is done in the vertex shader: legs swing about the hips and arms about the
// shoulders, each arm against its leg, driven by a per-person stride phase. Its parts are plain
// colours, so they merge into one vertex-coloured mesh and the whole crowd is one InstancedMesh.

export const PERSON_HEIGHT = 1.78; // m
/** Rest pose in the model frame (metres, feet at y = 0, facing +z); the arms hang outside |x| = armX. */
export const WALK = { hipY: 0.92, armX: 0.185, shoulderX: 0.22, shoulderY: 1.42, leg: 0.42, arm: 0.32, stride: 1.4 };
export const SUIT_TONES = ['#0d1018', '#1c2333', '#2a2c31', '#3b4049', '#2e2924', '#1e2a23'];

const glf = (v: number) => v.toFixed(3); // GLSL float literal
const WALK_GLSL = `
attribute vec2 aWalk; // stride phase (rad), swing amount (0-1)
attribute float aSuit; // 1 on the suit fabric
attribute vec3 aSuitColor;
mat3 walkRotX(float a) {
  float c = cos(a);
  float s = sin(a);
  return mat3(1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c);
}
// Rotation, and its pivot, of the limb holding rest-pose point p. Positive angles swing backwards.
mat3 walkLimb(vec3 p, out vec3 pivot) {
  float side = p.x >= 0.0 ? 1.0 : -1.0;
  float swing = sin(aWalk.x) * aWalk.y;
  if (abs(p.x) > ${glf(WALK.armX)}) {
    pivot = vec3(side * ${glf(WALK.shoulderX)}, ${glf(WALK.shoulderY)}, 0.0);
    return walkRotX(-side * ${glf(WALK.arm)} * swing * smoothstep(${glf(WALK.shoulderY + 0.06)}, ${glf(WALK.shoulderY - 0.06)}, p.y));
  }
  pivot = vec3(0.0, ${glf(WALK.hipY)}, 0.02);
  return walkRotX(side * ${glf(WALK.leg)} * swing * smoothstep(${glf(WALK.hipY)}, ${glf(WALK.hipY - 0.12)}, p.y));
}
`;

/** Adds the walk to a material's vertex shader (and the suit colour to its vertex colours). */
export function addWalk<T extends THREE.Material>(material: T): T {
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\n${WALK_GLSL}`)
      .replace('#include <beginnormal_vertex>', '#include <beginnormal_vertex>\n{ vec3 pv; objectNormal = walkLimb(position, pv) * objectNormal; }')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\n{ vec3 pv; mat3 r = walkLimb(position, pv); transformed = pv + r * (position - pv); }')
      .replace('#include <color_vertex>', '#include <color_vertex>\n#ifdef USE_COLOR\nvColor.rgb = mix(vColor.rgb, aSuitColor, aSuit);\n#endif');
  };
  return material;
}

/** Vertical drop of the body when the straight legs swing (keeps the feet on the ground). */
export function walkDrop(phase: number): number {
  return WALK.hipY * (1 - Math.cos(WALK.leg * Math.sin(phase)));
}

/**
 * Loads the Man In Suit model as one geometry: parts merged with their colours as vertex colours,
 * an aSuit attribute on the suit fabric, feet at y = 0, scaled to PERSON_HEIGHT, facing +z.
 */
export function loadPersonGeometry(url: string, onProgress: (fraction: number | null) => void): Promise<THREE.BufferGeometry> {
  return new Promise((resolve, reject) => {
    new GLTFLoader().load(
      url,
      (gltf) => {
        gltf.scene.updateMatrixWorld(true);
        const parts: THREE.BufferGeometry[] = [];
        gltf.scene.traverse((o) => {
          const mesh = o as THREE.Mesh;
          if (!mesh.isMesh || /floor/i.test(o.name)) return; // the model ships with a floor disc
          let g = mesh.geometry.clone().applyMatrix4(o.matrixWorld);
          if (g.index) g = g.toNonIndexed();
          if (!g.attributes['normal']) g.computeVertexNormals();
          const n = g.attributes['position'].count;
          const part = new THREE.BufferGeometry();
          part.setAttribute('position', g.attributes['position']);
          part.setAttribute('normal', g.attributes['normal']);
          const material = mesh.material as THREE.MeshStandardMaterial;
          const { r, g: gr, b } = material.color;
          part.setAttribute('color', new THREE.Float32BufferAttribute(new Float32Array(n * 3).map((_, i) => [r, gr, b][i % 3]), 3));
          part.setAttribute('aSuit', new THREE.Float32BufferAttribute(new Float32Array(n).fill(material.name === 'suit' ? 1 : 0), 1));
          parts.push(part);
        });
        const geo = mergeGeometries(parts);
        geo.computeBoundingBox();
        const bb = geo.boundingBox!;
        const s = PERSON_HEIGHT / (bb.max.y - bb.min.y);
        geo.translate(-(bb.min.x + bb.max.x) / 2, -bb.min.y, 0).scale(s, s, s);
        resolve(geo);
      },
      (xhr) => onProgress(xhr.total ? xhr.loaded / xhr.total : null),
      reject,
    );
  });
}
