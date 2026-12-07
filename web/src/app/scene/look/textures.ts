import * as THREE from 'three';

import { mulberry32 } from './random';

// Procedural textures and materials of the prototype (public/demo/main.js), with the same seeds,
// sizes and colours, so the road and the sidewalks look the same.

/** Sidewalk surface height (m). */
export const PAVE_TOP = 0.15;
/** Metres covered by one repeat of the paving texture: 4 x 4 flags of 1.5 m. */
export const PAVE_TILE = 6;
/** Granite kerb width and height (1 cm proud of the paving). */
export const KERB_W = 0.3;
export const KERB_TOP = 0.16;
/** Metres covered by one repeat of the asphalt texture. */
export const ASPHALT_TILE = 8;
/** Lane width of the prototype's roads (m). */
export const LANE_W = 3.6;
/** Ground colour around the roads. */
export const GROUND_COLOR = '#757a6b';

export const stdMat = (color: THREE.ColorRepresentation, extra: THREE.MeshStandardMaterialParameters = {}) =>
  new THREE.MeshStandardMaterial({ color, roughness: 0.9, metalness: 0, ...extra });

/** UVs from world position, projected along each face's normal (`size` metres per repeat). For axis-aligned boxes. */
export function worldBoxUV(g: THREE.BufferGeometry, size: number): THREE.BufferGeometry {
  const p = g.attributes['position'];
  const n = g.attributes['normal'];
  const uv = g.attributes['uv'];
  for (let i = 0; i < p.count; i++) {
    const ax = Math.abs(n.getX(i));
    const ay = Math.abs(n.getY(i));
    const az = Math.abs(n.getZ(i));
    const [u, v] =
      ay >= ax && ay >= az ? [p.getX(i), p.getZ(i)] : ax >= az ? [p.getZ(i), p.getY(i)] : [p.getX(i), p.getY(i)];
    uv.setXY(i, u / size, v / size);
  }
  return g;
}

export function canvasTexture(
  renderer: THREE.WebGLRenderer,
  width: number,
  height: number,
  pixels: Uint8ClampedArray,
  colorSpace: THREE.ColorSpace,
): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(width, height);
  img.data.set(pixels);
  ctx.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = colorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return t;
}

/**
 * Concrete sidewalk flags: a tone per flag, aggregate speckle, stains, chewing-gum spots and the odd
 * crack, with scored joints. A height field becomes the normal map, so joints and cracks read as
 * grooves. Tiles seamlessly. Plus a speckled granite for the kerbs.
 */
export function sidewalkTextures(renderer: THREE.WebGLRenderer) {
  const N = 1024;
  const FLAGS = 4;
  const P = N / FLAGS;
  const rand = mulberry32(21);
  const grey = new Float32Array(N * N);
  const hgt = new Float32Array(N * N);
  const flags = Array.from({ length: FLAGS * FLAGS }, () => ({ g: 172 + rand() * 28, lift: rand() * 0.12 }));
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = y * N + x;
      const fl = flags[Math.floor(y / P) * FLAGS + Math.floor(x / P)];
      let g = fl.g + (rand() - 0.5) * 16;
      const r = rand();
      if (r < 0.025) g -= 35 + rand() * 30; // dark aggregate
      else if (r < 0.04) g += 22;
      let h = 1 + fl.lift + (rand() - 0.5) * 0.04;
      const j = Math.min(x % P, P - (x % P), y % P, P - (y % P)); // px to the nearest joint
      if (j < 2) {
        g *= 0.5;
        h = 0;
      } else if (j < 5) {
        const t = (j - 2) / 3;
        g *= 0.82 + 0.18 * t;
        h *= t;
      }
      grey[i] = g;
      hgt[i] = h;
    }
  }
  const wrap = (v: number) => ((v % N) + N) % N;
  const blot = (cx: number, cy: number, radius: number, fn: (i: number, d: number) => void) => {
    for (let dy = -radius; dy <= radius; dy++) {
      for (let dx = -radius; dx <= radius; dx++) {
        const d = Math.hypot(dx, dy) / radius;
        if (d <= 1) fn(wrap(cy + dy) * N + wrap(cx + dx), d);
      }
    }
  };
  for (let k = 0; k < 14; k++) {
    const strength = 0.05 + rand() * 0.1;
    blot(Math.floor(rand() * N), Math.floor(rand() * N), Math.floor(25 + rand() * 85), (i, d) => (grey[i] *= 1 - strength * (1 - d * d)));
  }
  for (let k = 0; k < 45; k++) {
    const shade = 70 + rand() * 40;
    blot(Math.floor(rand() * N), Math.floor(rand() * N), Math.floor(2 + rand() * 3), (i, d) => (grey[i] = d < 0.8 ? shade : (grey[i] + shade) / 2));
  }
  for (let k = 0; k < 4; k++) {
    let x = rand() * N;
    let y = rand() * N;
    let a = rand() * Math.PI * 2;
    for (let step = 0, n = 80 + rand() * 160; step < n; step++) {
      a += (rand() - 0.5) * 0.6;
      x += Math.cos(a) * 1.5;
      y += Math.sin(a) * 1.5;
      for (const [ox, oy] of [[0, 0], [1, 0]]) {
        const i = wrap(Math.round(y) + oy) * N + wrap(Math.round(x) + ox);
        grey[i] *= 0.6;
        hgt[i] -= 0.5;
      }
    }
  }
  const color = new Uint8ClampedArray(N * N * 4);
  const normal = new Uint8ClampedArray(N * N * 4);
  const S = 3; // normal-map strength
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = y * N + x;
      color.set([grey[i] * 1.02, grey[i], grey[i] * 0.95, 255], i * 4);
      const dx = (hgt[y * N + wrap(x + 1)] - hgt[y * N + wrap(x - 1)]) * S;
      const dy = (hgt[wrap(y + 1) * N + x] - hgt[wrap(y - 1) * N + x]) * S;
      const len = Math.hypot(dx, dy, 1);
      normal.set([(-dx / len) * 127.5 + 127.5, (dy / len) * 127.5 + 127.5, (1 / len) * 127.5 + 127.5, 255], i * 4);
    }
  }
  const G = 256;
  const granite = new Uint8ClampedArray(G * G * 4);
  for (let i = 0; i < G * G; i++) {
    const r = rand();
    const v = r < 0.28 ? 95 + rand() * 25 : r < 0.38 ? 200 + rand() * 25 : 158 + (rand() - 0.5) * 24;
    granite.set([v, v, v * 1.02, 255], i * 4);
  }
  return {
    paving: canvasTexture(renderer, N, N, color, THREE.SRGBColorSpace),
    paveNormal: canvasTexture(renderer, N, N, normal, THREE.NoColorSpace),
    granite: canvasTexture(renderer, G, G, granite, THREE.SRGBColorSpace),
  };
}

/** Worn asphalt: dark binder with lighter aggregate, darker patches and pale sealed cracks. */
export function asphaltTexture(renderer: THREE.WebGLRenderer): THREE.CanvasTexture {
  const N = 512;
  const rand = mulberry32(23);
  const px = new Uint8ClampedArray(N * N * 4);
  const g = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) {
    const r = rand();
    g[i] = 78 + (rand() - 0.5) * 22 + (r < 0.06 ? 28 + rand() * 30 : r < 0.1 ? -18 : 0);
  }
  const wrap = (v: number) => ((v % N) + N) % N;
  for (let k = 0; k < 10; k++) {
    const cx = rand() * N;
    const cy = rand() * N;
    const rx = 30 + rand() * 90;
    const ry = 20 + rand() * 60;
    const f = rand() < 0.6 ? 0.88 : 1.08;
    for (let y = -ry; y <= ry; y++) {
      for (let x = -rx; x <= rx; x++) {
        const d = (x / rx) ** 2 + (y / ry) ** 2;
        if (d <= 1) g[wrap(Math.round(cy + y)) * N + wrap(Math.round(cx + x))] *= 1 + (f - 1) * Math.min(1, (1 - d) * 3);
      }
    }
  }
  for (let k = 0; k < 6; k++) {
    let x = rand() * N;
    let y = rand() * N;
    let a = rand() * Math.PI * 2;
    for (let s = 0, n = 60 + rand() * 140; s < n; s++) {
      a += (rand() - 0.5) * 0.5;
      x += Math.cos(a) * 1.5;
      y += Math.sin(a) * 1.5;
      for (const o of [0, 1]) g[wrap(Math.round(y)) * N + wrap(Math.round(x) + o)] = 58;
    }
  }
  for (let i = 0; i < N * N; i++) px.set([g[i] * 1.0, g[i] * 0.99, g[i] * 0.96, 255], i * 4);
  return canvasTexture(renderer, N, N, px, THREE.SRGBColorSpace);
}

/** The road and sidewalk materials of the prototype, created once per renderer. */
export interface RoadMaterials {
  ground: THREE.MeshStandardMaterial;
  asphalt: THREE.MeshStandardMaterial;
  paving: THREE.MeshStandardMaterial;
  kerb: THREE.MeshStandardMaterial;
  markWhite: THREE.MeshStandardMaterial;
  markYellow: THREE.MeshStandardMaterial;
}

export function createRoadMaterials(renderer: THREE.WebGLRenderer): RoadMaterials {
  const { paving, paveNormal, granite } = sidewalkTextures(renderer);
  const markMat = (c: string) =>
    new THREE.MeshStandardMaterial({ color: c, roughness: 0.7, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
  return {
    ground: stdMat(GROUND_COLOR),
    asphalt: new THREE.MeshStandardMaterial({ map: asphaltTexture(renderer), roughness: 0.93 }),
    paving: new THREE.MeshStandardMaterial({
      color: '#d9d5cc',
      map: paving,
      normalMap: paveNormal,
      normalScale: new THREE.Vector2(0.9, 0.9),
      roughness: 0.93,
    }),
    kerb: new THREE.MeshStandardMaterial({ map: granite, roughness: 0.72 }),
    markWhite: markMat('#e4e2da'),
    markYellow: markMat('#d9a531'),
  };
}
