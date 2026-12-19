import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

import { mulberry32 } from '../scene/look/random';
import { canvasTexture } from '../scene/look/textures';

// Decoration of the trip scene (not data): ground and verge textures, palms, trees, shrubs, lamp posts,
// guard-rail posts, a truck, NPC lamp quads and the incident signs. Geometries carry vertex colours so each
// kind of prop is one instanced mesh.

const col = new THREE.Color();

/** Geometry with only position/normal/uv and a uniform vertex colour (so different parts can be merged). */
function painted(g: THREE.BufferGeometry, hex: THREE.ColorRepresentation): THREE.BufferGeometry {
  const out = g.index ? g.toNonIndexed() : g;
  for (const k of Object.keys(out.attributes)) if (!['position', 'normal', 'uv'].includes(k)) out.deleteAttribute(k);
  if (!out.getAttribute('uv')) out.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array(out.getAttribute('position').count * 2), 2));
  col.set(hex);
  const n = out.getAttribute('position').count;
  const c = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) c.set([col.r, col.g, col.b], i * 3);
  out.setAttribute('color', new THREE.BufferAttribute(c, 3));
  return out;
}

function merged(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const g = mergeGeometries(parts)!;
  parts.forEach((p) => p.dispose());
  g.userData['shared'] = true;
  return g;
}

/** Tileable noise texture blending a few colours (`size` px). */
function noiseTexture(renderer: THREE.WebGLRenderer, size: number, seed: number, palette: [number, number, number][], blobs: number, grain: number): THREE.CanvasTexture {
  const rand = mulberry32(seed);
  const px = new Uint8ClampedArray(size * size * 4);
  const f = new Float32Array(size * size);
  // Smooth value noise from wrapped blobs.
  for (let b = 0; b < blobs; b++) {
    const cx = rand() * size;
    const cy = rand() * size;
    const r = size * (0.04 + rand() * 0.12);
    const w = rand() * 2 - 1;
    for (let y = -r; y <= r; y++) {
      for (let x = -r; x <= r; x++) {
        const d = (x * x + y * y) / (r * r);
        if (d > 1) continue;
        const ix = (((Math.round(cx + x) % size) + size) % size) | 0;
        const iy = (((Math.round(cy + y) % size) + size) % size) | 0;
        f[iy * size + ix] += w * (1 - d) * (1 - d);
      }
    }
  }
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of f) {
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  for (let i = 0; i < size * size; i++) {
    const t = Math.min(Math.max((f[i] - lo) / (hi - lo || 1) + (rand() - 0.5) * grain, 0), 0.999) * (palette.length - 1);
    const k = Math.floor(t);
    const a = palette[k];
    const b = palette[k + 1];
    const u = t - k;
    const g = 1 + (rand() - 0.5) * grain * 0.6;
    px.set([(a[0] + (b[0] - a[0]) * u) * g, (a[1] + (b[1] - a[1]) * u) * g, (a[2] + (b[2] - a[2]) * u) * g, 255], i * 4);
  }
  return canvasTexture(renderer, size, size, px, THREE.SRGBColorSpace);
}

/** Dry Southern-California ground: patchy straw grass, dust and darker scrub. */
export function groundTexture(renderer: THREE.WebGLRenderer): THREE.CanvasTexture {
  return noiseTexture(
    renderer,
    256,
    5,
    [
      [92, 96, 66],
      [122, 118, 80],
      [146, 134, 96],
      [160, 146, 112],
      [118, 112, 78],
    ],
    90,
    0.25,
  );
}

/** Ice plant and ivy on the freeway verges. */
export function vergeTexture(renderer: THREE.WebGLRenderer): THREE.CanvasTexture {
  return noiseTexture(
    renderer,
    128,
    9,
    [
      [52, 78, 40],
      [70, 98, 48],
      [88, 112, 56],
      [64, 84, 44],
    ],
    60,
    0.5,
  );
}

/** Concrete with faint formwork streaks. */
export function concreteTexture(renderer: THREE.WebGLRenderer): THREE.CanvasTexture {
  return noiseTexture(
    renderer,
    128,
    13,
    [
      [176, 172, 164],
      [196, 192, 184],
      [184, 180, 172],
    ],
    40,
    0.18,
  );
}

/** Canary Island / Mexican fan palm: a tall thin trunk and a crown of drooping fronds (about 14 m tall at scale 1). */
export function palmGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const H = 13;
  parts.push(painted(new THREE.CylinderGeometry(0.17, 0.26, H, 7, 1, true).translate(0, H / 2, 0), '#8a7a64'));
  parts.push(painted(new THREE.CylinderGeometry(0.42, 0.2, 1.2, 7).translate(0, H + 0.2, 0), '#6c6044')); // frond skirt
  const rand = mulberry32(3);
  const fronds = 14;
  for (let k = 0; k < fronds; k++) {
    const a = (k / fronds) * Math.PI * 2 + rand() * 0.3;
    const len = 3.6 + rand() * 1;
    const lift = k % 2 ? 0.5 : -0.1;
    // A frond: 4 segments drooping from the crown, as a flat strip twisted a little.
    const pos: number[] = [];
    const idx: number[] = [];
    const segs = 4;
    for (let s = 0; s <= segs; s++) {
      const t = s / segs;
      const r = t * len;
      const y = H + 0.6 + lift * t * 2 - 2.2 * t * t;
      const w = 0.55 * Math.sin(Math.PI * Math.min(t * 1.15, 1)) + 0.06;
      const cx = Math.cos(a) * r;
      const cz = Math.sin(a) * r;
      const px = -Math.sin(a) * w;
      const pz = Math.cos(a) * w;
      pos.push(cx - px, y - 0.15 * t, cz - pz, cx + px, y - 0.15 * t, cz + pz);
      if (s) idx.push(2 * s - 2, 2 * s - 1, 2 * s + 1, 2 * s - 2, 2 * s + 1, 2 * s);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    parts.push(painted(g, k % 3 ? '#4f6e2c' : '#5f7c34'));
  }
  return merged(parts);
}

/** A broadleaf street tree (ficus / sycamore): a trunk and a few lumpy canopy blobs, about 8 m tall. */
export function treeGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  parts.push(painted(new THREE.CylinderGeometry(0.18, 0.3, 4, 6, 1, true).translate(0, 2, 0), '#5d4a38'));
  const rand = mulberry32(11);
  const greens = ['#3f5f2a', '#4a6b30', '#365426', '#55743a'];
  for (let k = 0; k < 5; k++) {
    const r = 1.6 + rand() * 1.1;
    const g = new THREE.IcosahedronGeometry(r, 1);
    const p = g.getAttribute('position');
    for (let i = 0; i < p.count; i++) p.setXYZ(i, p.getX(i) * (1 + (rand() - 0.5) * 0.25), p.getY(i) * 0.8, p.getZ(i) * (1 + (rand() - 0.5) * 0.25));
    g.computeVertexNormals();
    const a = (k / 5) * Math.PI * 2;
    const d = k === 0 ? 0 : 1.5;
    parts.push(painted(g.translate(Math.cos(a) * d, 5.2 + (k === 0 ? 1 : rand() * 0.8), Math.sin(a) * d), greens[k % greens.length]));
  }
  return merged(parts);
}

/** Oleander / ice-plant shrub, about 1.6 m. */
export function shrubGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const rand = mulberry32(17);
  for (let k = 0; k < 3; k++) {
    const g = new THREE.IcosahedronGeometry(0.9 + rand() * 0.4, 0);
    g.scale(1, 0.75, 1).translate((rand() - 0.5) * 1.4, 0.7, (rand() - 0.5) * 1.4);
    parts.push(painted(g, k === 1 ? '#5b7a35' : '#466628'));
  }
  return merged(parts);
}

/** Street light: 10 m pole, arm towards local +z (and -z when double), luminaire heads. */
export function lampGeometry(double: boolean): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const H = double ? 11 : 9;
  parts.push(painted(new THREE.CylinderGeometry(0.09, 0.15, H, 6, 1, true).translate(0, H / 2, 0), '#8d9296'));
  for (const side of double ? [1, -1] : [1]) {
    parts.push(painted(new THREE.BoxGeometry(0.1, 0.1, 2.6).translate(0, H - 0.1, side * 1.3), '#8d9296'));
    parts.push(painted(new THREE.BoxGeometry(0.4, 0.16, 0.9).translate(0, H - 0.18, side * 2.7), '#5e6366'));
    parts.push(painted(new THREE.BoxGeometry(0.32, 0.03, 0.75).translate(0, H - 0.27, side * 2.7), '#fff6dc'));
  }
  if (!double) parts.push(painted(new THREE.CylinderGeometry(0.22, 0.26, 0.5, 6).translate(0, 0.25, 0), '#7a7f83'));
  return merged(parts);
}

/** Guard-rail post (W6x9 style), 0.8 m. */
/** Bridge pier column, 1 m high from its base (instances are scaled to the pier's height). */
export function pierGeometry(): THREE.BufferGeometry {
  return merged([painted(new THREE.BoxGeometry(1.8, 1, 1.8).translate(0, 0.5, 0), '#b8b3a8')]);
}

/** Bridge pier cap: the cross beam under the deck, 1 m high from its base, 15 m across (local z). */
export function pierCapGeometry(): THREE.BufferGeometry {
  return merged([painted(new THREE.BoxGeometry(2.2, 1, 15).translate(0, 0.5, 0), '#aca79c')]);
}

/** Crash cushion at a gore nose: a yellow attenuator 3 m long (local +x, from its nose at x = 0) with black bands. */
export function cushionGeometry(): THREE.BufferGeometry {
  const parts = [painted(new THREE.BoxGeometry(3, 0.8, 0.9).translate(1.5, 0.4, 0), '#f2c200')];
  for (const x of [0.02, 0.7, 1.4, 2.1]) parts.push(painted(new THREE.BoxGeometry(0.22, 0.82, 0.92).translate(x + 0.11, 0.41, 0), '#1b1b1b'));
  return merged(parts);
}

export function postGeometry(): THREE.BufferGeometry {
  return merged([painted(new THREE.BoxGeometry(0.12, 0.8, 0.15).translate(0, 0.4, 0), '#9aa0a4')]);
}

/** Tractor-trailer, 14 m long facing +x, centred: white trailer (tinted per instance), cab, wheels. */
export function truckGeometry(): { paint: THREE.BufferGeometry; rest: THREE.BufferGeometry } {
  const L = 14;
  const paint = merged([painted(new THREE.BoxGeometry(10.4, 2.7, 2.5).translate(-L / 2 + 5.4, 2.55, 0), '#ffffff')]);
  const rest: THREE.BufferGeometry[] = [];
  rest.push(painted(new THREE.BoxGeometry(2.4, 2.3, 2.45).translate(L / 2 - 1.5, 1.95, 0), '#c9ccd0'));
  rest.push(painted(new THREE.BoxGeometry(0.9, 1.3, 2.4).translate(L / 2 - 0.25, 1.35, 0), '#b8bcc0'));
  rest.push(painted(new THREE.BoxGeometry(0.05, 0.8, 2.1).translate(L / 2 - 0.27, 2.55, 0).rotateZ(0), '#1c2631'));
  rest.push(painted(new THREE.BoxGeometry(13.6, 0.35, 2.3).translate(0, 0.95, 0), '#2a2b2e'));
  for (const x of [L / 2 - 1.2, 1.2, -L / 2 + 1.6, -L / 2 + 2.9]) {
    for (const z of [-1.05, 1.05]) rest.push(painted(new THREE.CylinderGeometry(0.5, 0.5, 0.35, 10).rotateX(Math.PI / 2).translate(x, 0.5, z), '#18191b'));
  }
  return { paint, rest: merged(rest) };
}

/** Rear lamps of a vehicle of length `len` (two quads facing -x at its back), coloured per instance. */
export function rearLampGeometry(len: number, y = 0.78, halfW = 0.68): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  for (const z of [-halfW, halfW]) parts.push(new THREE.PlaneGeometry(0.34, 0.16).rotateY(-Math.PI / 2).translate(-len / 2 - 0.03, y, z));
  const g = mergeGeometries(parts)!;
  parts.forEach((p) => p.dispose());
  g.userData['shared'] = true;
  return g;
}

function signCanvas(w: number, h: number, draw: (c: CanvasRenderingContext2D) => void): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const c = canvas.getContext('2d');
  if (c) draw(c);
  const t = new THREE.CanvasTexture(canvas);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

/** Orange diamond warning sign on a post ("SLOW TRAFFIC AHEAD"), facing local +x... rotate to face traffic. */
export function warningSign(text: string[]): THREE.Group {
  const g = new THREE.Group();
  const tex = signCanvas(256, 256, (c) => {
    c.translate(128, 128);
    c.rotate(Math.PI / 4);
    c.fillStyle = '#111';
    c.fillRect(-86, -86, 172, 172);
    c.fillStyle = '#ff8c1a';
    c.fillRect(-80, -80, 160, 160);
    c.rotate(-Math.PI / 4);
    c.fillStyle = '#111';
    c.textAlign = 'center';
    c.font = '900 30px Arial, sans-serif';
    text.forEach((l, i) => c.fillText(l, 0, (i - (text.length - 1) / 2) * 34 + 11));
  });
  const board = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 2.6), new THREE.MeshStandardMaterial({ map: tex, transparent: true, alphaTest: 0.5, roughness: 0.6, side: THREE.DoubleSide }));
  board.position.y = 3.2;
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 3.2, 6), new THREE.MeshStandardMaterial({ color: '#8d9296', roughness: 0.5, metalness: 0.5 }));
  pole.position.y = 1.6;
  g.add(pole, board);
  return g;
}

/** Caltrans-style portable changeable message sign on a trailer; `draw(lines)` repaints its amber text. */
export function messageSign(): { group: THREE.Group; draw: (lines: string[]) => void; beacon: THREE.Mesh } {
  const g = new THREE.Group();
  let lines: string[] = [];
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const draw = (next: string[]) => {
    if (next.join('|') === lines.join('|')) return;
    lines = next;
    const c = canvas.getContext('2d');
    if (!c) return;
    c.fillStyle = '#0b0b0b';
    c.fillRect(0, 0, 512, 256);
    c.fillStyle = '#ffb31a';
    c.textAlign = 'center';
    c.font = '700 70px "Courier New", monospace';
    lines.slice(0, 3).forEach((l, i) => c.fillText(l, 256, 90 + i * 90 - (lines.length > 2 ? 30 : 0)));
    // Dot-matrix look: a grid of dark gaps over the text.
    c.fillStyle = 'rgba(0,0,0,0.55)';
    for (let x = 0; x < 512; x += 6) c.fillRect(x, 0, 2, 256);
    for (let y = 0; y < 256; y += 6) c.fillRect(0, y, 512, 2);
    tex.needsUpdate = true;
  };
  const frame = new THREE.MeshStandardMaterial({ color: '#e4b21c', roughness: 0.6 });
  const dark = new THREE.MeshStandardMaterial({ color: '#2a2b2e', roughness: 0.8 });
  const board = new THREE.Mesh(new THREE.PlaneGeometry(3.4, 1.7), new THREE.MeshBasicMaterial({ map: tex, toneMapped: false }));
  board.position.set(0.16, 3.2, 0);
  board.rotation.y = Math.PI / 2;
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.3, 1.9, 3.6), frame);
  back.position.set(0, 3.2, 0);
  const mast = new THREE.Mesh(new THREE.BoxGeometry(0.15, 2.4, 0.15), dark);
  mast.position.set(0, 1.4, 0);
  const trailer = new THREE.Mesh(new THREE.BoxGeometry(2.6, 0.7, 1.6), frame);
  trailer.position.set(0, 0.75, 0);
  const wheels = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.38, 1.9, 10).rotateX(Math.PI / 2), dark);
  wheels.position.set(0, 0.38, 0);
  const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.14, 8, 6), new THREE.MeshBasicMaterial({ color: '#ffb000', toneMapped: false }));
  beacon.position.set(0, 4.3, 0);
  for (const m of [back, mast, trailer, wheels]) m.castShadow = true;
  g.add(back, board, mast, trailer, wheels, beacon);
  draw(['SLOW', 'TRAFFIC']);
  return { group: g, draw, beacon };
}

/** Red-and-white warning triangle on the shoulder. */
export function warningTriangle(): THREE.Mesh {
  const s = 0.5;
  const shape = new THREE.Shape([new THREE.Vector2(-s, 0), new THREE.Vector2(s, 0), new THREE.Vector2(0, s * 1.7)]);
  shape.holes.push(new THREE.Path([new THREE.Vector2(-s * 0.55, 0.12), new THREE.Vector2(0, s * 1.7 - 0.2), new THREE.Vector2(s * 0.55, 0.12)]));
  const m = new THREE.Mesh(new THREE.ShapeGeometry(shape), new THREE.MeshBasicMaterial({ color: '#ff2a1a', side: THREE.DoubleSide, toneMapped: false }));
  m.rotation.y = Math.PI / 2;
  return m;
}

/** Side profile (x forward in units of the length, y up in m) extruded across `w` m, centred. */
function profile(pts: [number, number][], len: number, w: number, bevel = 0.05): THREE.BufferGeometry {
  const sh = new THREE.Shape();
  pts.forEach(([x, y], i) => (i ? sh.lineTo(x * len, y) : sh.moveTo(x * len, y)));
  const g = new THREE.ExtrudeGeometry(sh, { depth: w - 2 * bevel, bevelEnabled: bevel > 0, bevelSize: bevel, bevelThickness: bevel, bevelSegments: 1, curveSegments: 1 });
  g.translate(0, 0, -(w - 2 * bevel) / 2);
  return g;
}

/**
 * Generic car facing +x, centred, wheels on y = 0: the paint (body and cabin, tinted per instance) and the rest
 * (glass bands, bumpers, wheels with rims, headlights) in vertex colours. `len` is the modelled length.
 */
export function carGeometry(kind: 'sedan' | 'suv'): { paint: THREE.BufferGeometry; rest: THREE.BufferGeometry; len: number } {
  const suv = kind === 'suv';
  const L = suv ? 4.8 : 4.5;
  const W = suv ? 1.95 : 1.8;
  const sill = 0.3;
  const belt = suv ? 1.05 : 0.86;
  const roof = suv ? 1.72 : 1.42;
  const paint: THREE.BufferGeometry[] = [];
  const rest: THREE.BufferGeometry[] = [];
  // Lower body: bumpers rounded off, hood and boot sloping slightly to the belt line.
  paint.push(
    painted(
      profile(
        [
          [-0.5, sill + 0.08],
          [-0.5, belt - 0.12],
          [-0.47, belt],
          [-0.3, belt + 0.03],
          [0.22, belt + 0.03],
          [0.47, belt - 0.08],
          [0.5, belt - 0.2],
          [0.5, sill + 0.08],
          [0.46, sill],
          [-0.46, sill],
        ],
        L,
        W,
      ),
      '#ffffff',
    ),
  );
  // Cabin: narrower, with raked screens (an SUV's is boxier and longer).
  const cab: [number, number][] = suv
    ? [
        [-0.44, belt],
        [-0.41, roof],
        [0.12, roof],
        [0.27, belt],
      ]
    : [
        [-0.3, belt],
        [-0.2, roof],
        [0.06, roof],
        [0.24, belt],
      ];
  const cabW = W - 0.22;
  paint.push(painted(profile(cab, L, cabW, 0.04), '#ffffff'));
  // Side glass: a band inside the cabin outline but slightly wider, so pillars stay painted.
  const inset = (pts: [number, number][], dx: number, y0: number, y1: number): [number, number][] => [
    [pts[0][0] + dx + (pts[1][0] - pts[0][0]) * 0.1, y0],
    [pts[1][0] + dx * 0.6, y1],
    [pts[2][0] - dx * 0.6, y1],
    [pts[3][0] - dx - (pts[3][0] - pts[2][0]) * 0.1, y0],
  ];
  rest.push(painted(profile(inset(cab, 0.03, belt + 0.07, roof - 0.07), L, cabW + 0.03, 0.02), '#1a222b'));
  // Windscreen and rear screen: full-width band just outside the raked faces.
  rest.push(painted(profile(inset(cab, -0.006, belt + 0.06, roof - 0.06), L, cabW - 0.16, 0.02), '#16202a'));
  // Bumpers, sills and grille in dark plastic.
  rest.push(painted(new THREE.BoxGeometry(0.16, 0.24, W - 0.1).translate(L / 2 - 0.02, sill + 0.14, 0), '#2a2c30'));
  rest.push(painted(new THREE.BoxGeometry(0.16, 0.24, W - 0.1).translate(-L / 2 + 0.02, sill + 0.14, 0), '#2a2c30'));
  rest.push(painted(new THREE.BoxGeometry(L * 0.62, 0.1, W + 0.02).translate(0, sill + 0.02, 0), '#24262a'));
  // Headlights.
  for (const z of [-1, 1]) rest.push(painted(new THREE.BoxGeometry(0.05, 0.12, 0.36).translate(L / 2 + 0.03, belt - 0.2, z * (W / 2 - 0.3)), '#f4f1e6'));
  // Mirrors.
  for (const z of [-1, 1]) paint.push(painted(new THREE.BoxGeometry(0.18, 0.12, 0.16).translate(L * 0.2, belt + 0.1, z * (W / 2 + 0.05)), '#ffffff'));
  // Wheels: tyre and a lighter rim on the outer face, in dark arches.
  const r = suv ? 0.38 : 0.33;
  for (const x of [L * 0.33, -L * 0.33]) {
    for (const z of [-1, 1]) {
      rest.push(painted(new THREE.CylinderGeometry(r, r, 0.24, 12).rotateX(Math.PI / 2).translate(x, r, z * (W / 2 - 0.14)), '#151618'));
      rest.push(painted(new THREE.CylinderGeometry(r * 0.62, r * 0.62, 0.02, 10).rotateX(Math.PI / 2).translate(x, r, z * (W / 2 - 0.01)), '#a8adb2'));
    }
  }
  return { paint: merged(paint), rest: merged(rest), len: L };
}
