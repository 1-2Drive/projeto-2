// Predict-to-Plan 3D demo: rendering, cameras, cockpit view and the in-dash navigation screen.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
// ?v= busts the browser cache for ES modules when the demo files change.
import { World, lightState, mulberry32, LANE_W, ROAD_HALF, JUNCTION_HALF, NPC_LENGTH, GRID_EXTENT, SPACING } from './sim.js?v=11';
import { planBuildings, SIDEWALK } from './buildings.js?v=12';
import { buildArchitecture } from './architecture.js?v=14';
import { buildingMaterials } from './facades.js?v=14';
import { planStreetFurniture } from './furniture.js?v=11';

const MODEL_URL = '../models/2019_lamborghini_urus.glb';
const EGO_LENGTH = 5.11; // Lamborghini Urus, metres
const NPC_MODEL_URL = '../models/renault_clio_moschino.glb';
const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const toV3 = (x, y, h = 0) => new THREE.Vector3(x, h, -y); // sim (x east, y north) -> three (y up)
const lerpAngle = (a, b, t) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * t;

$('nojs')?.remove();

// ---------------------------------------------------------------- renderer & scene
const canvas = $('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.AgXToneMapping; // filmic, without ACES's hue shifts (sunlit brick going pink)
renderer.toneMappingExposure = 1.25;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

// Outdoor sky, drawn once into equirectangular canvases. The background is the sky alone: deep blue
// overhead, paling to a haze at the horizon, the same colour as the fog, so distant buildings fade
// into it. The environment map (reflections and ambient light) is that sky above a grey-brown
// street and a soft glow around the sun, so glass and paint reflect sky above and street below.
// The environment uses a paler sky than the background: as light it stands for the whole sky dome
// (haze, clouds, other buildings), which is far less blue than the patch overhead.
const SKY = { zenith: [86, 132, 190], horizon: [206, 216, 224], ground: [104, 100, 92], envZenith: [138, 162, 196] };
const SUN_DIR = new THREE.Vector3(60, 95, 35).normalize();
function skyTexture({ ground, glow }) {
  const W = 256;
  const H = 128;
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(W, H);
  const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
  const d = new THREE.Vector3();
  for (let y = 0; y < H; y++) {
    const elev = (0.5 - (y + 0.5) / H) * Math.PI; // canvas top = zenith
    for (let x = 0; x < W; x++) {
      let col;
      if (elev >= 0) col = mix(SKY.horizon, ground ? SKY.envZenith : SKY.zenith, Math.pow(elev / (Math.PI / 2), 0.55));
      else col = ground ? mix(SKY.horizon, SKY.ground, Math.min(1, -elev / 0.12)) : SKY.horizon;
      if (glow && elev > -0.05) {
        const az = ((x + 0.5) / W - 0.5) * Math.PI * 2; // three.js equirect: u = atan(z, x) / 2pi + 0.5
        d.set(Math.cos(elev) * Math.cos(az), Math.sin(elev), Math.cos(elev) * Math.sin(az));
        const g = Math.pow(Math.max(0, d.dot(SUN_DIR)), 8) * 0.55;
        col = mix(col, [255, 246, 228], g);
      }
      img.data.set([...col, 255], (y * W + x) * 4);
    }
  }
  ctx.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.mapping = THREE.EquirectangularReflectionMapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
const scene = new THREE.Scene();
scene.background = skyTexture({ ground: false, glow: false });
scene.fog = new THREE.Fog(new THREE.Color().setRGB(...SKY.horizon.map((v) => v / 255), THREE.SRGBColorSpace), 220, 700);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromEquirectangular(skyTexture({ ground: true, glow: true })).texture;
scene.environmentIntensity = 0.8;

const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.1, 2000); // far enough for the jet
camera.position.set(-60, 45, 60);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.47;
controls.minDistance = 6;
controls.maxDistance = 520;

// The environment map does most of the fill; the hemisphere light adds a little, for the few
// materials it does not reach as strongly (rough, dark ones).
const hemi = new THREE.HemisphereLight('#dce6f5', '#6b6152', 0.3);
scene.add(hemi);
const sun = new THREE.DirectionalLight('#ffefd6', 3.3);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
// The sun sits 400 m out along SUN_DIR so even the tallest tower is in front of the shadow camera.
Object.assign(sun.shadow.camera, { left: -70, right: 70, top: 70, bottom: -70, near: 1, far: 800 });
sun.shadow.bias = -0.00016; // ~13 cm of depth, as before the range grew
scene.add(sun, sun.target);

const world = new World({ seed: 11, agents: 32 });
const city = world.city;

// ---------------------------------------------------------------- static city
const stdMat = (color, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.9, metalness: 0, ...extra });

class QuadBatch {
  constructor() {
    this.pos = [];
  }
  // Rectangle centred at (cx, cy) (sim coords), `len` along angle `ang`, `wid` across, at height h.
  add(cx, cy, len, wid, ang, h) {
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    const P = [[-len / 2, -wid / 2], [len / 2, -wid / 2], [len / 2, wid / 2], [-len / 2, wid / 2]].map(([u, v]) => {
      const x = cx + u * c - v * s;
      const y = cy + u * s + v * c;
      return [x, h, -y];
    });
    this.pos.push(...P[0], ...P[1], ...P[2], ...P[0], ...P[2], ...P[3]);
  }
  mesh(material) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.computeVertexNormals();
    const m = new THREE.Mesh(g, material);
    m.receiveShadow = true;
    return m;
  }
}

// ---------------------------------------------------------------- sidewalk textures
const PAVE_TOP = 0.15; // sidewalk surface height (m)
const PAVE_TILE = 6; // m covered by one repeat of the paving texture: 4 x 4 flags of 1.5 m
const KERB_W = 0.3; // granite kerb around every block
const KERB_TOP = 0.16; // 1 cm proud of the paving
const parkTrees = []; // filled by buildStaticCity, drawn with the street trees (see "trees")

// UVs from world position, projected along each face's normal, so boxes of any size share one
// texture scale (`size` metres per repeat). For axis-aligned boxes.
function worldBoxUV(g, size) {
  const p = g.attributes.position;
  const n = g.attributes.normal;
  for (let i = 0; i < p.count; i++) {
    const ax = Math.abs(n.getX(i));
    const ay = Math.abs(n.getY(i));
    const az = Math.abs(n.getZ(i));
    const [u, v] = ay >= ax && ay >= az ? [p.getX(i), p.getZ(i)] : ax >= az ? [p.getZ(i), p.getY(i)] : [p.getX(i), p.getY(i)];
    g.attributes.uv.setXY(i, u / size, v / size);
  }
  return g;
}

function canvasTexture(width, height, pixels, colorSpace) {
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(width, height);
  img.data.set(pixels);
  ctx.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = colorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return t;
}

// Concrete sidewalk flags, drawn once: a tone per flag, aggregate speckle, stains, chewing-gum spots
// and the odd crack, with scored joints. A height field drawn alongside becomes the normal map, so
// joints and cracks read as grooves. The texture tiles seamlessly (joints sit on its edges).
// Plus a speckled granite for the kerbs.
function sidewalkTextures() {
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
  const wrap = (v) => ((v % N) + N) % N;
  const blot = (cx, cy, radius, fn) => {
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
      normal.set([(-dx / len) * 127.5 + 127.5, (dy / len) * 127.5 + 127.5, (1 / len) * 127.5 + 127.5, 255], i * 4); // canvas rows run down, v runs up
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
    paving: canvasTexture(N, N, color, THREE.SRGBColorSpace),
    paveNormal: canvasTexture(N, N, normal, THREE.NoColorSpace),
    granite: canvasTexture(G, G, granite, THREE.SRGBColorSpace),
  };
}

// Worn asphalt: dark binder with lighter aggregate, darker patches of newer tarmac and pale
// sealed cracks. Tiles every ASPHALT_TILE metres.
const ASPHALT_TILE = 8;
function asphaltTexture() {
  const N = 512;
  const rand = mulberry32(23);
  const px = new Uint8ClampedArray(N * N * 4);
  const g = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) {
    const r = rand();
    g[i] = 78 + (rand() - 0.5) * 22 + (r < 0.06 ? 28 + rand() * 30 : r < 0.1 ? -18 : 0);
  }
  const wrap = (v) => ((v % N) + N) % N;
  for (let k = 0; k < 10; k++) {
    // patches: soft-edged, a little darker (newer) or lighter (more worn)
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
    // sealed cracks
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
  return canvasTexture(N, N, px, THREE.SRGBColorSpace);
}

function buildStaticCity() {
  const g = new THREE.Group();
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(4000, 4000), stdMat('#757a6b')); // edge well past the fog
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  g.add(ground);

  // Roads: one merged mesh, UVs from world position, so where two roads overlap at a junction
  // they show the same texture and the overlap cannot flicker.
  const asphalt = new THREE.MeshStandardMaterial({ map: asphaltTexture(), roughness: 0.93 });
  const roadGeos = [];
  for (const [a, b] of city.roads) {
    const horiz = a.y === b.y;
    const len = Math.hypot(b.x - a.x, b.y - a.y) + ROAD_HALF * 2;
    const rg = new THREE.PlaneGeometry(horiz ? len : ROAD_HALF * 2, horiz ? ROAD_HALF * 2 : len).rotateX(-Math.PI / 2);
    rg.translate((a.x + b.x) / 2, 0.02, -(a.y + b.y) / 2);
    const pos = rg.attributes.position;
    for (let i = 0; i < pos.count; i++) rg.attributes.uv.setXY(i, pos.getX(i) / ASPHALT_TILE, -pos.getZ(i) / ASPHALT_TILE);
    roadGeos.push(rg);
  }
  const roads = new THREE.Mesh(mergeGeometries(roadGeos), asphalt);
  roads.receiveShadow = true;
  g.add(roads);

  const white = new QuadBatch();
  const yellow = new QuadBatch();
  for (const [a, b] of city.roads) {
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy);
    const ux = dx / len;
    const uy = dy / len;
    const nx = -uy;
    const ny = ux;
    const ang = Math.atan2(dy, dx);
    const segLen = len - 2 * JUNCTION_HALF;
    const cx = (a.x + b.x) / 2;
    const cy = (a.y + b.y) / 2;
    yellow.add(cx + nx * 0.15, cy + ny * 0.15, segLen, 0.12, ang, 0.035);
    yellow.add(cx - nx * 0.15, cy - ny * 0.15, segLen, 0.12, ang, 0.035);
    white.add(cx + nx * (LANE_W - 0.1), cy + ny * (LANE_W - 0.1), segLen, 0.15, ang, 0.035);
    white.add(cx - nx * (LANE_W - 0.1), cy - ny * (LANE_W - 0.1), segLen, 0.15, ang, 0.035);
    for (const [p, sg] of [[a, 1], [b, -1]]) {
      const c0 = ROAD_HALF + 0.5;
      const c1 = JUNCTION_HALF - 0.7;
      const mid = (c0 + c1) / 2;
      const mx = p.x + ux * sg * mid;
      const my = p.y + uy * sg * mid;
      for (let k = -3; k <= 3; k++) white.add(mx + nx * k * 1.2, my + ny * k * 1.2, c1 - c0, 0.6, ang, 0.035);
    }
  }
  for (const lane of city.lanes) {
    if (lane.kind !== 'road') continue;
    const e = lane.pts[lane.pts.length - 1];
    white.add(e.x - lane.dir.x * 0.2, e.y - lane.dir.y * 0.2, 0.45, LANE_W - 0.3, Math.atan2(lane.dir.y, lane.dir.x), 0.036);
  }
  const markMat = (c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.7, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
  g.add(white.mesh(markMat('#e4e2da')), yellow.mesh(markMat('#d9a531')));

  // Sidewalks: concrete flags inside a granite kerb ring, one merged mesh each for the whole city.
  // The flags start square at each block's south-west kerb corner, as a paver would lay them.
  const { paving, paveNormal, granite } = sidewalkTextures();
  const tops = [];
  const kerbs = [];
  for (const bl of city.blocks) {
    const x0 = bl.x0 + ROAD_HALF;
    const x1 = bl.x1 - ROAD_HALF;
    const y0 = bl.y0 + ROAD_HALF;
    const y1 = bl.y1 - ROAD_HALF;
    const top = new THREE.PlaneGeometry(x1 - x0 - 2 * KERB_W, y1 - y0 - 2 * KERB_W).rotateX(-Math.PI / 2);
    top.translate((x0 + x1) / 2, PAVE_TOP, -(y0 + y1) / 2);
    const pos = top.attributes.position;
    for (let i = 0; i < pos.count; i++) top.attributes.uv.setXY(i, (pos.getX(i) - x0 - KERB_W) / PAVE_TILE, (-pos.getZ(i) - y0 - KERB_W) / PAVE_TILE);
    tops.push(top);
    const w = x1 - x0;
    const d = y1 - y0 - 2 * KERB_W;
    for (const [len, along, cx, cy] of [[w, 'x', (x0 + x1) / 2, y0 + KERB_W / 2], [w, 'x', (x0 + x1) / 2, y1 - KERB_W / 2], [d, 'y', x0 + KERB_W / 2, (y0 + y1) / 2], [d, 'y', x1 - KERB_W / 2, (y0 + y1) / 2]]) {
      const k = along === 'x' ? new THREE.BoxGeometry(len, KERB_TOP, KERB_W) : new THREE.BoxGeometry(KERB_W, KERB_TOP, len);
      kerbs.push(worldBoxUV(k.translate(cx, KERB_TOP / 2, -cy), 0.8));
    }
  }
  const paveMat = new THREE.MeshStandardMaterial({ color: '#d9d5cc', map: paving, normalMap: paveNormal, normalScale: new THREE.Vector2(0.9, 0.9), roughness: 0.93 }); // concrete, ~0.35 albedo
  const kerbMat = new THREE.MeshStandardMaterial({ map: granite, roughness: 0.72 });
  const paveMesh = new THREE.Mesh(mergeGeometries(tops), paveMat);
  const kerbMesh = new THREE.Mesh(mergeGeometries(kerbs), kerbMat);
  paveMesh.receiveShadow = kerbMesh.receiveShadow = true;
  g.add(paveMesh, kerbMesh);

  const rand = mulberry32(5);
  for (const bl of city.blocks) {
    const w = bl.x1 - bl.x0 - 2 * ROAD_HALF;
    const d = bl.y1 - bl.y0 - 2 * ROAD_HALF;
    const cx = (bl.x0 + bl.x1) / 2;
    const cy = (bl.y0 + bl.y1) / 2;
    if (bl.park) {
      const grass = new THREE.Mesh(new THREE.BoxGeometry(w - 8, 0.1, d - 8), stdMat('#5a7a41'));
      grass.position.copy(toV3(cx, cy, 0.2));
      grass.receiveShadow = true;
      g.add(grass);
      for (let k = 0; k < 16; k++) {
        parkTrees.push({ x: cx + (rand() - 0.5) * (w - 14), y: cy + (rand() - 0.5) * (d - 14), rot: rand() * Math.PI * 2, scale: 1.25 + rand() * 0.45 });
      }
    }
  }
  return g;
}
scene.add(buildStaticCity()); // buildings: see "buildings" below

// Traffic lights: one head per approach, on the far-right corner of the junction, facing incoming
// traffic, so a driver waiting at the stop line can see it through the windscreen.
const lightHeads = [];
{
  const poleMat = stdMat('#3b3f45', { metalness: 0.5, roughness: 0.5 });
  const boxMat = stdMat('#16181b');
  const lampGeo = new THREE.SphereGeometry(0.12, 12, 8);
  const colors = { red: '#ff3b30', yellow: '#ffb300', green: '#22c55e' };
  for (const lane of city.lanes) {
    if (lane.kind !== 'road') continue;
    const stop = lane.pts[lane.pts.length - 1];
    const { x: dx, y: dy } = lane.dir;
    const e = { x: stop.x + dx * (2 * JUNCTION_HALF + 0.5), y: stop.y + dy * (2 * JUNCTION_HALF + 0.5) };
    const rx = dy;
    const ry = -dx;
    const px = e.x + rx * (LANE_W / 2 + 1.4);
    const py = e.y + ry * (LANE_W / 2 + 1.4);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.1, 5.2, 8), poleMat);
    pole.position.copy(toV3(px, py, 2.6));
    pole.castShadow = true;
    const arm = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.12, 0.12), poleMat);
    arm.position.copy(toV3(px - rx * 1.7, py - ry * 1.7, 5.1));
    arm.rotation.y = Math.atan2(ry, rx);
    const hx = px - rx * 3.3;
    const hy = py - ry * 3.3;
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.36, 1.05, 0.36), boxMat);
    head.position.copy(toV3(hx, hy, 4.5));
    head.castShadow = true;
    const mats = {};
    [['red', 0.33], ['yellow', 0], ['green', -0.33]].forEach(([k, dz]) => {
      const m = new THREE.MeshStandardMaterial({ color: '#202020', emissive: colors[k], emissiveIntensity: 0.05 });
      const lamp = new THREE.Mesh(lampGeo, m);
      lamp.position.copy(toV3(hx - dx * 0.19, hy - dy * 0.19, 4.5 + dz));
      mats[k] = m;
      scene.add(lamp);
    });
    scene.add(pole, arm, head);
    lightHeads.push({ key: lane.approachKey, mats });
  }
}
function updateLights() {
  for (const h of lightHeads) {
    const st = lightState(city, h.key, world.t);
    for (const k of ['red', 'yellow', 'green']) h.mats[k].emissiveIntensity = k === st ? 3 : 0.05;
  }
}

// ---------------------------------------------------------------- street furniture
// Low-poly models built from boxes and cylinders (local x along the item, +z its front, y up, base
// at 0), one InstancedMesh per model part. Placement comes from furniture.js.
{
  const box = (w, h, d, x, y, z) => new THREE.BoxGeometry(w, h, d).translate(x, y, z);
  const cyl = (rTop, rBot, h, x, y, z, seg = 10) => new THREE.CylinderGeometry(rTop, rBot, h, seg).translate(x, y, z);
  const bench = {
    wood: mergeGeometries([
      ...[-0.13, 0, 0.13].map((z) => box(1.8, 0.035, 0.12, 0, 0.45, z)), // seat slats
      box(1.8, 0.1, 0.03, 0, 0.62, -0.24), // backrest slats, leaning back
      box(1.8, 0.1, 0.03, 0, 0.77, -0.27),
    ]),
    metal: mergeGeometries(
      [-0.78, 0.78].flatMap((x) => [
        box(0.05, 0.43, 0.05, x, 0.215, 0.17), // front leg
        box(0.05, 0.43, 0.05, x, 0.215, -0.2), // back leg
        box(0.05, 0.04, 0.46, x, 0.41, -0.01), // seat rail
        box(0.05, 0.5, 0.04, x, 0.68, -0.26), // back post
        box(0.05, 0.035, 0.42, x, 0.66, -0.03), // armrest
        box(0.04, 0.2, 0.04, x, 0.55, 0.15), // armrest post
      ]),
    ),
  };
  const lamp = {
    metal: mergeGeometries([cyl(0.17, 0.2, 0.5, 0, 0.25, 0), cyl(0.065, 0.1, 7, 0, 3.5, 0, 12), box(1.7, 0.07, 0.07, 0.85, 7, 0), box(0.6, 0.14, 0.28, 1.75, 6.95, 0)]),
    lens: box(0.48, 0.02, 0.2, 1.75, 6.87, 0),
  };
  const hydrant = mergeGeometries([
    cyl(0.15, 0.17, 0.06, 0, 0.03, 0),
    cyl(0.11, 0.12, 0.5, 0, 0.31, 0),
    cyl(0.14, 0.14, 0.05, 0, 0.56, 0),
    new THREE.SphereGeometry(0.12, 10, 6, 0, Math.PI * 2, 0, Math.PI / 2).translate(0, 0.58, 0),
    cyl(0.035, 0.035, 0.06, 0, 0.73, 0, 6),
    new THREE.CylinderGeometry(0.045, 0.045, 0.3, 8).rotateZ(Math.PI / 2).translate(0, 0.42, 0), // side outlets
    new THREE.CylinderGeometry(0.06, 0.06, 0.16, 8).rotateX(Math.PI / 2).translate(0, 0.4, 0.1), // pumper outlet
  ]);
  const bin = mergeGeometries([cyl(0.27, 0.24, 0.85, 0, 0.425, 0, 14), cyl(0.29, 0.29, 0.05, 0, 0.86, 0, 14)]);
  const tree = { pit: box(0.95, 0.02, 0.95, 0, 0.01, 0) }; // the trees themselves: treeModel()
  const mats = {
    wood: stdMat('#8a5a35', { roughness: 0.75 }),
    metal: stdMat('#2b2f33', { metalness: 0.6, roughness: 0.45 }),
    lens: new THREE.MeshStandardMaterial({ color: '#fff4dc', emissive: '#ffe2a8', emissiveIntensity: 0.6 }),
    hydrant: stdMat('#b22d22', { roughness: 0.5, metalness: 0.2 }),
    bin: stdMat('#2e4a3c', { roughness: 0.6, metalness: 0.3 }),
    pit: stdMat('#3a332c', { roughness: 1 }),
  };
  const f = planStreetFurniture(city, { rand: mulberry32(9), roadHalf: ROAD_HALF, parkPavement: 4 });
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const up = new THREE.Vector3(0, 1, 0);
  const s = new THREE.Vector3();
  const instanced = (geometry, material, items, { cast = true } = {}) => {
    const im = new THREE.InstancedMesh(geometry, material, items.length);
    items.forEach((it, i) => im.setMatrixAt(i, m.compose(toV3(it.x, it.y, PAVE_TOP), q.setFromAxisAngle(up, it.rot), s.setScalar(it.scale ?? 1))));
    im.computeBoundingSphere();
    im.castShadow = cast;
    im.receiveShadow = true;
    return im;
  };
  scene.add(
    instanced(bench.wood, mats.wood, f.benches),
    instanced(bench.metal, mats.metal, f.benches),
    instanced(lamp.metal, mats.metal, f.lamps),
    instanced(lamp.lens, mats.lens, f.lamps, { cast: false }),
    instanced(hydrant, mats.hydrant, f.hydrants),
    instanced(bin, mats.bin, f.bins),
    instanced(tree.pit, mats.pit, f.trees.map((t) => ({ ...t, scale: 1 })), { cast: false }),
  );
  // Trees: street trees in their pits plus the park trees, all from one model, tinted per tree.
  const trees = [...f.trees, ...parkTrees];
  const parts = treeModel();
  const tint = new THREE.Color();
  const tr = mulberry32(17);
  for (const [geometry, material, depth] of [[parts.wood, parts.bark], [parts.core, parts.coreMat], [parts.leaves, parts.leafMat, parts.leafDepth]]) {
    const im = instanced(geometry, material, trees);
    if (depth) im.customDepthMaterial = depth; // shadows through the gaps between leaves
    if (geometry !== parts.wood) {
      // Near-white tints (they multiply the leaves): yellower or bluer greens, lighter or darker.
      trees.forEach((_, i) => im.setColorAt(i, tint.setHSL(0.18 + tr() * 0.14, 0.2 + tr() * 0.25, 0.78 + tr() * 0.14)));
    }
    scene.add(im);
  }
}

// A deciduous street tree (local frame, base at 0, metres at scale 1): a tapered trunk forking into
// four limbs, and a canopy of leaf cards (crossed quads carrying a drawn leaf-cluster texture,
// alpha-cut) around a dark core that hides the gaps. The cards get normals pointing out from the
// canopy centre, so the crown shades like one volume instead of a pile of flat cards; each card is
// built twice (one per side) so both faces keep those normals. Limbed up to ~3.8 m, so the crown
// clears the traffic and the chase camera.
function treeModel() {
  const rand = mulberry32(31);
  const C = new THREE.Vector3(0, 5.4, 0); // canopy centre
  const R = new THREE.Vector3(2.1, 1.6, 2.1); // canopy radii
  const limbs = [0, 1, 2, 3].map((k) => {
    const a = k * (Math.PI / 2) + 0.4 + rand() * 0.5;
    const limb = new THREE.CylinderGeometry(0.045, 0.075, 1.9, 6).translate(0, 0.95, 0);
    limb.rotateZ(0.55 + rand() * 0.25).rotateY(a).translate(0, 3.1, 0);
    return limb;
  });
  const wood = mergeGeometries([new THREE.CylinderGeometry(0.09, 0.16, 3.4, 8).translate(0, 1.7, 0), ...limbs]);
  const core = new THREE.SphereGeometry(1, 12, 9).scale(R.x * 0.5, R.y * 0.5, R.z * 0.5).translate(C.x, C.y, C.z);

  const cards = [];
  const e = new THREE.Euler();
  const n = new THREE.Vector3();
  for (let k = 0; k < 64; k++) {
    // Uniform direction, radius biased towards the surface of the crown.
    const u = rand() * 2 - 1;
    const phi = rand() * Math.PI * 2;
    const r = 0.45 + 0.55 * Math.sqrt(rand());
    const s = Math.sqrt(1 - u * u);
    const pos = new THREE.Vector3(s * Math.cos(phi) * R.x * r, u * R.y * r, s * Math.sin(phi) * R.z * r).add(C);
    const size = 1.3 + rand() * 0.6;
    const quad = new THREE.PlaneGeometry(size, size).applyMatrix4(new THREE.Matrix4().makeRotationFromEuler(e.set(rand() * Math.PI, rand() * Math.PI, rand() * Math.PI)));
    quad.translate(pos.x, pos.y, pos.z);
    const back = quad.clone();
    back.setIndex([...quad.index.array].reverse()); // the other face, wound the other way
    for (const g of [quad, back]) {
      const p = g.attributes.position;
      for (let i = 0; i < p.count; i++) {
        n.set(p.getX(i) - C.x, (p.getY(i) - C.y) * 1.3, p.getZ(i) - C.z).normalize();
        g.attributes.normal.setXYZ(i, n.x, n.y, n.z);
      }
      cards.push(g);
    }
  }
  const leafTex = leafTexture();
  return {
    wood,
    core,
    leaves: mergeGeometries(cards),
    bark: stdMat('#5b4a3c', { roughness: 0.95 }),
    coreMat: stdMat('#4a6b35', { roughness: 1 }),
    leafMat: new THREE.MeshStandardMaterial({ map: leafTex, alphaTest: 0.4, alphaToCoverage: true, roughness: 0.85 }),
    leafDepth: new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, map: leafTex, alphaTest: 0.4 }),
  };
}

// A cluster of leaves on a transparent canvas: a few hundred small ellipses in varied greens, densest
// in the middle and thinning out towards the edge, each with a lighter midrib.
function leafTexture() {
  const S = 256;
  const c = document.createElement('canvas');
  c.width = c.height = S;
  const x = c.getContext('2d');
  const rand = mulberry32(41);
  for (let k = 0; k < 520; k++) {
    const a = rand() * Math.PI * 2;
    const d = Math.sqrt(rand()) * S * 0.43;
    const px = S / 2 + Math.cos(a) * d;
    const py = S / 2 + Math.sin(a) * d;
    const rot = rand() * Math.PI;
    const len = 7 + rand() * 6;
    x.save();
    x.translate(px, py);
    x.rotate(rot);
    x.fillStyle = `hsl(${88 + rand() * 32}, ${38 + rand() * 25}%, ${20 + rand() * 26}%)`;
    x.beginPath();
    x.ellipse(0, 0, len, len * 0.45, 0, 0, Math.PI * 2);
    x.fill();
    x.strokeStyle = 'rgba(200, 230, 150, 0.35)';
    x.lineWidth = 0.8;
    x.beginPath();
    x.moveTo(-len * 0.8, 0);
    x.lineTo(len * 0.8, 0);
    x.stroke();
    x.restore();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

// ---------------------------------------------------------------- vehicles & pedestrians
const carGeo = {
  body: new THREE.BoxGeometry(1, 0.62, 1),
  cabin: new THREE.BoxGeometry(0.56, 0.5, 0.9),
  wheel: new THREE.CylinderGeometry(0.34, 0.34, 0.24, 14).rotateX(Math.PI / 2),
};
const wheelMat = stdMat('#1a1b1d');
const glassMat = new THREE.MeshStandardMaterial({ color: '#1c2631', roughness: 0.15, metalness: 0.5 });
const paint = ['#e8e6e1', '#2f3237', '#8c1c13', '#2f5d8a', '#9aa1a6', '#1f6f5c', '#c9a227'].map(
  (c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.4, metalness: 0.35 }),
);

function makeCar(len, wid, colorIdx) {
  const g = new THREE.Group();
  const body = new THREE.Mesh(carGeo.body, paint[colorIdx % paint.length]);
  body.scale.set(len, 1, wid);
  body.position.y = 0.66;
  const cabin = new THREE.Mesh(carGeo.cabin, glassMat);
  cabin.scale.set(len, 1, wid);
  cabin.position.set(-0.06 * len, 1.22, 0);
  body.castShadow = cabin.castShadow = true;
  g.add(body, cabin);
  g.userData.wheels = [];
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const w = new THREE.Mesh(carGeo.wheel, wheelMat);
      w.position.set(sx * 0.33 * len, 0.34, sz * (wid / 2 - 0.1));
      g.add(w);
      g.userData.wheels.push({ mesh: w, front: sx > 0 });
    }
  }
  g.userData.wheelbase = 0.66 * len;
  g.userData.radius = 0.34;
  return g;
}

// Wheel spin + steering. Bicycle model: road-wheel angle delta = atan(wheelbase * curvature), with the
// curvature taken from the planned path geometry (not from frame-to-frame heading changes, which are
// noisy and frame-rate dependent), then lightly low-passed in real time.
const MAX_STEER = 0.6; // rad at the road wheels
// Steering-wheel angle / road-wheel angle, limited to +-180 degrees of steering-wheel rotation.
// 7.5:1 maps the tightest turn in this city (~24 degrees at the road wheels) to the 180-degree limit;
// the wider left turns use ~120 degrees.
const STEER_RATIO = 7.5;
const MAX_WHEEL_ROT = Math.PI;
function updateDrive(state, kappa, v, simDt, realDt, wheelbase) {
  const target = clamp(Math.atan(wheelbase * kappa), -MAX_STEER, MAX_STEER);
  state.steer = state.steer === undefined ? target : state.steer + (target - state.steer) * (1 - Math.exp(-realDt * 10));
  state.dist = (state.dist || 0) + v * simDt;
  return state;
}
function poseLowPolyWheels(obj, state) {
  for (const w of obj.userData.wheels) w.mesh.rotation.set(0, w.front ? state.steer || 0 : 0, -(state.dist || 0) / obj.userData.radius);
}

const agentObjs = new Map();
for (const v of world.vehicles) {
  if (v.isEgo) continue;
  const obj = makeCar(v.length, v.width, v.color);
  obj.userData.rh = v.heading;
  scene.add(obj);
  agentObjs.set(v.id, obj);
}
// ---------------------------------------------------------------- pedestrians (Man In Suit model)
// Capsules until the model arrives. The model has no skeleton, so the walk is done in the vertex
// shader: legs swing about the hips and arms about the shoulders, each arm against its leg, driven
// by a per-person stride phase. Its parts are plain colours, so they merge into one vertex-coloured
// mesh and the whole crowd is a single InstancedMesh. Suits come in a few dark tones.
const PERSON_URL = '../models/man_in_suit.glb';
const PERSON_HEIGHT = 1.78; // m
// Rest pose in the model frame (metres, feet at y = 0, facing +z); the arms hang outside |x| = armX.
const WALK = { hipY: 0.92, armX: 0.185, shoulderX: 0.22, shoulderY: 1.42, leg: 0.42, arm: 0.32, stride: 1.4 };
const SUIT_TONES = ['#0d1018', '#1c2333', '#2a2c31', '#3b4049', '#2e2924', '#1e2a23'];
const pedGeo = new THREE.CapsuleGeometry(0.24, 1.0, 4, 8);
const pedMat = stdMat('#d97706');
const pedObjs = world.peds.map(() => {
  const m = new THREE.Mesh(pedGeo, pedMat);
  m.castShadow = true;
  scene.add(m);
  return m;
});
const pedState = world.peds.map((p, i) => ({ rh: p.heading, phase: i * 2.4 }));
let crowd = null; // { mesh, walk } once the model has loaded

const glf = (v) => v.toFixed(3); // GLSL float literal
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
function addWalk(material) {
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\n${WALK_GLSL}`)
      .replace('#include <beginnormal_vertex>', '#include <beginnormal_vertex>\n{ vec3 pv; objectNormal = walkLimb(position, pv) * objectNormal; }')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\n{ vec3 pv; mat3 r = walkLimb(position, pv); transformed = pv + r * (position - pv); }')
      .replace('#include <color_vertex>', '#include <color_vertex>\n#ifdef USE_COLOR\nvColor.rgb = mix(vColor.rgb, aSuitColor, aSuit);\n#endif');
  };
  return material;
}

new GLTFLoader().load(
  PERSON_URL,
  (gltf) => {
    gltf.scene.updateMatrixWorld(true);
    const parts = [];
    gltf.scene.traverse((o) => {
      if (!o.isMesh || /floor/i.test(o.name)) return; // the model ships with a floor disc
      let g = o.geometry.clone().applyMatrix4(o.matrixWorld);
      if (g.index) g = g.toNonIndexed();
      if (!g.attributes.normal) g.computeVertexNormals();
      const n = g.attributes.position.count;
      const part = new THREE.BufferGeometry();
      part.setAttribute('position', g.attributes.position);
      part.setAttribute('normal', g.attributes.normal);
      const { r, g: gr, b } = o.material.color;
      part.setAttribute('color', new THREE.Float32BufferAttribute(new Float32Array(n * 3).map((_, i) => [r, gr, b][i % 3]), 3));
      part.setAttribute('aSuit', new THREE.Float32BufferAttribute(new Float32Array(n).fill(o.material.name === 'suit' ? 1 : 0), 1));
      parts.push(part);
    });
    const geo = mergeGeometries(parts);
    geo.computeBoundingBox();
    const bb = geo.boundingBox;
    const s = PERSON_HEIGHT / (bb.max.y - bb.min.y);
    geo.translate(-(bb.min.x + bb.max.x) / 2, -bb.min.y, 0).scale(s, s, s);
    const n = world.peds.length;
    const walk = new THREE.InstancedBufferAttribute(new Float32Array(n * 2), 2).setUsage(THREE.DynamicDrawUsage);
    const tone = new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3);
    const rand = mulberry32(13);
    const c = new THREE.Color();
    for (let i = 0; i < n; i++) {
      c.set(SUIT_TONES[Math.floor(rand() * SUIT_TONES.length)]);
      tone.setXYZ(i, c.r, c.g, c.b);
    }
    geo.setAttribute('aWalk', walk);
    geo.setAttribute('aSuitColor', tone);
    const mesh = new THREE.InstancedMesh(geo, addWalk(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7 })), n);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.customDepthMaterial = addWalk(new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking })); // shadows walk too
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false; // people roam the whole city; a bounding sphere from one frame goes stale
    scene.add(mesh);
    for (const o of pedObjs) scene.remove(o);
    crowd = { mesh, walk };
  },
  undefined,
  (err) => {
    console.error(err);
    toast('Could not load the pedestrian model · people stay as capsules', 6000);
  },
);

const pedM = new THREE.Matrix4();
const pedQ = new THREE.Quaternion();
const PED_UP = new THREE.Vector3(0, 1, 0);
const PED_ONE = new THREE.Vector3(1, 1, 1);
function syncPeds(dt, simDt) {
  const k = 1 - Math.exp(-dt * 10);
  world.peds.forEach((p, i) => {
    const st = pedState[i];
    st.rh = lerpAngle(st.rh, p.heading, k); // round corners instead of snapping
    st.phase += ((p.speed * simDt) / WALK.stride) * Math.PI * 2;
    if (!crowd) {
      pedObjs[i].position.copy(toV3(p.x, p.y, 0.86));
      pedObjs[i].rotation.y = st.rh;
      return;
    }
    // Straight legs swung by angle a lift the feet by hipY (1 - cos a): drop the body by as much.
    const drop = WALK.hipY * (1 - Math.cos(WALK.leg * Math.sin(st.phase)));
    // The model faces +z; rotation.y = heading + 90 degrees turns +z onto the heading.
    crowd.mesh.setMatrixAt(i, pedM.compose(toV3(p.x, p.y, PAVE_TOP - drop), pedQ.setFromAxisAngle(PED_UP, st.rh + Math.PI / 2), PED_ONE));
    crowd.walk.setXY(i, st.phase, 1);
  });
  if (crowd) {
    crowd.mesh.instanceMatrix.needsUpdate = true;
    crowd.walk.needsUpdate = true;
  }
}

// Ego: low-poly placeholder until the Urus has loaded.
const egoGroup = new THREE.Group();
scene.add(egoGroup);
let egoRenderHeading = world.ego.heading;
let egoModel = makeCar(EGO_LENGTH, 2.0, 3);
egoGroup.add(egoModel);
let dims = { L: EGO_LENGTH, W: 2.0, H: 1.65 };
let driverSide = -1; // -1 = left-hand drive (driver on the vehicle's left, -Z in the vehicle frame)
let flipGroup = null;
const cabinLight = new THREE.PointLight('#fff1dc', 0, 3.5);
cabinLight.position.set(0.1, 1.45, 0);
egoGroup.add(cabinLight);

// ---------------------------------------------------------------- cockpit calibration
// Fractions of the car's length / height / width (L 5.11, H 1.672, W 2.215 m), measured on the model.
// Eye: driver seat back at x ~ -0.25 m, roof at 1.57 m.
// Screen: the Urus' own upper infotainment display (below the centre vents), a flat face centred at
// (0.571, 1.067, 0) m with normal (-0.980, 0.197, 0), i.e. 11.4 degrees from vertical, 0.228 m wide
// at its bottom edge and 0.1156 m tall. The navigation canvas sits 2 mm in front of it, same size
// and aspect. (The reclined quad lower down, at (0.423, 0.952, 0), is the climate display.)
const CALIB_DEFAULT = { eyeFwd: -0.024, eyeUp: 0.785, eyeSide: 0.19, scrFwd: 0.11136, scrUp: 0.63845, scrSide: 0.0, scrTilt: 0.1983, scrWidth: 0.228, flip: false, doubleSided: false };
const CALIB_KEY = 'p2p-demo-cockpit-calibration-v4';
let calib = { ...CALIB_DEFAULT };
try {
  calib = { ...CALIB_DEFAULT, ...JSON.parse(localStorage.getItem(CALIB_KEY) || '{}') };
} catch {
  /* storage unavailable: defaults */
}
const saveCalib = () => {
  try {
    localStorage.setItem(CALIB_KEY, JSON.stringify(calib));
  } catch {
    /* ignore */
  }
};

// ---------------------------------------------------------------- in-dash navigation screen
const STATUS = {
  cruise: { text: 'Cruising · choose a destination', color: '#9fb0c0' },
  preview: { text: 'Route ready · press GO', color: '#22d3ee' },
  driving: { text: 'Driving autonomously', color: '#34d399' },
  arrived: { text: 'You have arrived', color: '#34d399' },
  noroute: { text: 'No route to that point', color: '#f87171' },
};
const LIGHT_COLORS = { red: '#ef4444', yellow: '#f59e0b', green: '#22c55e' };
const fmtTime = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`;

class DashScreen {
  constructor() {
    // Same aspect as the Urus upper display (0.228 x 0.1156 m).
    this.W = 1024;
    this.H = 520;
    this.TOP = 52;
    this.FOOT = 70;
    this.MAP_H = this.H - this.TOP - this.FOOT;
    this.defaultScale = this.MAP_H / (2 * (GRID_EXTENT + ROAD_HALF) + 6); // whole road network fits
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.W;
    this.canvas.height = this.H;
    this.ctx = this.canvas.getContext('2d');
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = 8;
    this.mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(1, this.H / this.W),
      new THREE.MeshBasicMaterial({ map: this.texture, toneMapped: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 }),
    );
    this.view = { cx: 0, cy: 0, scale: this.defaultScale };
    this.follow = false;
    this.hover = null;
    this.msg = null;
    this.buttons = [];
  }

  layout() {
    this.mesh.position.set(calib.scrFwd * dims.L, calib.scrUp * dims.H, calib.scrSide * dims.W);
    this.mesh.rotation.set(-calib.scrTilt, -Math.PI / 2, 0, 'YXZ');
    this.mesh.scale.setScalar(calib.scrWidth);
  }

  toPx(x, y) {
    return [this.W / 2 + (x - this.view.cx) * this.view.scale, this.TOP + this.MAP_H / 2 - (y - this.view.cy) * this.view.scale];
  }

  toWorld(px, py) {
    return [this.view.cx + (px - this.W / 2) / this.view.scale, this.view.cy - (py - this.TOP - this.MAP_H / 2) / this.view.scale];
  }

  flash(text) {
    this.msg = { text, until: performance.now() + 2200 };
  }

  pan(dxPx, dyPx) {
    this.follow = false;
    this.view.cx -= dxPx / this.view.scale;
    this.view.cy += dyPx / this.view.scale;
  }

  zoom(factor, pt) {
    const before = pt ? this.toWorld(pt.x, pt.y) : null;
    this.view.scale = clamp(this.view.scale * factor, 0.9, 9);
    if (before && !this.follow) {
      const after = this.toWorld(pt.x, pt.y);
      this.view.cx += before[0] - after[0];
      this.view.cy += before[1] - after[1];
    }
  }

  click(pt) {
    const b = this.buttons.find((k) => pt.x >= k.x && pt.x <= k.x + k.w && pt.y >= k.y && pt.y <= k.y + k.h);
    if (b) {
      if (!b.enabled) return;
      if (b.id === 'go' && world.go()) toast('Driving to destination');
      if (b.id === 'cancel') world.cancel();
      if (b.id === 'follow') {
        this.follow = !this.follow;
        if (!this.follow) this.view = { cx: 0, cy: 0, scale: this.defaultScale };
        else this.view.scale = Math.max(this.view.scale, 4.5);
      }
      return;
    }
    if (pt.y < this.TOP || pt.y > this.TOP + this.MAP_H) return;
    const [x, y] = this.toWorld(pt.x, pt.y);
    const r = world.setDestination(x, y);
    if (!r.ok) this.flash(r.reason === 'offroad' ? 'Pick a point on a road' : 'No route to that point');
    else this.flash(`A* explored ${r.expanded} lanes · ${Math.round(r.length)} m`);
  }

  strokePath(pts) {
    const c = this.ctx;
    c.beginPath();
    pts.forEach((p, i) => {
      const [x, y] = this.toPx(p.x, p.y);
      if (i) c.lineTo(x, y);
      else c.moveTo(x, y);
    });
    c.stroke();
  }

  drawCar(v, color, isEgo) {
    const c = this.ctx;
    const [x, y] = this.toPx(v.x, v.y);
    const L = Math.max(isEgo ? 16 : 8, v.length * this.view.scale);
    const Wd = Math.max(isEgo ? 11 : 5, v.width * this.view.scale);
    c.save();
    c.translate(x, y);
    c.rotate(-v.heading);
    c.fillStyle = color;
    c.beginPath();
    c.moveTo(L / 2, 0);
    c.lineTo(-L / 2, Wd / 2);
    c.lineTo(-L * 0.3, 0);
    c.lineTo(-L / 2, -Wd / 2);
    c.closePath();
    c.fill();
    if (isEgo) {
      c.strokeStyle = '#22d3ee';
      c.lineWidth = 2.5;
      c.stroke();
    }
    c.restore();
  }

  draw() {
    const c = this.ctx;
    const { W, H, TOP, MAP_H } = this;
    const ego = world.ego;
    if (this.follow) {
      this.view.cx = ego.x;
      this.view.cy = ego.y;
    }
    c.textBaseline = 'middle';
    c.fillStyle = '#0a0e13';
    c.fillRect(0, 0, W, H);

    // header
    c.fillStyle = '#111821';
    c.fillRect(0, 0, W, TOP);
    c.textAlign = 'left';
    c.fillStyle = '#e6edf3';
    c.font = '600 28px system-ui, -apple-system, "Segoe UI", sans-serif';
    c.fillText('Navigation', 28, TOP / 2);
    const st = STATUS[world.status];
    c.textAlign = 'center';
    c.font = '500 23px system-ui, -apple-system, "Segoe UI", sans-serif';
    c.fillStyle = st.color;
    c.fillText(st.text, W / 2 + 40, TOP / 2);
    c.textAlign = 'right';
    c.fillStyle = '#9fb0c0';
    c.fillText(`${Math.round(ego.v * 3.6)} km/h`, W - 28, TOP / 2);

    // map
    c.save();
    c.beginPath();
    c.rect(0, TOP, W, MAP_H);
    c.clip();
    c.fillStyle = '#0d141c';
    c.fillRect(0, TOP, W, MAP_H);
    for (const bl of city.blocks) {
      const [x0, y0] = this.toPx(bl.x0 + ROAD_HALF, bl.y1 - ROAD_HALF);
      const [x1, y1] = this.toPx(bl.x1 - ROAD_HALF, bl.y0 + ROAD_HALF);
      c.fillStyle = bl.park ? '#12241a' : '#151f2a';
      c.fillRect(x0, y0, x1 - x0, y1 - y0);
    }
    c.lineCap = 'round';
    c.lineJoin = 'round';
    c.strokeStyle = '#2c3848';
    c.lineWidth = ROAD_HALF * 2 * this.view.scale;
    c.beginPath();
    for (const [a, b] of city.roads) {
      const [ax, ay] = this.toPx(a.x, a.y);
      const [bx, by] = this.toPx(b.x, b.y);
      c.moveTo(ax, ay);
      c.lineTo(bx, by);
    }
    c.stroke();
    c.strokeStyle = '#4b5b6e';
    c.lineWidth = 1.5;
    c.setLineDash([8, 8]);
    c.beginPath();
    for (const [a, b] of city.roads) {
      const [ax, ay] = this.toPx(a.x, a.y);
      const [bx, by] = this.toPx(b.x, b.y);
      c.moveTo(ax, ay);
      c.lineTo(bx, by);
    }
    c.stroke();
    c.setLineDash([]);

    if (world.route && world.status === 'preview') {
      c.strokeStyle = 'rgba(139, 92, 246, 0.6)';
      c.lineWidth = 4;
      for (const id of world.route.expanded) this.strokePath(city.lanes[id].pts);
    }
    const rp = world.routePoints(3);
    if (rp.length > 1) {
      c.strokeStyle = '#22d3ee';
      c.lineWidth = 7;
      this.strokePath(rp);
    }
    for (const lane of city.lanes) {
      if (lane.kind !== 'road') continue;
      const e = lane.pts[lane.pts.length - 1];
      const [x, y] = this.toPx(e.x, e.y);
      c.fillStyle = LIGHT_COLORS[lightState(city, lane.approachKey, world.t)];
      c.beginPath();
      c.arc(x, y, 4, 0, Math.PI * 2);
      c.fill();
    }
    c.fillStyle = '#f59e0b';
    for (const p of world.peds) {
      const [x, y] = this.toPx(p.x, p.y);
      c.beginPath();
      c.arc(x, y, 3, 0, Math.PI * 2);
      c.fill();
    }
    for (const v of world.vehicles) if (!v.isEgo) this.drawCar(v, '#93a6ba', false);
    if (world.dest) {
      const [x, y] = this.toPx(world.dest.x, world.dest.y);
      c.fillStyle = '#ef4444';
      c.beginPath();
      c.arc(x, y - 22, 11, Math.PI, 0);
      c.lineTo(x, y);
      c.closePath();
      c.fill();
      c.fillStyle = '#fff';
      c.beginPath();
      c.arc(x, y - 22, 4.5, 0, Math.PI * 2);
      c.fill();
    }
    this.drawCar(ego, '#ffffff', true);

    if (world.status === 'cruise' || (this.msg && performance.now() < this.msg.until)) {
      const text = this.msg && performance.now() < this.msg.until ? this.msg.text : 'Tap a road to choose a destination';
      c.font = '500 22px system-ui, -apple-system, "Segoe UI", sans-serif';
      const tw = c.measureText(text).width + 36;
      c.fillStyle = 'rgba(10, 14, 19, 0.82)';
      c.beginPath();
      c.roundRect(W / 2 - tw / 2, TOP + 14, tw, 40, 20);
      c.fill();
      c.fillStyle = '#e6edf3';
      c.textAlign = 'center';
      c.fillText(text, W / 2, TOP + 34);
    }
    c.restore();

    // footer
    const fy = TOP + MAP_H;
    c.fillStyle = '#111821';
    c.fillRect(0, fy, W, H - fy);
    this.buttons = [
      { id: 'go', label: 'GO', x: 24, enabled: world.status === 'preview', primary: true },
      { id: 'cancel', label: 'Cancel', x: 214, enabled: ['preview', 'driving', 'noroute'].includes(world.status) },
      { id: 'follow', label: this.follow ? 'Whole city' : 'Follow car', x: 404, enabled: true },
    ].map((b) => ({ ...b, y: fy + 12, w: 170, h: 48 }));
    c.font = '600 22px system-ui, -apple-system, "Segoe UI", sans-serif';
    c.textAlign = 'center';
    for (const b of this.buttons) {
      const hover = this.hover && this.hover.x >= b.x && this.hover.x <= b.x + b.w && this.hover.y >= b.y && this.hover.y <= b.y + b.h;
      c.fillStyle = !b.enabled ? '#151c25' : b.primary ? (hover ? '#67e8f9' : '#22d3ee') : hover ? '#2b394a' : '#1f2a37';
      c.beginPath();
      c.roundRect(b.x, b.y, b.w, b.h, 12);
      c.fill();
      c.fillStyle = !b.enabled ? '#4b5868' : b.primary ? '#06202a' : '#e6edf3';
      c.fillText(b.label, b.x + b.w / 2, b.y + b.h / 2);
    }
    let info = '';
    if (world.status === 'preview' && world.route) info = `${Math.round(world.route.length)} m · ETA ${fmtTime(world.route.length / 8.5)}`;
    if (world.status === 'driving') {
      const d = Math.max(0, world.distToDest() ?? 0);
      info = `${Math.round(d)} m left · ETA ${fmtTime(d / Math.max(ego.v, 6))}`;
    }
    c.textAlign = 'right';
    c.fillStyle = '#c9d4df';
    c.font = '500 22px system-ui, -apple-system, "Segoe UI", sans-serif';
    c.fillText(info, W - 28, fy + 36);
    this.texture.needsUpdate = true;
  }
}
const dash = new DashScreen();
egoGroup.add(dash.mesh);
dash.layout();

// ---------------------------------------------------------------- Urus model
// `frontRe` names a part that sits in the front half of the car (engine bay, headlights).
function normalizeModel(root, targetLen, frontRe = /Engine/i) {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  const lengthAxis = size.z >= size.x ? 'z' : 'x';
  const partCenter = (re) => {
    const b = new THREE.Box3();
    root.traverse((o) => {
      if (!o.isMesh) return;
      for (let p = o; p; p = p.parent) {
        if (re.test(p.name)) {
          b.expandByObject(o);
          return;
        }
      }
    });
    return b.isEmpty() ? null : b.getCenter(new THREE.Vector3());
  };
  const front = partCenter(frontRe);
  const belt = partCenter(/SeatBelt/i); // seat belts = driver side
  const fwdSign = front ? Math.sign(front[lengthAxis] - center[lengthAxis]) || 1 : 1;
  const s = targetLen / size[lengthAxis];
  const offset = new THREE.Group();
  root.position.sub(new THREE.Vector3(center.x, box.min.y, center.z));
  offset.add(root);
  offset.scale.setScalar(s);
  const rot = new THREE.Group();
  rot.add(offset);
  rot.rotation.y = lengthAxis === 'z' ? (fwdSign > 0 ? Math.PI / 2 : -Math.PI / 2) : fwdSign > 0 ? 0 : Math.PI;
  let side = -1;
  if (belt) {
    const b = belt.clone().sub(new THREE.Vector3(center.x, box.min.y, center.z)).multiplyScalar(s).applyEuler(rot.rotation);
    side = Math.sign(b.z) || -1;
  }
  return { group: rot, dims: { L: targetLen, W: size[lengthAxis === 'z' ? 'x' : 'z'] * s, H: size.y * s }, side };
}

// The Urus wheels are 416 separate meshes under "Wheels" (104 per wheel); brake calipers are separate.
// The steering wheel is merged into the interior mesh, so it is cut out with a cylinder test.
// Measured on the model (vehicle frame: x forward, y up, z right; metres):
// - `center` / `radius` / `hMin..hMax`: the cylinder that selects the wheel's parts.
// - `axis`: the column axis, tilted 22 degrees. The rim is planar about it (its axial offset does
//   not vary around the rim).
// - `pivot`: the centre of the rim, from a circle fit to its outer edge with the flat bottom left
//   out. Rim radius 0.187 m, fit residual 7 mm, centred laterally to 0.1 mm; the badge sits on it.
//   This is 4.6 cm above the cylinder centre. Turning about the cylinder centre instead dropped the
//   wheel ~9 cm at half a turn.
const STEER = {
  center: new THREE.Vector3(0.397, 1.065, -0.395),
  pivot: new THREE.Vector3(0.4145, 1.1075, -0.395),
  axis: new THREE.Vector3(-0.925, 0.381, 0).normalize(), // points from the dashboard towards the driver
  radius: 0.245,
  hMin: -0.07,
  hMax: 0.07,
};
let steerOverride = null; // debug: fixed steering-wheel angle (rad), set from the console
let urusRig = null;
const egoDrive = {};

function rigUrus(root) {
  // Refresh the whole chain (ego group included): world matrices may be stale if no frame has
  // rendered since the ego last moved, and every measurement below is relative to `root`.
  root.updateWorldMatrix(true, true);
  const toRoot = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const rig = { wheels: [], steering: null, radius: 0.395, wheelbase: 3.0 };

  // Road wheels: group meshes by quadrant, then add steer (yaw) and spin (roll) pivots.
  const parts = { FL: [], FR: [], RL: [], RR: [] };
  const calipers = { FL: [], FR: [], RL: [], RR: [] };
  const c = new THREE.Vector3();
  const others = [];
  root.traverse((o) => {
    if (!o.isMesh) return;
    let wheel = false;
    let caliper = false;
    for (let p = o; p && p !== root; p = p.parent) {
      if (/^Wheels/i.test(p.name)) wheel = true;
      if (/Caliper/i.test(p.name)) caliper = true;
    }
    if (!wheel && !caliper) {
      others.push(o);
      return;
    }
    new THREE.Box3().setFromObject(o).getCenter(c).applyMatrix4(toRoot);
    const key = (c.x > 0 ? 'F' : 'R') + (c.z < 0 ? 'L' : 'R');
    (caliper ? calipers : parts)[key].push(o);
  });
  const centres = {};
  for (const key of Object.keys(parts)) {
    if (!parts[key].length) continue;
    const bb = new THREE.Box3();
    for (const o of parts[key]) bb.union(new THREE.Box3().setFromObject(o));
    const centre = bb.getCenter(new THREE.Vector3()).applyMatrix4(toRoot);
    centres[key] = centre;
    const steer = new THREE.Group();
    steer.position.copy(centre);
    const spin = new THREE.Group();
    steer.add(spin);
    root.add(steer);
    root.updateWorldMatrix(true, true);
    for (const o of parts[key]) spin.attach(o);
    for (const o of calipers[key]) steer.attach(o);
    rig.wheels.push({ key, steer, spin, front: key[0] === 'F' });
    rig.radius = (bb.max.y - bb.min.y) / 2;
  }
  if (centres.FL && centres.RL) rig.wheelbase = centres.FL.x - centres.RL.x;

  // Steering wheel: move whole mesh islands (connected parts) that lie mostly inside the cylinder
  // into meshes under a rotating pivot. Working per island, never per triangle, means no part is
  // cut in half; column-mounted parts (paddles, stalks) are mostly outside and stay put.
  const pivot = new THREE.Group();
  pivot.position.copy(STEER.pivot);
  const inner = new THREE.Group();
  inner.position.copy(STEER.pivot).negate();
  pivot.add(inner);
  const v = new THREE.Vector3();
  const d = new THREE.Vector3();
  let moved = 0;
  for (const o of others) {
    const g = o.geometry;
    const pos = g.attributes.position;
    if (!pos) continue;
    const M = new THREE.Matrix4().multiplyMatrices(toRoot, o.matrixWorld);
    const inside = new Uint8Array(pos.count);
    const weldKey = new Array(pos.count);
    let any = 0;
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(M);
      weldKey[i] = `${Math.round(v.x * 2000)},${Math.round(v.y * 2000)},${Math.round(v.z * 2000)}`;
      d.subVectors(v, STEER.center);
      const h = d.dot(STEER.axis);
      const r = d.addScaledVector(STEER.axis, -h).length();
      if (h > STEER.hMin && h < STEER.hMax && r < STEER.radius) {
        inside[i] = 1;
        any++;
      }
    }
    if (any < 3) continue;
    const idx = g.index ? g.index.array : null;
    const triCount = (idx ? idx.length : pos.count) / 3;
    const corner = (t, k) => (idx ? idx[3 * t + k] : 3 * t + k);

    // Union-find over vertices welded by position (UV/normal seams split vertices, not parts).
    const weldId = new Int32Array(pos.count);
    const ids = new Map();
    for (let i = 0; i < pos.count; i++) {
      let id = ids.get(weldKey[i]);
      if (id === undefined) {
        id = ids.size;
        ids.set(weldKey[i], id);
      }
      weldId[i] = id;
    }
    const parent = new Int32Array(ids.size).map((_, i) => i);
    const find = (x) => {
      while (parent[x] !== x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    };
    for (let t = 0; t < triCount; t++) {
      const ra = find(weldId[corner(t, 0)]);
      parent[find(weldId[corner(t, 1)])] = ra;
      parent[find(weldId[corner(t, 2)])] = ra;
    }
    const total = new Map();
    const hits = new Map();
    for (let i = 0; i < pos.count; i++) {
      const root = find(weldId[i]);
      total.set(root, (total.get(root) || 0) + 1);
      if (inside[i]) hits.set(root, (hits.get(root) || 0) + 1);
    }
    const take = new Set();
    for (const [root, n] of hits) if (n / total.get(root) >= 0.6) take.add(root);
    if (!take.size) continue;

    const keep = [];
    const cut = [];
    for (let t = 0; t < triCount; t++) {
      const a = corner(t, 0);
      const b = corner(t, 1);
      const e = corner(t, 2);
      (take.has(find(weldId[a])) ? cut : keep).push(a, b, e);
    }
    if (!cut.length) continue;
    const IndexArray = pos.count > 65535 ? Uint32Array : Uint16Array;
    const wg = new THREE.BufferGeometry();
    for (const [name, attr] of Object.entries(g.attributes)) wg.setAttribute(name, attr);
    wg.setIndex(new THREE.BufferAttribute(new IndexArray(cut), 1));
    wg.computeBoundingSphere();
    g.setIndex(new THREE.BufferAttribute(new IndexArray(keep), 1));
    g.computeBoundingSphere();
    const wm = new THREE.Mesh(wg, o.material);
    wm.matrixAutoUpdate = false;
    wm.matrix.copy(M);
    wm.castShadow = true;
    wm.name = `steering-wheel-part:${o.name}`;
    inner.add(wm);
    moved += cut.length / 3;
  }
  if (moved > 200) {
    root.add(pivot);
    rig.steering = { pivot, axis: STEER.axis.clone(), triangles: moved };
  }
  return rig;
}

// Splits meshes that hold all four wheels in one geometry (the Clio: tyres, rims, bolts and brake
// discs are one mesh each) into per-wheel meshes under steer (yaw) and spin (roll) pivots. Each
// triangle goes to the wheel whose quadrant holds its centroid (normalized vehicle frame: x > 0
// front, z < 0 left) and each wheel gets a compact copy of the vertices it uses, so its bounds are
// tight. Pivots are named, so clones of `root` can find their own.
const WHEEL_KEYS = ['FL', 'FR', 'RL', 'RR'];

// Copy of `g` with only the triangles in `tris` (vertex indices into `g`) and the vertices they use.
function subGeometry(g, tris) {
  const remap = new Map();
  const used = [];
  const index = tris.map((i) => {
    let j = remap.get(i);
    if (j === undefined) {
      j = used.length;
      remap.set(i, j);
      used.push(i);
    }
    return j;
  });
  const out = new THREE.BufferGeometry();
  const get = ['getX', 'getY', 'getZ', 'getW'];
  for (const [name, attr] of Object.entries(g.attributes)) {
    const n = attr.itemSize;
    const arr = new Float32Array(used.length * n); // getX..getW return de-normalized values
    used.forEach((i, j) => {
      for (let k = 0; k < n; k++) arr[j * n + k] = attr[get[k]](i);
    });
    out.setAttribute(name, new THREE.BufferAttribute(arr, n));
  }
  out.setIndex(index);
  out.computeBoundingBox();
  out.computeBoundingSphere();
  return out;
}
function rigSplitWheels(root, { spin: spinRe, steer: steerRe, tyre: tyreRe }) {
  root.updateWorldMatrix(true, true);
  const toRoot = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const matches = (o, re) => {
    for (let p = o; p && p !== root; p = p.parent) if (re.test(p.name)) return true;
    return false;
  };
  const parts = [];
  root.traverse((o) => {
    if (!o.isMesh) return;
    const spin = matches(o, spinRe);
    if (spin || matches(o, steerRe)) parts.push({ o, spin, tyre: matches(o, tyreRe) });
  });
  const tyreBox = Object.fromEntries(WHEEL_KEYS.map((k) => [k, new THREE.Box3()]));
  const anyBox = Object.fromEntries(WHEEL_KEYS.map((k) => [k, new THREE.Box3()]));
  const pieces = [];
  const v = new THREE.Vector3();
  for (const { o, spin, tyre } of parts) {
    const g = o.geometry;
    const pos = g.attributes.position;
    const M = new THREE.Matrix4().multiplyMatrices(toRoot, o.matrixWorld);
    const P = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) v.fromBufferAttribute(pos, i).applyMatrix4(M).toArray(P, 3 * i);
    const idx = g.index ? g.index.array : null;
    const triCount = (idx ? idx.length : pos.count) / 3;
    const lists = Object.fromEntries(WHEEL_KEYS.map((k) => [k, []]));
    for (let t = 0; t < triCount; t++) {
      const a = idx ? idx[3 * t] : 3 * t;
      const b = idx ? idx[3 * t + 1] : 3 * t + 1;
      const c = idx ? idx[3 * t + 2] : 3 * t + 2;
      const key = (P[3 * a] + P[3 * b] + P[3 * c] > 0 ? 'F' : 'R') + (P[3 * a + 2] + P[3 * b + 2] + P[3 * c + 2] < 0 ? 'L' : 'R');
      lists[key].push(a, b, c);
      for (const i of [a, b, c]) {
        v.fromArray(P, 3 * i);
        anyBox[key].expandByPoint(v);
        if (tyre) tyreBox[key].expandByPoint(v);
      }
    }
    for (const key of WHEEL_KEYS) {
      if (lists[key].length) pieces.push({ key, spin, geometry: subGeometry(g, lists[key]), material: o.material, M, name: o.name });
    }
  }
  const rig = { wheels: [], radius: 0.3, wheelbase: 2.5 };
  const centres = {};
  for (const key of WHEEL_KEYS) {
    const box = tyreBox[key].isEmpty() ? anyBox[key] : tyreBox[key];
    if (box.isEmpty()) continue;
    const centre = box.getCenter(new THREE.Vector3());
    centres[key] = centre;
    const steer = new THREE.Group();
    steer.name = `wheel-steer:${key}`;
    steer.position.copy(centre);
    const spin = new THREE.Group();
    spin.name = `wheel-spin:${key}`;
    steer.add(spin);
    root.add(steer);
    const toPivot = new THREE.Matrix4().makeTranslation(-centre.x, -centre.y, -centre.z);
    for (const p of pieces) {
      if (p.key !== key) continue;
      const m = new THREE.Mesh(p.geometry, p.material);
      m.name = `${p.name}:${key}`;
      m.matrixAutoUpdate = false;
      m.matrix.multiplyMatrices(toPivot, p.M);
      (p.spin ? spin : steer).add(m);
    }
    rig.wheels.push({ key, steer, spin, front: key[0] === 'F' });
    rig.radius = (box.max.y - box.min.y) / 2;
  }
  for (const { o } of parts) o.removeFromParent();
  if (centres.FL && centres.RL) rig.wheelbase = centres.FL.x - centres.RL.x;
  return rig;
}

// Finds the wheel pivots of a clone of a model rigged by rigSplitWheels.
function findWheelRig(obj, template) {
  const wheels = [];
  for (const key of WHEEL_KEYS) {
    const steer = obj.getObjectByName(`wheel-steer:${key}`);
    if (steer) wheels.push({ key, steer, spin: steer.getObjectByName(`wheel-spin:${key}`), front: key[0] === 'F' });
  }
  return { wheels, radius: template.radius, wheelbase: template.wheelbase };
}

function poseRig(rig, state) {
  for (const w of rig.wheels) {
    w.spin.rotation.z = -(state.dist || 0) / rig.radius;
    w.steer.rotation.y = w.front ? state.steer || 0 : 0;
  }
  if (rig.steering) {
    const rot = steerOverride ?? clamp((state.steer || 0) * STEER_RATIO, -MAX_WHEEL_ROT, MAX_WHEEL_ROT);
    rig.steering.pivot.quaternion.setFromAxisAngle(rig.steering.axis, rot);
  }
}

function applyMaterialSides() {
  if (!flipGroup) return;
  flipGroup.traverse((o) => {
    if (!o.isMesh) return;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
      if (m.userData.origSide === undefined) m.userData.origSide = m.side;
      m.side = calib.doubleSided ? THREE.DoubleSide : m.userData.origSide;
      m.needsUpdate = true;
    }
  });
}

// ---------------------------------------------------------------- cabin props
// Fuzzy dice hanging from the rear-view mirror, swinging with the car, and a takeaway coffee in the
// cup holder. Positions in the Urus frame (x forward, y up, z right; metres), found by raycasting
// the interior: the mirror glass is at x 0.475, its lower edge at y 1.43, centred on z = 0, with
// the windscreen ~0.65 behind it at that height; the cup holder is a 7 cm deep recess in the
// console at x 0.09-0.24, z 0.02-0.085, with its floor at y 0.79.
const CABIN = { pivot: new THREE.Vector3(0.545, 1.495, 0.02), cup: new THREE.Vector3(0.19, 0.79, 0.052) };
// Each die is a pendulum hanging from the mirror arm, pushed by the car's acceleration as felt
// inside it: backwards when speeding up, forwards when braking, outwards in a turn.
const DICE = { size: 0.062, strings: [0.105, 0.15], damping: 1.3, maxFwd: 0.85, maxBack: 1.1, maxSide: 1.1 };
let cabinProps = null;

// A die face: red felt (fibre noise), white pips with soft edges. Opposite faces add up to 7.
function diceFaceTexture(n) {
  const S = 128;
  const c = document.createElement('canvas');
  c.width = c.height = S;
  const x = c.getContext('2d');
  const rand = mulberry32(50 + n);
  x.fillStyle = '#b3121c';
  x.fillRect(0, 0, S, S);
  for (let k = 0; k < 2600; k++) {
    x.fillStyle = `rgba(${rand() < 0.5 ? '255,90,90' : '60,0,0'},${0.08 + rand() * 0.12})`;
    x.fillRect(rand() * S, rand() * S, 1 + rand() * 2, 1 + rand() * 2);
  }
  const P = { 1: [[0.5, 0.5]], 2: [[0.27, 0.27], [0.73, 0.73]], 3: [[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]], 4: [[0.27, 0.27], [0.73, 0.27], [0.27, 0.73], [0.73, 0.73]] };
  P[5] = [...P[4], [0.5, 0.5]];
  P[6] = [...P[4], [0.27, 0.5], [0.73, 0.5]];
  for (const [u, v] of P[n]) {
    const g = x.createRadialGradient(u * S, v * S, 0, u * S, v * S, S * 0.1);
    g.addColorStop(0, '#f6f1ea');
    g.addColorStop(0.75, '#efe8de');
    g.addColorStop(1, 'rgba(239,232,222,0)');
    x.fillStyle = g;
    x.beginPath();
    x.arc(u * S, v * S, S * 0.1, 0, Math.PI * 2);
    x.fill();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

function addCabinProps(root) {
  const props = new THREE.Group();
  props.name = 'cabin-props';
  // Dice: BoxGeometry face order is +x, -x, +y, -y, +z, -z.
  const faces = [1, 6, 2, 5, 3, 4].map(
    (n) => new THREE.MeshPhysicalMaterial({ map: diceFaceTexture(n), roughness: 1, sheen: 1, sheenColor: '#ff8a8a', sheenRoughness: 0.7 }),
  );
  const dieGeo = new RoundedBoxGeometry(DICE.size, DICE.size, DICE.size, 3, DICE.size * 0.22);
  const stringMat = new THREE.MeshStandardMaterial({ color: '#e9e4da', roughness: 0.9 });
  const anchor = new THREE.Group();
  anchor.position.copy(CABIN.pivot);
  props.add(anchor);
  const dice = DICE.strings.map((len, i) => {
    const swing = new THREE.Group(); // the pendulum: rotates about the knot on the mirror arm
    const side = i === 0 ? -0.016 : 0.016;
    const end = new THREE.Vector3(i === 0 ? -0.004 : 0.006, -len, side);
    const string = new THREE.Mesh(new THREE.CylinderGeometry(0.0012, 0.0012, end.length(), 5).translate(0, -end.length() / 2, 0), stringMat);
    string.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), end.clone().normalize());
    const die = new THREE.Mesh(dieGeo, faces);
    die.position.copy(end).add(new THREE.Vector3(0, -DICE.size / 2, 0));
    die.rotation.set(0.25 * (i ? -1 : 1), i ? 0.9 : 0.2, 0.15);
    swing.add(string, die);
    anchor.add(swing);
    return { swing, die, len: len + DICE.size / 2, ax: 0, vx: 0, az: 0, vz: 0, twist: i * 2.1, yaw: die.rotation.y };
  });

  // Takeaway coffee: paper cup with a kraft sleeve and a black lid.
  const cup = new THREE.Group();
  const paper = stdMat('#f2efe8', { roughness: 0.75 });
  const R0 = 0.029; // bottom radius
  const R1 = 0.042; // rim radius
  const H = 0.118;
  const r = (y) => R0 + ((R1 - R0) * y) / H;
  const body = new THREE.Mesh(new THREE.CylinderGeometry(R1, R0, H, 28).translate(0, H / 2, 0), paper);
  const sleeve = new THREE.Mesh(new THREE.CylinderGeometry(r(0.085) + 0.0015, r(0.035) + 0.0015, 0.05, 28, 1, true).translate(0, 0.06, 0), stdMat('#9c7650', { roughness: 0.95 }));
  const lidMat = stdMat('#1c1c1e', { roughness: 0.35 });
  const lid = new THREE.Mesh(new THREE.CylinderGeometry(R1 + 0.002, R1 + 0.003, 0.009, 28).translate(0, H + 0.0045, 0), lidMat);
  const dome = new THREE.Mesh(new THREE.CylinderGeometry(R1 - 0.008, R1 - 0.002, 0.009, 28).translate(0, H + 0.0135, 0), lidMat);
  const sip = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.004, 0.005).translate(0, H + 0.018, R1 - 0.016), stdMat('#050505'));
  cup.add(body, sleeve, lid, dome, sip);
  cup.position.copy(CABIN.cup);
  cup.rotation.y = 2.4; // sip hole towards the driver
  props.add(cup);

  props.traverse((o) => {
    if (o.isMesh) o.castShadow = o.receiveShadow = false;
  });
  root.add(props);
  return { props, dice, prevV: null, aLong: 0 };
}

// aLong: forward acceleration; aLeft: v^2 * curvature, towards the inside of a left turn.
function swingDice(p, dt, simDt, v, kappa) {
  if (dt <= 0) return;
  const raw = p.prevV === null || simDt <= 0 ? 0 : (v - p.prevV) / simDt;
  p.prevV = v;
  p.aLong += (clamp(raw, -9, 9) - p.aLong) * (1 - Math.exp(-dt * 10));
  const fx = simDt > 0 ? -p.aLong : 0; // felt in the car frame (x forward, z right)
  const fz = simDt > 0 ? v * v * kappa : 0; // a left turn (kappa > 0) throws them right
  const g = 9.81;
  const steps = 4;
  const h = Math.min(dt, 0.1) / steps;
  for (const d of p.dice) {
    for (let k = 0; k < steps; k++) {
      d.vx += (-(g / d.len) * Math.sin(d.ax) + (fx / d.len) * Math.cos(d.ax) - DICE.damping * d.vx) * h;
      d.vz += (-(g / d.len) * Math.sin(d.az) + (fz / d.len) * Math.cos(d.az) - DICE.damping * d.vz) * h;
      d.ax += d.vx * h;
      d.az += d.vz * h;
      // the windscreen in front, the mirror behind: stop (and lose most speed) at the limits
      if (d.ax > DICE.maxFwd || d.ax < -DICE.maxBack) {
        d.ax = clamp(d.ax, -DICE.maxBack, DICE.maxFwd);
        d.vx *= -0.3;
      }
      if (Math.abs(d.az) > DICE.maxSide) {
        d.az = clamp(d.az, -DICE.maxSide, DICE.maxSide);
        d.vz *= -0.3;
      }
    }
    // Rough road: small knocks, more of them the faster the car goes.
    if (simDt > 0 && v > 1 && Math.random() < dt * (1 + v * 0.25)) {
      d.vx += (Math.random() - 0.5) * 0.5;
      d.vz += (Math.random() - 0.5) * 0.5;
    }
    d.twist += dt * (0.6 + Math.abs(d.vz) * 0.8);
    // rotation.z = +ax swings the die forward (+x); rotation.x = -az swings it right (+z). The
    // die also turns a little on its string.
    d.swing.rotation.set(-d.az, 0, d.ax);
    d.die.rotation.y = d.yaw + Math.sin(d.twist) * 0.35;
  }
}

const loadingEl = $('loading');
new GLTFLoader().load(
  MODEL_URL,
  (gltf) => {
    const n = normalizeModel(gltf.scene, EGO_LENGTH);
    n.group.traverse((o) => {
      if (o.isMesh) {
        o.castShadow = true;
        o.receiveShadow = false;
      }
    });
    flipGroup = new THREE.Group();
    flipGroup.add(n.group);
    egoGroup.remove(egoModel);
    egoModel = flipGroup;
    egoGroup.add(egoModel);
    dims = n.dims;
    driverSide = n.side;
    urusRig = rigUrus(flipGroup);
    cabinProps = addCabinProps(flipGroup);
    console.info(`Urus rig: ${urusRig.wheels.length} wheels, wheelbase ${urusRig.wheelbase.toFixed(2)} m, radius ${urusRig.radius.toFixed(3)} m, steering wheel ${urusRig.steering ? urusRig.steering.triangles + ' triangles' : 'not found'}`);
    if (urusRig.steering && new URLSearchParams(window.location.search).get('debugSteer') === '1') {
      const red = new THREE.MeshStandardMaterial({ color: '#ff2d55', emissive: '#ff2d55', emissiveIntensity: 0.4 });
      urusRig.steering.pivot.traverse((o) => {
        if (o.isMesh) o.material = red;
      });
    }
    flipGroup.rotation.y = calib.flip ? Math.PI : 0;
    applyMaterialSides();
    dash.layout();
    loadingEl.hidden = true;
    toast('Urus loaded · press E to sit in the driver seat');
  },
  (xhr) => {
    if (xhr.total) $('loadPct').textContent = `${Math.round((xhr.loaded / xhr.total) * 100)}%`;
    $('loadBar').style.width = xhr.total ? `${(xhr.loaded / xhr.total) * 100}%` : '30%';
  },
  (err) => {
    console.error(err);
    loadingEl.hidden = true;
    toast('Could not load the Urus model · using a placeholder car', 6000);
  },
);

// ---------------------------------------------------------------- Clio model (every other vehicle)
// Loaded and rigged once, then cloned per vehicle: clones share geometry, materials and textures.
// Until it arrives (or if it fails) the vehicles stay low-poly.
new GLTFLoader().load(
  NPC_MODEL_URL,
  (gltf) => {
    const n = normalizeModel(gltf.scene, NPC_LENGTH, /^FARI_ANTERIORI/); // front headlight units
    const template = new THREE.Group();
    template.add(n.group);
    const rig = rigSplitWheels(template, { spin: /^(RUOTE|CERCHIONE|BULLONI|DISCHI_FRENO)/, steer: /^PINZE_FRENI/, tyre: /^RUOTE/ });
    template.traverse((o) => {
      if (!o.isMesh) return;
      o.castShadow = !o.material.transparent; // tinted glass would cast a solid shadow
      o.receiveShadow = false;
    });
    for (const [id, old] of agentObjs) {
      const obj = template.clone();
      obj.userData = { rh: old.userData.rh, drive: old.userData.drive, wheelbase: rig.wheelbase, rig: findWheelRig(obj, rig) };
      obj.position.copy(old.position);
      obj.rotation.copy(old.rotation);
      scene.remove(old);
      scene.add(obj);
      agentObjs.set(id, obj);
    }
    console.info(`Clio rig: ${rig.wheels.length} wheels, wheelbase ${rig.wheelbase.toFixed(2)} m, radius ${rig.radius.toFixed(3)} m, ${agentObjs.size} vehicles`);
  },
  undefined,
  (err) => {
    console.error(err);
    toast('Could not load the Clio model · other vehicles stay low-poly', 6000);
  },
);

// ---------------------------------------------------------------- buildings (procedural)
// Layout from buildings.js, geometry from architecture.js, facade textures from facades.js. The
// whole city is one merged mesh per material: ten draw calls.
const SLAB_TOP = 0.15;
const buildingInfo = (() => {
  const t0 = performance.now();
  const specs = planBuildings(city.blocks, { rand: mulberry32(7), inset: ROAD_HALF + SIDEWALK });
  const c = new THREE.Color();
  const { buckets, tops } = buildArchitecture(specs, { base: SLAB_TOP, rand: mulberry32(8), color: (hex) => c.set(hex).toArray() });
  const mats = buildingMaterials(renderer);
  const group = new THREE.Group();
  let triangles = 0;
  for (const [key, b] of Object.entries(buckets)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(b.position, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(b.normal, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(b.uv, 2));
    g.setAttribute('color', new THREE.Float32BufferAttribute(b.color, 3));
    g.setIndex(b.index);
    g.computeBoundingSphere();
    const m = new THREE.Mesh(g, mats[key]);
    m.name = `buildings:${key}`;
    m.castShadow = m.receiveShadow = true;
    group.add(m);
    triangles += b.index.length / 3;
  }
  scene.add(group);
  const kinds = {};
  for (const sp of specs) kinds[sp.kind] = (kinds[sp.kind] || 0) + 1;
  console.info(`Buildings: ${specs.length} (${Object.entries(kinds).map(([k, n]) => `${n} ${k}`).join(', ')}), ${triangles} triangles, ${group.children.length} draw calls, built in ${Math.round(performance.now() - t0)} ms`);
  return { specs, group, materials: mats, tops };
})();

// ---------------------------------------------------------------- private jet fly-over
// One jet flies the length of the street the ego is on, head-on or from behind at random, from one
// side of the city to the other; 15 s after it has gone it comes back. Along the street because
// that strip of sky is what the driving cameras see: the buildings hide anything crossing it. It
// flies as low as it safely can: 25 m above the tallest building under its wings (min 70 m).
// The fog would hide it, so it ignores the fog and fades with distance instead, appearing and
// disappearing far out rather than popping in or out.
const JET_URL = '../models/private_jet.glb';
const JET = { speed: 120, reach: 1700, gap: 15, fadeFrom: 1200, fadeTo: 1600, minAltitude: 70, clearance: 25, corridor: 15, firstPass: 4 }; // corridor: half wingspan 13.2 m + 2 m
const jet = { obj: null, mats: [], s: 0, heading: 0, origin: { x: 0, y: 0 }, altitude: 300, wait: JET.firstPass };
const buildingTops = buildingInfo.tops; // [{ x, y, hx, hy, top }] (half extents in x / y)
new GLTFLoader().load(
  JET_URL,
  (gltf) => {
    const turn = new THREE.Group();
    turn.rotation.y = Math.PI; // the model's nose points along -x; here everything travels along +x
    turn.add(gltf.scene);
    jet.obj = new THREE.Group();
    jet.obj.add(turn);
    jet.obj.visible = false;
    gltf.scene.traverse((o) => {
      if (!o.isMesh) return;
      o.castShadow = true; // its shadow sweeps over the street when it passes low
      for (const m of [].concat(o.material)) {
        m.fog = false;
        m.transparent = true;
        jet.mats.push(m);
      }
    });
    scene.add(jet.obj);
  },
  undefined,
  (err) => console.error(err),
);
// Lowest safe altitude along a grid line: clear of every building whose footprint reaches into the
// corridor under the wings.
function jetAltitude(eastWest, line) {
  let top = 0;
  for (const b of buildingTops) if (Math.abs((eastWest ? b.y : b.x) - line) < JET.corridor + (eastWest ? b.hy : b.hx)) top = Math.max(top, b.top);
  return Math.max(JET.minAltitude, top + JET.clearance);
}
function startJetPass() {
  const ego = world.ego;
  const eastWest = Math.abs(Math.cos(ego.heading)) >= Math.abs(Math.sin(ego.heading));
  const line = clamp(Math.round((eastWest ? ego.y : ego.x) / SPACING) * SPACING, -GRID_EXTENT, GRID_EXTENT);
  const ahead = Math.random() < 0.5; // head-on, or from behind
  const along = eastWest ? (Math.cos(ego.heading) > 0 ? 0 : Math.PI) : Math.sin(ego.heading) > 0 ? Math.PI / 2 : -Math.PI / 2;
  jet.heading = ahead ? along + Math.PI : along;
  jet.origin = eastWest ? { x: ego.x, y: line } : { x: line, y: ego.y };
  jet.altitude = jetAltitude(eastWest, line);
  jet.s = -JET.reach;
  jet.obj.visible = true;
}
function updateJet(simDt) {
  if (!jet.obj) return;
  if (!jet.obj.visible) {
    jet.wait -= simDt;
    if (jet.wait <= 0) startJetPass();
    return;
  }
  jet.s += JET.speed * simDt;
  if (jet.s > JET.reach) {
    jet.obj.visible = false;
    jet.wait = JET.gap;
    return;
  }
  jet.obj.position.copy(toV3(jet.origin.x + Math.cos(jet.heading) * jet.s, jet.origin.y + Math.sin(jet.heading) * jet.s, jet.altitude));
  jet.obj.rotation.y = jet.heading;
  const fade = 1 - THREE.MathUtils.smoothstep(jet.obj.position.distanceTo(camera.position), JET.fadeFrom, JET.fadeTo);
  for (const m of jet.mats) m.opacity = fade;
}

// ---------------------------------------------------------------- route ribbon, destination pin
const ribbon = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color: '#22d3ee', transparent: true, opacity: 0.7, depthWrite: false, side: THREE.DoubleSide }));
ribbon.renderOrder = 2;
scene.add(ribbon);
function updateRibbon() {
  const pts = world.routePoints(1.5);
  ribbon.visible = pts.length > 1;
  if (!ribbon.visible) return;
  const pos = [];
  const hw = 0.7;
  const h = 0.07;
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    const l = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    const nx = (-(b.y - a.y) / l) * hw;
    const ny = ((b.x - a.x) / l) * hw;
    const A1 = [a.x + nx, h, -(a.y + ny)];
    const A2 = [a.x - nx, h, -(a.y - ny)];
    const B1 = [b.x + nx, h, -(b.y + ny)];
    const B2 = [b.x - nx, h, -(b.y - ny)];
    pos.push(...A2, ...B2, ...B1, ...A2, ...B1, ...A1);
  }
  ribbon.geometry.dispose();
  ribbon.geometry = new THREE.BufferGeometry();
  ribbon.geometry.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
}

const pin = new THREE.Group();
{
  const m = new THREE.MeshStandardMaterial({ color: '#ef4444', emissive: '#ef4444', emissiveIntensity: 0.6 });
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 3, 8), m);
  pole.position.y = 1.5;
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.5, 20, 14), m);
  ball.position.y = 3.3;
  pin.add(pole, ball);
  scene.add(pin);
}

// ---------------------------------------------------------------- cameras
const CAMS = ['orbit', 'chase', 'top', 'cockpit'];
let camMode = 'orbit';
let prevNonCockpit = 'chase';
const COCKPIT_PITCH = -0.1;
const cockpit = { yaw: 0, pitch: COCKPIT_PITCH, focus: 0, focusTarget: 0 };
const lastEgoPos = new THREE.Vector3();
const tmpV = new THREE.Vector3();
const tmpQ = new THREE.Quaternion();
const tmpM = new THREE.Matrix4();

function setCam(mode) {
  if (mode === camMode) return;
  if (dash.mesh.material.depthTest === false) {
    dash.mesh.material.depthTest = true;
    dash.mesh.renderOrder = 0;
    dash.mesh.material.needsUpdate = true;
  }
  if (mode === 'cockpit' && camMode !== 'cockpit') prevNonCockpit = camMode;
  camMode = mode;
  controls.enabled = mode === 'orbit';
  cockpit.focusTarget = 0;
  cockpit.focus = 0;
  if (mode === 'cockpit') {
    cockpit.yaw = 0;
    cockpit.pitch = COCKPIT_PITCH;
  }
  camera.up.set(0, 1, 0);
  if (mode === 'orbit') {
    controls.target.copy(egoGroup.position);
    camera.position.copy(egoGroup.position).add(new THREE.Vector3(-22, 16, 22));
  }
  camera.fov = mode === 'cockpit' ? 68 : 55;
  camera.near = mode === 'cockpit' ? 0.02 : 0.1;
  camera.updateProjectionMatrix();
  cabinLight.intensity = mode === 'cockpit' ? 1.2 : 0;
  document.querySelectorAll('[data-cam]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.cam === mode)));
  $('btnMap').setAttribute('aria-pressed', 'false');
}

function setFocus(on) {
  if (on && camMode !== 'cockpit') setCam('cockpit');
  cockpit.focusTarget = on ? 1 : 0;
  $('btnMap').setAttribute('aria-pressed', String(on));
}

let firstCameraFrame = true; // start in place: easing in from afar would fly through buildings
function updateCamera(dt) {
  const egoPos = egoGroup.position;
  egoGroup.updateWorldMatrix(false, false); // localToWorld below needs this frame's pose
  const k = firstCameraFrame ? 1 : 1 - Math.exp(-dt * 5);
  firstCameraFrame = false;
  if (camMode === 'orbit') {
    tmpV.subVectors(egoPos, lastEgoPos);
    camera.position.add(tmpV);
    controls.target.add(tmpV);
    controls.update();
  } else if (camMode === 'chase') {
    const want = egoGroup.localToWorld(new THREE.Vector3(-10.5, 4.2, 0));
    camera.position.lerp(want, k);
    camera.lookAt(egoGroup.localToWorld(new THREE.Vector3(6, 1.2, 0)));
  } else if (camMode === 'top') {
    // North-up, like the dashboard map.
    camera.position.lerp(tmpV.copy(egoPos).add(new THREE.Vector3(0, 120, 0)), k);
    camera.up.set(0, 0, -1);
    camera.lookAt(egoPos);
  } else {
    cockpit.focus += (cockpit.focusTarget - cockpit.focus) * (1 - Math.exp(-dt * 6));
    const f = cockpit.focus;
    // While the map is in use, draw the screen on top so cabin parts never hide its buttons.
    const onTop = f > 0.5;
    if (dash.mesh.material.depthTest === onTop) {
      dash.mesh.material.depthTest = !onTop;
      dash.mesh.renderOrder = onTop ? 10 : 0;
      dash.mesh.material.needsUpdate = true;
    }
    const eye = egoGroup.localToWorld(new THREE.Vector3(calib.eyeFwd * dims.L, calib.eyeUp * dims.H, driverSide * calib.eyeSide * dims.W));
    const qEye = egoGroup.getWorldQuaternion(new THREE.Quaternion()).multiply(tmpQ.setFromEuler(new THREE.Euler(cockpit.pitch, cockpit.yaw - Math.PI / 2, 0, 'YXZ')));
    dash.mesh.updateMatrixWorld();
    const scrPos = dash.mesh.getWorldPosition(new THREE.Vector3());
    const normal = new THREE.Vector3(0, 0, 1).applyQuaternion(dash.mesh.getWorldQuaternion(new THREE.Quaternion()));
    const focusPos = scrPos.clone().addScaledVector(normal, calib.scrWidth * 0.62);
    const qFocus = new THREE.Quaternion().setFromRotationMatrix(tmpM.lookAt(focusPos, scrPos, new THREE.Vector3(0, 1, 0)));
    camera.position.lerpVectors(eye, focusPos, f);
    camera.quaternion.slerpQuaternions(qEye, qFocus, f);
  }
  lastEgoPos.copy(egoPos);
  sun.position.copy(egoPos).addScaledVector(SUN_DIR, 400);
  sun.target.position.copy(egoPos);
}

// ---------------------------------------------------------------- input
const raycaster = new THREE.Raycaster();
const ndc = new THREE.Vector2();
function screenHit(ev) {
  ndc.set((ev.clientX / window.innerWidth) * 2 - 1, -(ev.clientY / window.innerHeight) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const hit = raycaster.intersectObject(dash.mesh, false)[0];
  return hit ? { x: hit.uv.x * dash.W, y: (1 - hit.uv.y) * dash.H } : null;
}

let ptr = null;
canvas.addEventListener('pointerdown', (ev) => {
  if (camMode !== 'cockpit') return;
  const pt = screenHit(ev);
  ptr = { x: ev.clientX, y: ev.clientY, moved: false, screen: pt, last: pt };
  canvas.setPointerCapture(ev.pointerId);
});
canvas.addEventListener('pointermove', (ev) => {
  if (camMode !== 'cockpit') return;
  const pt = screenHit(ev);
  dash.hover = pt;
  canvas.style.cursor = pt ? 'pointer' : cockpit.focusTarget ? 'default' : 'grab';
  if (!ptr) return;
  if (Math.hypot(ev.clientX - ptr.x, ev.clientY - ptr.y) > 4) ptr.moved = true;
  if (cockpit.focusTarget === 1 && ptr.screen) {
    if (pt && ptr.last && ptr.last.y > dash.TOP && ptr.last.y < dash.TOP + dash.MAP_H) dash.pan(pt.x - ptr.last.x, pt.y - ptr.last.y);
    ptr.last = pt;
  } else if (cockpit.focusTarget === 0) {
    cockpit.yaw = clamp(cockpit.yaw - ev.movementX * 0.0035, -1.75, 1.75);
    cockpit.pitch = clamp(cockpit.pitch - ev.movementY * 0.0035, -0.6, 0.45);
  }
});
canvas.addEventListener('pointerup', (ev) => {
  if (camMode !== 'cockpit' || !ptr) return;
  const p = ptr;
  ptr = null;
  if (p.moved) return;
  const pt = screenHit(ev);
  if (cockpit.focusTarget === 1) {
    if (pt) dash.click(pt);
    else setFocus(false);
  } else if (pt) setFocus(true);
});
canvas.addEventListener(
  'wheel',
  (ev) => {
    if (camMode !== 'cockpit' || cockpit.focusTarget !== 1) return;
    ev.preventDefault();
    dash.zoom(ev.deltaY < 0 ? 1.15 : 1 / 1.15, screenHit(ev));
  },
  { passive: false },
);

let paused = false;
let simSpeed = 1;
function togglePause() {
  paused = !paused;
  $('btnPause').textContent = paused ? 'Play' : 'Pause';
  $('btnPause').setAttribute('aria-pressed', String(paused));
}
function toggleSpeed() {
  simSpeed = simSpeed === 1 ? 2 : simSpeed === 2 ? 4 : 1;
  $('btnSpeed').textContent = `${simSpeed}×`;
}
function toggleCockpit() {
  setCam(camMode === 'cockpit' ? prevNonCockpit : 'cockpit');
}

window.addEventListener('keydown', (ev) => {
  if (ev.target instanceof HTMLInputElement) return;
  const k = ev.key.toLowerCase();
  if (k === 'c') setCam(CAMS[(CAMS.indexOf(camMode) + 1) % CAMS.length]);
  else if (k === 'e') toggleCockpit();
  else if (k === 'm') setFocus(!(camMode === 'cockpit' && cockpit.focusTarget === 1));
  else if (k === 'escape') setFocus(false);
  else if (k === 'g' && world.go()) toast('Driving to destination');
  else if (k === ' ') {
    ev.preventDefault();
    togglePause();
  } else return;
});
document.querySelectorAll('[data-cam]').forEach((b) => b.addEventListener('click', () => setCam(b.dataset.cam)));
$('btnMap').addEventListener('click', () => setFocus(!(camMode === 'cockpit' && cockpit.focusTarget === 1)));
$('btnPause').addEventListener('click', togglePause);
$('btnSpeed').addEventListener('click', toggleSpeed);

// Calibration panel (the Urus interior is a single mesh, so eye and screen positions are tunable).
const CALIB_SPEC = [
  ['eyeFwd', 'Eye forward', -0.25, 0.25, 0.005],
  ['eyeUp', 'Eye height', 0.45, 0.95, 0.005],
  ['eyeSide', 'Eye to the side', 0, 0.35, 0.005],
  ['scrFwd', 'Screen forward', -0.05, 0.35, 0.005],
  ['scrUp', 'Screen height', 0.35, 0.8, 0.005],
  ['scrSide', 'Screen to the side', -0.2, 0.2, 0.005],
  ['scrTilt', 'Screen tilt', 0, 1.4, 0.005],
  ['scrWidth', 'Screen width (m)', 0.12, 0.6, 0.002],
];
const calibBody = $('calibBody');
for (const [key, label, min, max, step] of CALIB_SPEC) {
  const row = document.createElement('label');
  row.className = 'row';
  row.innerHTML = `<span>${label}</span><input type="range" min="${min}" max="${max}" step="${step}" value="${calib[key]}"><output>${calib[key]}</output>`;
  const input = row.querySelector('input');
  const out = row.querySelector('output');
  input.addEventListener('input', () => {
    calib[key] = Number(input.value);
    out.textContent = input.value;
    dash.layout();
    saveCalib();
  });
  calibBody.appendChild(row);
}
for (const [key, label] of [['flip', 'Flip model 180°'], ['doubleSided', 'Double-sided materials']]) {
  const row = document.createElement('label');
  row.className = 'row check';
  row.innerHTML = `<input type="checkbox" ${calib[key] ? 'checked' : ''}><span>${label}</span>`;
  row.querySelector('input').addEventListener('change', (e) => {
    calib[key] = e.target.checked;
    if (flipGroup) flipGroup.rotation.y = calib.flip ? Math.PI : 0;
    applyMaterialSides();
    saveCalib();
  });
  calibBody.appendChild(row);
}
calibBody.appendChild($('calibReset'));
$('calibReset').addEventListener('click', () => {
  calib = { ...CALIB_DEFAULT };
  saveCalib();
  calibBody.querySelectorAll('input[type=range]').forEach((input, i) => {
    input.value = calib[CALIB_SPEC[i][0]];
    input.nextElementSibling.textContent = input.value;
  });
  calibBody.querySelectorAll('input[type=checkbox]').forEach((input, i) => {
    input.checked = calib[['flip', 'doubleSided'][i]];
  });
  if (flipGroup) flipGroup.rotation.y = 0;
  applyMaterialSides();
  dash.layout();
});

let toastTimer = 0;
function toast(text, ms = 2600) {
  const el = $('toast');
  el.textContent = text;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), ms);
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// ---------------------------------------------------------------- main loop
function syncObjects(dt, simDt) {
  const k = 1 - Math.exp(-dt * 12);
  const ego = world.ego;
  egoRenderHeading = lerpAngle(egoRenderHeading, ego.heading, k);
  egoGroup.position.copy(toV3(ego.x, ego.y));
  egoGroup.rotation.y = egoRenderHeading;
  const egoWheelbase = urusRig ? urusRig.wheelbase : 3.0;
  const egoKappa = world.curvature(ego, egoWheelbase / 2);
  updateDrive(egoDrive, egoKappa, ego.v, simDt, dt, egoWheelbase);
  if (urusRig) poseRig(urusRig, egoDrive);
  if (cabinProps) swingDice(cabinProps, dt, simDt, ego.v, egoKappa);
  else if (egoModel.userData.wheels) poseLowPolyWheels(egoModel, egoDrive);
  for (const v of world.vehicles) {
    if (v.isEgo) continue;
    const obj = agentObjs.get(v.id);
    obj.userData.rh = lerpAngle(obj.userData.rh, v.heading, k);
    obj.position.copy(toV3(v.x, v.y));
    obj.rotation.y = obj.userData.rh;
    obj.userData.drive = updateDrive(obj.userData.drive || {}, world.curvature(v, obj.userData.wheelbase / 2), v.v, simDt, dt, obj.userData.wheelbase);
    if (obj.userData.rig) poseRig(obj.userData.rig, obj.userData.drive);
    else poseLowPolyWheels(obj, obj.userData.drive);
  }
  syncPeds(dt, simDt);
  updateJet(simDt);
  pin.visible = Boolean(world.dest);
  if (world.dest) {
    pin.position.copy(toV3(world.dest.x, world.dest.y, 0.15 + Math.sin(performance.now() / 300) * 0.15));
  }
}

const hud = { cam: $('hudCam'), speed: $('hudSpeed'), status: $('hudStatus'), route: $('hudRoute'), clock: $('hudClock') };
const CAM_NAMES = { orbit: 'Orbit', chase: 'Chase', top: 'Top-down', cockpit: 'Driver seat' };
function updateHud() {
  hud.cam.textContent = CAM_NAMES[camMode];
  hud.speed.textContent = `${Math.round(world.ego.v * 3.6)} km/h`;
  hud.status.textContent = STATUS[world.status].text;
  hud.status.style.color = STATUS[world.status].color;
  const d = world.status === 'driving' ? world.distToDest() : world.route?.length;
  hud.route.textContent = d != null && world.dest ? `${Math.round(Math.max(0, d))} m` : '–';
  hud.clock.textContent = fmtTime(world.t);
}

let last = performance.now();
let acc = 0;
let frameNo = 0;
let ribbonClock = 0;
const STEP = 1 / 60;
function frame() {
  // Measure with performance.now(): rAF timestamps can arrive out of order (background tabs, headless).
  const now = performance.now();
  const dt = clamp((now - last) / 1000, 0, 0.1);
  last = now;
  const t0 = world.t;
  if (!paused) {
    acc += dt * simSpeed;
    let n = 0;
    while (acc >= STEP && n++ < 16) {
      world.step(STEP);
      acc -= STEP;
    }
  }
  syncObjects(dt, world.t - t0);
  updateLights();
  ribbonClock += dt;
  if (ribbonClock > 0.15) {
    ribbonClock = 0;
    updateRibbon();
  }
  updateCamera(dt);
  frameNo++;
  const focused = camMode === 'cockpit' && cockpit.focus > 0.05;
  if (focused || frameNo % 4 === 0) dash.draw();
  if (frameNo % 6 === 0) updateHud();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
// Optional deep links, e.g. ?cam=cockpit&map=1 or ?dest=65,30&go=1
const params = new URLSearchParams(window.location.search);
setCam(CAMS.includes(params.get('cam')) ? params.get('cam') : 'chase');
if (params.get('map') === '1') setFocus(true);
if (params.get('dest')) {
  const [dx, dy] = params.get('dest').split(',').map(Number);
  if (Number.isFinite(dx) && Number.isFinite(dy) && world.setDestination(dx, dy).ok && params.get('go') === '1') world.go();
}
dash.draw();
updateHud();
requestAnimationFrame(frame);

// Handle for debugging from the browser console.
window.p2pDemo = { world, camera, controls, scene, setCam, setFocus, dash, calib, egoGroup, agentObjs, THREE, getDims: () => dims, getRig: () => urusRig, egoDrive, jet, jetPass: startJetPass, getCrowd: () => crowd, setSteer: (rad) => (steerOverride = rad), buildings: buildingInfo, renderer, sun, hemi, getCabin: () => cabinProps };
