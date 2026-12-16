import * as THREE from 'three';

import { mulberry32 } from '../scene/look/random';
import { Corridor, GeoBuf, Path, STEP_M, Y, fromRaw } from './scene-road';
import { Building, SideRoad } from './trip.model';

// One chunk of real surroundings (OpenStreetMap through the backend): building footprints extruded to their
// mapped heights and dressed with the City facades (windows, shopfronts, roofs and parapets; the tint is a
// plausible Los Angeles colour), the side streets as asphalt ribbons with sidewalks, and decorative trees
// placed on open ground (never inside a footprint, on a street or on the route's road).

/** Height used when OSM has none (a typical one/two-storey LA building). */
const DEFAULT_HEIGHT_M = 7;
const SIDE_ROAD_W: Record<string, number> = { motorway: 12, trunk: 11, primary: 11, secondary: 9, tertiary: 8, minor: 7, service: 4.5 };
const SIDEWALK_KINDS = new Set(['primary', 'secondary', 'tertiary', 'minor']);
const BAY: Record<string, number> = { brick: 3.0, stone: 3.3, office: 3.0, deco: 2.7, glass: 1.6 };
const SHOP_BAY = 4.5;
const PAD = 1 / 512;

// Stucco and painted render (cream, sand, white, pastel), brick, concrete offices, glass.
const STUCCO = ['#efe4cf', '#e6d6b8', '#f3ede1', '#ddc7a4', '#e9d3bd', '#d8c3a8', '#eadfc2', '#c9c2b2', '#e3cfae', '#d6c8b8', '#f0dcc4', '#cdbba0', '#e2d9cc', '#d9b79a'];
const BRICK = ['#a5563f', '#934a37', '#b4694e', '#b8a084', '#8c5a45'];
const OFFICE = ['#d2d0ca', '#bdb9b0', '#aaa79f', '#d8d0c0', '#9ca2a8', '#c6c0b4'];
const GLASS = ['#9fb3c6', '#a7bab5', '#b8ad9c', '#b9c2ca', '#8ea5bb', '#aeb9c0'];
const ROOF = ['#6c6d6c', '#5e5f60', '#77746d', '#83817a', '#a39d92', '#8f8a80'];
const TILE_ROOF = ['#a4553a', '#94503a', '#7b6a5c', '#5e5a58', '#8a4a35'];
const SHOP = ['#2f4a3a', '#6a2422', '#1f2d44', '#262626', '#e3dccd', '#24524f', '#8a3a22'];

const lin = new THREE.Color();
const rgb = (hex: string): number[] => lin.set(hex).toArray();

export interface TreeSpot {
  x: number;
  z: number;
  kind: 0 | 1 | 2; // palm, tree, shrub
  scale: number;
  yaw: number;
}

interface Poly {
  pts: [number, number][]; // scene x, z
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

function pointInPoly(x: number, z: number, p: Poly): boolean {
  if (x < p.minX || x > p.maxX || z < p.minZ || z > p.maxZ) return false;
  let inside = false;
  const P = p.pts;
  for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
    if (P[i][1] > z !== P[j][1] > z && x < ((P[j][0] - P[i][0]) * (z - P[i][1])) / (P[j][1] - P[i][1]) + P[i][0]) inside = !inside;
  }
  return inside;
}

/** Simple grid of items by bounding box. */
class Grid<T> {
  private readonly cells = new Map<number, T[]>();
  constructor(private readonly cell = 25) {}
  private key(ix: number, iz: number) {
    return (ix + 100000) * 200000 + iz + 100000;
  }
  add(item: T, minX: number, minZ: number, maxX: number, maxZ: number): void {
    for (let ix = Math.floor(minX / this.cell); ix <= Math.floor(maxX / this.cell); ix++) {
      for (let iz = Math.floor(minZ / this.cell); iz <= Math.floor(maxZ / this.cell); iz++) {
        const k = this.key(ix, iz);
        let l = this.cells.get(k);
        if (!l) this.cells.set(k, (l = []));
        l.push(item);
      }
    }
  }
  at(x: number, z: number): T[] {
    return this.cells.get(this.key(Math.floor(x / this.cell), Math.floor(z / this.cell))) ?? [];
  }
}

interface Seg {
  ax: number;
  az: number;
  bx: number;
  bz: number;
  half: number;
}

function segDist(x: number, z: number, s: Seg): number {
  const dx = s.bx - s.ax;
  const dz = s.bz - s.az;
  const l2 = dx * dx + dz * dz || 1;
  const t = Math.min(Math.max(((x - s.ax) * dx + (z - s.az) * dz) / l2, 0), 1);
  return Math.hypot(x - s.ax - dx * t, z - s.az - dz * t);
}

export interface ChunkMaterials {
  facades: Record<string, THREE.Material>;
  sideAsphalt: THREE.Material;
  paving: THREE.Material;
  yellow: THREE.Material;
}

/**
 * Builds a chunk a few buildings at a time (`step(budgetMs)`), so a new chunk never stalls a frame.
 * When `done`, `group` holds the meshes and `trees` the tree spots.
 */
export class ChunkBuilder {
  readonly group = new THREE.Group();
  trees: TreeSpot[] = [];
  done = false;
  private readonly bufs = new Map<string, GeoBuf>();
  private readonly polys: Poly[] = [];
  private readonly polyGrid = new Grid<Poly>();
  private readonly segGrid = new Grid<Seg>(20);
  private next = 0;
  private phase = 0;
  private readonly rand: () => number;
  /** Buildings kept: not on the route's road (OSM footprints overlapping our drawn carriageways are hidden). */
  private readonly buildings: Building[];
  private readonly roads: SideRoad[];

  constructor(
    data: { buildings: Building[]; roads: SideRoad[] },
    private readonly corridor: Corridor,
    private readonly path: Path,
    private readonly chunk: number,
    private readonly chunkM: number,
    private readonly mats: ChunkMaterials,
  ) {
    this.rand = mulberry32(1000 + chunk);
    this.buildings = data.buildings.filter((b) => b.ring.length >= 4);
    this.roads = data.roads;
  }

  private buf(key: string): GeoBuf {
    let b = this.bufs.get(key);
    if (!b) this.bufs.set(key, (b = new GeoBuf()));
    return b;
  }

  step(budgetMs: number): void {
    if (this.done) return;
    const t0 = performance.now();
    if (this.phase === 0) {
      this.sideRoads();
      this.phase = 1;
    }
    while (this.phase === 1 && this.next < this.buildings.length) {
      this.building(this.buildings[this.next++]);
      if (performance.now() - t0 > budgetMs) return;
    }
    if (this.phase === 1) {
      this.phase = 2;
      if (performance.now() - t0 > budgetMs * 0.5) return;
    }
    this.placeTrees();
    this.finish();
  }

  dispose(): void {
    this.group.traverse((o) => {
      const g = (o as THREE.Mesh).geometry;
      if (g && !g.userData['shared']) g.dispose();
    });
    this.group.clear();
  }

  private finish(): void {
    for (const [key, b] of this.bufs) {
      const g = b.geometry();
      if (!g) continue;
      const mat = key === 'side' ? this.mats.sideAsphalt : key === 'walk' ? this.mats.paving : key === 'sideYellow' ? this.mats.yellow : this.mats.facades[key];
      if (!mat) continue;
      const m = new THREE.Mesh(g, mat);
      const ground = key === 'side' || key === 'walk' || key === 'sideYellow';
      m.receiveShadow = true;
      m.castShadow = !ground;
      this.group.add(m);
    }
    this.bufs.clear();
    this.done = true;
  }

  // ------------------------------------------------------------------ side streets

  private sideRoads(): void {
    for (const r of this.roads) {
      const half = (SIDE_ROAD_W[r.kind] ?? 6) / 2;
      const pts = r.ring.map(([x, y]) => [x * 1000, -y * 1000] as [number, number]);
      // Parts of the street on the route's own road (the freeway itself, its other carriageway) are not drawn.
      const off = pts.map(([x, z]) => this.corridor.inRoad(x, z, half));
      let run: [number, number][] = [];
      const flush = () => {
        if (run.length >= 2) this.ribbon(run, half, r.kind);
        run = [];
      };
      pts.forEach((p, i) => {
        if (off[i]) flush();
        else run.push(p);
      });
      flush();
    }
  }

  private ribbon(pts: [number, number][], half: number, kind: string): void {
    const walk = SIDEWALK_KINDS.has(kind);
    const n = pts.length;
    const normals = pts.map((_, i) => {
      const a = pts[Math.max(i - 1, 0)];
      const b = pts[Math.min(i + 1, n - 1)];
      const dx = b[0] - a[0];
      const dz = b[1] - a[1];
      const l = Math.hypot(dx, dz) || 1;
      return [-dz / l, dx / l];
    });
    let dist = 0;
    const band = (buf: GeoBuf, lo: number, hi: number, y: number, tile: number) => {
      const base = buf.count;
      dist = 0;
      for (let i = 0; i < n; i++) {
        if (i) dist += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
        const [nx, nz] = normals[i];
        buf.vert(pts[i][0] + nx * lo, y, pts[i][1] + nz * lo, lo / tile, dist / tile);
        buf.vert(pts[i][0] + nx * hi, y, pts[i][1] + nz * hi, hi / tile, dist / tile);
        if (i) {
          const a = base + (i - 1) * 2;
          buf.idx.push(a, a + 1, a + 3, a, a + 3, a + 2);
        }
      }
    };
    band(this.buf('side'), -half, half, Y.sideRoad, 8);
    if (walk) {
      band(this.buf('walk'), -half - 2.2, -half, Y.sidewalk, 6);
      band(this.buf('walk'), half, half + 2.2, Y.sidewalk, 6);
    }
    if (kind === 'primary' || kind === 'secondary') {
      band(this.buf('sideYellow'), -0.2, -0.08, Y.sideRoad + 0.02, 1);
      band(this.buf('sideYellow'), 0.08, 0.2, Y.sideRoad + 0.02, 1);
    }
    for (let i = 1; i < n; i++) {
      const s: Seg = { ax: pts[i - 1][0], az: pts[i - 1][1], bx: pts[i][0], bz: pts[i][1], half: half + (walk ? 2.2 : 0) };
      const pad = s.half + 4;
      this.segGrid.add(s, Math.min(s.ax, s.bx) - pad, Math.min(s.az, s.bz) - pad, Math.max(s.ax, s.bx) + pad, Math.max(s.az, s.bz) + pad);
    }
  }

  // ------------------------------------------------------------------ buildings

  private building(b: Building): void {
    // Footprint in "plan" coordinates (x east, y north), counter-clockwise, without the closing point.
    let ring = b.ring.map(([x, y]) => [x * 1000, y * 1000] as [number, number]);
    const f = ring[0];
    const l = ring[ring.length - 1];
    if (Math.abs(f[0] - l[0]) < 1e-6 && Math.abs(f[1] - l[1]) < 1e-6) ring = ring.slice(0, -1);
    if (ring.length < 3) return;
    let area = 0;
    let cx = 0;
    let cy = 0;
    for (let i = 0; i < ring.length; i++) {
      const [x0, y0] = ring[i];
      const [x1, y1] = ring[(i + 1) % ring.length];
      area += x0 * y1 - x1 * y0;
      cx += x0;
      cy += y0;
    }
    area /= 2;
    if (Math.abs(area) < 4) return;
    if (area < 0) ring.reverse();
    cx /= ring.length;
    cy /= ring.length;
    if (this.corridor.inRoad(cx, -cy)) return;
    area = Math.abs(area);

    const poly: Poly = { pts: ring.map(([x, y]) => [x, -y]), minX: Infinity, maxX: -Infinity, minZ: Infinity, maxZ: -Infinity };
    for (const [x, z] of poly.pts) {
      poly.minX = Math.min(poly.minX, x);
      poly.maxX = Math.max(poly.maxX, x);
      poly.minZ = Math.min(poly.minZ, z);
      poly.maxZ = Math.max(poly.maxZ, z);
    }
    this.polys.push(poly);
    this.polyGrid.add(poly, poly.minX - 3, poly.minZ - 3, poly.maxX + 3, poly.maxZ + 3);

    const H = Math.max(b.height ?? DEFAULT_HEIGHT_M, 3);
    const r = this.rand();
    const pick = <T>(a: T[]) => a[Math.floor(this.rand() * a.length)];
    // A style per height class, with Los Angeles colours: stucco houses and low commercial, mid-rise offices,
    // glass and concrete towers.
    let style: string;
    let tint: string;
    if (H <= 8) {
      style = r < 0.12 ? 'brick' : r < 0.75 ? 'stone' : 'deco';
      tint = style === 'brick' ? pick(BRICK) : pick(STUCCO);
    } else if (H <= 24) {
      style = r < 0.35 ? 'office' : r < 0.65 ? 'deco' : r < 0.85 ? 'stone' : 'brick';
      tint = style === 'office' ? pick(OFFICE) : style === 'brick' ? pick(BRICK) : pick(STUCCO);
    } else {
      style = r < 0.5 ? 'glass' : r < 0.8 ? 'office' : 'deco';
      tint = style === 'glass' ? pick(GLASS) : style === 'office' ? pick(OFFICE) : pick(STUCCO);
    }
    const floorH = H > 24 ? 3.8 : 3.3;
    const house = H <= 7 && area < 260;
    const shops = !house && H >= 7 && H <= 30 && style !== 'glass' && this.rand() < 0.55;
    const lobby = H > 30;
    const groundH = shops || lobby ? Math.min(floorH * 1.3, H * 0.4) : 0;
    const wallTint = rgb(tint);
    const shopTint = shops ? rgb(pick(SHOP)) : wallTint;
    const roofTint = rgb(pick(ROOF));
    const trimTint = wallTint.map((c) => Math.min(1, c * 1.12));
    const floors = Math.max(1, Math.round((H - groundH) / floorH));
    const uOff = Math.floor(this.rand() * 4) / 4;
    const vOff = Math.floor(this.rand() * 4) / 4;

    const n = ring.length;
    for (let i = 0; i < n; i++) {
      const a = ring[i];
      const c = ring[(i + 1) % n];
      const len = Math.hypot(c[0] - a[0], c[1] - a[1]);
      if (len < 0.05) continue;
      if (groundH > 0) {
        const bays = Math.max(1, Math.round(len / SHOP_BAY));
        for (let k = 0; k < bays; k++) {
          const p = [a[0] + ((c[0] - a[0]) * k) / bays, a[1] + ((c[1] - a[1]) * k) / bays];
          const q = [a[0] + ((c[0] - a[0]) * (k + 1)) / bays, a[1] + ((c[1] - a[1]) * (k + 1)) / bays];
          const variant = lobby ? (this.rand() < 0.3 ? 1 : 0) : [0, 0, 3, 1, 2][Math.floor(this.rand() * 5)];
          const v0 = lobby ? PAD : 0.5 + PAD;
          const v1 = lobby ? 0.5 - PAD : 1 - PAD;
          this.wall('street', p, q, 0, groundH, [variant / 4 + PAD, (variant + 1) / 4 - PAD, v0, v1], lobby ? wallTint : shopTint);
        }
        this.wall('trim', a, c, groundH - 0.3, groundH, [0, 0, 0, 0], trimTint);
      }
      const bays = len < BAY[style] * 0.7 ? len / BAY[style] : Math.max(1, Math.round(len / BAY[style]));
      this.wall(style, a, c, groundH, H, [uOff, uOff + bays / 4, vOff, vOff + floors / 4], wallTint);
    }

    // Roof: a low hipped tile roof on small houses, otherwise a flat roof with a parapet.
    if (house) {
      const apexH = H + Math.min(Math.sqrt(area) * 0.22, 2.2);
      const apex = [cx, cy, apexH];
      const rt = rgb(pick(TILE_ROOF));
      for (let i = 0; i < n; i++) {
        const a = ring[i];
        const c = ring[(i + 1) % n];
        this.tri('trim', [a[0], a[1], H], [c[0], c[1], H], apex, rt);
      }
      return;
    }
    const contour = ring.map(([x, y]) => new THREE.Vector2(x, y));
    let tris: number[][] = [];
    try {
      tris = THREE.ShapeUtils.triangulateShape(contour, []);
    } catch {
      tris = [];
    }
    const roof = this.buf('roof');
    const base = roof.count;
    for (const [x, y] of ring) roof.vert(x, H, -y, x / 8, y / 8, roofTint);
    for (const [i, j, k] of tris) roof.idx.push(base + i, base + j, base + k);
    const parapet = H > 24 ? 1.2 : 0.7;
    const pt = style === 'glass' ? rgb('#8f9499') : trimTint;
    for (let i = 0; i < n; i++) {
      const a = ring[i];
      const c = ring[(i + 1) % n];
      this.wall('trim', a, c, H, H + parapet, [0, 0, 0, 0], pt);
      this.wall('trim', c, a, H, H + parapet, [0, 0, 0, 0], pt.map((v) => v * 0.8)); // inner face
    }
  }

  /** Vertical quad over a -> b (left to right seen from outside), from z0 to z1 (plan coordinates in, scene out). */
  private wall(key: string, a: number[], b: number[], z0: number, z1: number, [u0, u1, v0, v1]: number[], c: number[]): void {
    if (z1 - z0 < 0.01) return;
    const buf = this.buf(key);
    const i = buf.vert(a[0], z0, -a[1], u0, v0, c);
    buf.vert(b[0], z0, -b[1], u1, v0, c);
    buf.vert(b[0], z1, -b[1], u1, v1, c);
    buf.vert(a[0], z1, -a[1], u0, v1, c);
    buf.idx.push(i, i + 1, i + 2, i, i + 2, i + 3);
  }

  private tri(key: string, a: number[], b: number[], c: number[], col: number[]): void {
    const buf = this.buf(key);
    const i = buf.vert(a[0], a[2], -a[1], 0, 0, col);
    buf.vert(b[0], b[2], -b[1], 0, 0, col);
    buf.vert(c[0], c[2], -c[1], 0, 0, col);
    buf.idx.push(i, i + 1, i + 2);
  }

  // ------------------------------------------------------------------ trees

  private blocked(x: number, z: number, r: number): boolean {
    if (this.corridor.inRoad(x, z, r)) return true;
    for (const p of this.polyGrid.at(x, z)) {
      if (pointInPoly(x, z, p) || pointInPoly(x + r, z, p) || pointInPoly(x - r, z, p) || pointInPoly(x, z + r, p) || pointInPoly(x, z - r, p)) return true;
    }
    for (const s of this.segGrid.at(x, z)) if (segDist(x, z, s) < s.half + r) return true;
    return false;
  }

  private placeTrees(): void {
    const P = this.path;
    const i0 = Math.max(0, Math.floor(fromRaw(P, this.chunk * this.chunkM) / STEP_M));
    const i1 = Math.min(P.n - 1, Math.floor(fromRaw(P, (this.chunk + 1) * this.chunkM) / STEP_M));
    const out: TreeSpot[] = [];
    for (let i = i0; i < i1; i += 3) {
      for (const side of [1, -1]) {
        if (this.rand() < 0.25) continue;
        const fwy = P.fwy[i] === 1;
        // Freeway verges are planted close to the road; elsewhere trees stand further back.
        const near = side > 0 ? 12 : -31.5;
        const lat = near + side * (this.rand() < 0.45 ? this.rand() * 6 : 6 + this.rand() * 55);
        const x = P.x[i] - P.tz[i] * lat + (this.rand() - 0.5) * 3;
        const z = P.z[i] + P.tx[i] * lat + (this.rand() - 0.5) * 3;
        const r = this.rand();
        const kind: 0 | 1 | 2 = r < 0.38 ? 0 : r < (fwy ? 0.7 : 0.85) ? 1 : 2;
        if (this.blocked(x, z, kind === 0 ? 1 : kind === 1 ? 2.5 : 1.2)) continue;
        out.push({ x, z, kind, scale: kind === 0 ? 0.8 + this.rand() * 0.6 : 0.75 + this.rand() * 0.6, yaw: this.rand() * Math.PI * 2 });
      }
    }
    this.trees = out;
  }
}
