import * as THREE from 'three';

import { Lane } from './scene-traffic';
import { StreetPath } from './trip.model';

// The route's real street (OpenStreetMap, matched through the sensors) as a smooth centre line sampled every
// STEP_M metres, and the road built along it. The cross-section is fixed: four lanes each way (the route is
// almost entirely the Hollywood Freeway), a median with a concrete barrier on freeway stretches and kerbs and
// sidewalks on ordinary streets. Lateral offsets are metres right of the travel direction.

export const STEP_M = 2;
export const LANE_W = 3.6;
/** Heights (m) of the layers, far enough apart to never z-fight at fog distance. */
export const Y = { ground: -0.15, verge: 0.0, sidewalk: 0.02, sideRoad: 0.05, road: 0.1, mark: 0.12 };

export const LANES: Lane[] = [
  { off: 5.4, dir: 1 },
  { off: 1.8, dir: 1 },
  { off: -1.8, dir: 1 },
  { off: -5.4, dir: 1 },
  { off: -13, dir: -1 },
  { off: -16.6, dir: -1 },
  { off: -20.2, dir: -1 },
  { off: -23.8, dir: -1 },
];
export const EGO_LANE = 1;

/** Right edge of our carriageway and of the shoulder, the median, the far edge and shoulder. */
const EDGE_R = 7.2;
const ROAD_R = 10.2;
const MED_L = -7.2;
const MED_R = -11.2;
const MED_C = -9.2;
const EDGE_L = -25.6;
const ROAD_L = -28.6;
/** The corridor (m right of the path) that belongs to the road: no trees, side roads or buildings in it. */
export const CORRIDOR: [number, number] = [ROAD_L - 2.6, ROAD_R + 1.2];

export interface Path {
  n: number;
  length: number;
  x: Float32Array;
  z: Float32Array;
  /** Unit tangent; the right-hand normal is (-tz, tx). */
  tx: Float32Array;
  tz: Float32Array;
  /** 1 where the street is a freeway. */
  fwy: Uint8Array;
  /** Distance along the server's street polyline of each sample (it differs where an interchange corner is rounded). */
  raw: Float32Array;
}

/** Distance along the path of a distance along the server's street polyline (anchors, ramps, street names). */
export function fromRaw(P: Path, rawS: number): number {
  let lo = 0;
  let hi = P.n - 1;
  if (rawS <= P.raw[0]) return 0;
  if (rawS >= P.raw[hi]) return P.length;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (P.raw[mid] <= rawS) lo = mid;
    else hi = mid;
  }
  const span = P.raw[hi] - P.raw[lo] || 1;
  return (lo + (rawS - P.raw[lo]) / span) * STEP_M;
}

/** Distance along the server's street polyline of a distance along the path. */
export function toRaw(P: Path, s: number): number {
  const f = Math.min(Math.max(s / STEP_M, 0), P.n - 1);
  const i = Math.min(Math.floor(f), P.n - 2);
  return P.raw[i] + (P.raw[i + 1] - P.raw[i]) * (f - i);
}

/** Freeway by OSM name or route ref (I-, US-, CA-/SR- numbers). */
export function isFreeway(name: string, ref: string): boolean {
  if (!name && !ref) return true;
  return /freeway|fwy|expressway|motorway|parkway/i.test(name) || /\b(I|US|CA|SR)[- ]?\d/i.test(ref);
}

/** 1 where the sample of the street is a freeway (by its OSM name), short mislabelled runs taking their surroundings' type. */
function freewayMask(p: StreetPath, raw: Float32Array): Uint8Array {
  const n = raw.length;
  const fwy = new Uint8Array(n).fill(1);
  const streets = [...p.streets].sort((a, b) => a.from_m - b.from_m);
  streets.forEach((st, k) => {
    const to = k + 1 < streets.length ? streets[k + 1].from_m : Infinity;
    const v = isFreeway(st.name, st.ref) ? 1 : 0;
    for (let i = 0; i < n; i++) if (raw[i] >= st.from_m && raw[i] < to) fwy[i] = v;
  });
  // Runs shorter than 150 m (a mislabelled link) take the type of what is around them.
  for (let i = 0; i < n; ) {
    let e = i;
    while (e < n && fwy[e] === fwy[i]) e++;
    if ((e - i) * STEP_M < 150 && (i > 0 || e < n)) fwy.fill(i > 0 ? fwy[i - 1] : fwy[e], i, e);
    i = e;
  }
  return fwy;
}

/** Tightest freeway bend kept (m radius): real freeway curves and connectors are wider; tighter ones are map-matching kinks. */
const MIN_FWY_RADIUS_M = 110;
/** Most a bend is moved sideways to widen it (m), so the road never leaves the real one by more than ~a lane. */
const MAX_BEND_SHIFT_M = 8;

/** Curvature (1/m) at each sample over ±2 samples (8 m). */
function curvatures(x: Float32Array, z: Float32Array): Float32Array {
  const n = x.length;
  const k = new Float32Array(n);
  for (let i = 2; i < n - 2; i++) {
    const a = Math.atan2(z[i] - z[i - 2], x[i] - x[i - 2]);
    const b = Math.atan2(z[i + 2] - z[i], x[i + 2] - x[i]);
    let d = b - a;
    d = ((((d + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;
    k[i] = Math.abs(d) / (2 * STEP_M);
  }
  return k;
}

/**
 * Widens freeway bends tighter than MIN_FWY_RADIUS_M (kinks left where the map matching jumped) by extra box
 * smoothing around them only, each sample moving at most MAX_BEND_SHIFT_M from where it was; real curves of
 * the road are wider and stay untouched.
 */
export function relaxBends(x: Float32Array, z: Float32Array, fwy: Uint8Array): void {
  const n = x.length;
  const x0 = Float32Array.from(x);
  const z0 = Float32Array.from(z);
  const R = 6;
  const W = 20;
  for (let pass = 0; pass < 40; pass++) {
    const k = curvatures(x, z);
    const zone = new Uint8Array(n);
    let any = false;
    for (let i = 0; i < n; i++) {
      if (!fwy[i] || k[i] <= 1 / MIN_FWY_RADIUS_M) continue;
      any = true;
      for (let j = Math.max(i - W, 0); j <= Math.min(i + W, n - 1); j++) zone[j] = 1;
    }
    if (!any) break;
    const sx = Float32Array.from(x);
    const sz = Float32Array.from(z);
    for (let i = 0; i < n; i++) {
      if (!zone[i]) continue;
      const r = Math.min(R, i, n - 1 - i);
      let ax = 0;
      let az = 0;
      for (let j = -r; j <= r; j++) {
        ax += x[i + j];
        az += z[i + j];
      }
      let nx = ax / (2 * r + 1);
      let nz = az / (2 * r + 1);
      const dx = nx - x0[i];
      const dz = nz - z0[i];
      const d = Math.hypot(dx, dz);
      if (d > MAX_BEND_SHIFT_M) {
        nx = x0[i] + (dx / d) * MAX_BEND_SHIFT_M;
        nz = z0[i] + (dz / d) * MAX_BEND_SHIFT_M;
      }
      sx[i] = nx;
      sz[i] = nz;
    }
    x.set(sx);
    z.set(sz);
  }
  // Where the cap clamps one sample and not its neighbour the shift jumps; smoothing the shift itself keeps it gradual.
  const dx = x.map((v, i) => v - x0[i]);
  const dz = z.map((v, i) => v - z0[i]);
  for (let pass = 0; pass < 3; pass++) {
    const ax = Float32Array.from(dx);
    const az = Float32Array.from(dz);
    for (let i = 0; i < n; i++) {
      const r = Math.min(R, i, n - 1 - i);
      let sx = 0;
      let sz = 0;
      for (let j = -r; j <= r; j++) {
        sx += ax[i + j];
        sz += az[i + j];
      }
      dx[i] = sx / (2 * r + 1);
      dz[i] = sz / (2 * r + 1);
    }
  }
  for (let i = 0; i < n; i++) {
    x[i] = x0[i] + dx[i];
    z[i] = z0[i] + dz[i];
  }
}

/** Radius a sharp turn of the stitched street (where it changes freeway at an interchange) is rounded to (m), as a real connector. */
const CORNER_RADIUS_M = 150;
/** A cluster of vertices turning at least this much (net, within a few tens of m) is such a corner. */
const CORNER_MIN_RAD = (25 * Math.PI) / 180;
/** A sideways jog (turns that cancel out) is spread over this many times its offset, as a gentle lane shift. */
const JOG_RATIO = 10;

const wrap = (a: number) => ((((a + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;

/**
 * The street polyline (m, with its distance along the server's polyline per point) with every sharp corner
 * replaced by a quadratic curve of radius ~CORNER_RADIUS_M: the server stitches the freeways at interchanges
 * point to point, where the real connector ramp curves; a sideways jog (turns that cancel out, where two
 * pieces of the map matching meet) becomes a gentle shift.
 */
export function roundCorners(px: number[], pz: number[], cum: number[]): { x: number[]; z: number[]; raw: number[] } {
  const n = px.length;
  const head = (a: number, b: number) => Math.atan2(pz[b] - pz[a], px[b] - px[a]);
  const back = (i: number, d: number) => {
    let k = i;
    while (k > 0 && cum[i] - cum[k] < d) k--;
    return k;
  };
  const fwd = (i: number, d: number) => {
    let k = i;
    while (k < n - 1 && cum[k] - cum[i] < d) k++;
    return k;
  };
  // Vertices turning sharply (over ±15 m), grouped when within 40 m of each other.
  const sharp: number[] = [];
  for (let i = 1; i < n - 1; i++) {
    const a = back(i, 15);
    const b = fwd(i, 15);
    const turn = Math.abs(wrap(head(i, b) - head(a, i)));
    if (turn > (12 * Math.PI) / 180 && (cum[b] - cum[a]) / turn < 80) sharp.push(i);
  }
  const corners: { s: number; theta: number }[] = [];
  for (let k = 0; k < sharp.length; ) {
    let e = k;
    while (e + 1 < sharp.length && cum[sharp[e + 1]] - cum[sharp[e]] < 40) e++;
    const i0 = sharp[k];
    const i1 = sharp[e];
    const tin = head(back(i0, 50), back(i0, 20));
    const tout = head(fwd(i1, 20), fwd(i1, 50));
    const net = wrap(tout - tin);
    corners.push({ s: (cum[i0] + cum[i1]) / 2, theta: net });
    k = e + 1;
  }
  if (!corners.length) return { x: px, z: pz, raw: cum };
  const at = (s: number): [number, number] => {
    let k = 0;
    while (k < n - 2 && cum[k + 1] < s) k++;
    const t = Math.min(Math.max((s - cum[k]) / (cum[k + 1] - cum[k] || 1), 0), 1);
    return [px[k] + (px[k + 1] - px[k]) * t, pz[k] + (pz[k + 1] - pz[k]) * t];
  };
  const x: number[] = [];
  const z: number[] = [];
  const raw: number[] = [];
  let i = 0;
  corners.forEach((c, ci) => {
    const prevEnd = ci > 0 ? corners[ci - 1].s : 0;
    const nextStart = ci + 1 < corners.length ? corners[ci + 1].s : cum[n - 1];
    // A turn is rounded to CORNER_RADIUS_M; a sideways jog is spread over JOG_RATIO times its offset.
    const pa = at(Math.max(c.s - 60, 0));
    const pb = at(Math.min(c.s + 60, cum[n - 1]));
    const pa0 = at(Math.max(c.s - 90, 0));
    const ux = pa[0] - pa0[0];
    const uz = pa[1] - pa0[1];
    const offset = Math.abs(((pb[0] - pa[0]) * uz - (pb[1] - pa[1]) * ux) / (Math.hypot(ux, uz) || 1));
    const want = Math.abs(c.theta) >= CORNER_MIN_RAD ? CORNER_RADIUS_M * Math.tan(Math.min(Math.abs(c.theta), 2.6) / 2) : offset * JOG_RATIO;
    const L = Math.min(Math.max(want, 40), (c.s - prevEnd) / 2, (nextStart - c.s) / 2, 250);
    const sa = c.s - L;
    const sb = c.s + L;
    if (L < 10 || sa <= (raw.length ? raw[raw.length - 1] : -1)) return;
    while (i < n && cum[i] < sa) {
      x.push(px[i]);
      z.push(pz[i]);
      raw.push(cum[i]);
      i++;
    }
    // Cubic Hermite from A to B leaving and arriving along the road's own direction there.
    const A = at(sa);
    const B = at(sb);
    const A0 = at(Math.max(sa - 30, 0));
    const B1 = at(Math.min(sb + 30, cum[n - 1]));
    const chord = Math.hypot(B[0] - A[0], B[1] - A[1]);
    const unit = (v: [number, number]): [number, number] => {
      const l = Math.hypot(v[0], v[1]) || 1;
      return [(v[0] / l) * chord, (v[1] / l) * chord];
    };
    const m0 = unit([A[0] - A0[0], A[1] - A0[1]]);
    const m1 = unit([B1[0] - B[0], B1[1] - B[1]]);
    const steps = Math.max(Math.ceil((2 * L) / 4), 4);
    for (let k = 0; k <= steps; k++) {
      const t = k / steps;
      const h00 = 2 * t ** 3 - 3 * t ** 2 + 1;
      const h10 = t ** 3 - 2 * t ** 2 + t;
      const h01 = -2 * t ** 3 + 3 * t ** 2;
      const h11 = t ** 3 - t ** 2;
      x.push(h00 * A[0] + h10 * m0[0] + h01 * B[0] + h11 * m1[0]);
      z.push(h00 * A[1] + h10 * m0[1] + h01 * B[1] + h11 * m1[1]);
      raw.push(sa + (sb - sa) * t);
    }
    while (i < n && cum[i] <= sb) i++;
  });
  for (; i < n; i++) {
    x.push(px[i]);
    z.push(pz[i]);
    raw.push(cum[i]);
  }
  return { x, z, raw };
}

/** Resamples the street every STEP_M m and smooths out the polyline's kinks (two box passes of ±18 m: map-matching kinks go, real ramps stay within ~1.5 m). */
export function samplePath(p: StreetPath): Path {
  const r = roundCorners(
    p.points.map((q) => q[0] * 1000),
    p.points.map((q) => -q[1] * 1000),
    p.cum_m,
  );
  const cum = [0];
  for (let k = 1; k < r.x.length; k++) cum.push(cum[k - 1] + Math.hypot(r.x[k] - r.x[k - 1], r.z[k] - r.z[k - 1]));
  const total = cum[cum.length - 1];
  const n = Math.max(2, Math.floor(total / STEP_M) + 1);
  let x = new Float32Array(n);
  let z = new Float32Array(n);
  const raw = new Float32Array(n);
  let j = 0;
  for (let i = 0; i < n; i++) {
    const s = Math.min(i * STEP_M, total);
    while (j < cum.length - 2 && cum[j + 1] < s) j++;
    const span = cum[j + 1] - cum[j] || 1;
    const t = Math.min(Math.max((s - cum[j]) / span, 0), 1);
    x[i] = r.x[j] + (r.x[j + 1] - r.x[j]) * t;
    z[i] = r.z[j] + (r.z[j + 1] - r.z[j]) * t;
    raw[i] = r.raw[j] + (r.raw[j + 1] - r.raw[j]) * t;
  }
  const R = 9;
  for (let pass = 0; pass < 2; pass++) {
    const sx = new Float32Array(n);
    const sz = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const r = Math.min(R, i, n - 1 - i);
      let ax = 0;
      let az = 0;
      for (let k = -r; k <= r; k++) {
        ax += x[i + k];
        az += z[i + k];
      }
      sx[i] = ax / (2 * r + 1);
      sz[i] = az / (2 * r + 1);
    }
    x = sx;
    z = sz;
  }
  const fwy = freewayMask(p, raw);
  relaxBends(x, z, fwy);
  const tx = new Float32Array(n);
  const tz = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.max(i - 1, 0);
    const b = Math.min(i + 1, n - 1);
    const dx = x[b] - x[a];
    const dz = z[b] - z[a];
    const l = Math.hypot(dx, dz) || 1;
    tx[i] = dx / l;
    tz[i] = dz / l;
  }
  return { n, length: (n - 1) * STEP_M, x, z, tx, tz, fwy, raw };
}

/** Point `lat` m right of the path at `dist` m along it (y = 0); returns the heading (rotation.y of a +x-facing model). */
export function pointAt(P: Path, dist: number, lat: number, out: THREE.Vector3): number {
  const f = Math.min(Math.max(dist / STEP_M, 0), P.n - 1.0001);
  const i = Math.floor(f);
  const t = f - i;
  const tx = P.tx[i] + (P.tx[i + 1] - P.tx[i]) * t;
  const tz = P.tz[i] + (P.tz[i + 1] - P.tz[i]) * t;
  const l = Math.hypot(tx, tz) || 1;
  out.set(P.x[i] + (P.x[i + 1] - P.x[i]) * t - (tz / l) * lat, 0, P.z[i] + (P.z[i + 1] - P.z[i]) * t + (tx / l) * lat);
  return Math.atan2(-tz, tx);
}

/** Signed curvature (1/m, + turning left) of the path around `dist`. */
export function curvatureAt(P: Path, dist: number): number {
  const i = Math.min(Math.max(Math.round(dist / STEP_M), 2), P.n - 3);
  const a = Math.atan2(-P.tz[i - 2], P.tx[i - 2]);
  const b = Math.atan2(-P.tz[i + 2], P.tx[i + 2]);
  let d = b - a;
  d = ((d + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  return d / (4 * STEP_M);
}

/** Spatial index of the path samples: lateral offset and distance of any point near the path. */
export class Corridor {
  private readonly grid = new Map<number, number[]>();
  constructor(
    private readonly P: Path,
    private readonly cell = 50,
  ) {
    for (let i = 0; i < P.n; i++) {
      const k = this.key(Math.floor(P.x[i] / cell), Math.floor(P.z[i] / cell));
      let l = this.grid.get(k);
      if (!l) this.grid.set(k, (l = []));
      l.push(i);
    }
  }

  private key(ix: number, iz: number): number {
    return (ix + 100000) * 200000 + (iz + 100000);
  }

  /** Nearest sample within ~`cell` m, and the point's offset right of the path there; null when far from it. */
  query(x: number, z: number): { i: number; lat: number; d: number } | null {
    const cx = Math.floor(x / this.cell);
    const cz = Math.floor(z / this.cell);
    let best = -1;
    let bestD = Infinity;
    for (let a = -1; a <= 1; a++) {
      for (let b = -1; b <= 1; b++) {
        for (const i of this.grid.get(this.key(cx + a, cz + b)) ?? []) {
          const d = (this.P.x[i] - x) ** 2 + (this.P.z[i] - z) ** 2;
          if (d < bestD) {
            bestD = d;
            best = i;
          }
        }
      }
    }
    if (best < 0) return null;
    const lat = (x - this.P.x[best]) * -this.P.tz[best] + (z - this.P.z[best]) * this.P.tx[best];
    return { i: best, lat, d: Math.sqrt(bestD) };
  }

  /** Is the point on the road itself (inside the corridor)? */
  inRoad(x: number, z: number, margin = 0): boolean {
    const q = this.query(x, z);
    return !!q && q.d < 60 && q.lat > CORRIDOR[0] - margin && q.lat < CORRIDOR[1] + margin;
  }
}

/** Vertex arrays of one mesh being built (positions, uvs, optional colours, indices). */
export class GeoBuf {
  readonly pos: number[] = [];
  readonly uv: number[] = [];
  readonly col: number[] = [];
  readonly idx: number[] = [];

  get count(): number {
    return this.pos.length / 3;
  }

  vert(x: number, y: number, z: number, u: number, v: number, c?: number[]): number {
    this.pos.push(x, y, z);
    this.uv.push(u, v);
    if (c) this.col.push(c[0], c[1], c[2]);
    return this.count - 1;
  }

  geometry(): THREE.BufferGeometry | null {
    if (!this.idx.length) return null;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(this.uv, 2));
    if (this.col.length) g.setAttribute('color', new THREE.Float32BufferAttribute(this.col, 3));
    g.setIndex(this.idx);
    g.computeVertexNormals();
    g.computeBoundingSphere();
    return g;
  }
}

/** Keep segment i -> i+1? */
type SegMask = (i: number) => boolean;

/**
 * Cross-section profile [lat, y][] extruded along samples i0..i1. List the profile clockwise (lat to the right,
 * y up), e.g. a barrier from its bottom-left up and over to its bottom-right, so faces point outwards.
 */
export function extrude(buf: GeoBuf, P: Path, i0: number, i1: number, profile: [number, number][], keep: SegMask, tile = 4): void {
  for (let k = 0; k < profile.length - 1; k++) {
    const [l0, y0] = profile[k];
    const [l1, y1] = profile[k + 1];
    const v0 = 0;
    const v1 = Math.hypot(l1 - l0, y1 - y0) / tile;
    const base = buf.count;
    for (let i = i0; i <= i1; i++) {
      const nx = -P.tz[i];
      const nz = P.tx[i];
      const u = (i * STEP_M) / tile;
      buf.vert(P.x[i] + nx * l0, y0, P.z[i] + nz * l0, u, v0);
      buf.vert(P.x[i] + nx * l1, y1, P.z[i] + nz * l1, u, v1);
    }
    for (let i = i0; i < i1; i++) {
      if (!keep(i)) continue;
      const a = base + (i - i0) * 2;
      buf.idx.push(a, a + 1, a + 3, a, a + 3, a + 2);
    }
  }
}

/** Flat strip from `lo` to `hi` m right of the path at height y; UVs in metres / tile (u across, v along). */
export function strip(buf: GeoBuf, P: Path, i0: number, i1: number, lo: number, hi: number, y: number, keep: SegMask, tile = 8): void {
  const base = buf.count;
  for (let i = i0; i <= i1; i++) {
    const nx = -P.tz[i];
    const nz = P.tx[i];
    const v = (i * STEP_M) / tile;
    buf.vert(P.x[i] + nx * lo, y, P.z[i] + nz * lo, lo / tile, v);
    buf.vert(P.x[i] + nx * hi, y, P.z[i] + nz * hi, hi / tile, v);
  }
  for (let i = i0; i < i1; i++) {
    if (!keep(i)) continue;
    const a = base + (i - i0) * 2;
    buf.idx.push(a, a + 1, a + 3, a, a + 3, a + 2);
  }
}

export interface RoadMats {
  asphalt: THREE.Material;
  white: THREE.Material;
  yellow: THREE.Material;
  concrete: THREE.Material;
  steel: THREE.Material;
  paving: THREE.Material;
  kerb: THREE.Material;
  verge: THREE.Material;
}

/** Samples per road segment mesh (frustum culling works per segment). */
const SEG = 200;

/** Jersey (New Jersey shape) barrier, 0.81 m high, centred on `c`. */
const jersey = (c: number): [number, number][] => [
  [c - 0.3, 0],
  [c - 0.28, 0.08],
  [c - 0.2, 0.33],
  [c - 0.08, 0.81],
  [c + 0.08, 0.81],
  [c + 0.2, 0.33],
  [c + 0.28, 0.08],
  [c + 0.3, 0],
];
/** W-beam guard rail facing the road on its left (rail face only; posts are instanced). */
const wbeam = (c: number): [number, number][] => [
  [c, 0.5],
  [c - 0.05, 0.56],
  [c, 0.62],
  [c - 0.05, 0.68],
  [c, 0.74],
  [c + 0.02, 0.74],
  [c + 0.02, 0.5],
  [c, 0.5],
];

/** The road surface, markings, barriers, rails, kerbs and verges, as merged meshes per 400 m segment. */
export function buildRoad(P: Path, mats: RoadMats): { group: THREE.Group; posts: THREE.Matrix4[]; lamps: { m: THREE.Matrix4; double: boolean }[] } {
  const group = new THREE.Group();
  const fw = (i: number) => P.fwy[i] === 1 && P.fwy[Math.min(i + 1, P.n - 1)] === 1;
  const st = (i: number) => !fw(i);
  const all = () => true;
  const dash = (i: number) => i % 6 < 2;
  for (let i0 = 0; i0 < P.n - 1; i0 += SEG) {
    const i1 = Math.min(i0 + SEG, P.n - 1);
    const bufs: Record<keyof RoadMats, GeoBuf> = {
      asphalt: new GeoBuf(),
      white: new GeoBuf(),
      yellow: new GeoBuf(),
      concrete: new GeoBuf(),
      steel: new GeoBuf(),
      paving: new GeoBuf(),
      kerb: new GeoBuf(),
      verge: new GeoBuf(),
    };
    strip(bufs.asphalt, P, i0, i1, ROAD_L, ROAD_R, Y.road, all);
    // Our carriageway: solid edge lines, dashed lane lines.
    strip(bufs.white, P, i0, i1, EDGE_R - 0.2, EDGE_R, Y.mark, all);
    for (const l of [-LANE_W, 0, LANE_W]) strip(bufs.white, P, i0, i1, l - 0.08, l + 0.08, Y.mark, dash);
    strip(bufs.yellow, P, i0, i1, MED_L, MED_L + 0.15, Y.mark, fw);
    // Opposite carriageway.
    strip(bufs.white, P, i0, i1, EDGE_L, EDGE_L + 0.2, Y.mark, all);
    for (const l of [-14.8, -18.4, -22]) strip(bufs.white, P, i0, i1, l - 0.08, l + 0.08, Y.mark, dash);
    strip(bufs.yellow, P, i0, i1, MED_R - 0.15, MED_R, Y.mark, fw);
    // Freeway: concrete median barrier, guard rail on the right, concrete barrier on the far side, planted verges.
    extrude(bufs.concrete, P, i0, i1, jersey(MED_C).map(([l, y]) => [l, y + Y.road]), fw, 2);
    extrude(bufs.concrete, P, i0, i1, jersey(ROAD_L - 0.3).map(([l, y]) => [l, y + Y.road]), fw, 2);
    extrude(bufs.steel, P, i0, i1, wbeam(ROAD_R + 0.4).map(([l, y]) => [l, y + Y.road]), fw, 2);
    strip(bufs.verge, P, i0, i1, ROAD_R, ROAD_R + 6, Y.verge, fw, 6);
    strip(bufs.verge, P, i0, i1, ROAD_L - 10, ROAD_L, Y.verge, fw, 6);
    // City street: double yellow centre line, kerbs and sidewalks.
    strip(bufs.yellow, P, i0, i1, MED_C - 0.28, MED_C - 0.14, Y.mark, st);
    strip(bufs.yellow, P, i0, i1, MED_C + 0.14, MED_C + 0.28, Y.mark, st);
    for (const [lo, hi, edge] of [
      [ROAD_R, ROAD_R + 3.2, ROAD_R],
      [ROAD_L - 3.2, ROAD_L, ROAD_L],
    ]) {
      strip(bufs.paving, P, i0, i1, lo, hi, 0.17, st, 6);
      const kerbOut = edge === ROAD_R ? 1 : -1;
      const prof: [number, number][] =
        kerbOut > 0
          ? [
              [edge, Y.road],
              [edge, 0.17],
              [edge + 0.3, 0.17],
            ]
          : [
              [edge - 0.3, 0.17],
              [edge, 0.17],
              [edge, Y.road],
            ];
      extrude(bufs.kerb, P, i0, i1, prof, st, 1);
    }
    for (const [k, b] of Object.entries(bufs) as [keyof RoadMats, GeoBuf][]) {
      const g = b.geometry();
      if (!g) continue;
      const m = new THREE.Mesh(g, mats[k]);
      m.receiveShadow = true;
      m.castShadow = k === 'concrete' || k === 'steel';
      group.add(m);
    }
  }

  // Guard-rail posts every 4 m, lamps on the median (double-armed) or on the sidewalks.
  const posts: THREE.Matrix4[] = [];
  const lamps: { m: THREE.Matrix4; double: boolean }[] = [];
  const p = new THREE.Vector3();
  const q = new THREE.Quaternion();
  const one = new THREE.Vector3(1, 1, 1);
  const up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i < P.n; i += 2) {
    if (!P.fwy[i]) continue;
    const h = pointAt(P, i * STEP_M, ROAD_R + 0.5, p);
    p.y = Y.road;
    posts.push(new THREE.Matrix4().compose(p, q.setFromAxisAngle(up, h), one));
  }
  for (let i = 0; i < P.n; i += 25) {
    const h = pointAt(P, i * STEP_M, 0, p);
    if (P.fwy[i]) {
      pointAt(P, i * STEP_M, MED_C, p);
      p.y = Y.road + 0.81;
      lamps.push({ m: new THREE.Matrix4().compose(p, q.setFromAxisAngle(up, h), one), double: true });
    } else {
      for (const [lat, yaw] of [
        [ROAD_R + 0.8, h + Math.PI],
        [ROAD_L - 0.8, h],
      ]) {
        pointAt(P, i * STEP_M, lat, p);
        p.y = 0.17;
        lamps.push({ m: new THREE.Matrix4().compose(p, q.setFromAxisAngle(up, yaw), one), double: false });
      }
    }
  }
  return { group, posts, lamps };
}
