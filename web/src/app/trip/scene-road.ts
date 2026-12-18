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
export const EDGE_R = 7.2;
export const ROAD_R = 10.2;
export const MED_L = -7.2;
export const MED_R = -11.2;
export const MED_C = -9.2;
export const EDGE_L = -25.6;
export const ROAD_L = -28.6;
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
 * Cross-section profile [lat, y][] extruded along samples i0..i1, moved `shift(i)` m to the right and `lift(i)` m
 * up at each sample when given. List the profile clockwise (lat to the right, y up), e.g. a barrier from its
 * bottom-left up and over to its bottom-right, so faces point outwards.
 */
export function extrude(
  buf: GeoBuf,
  P: Path,
  i0: number,
  i1: number,
  profile: [number, number][],
  keep: SegMask,
  tile = 4,
  shift?: (i: number) => number,
  lift?: (i: number) => number,
): void {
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
      const sh = shift ? shift(i) : 0;
      const lf = lift ? lift(i) : 0;
      buf.vert(P.x[i] + nx * (l0 + sh), y0 + lf, P.z[i] + nz * (l0 + sh), u, v0);
      buf.vert(P.x[i] + nx * (l1 + sh), y1 + lf, P.z[i] + nz * (l1 + sh), u, v1);
    }
    for (let i = i0; i < i1; i++) {
      if (!keep(i)) continue;
      const a = base + (i - i0) * 2;
      buf.idx.push(a, a + 1, a + 3, a, a + 3, a + 2);
    }
  }
}

/** A value that is fixed or depends on the sample. */
export type PerSample = number | ((i: number) => number);
const valueAt = (v: PerSample, i: number) => (typeof v === 'number' ? v : v(i));

/**
 * Flat strip from `lo` to `hi` m right of the path at height y (each fixed or per sample); UVs in metres / tile
 * (u across, v along). It faces up when lo < hi, down when lo > hi.
 */
export function strip(buf: GeoBuf, P: Path, i0: number, i1: number, lo: PerSample, hi: PerSample, y: PerSample, keep: SegMask, tile = 8): void {
  const base = buf.count;
  for (let i = i0; i <= i1; i++) {
    const nx = -P.tz[i];
    const nz = P.tx[i];
    const v = (i * STEP_M) / tile;
    const l = valueAt(lo, i);
    const h = valueAt(hi, i);
    const yy = valueAt(y, i);
    buf.vert(P.x[i] + nx * l, yy, P.z[i] + nz * l, l / tile, v);
    buf.vert(P.x[i] + nx * h, yy, P.z[i] + nz * h, h / tile, v);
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

/**
 * The road surface, lane markings, kerbs and verges, as merged meshes per 400 m segment. The edge lines, the
 * freeway's barriers, guard rail and median lamps, and its other carriageway are built apart (`Rails`), since they
 * change where a road joins or leaves.
 */
export function buildRoad(P: Path, mats: RoadMats): { group: THREE.Group; lamps: { m: THREE.Matrix4; double: boolean }[] } {
  const group = new THREE.Group();
  const fw = (i: number) => P.fwy[i] === 1 && P.fwy[Math.min(i + 1, P.n - 1)] === 1;
  const st = (i: number) => !fw(i);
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
    // Freeway: our carriageway to the middle of the median (the other one is in `Rails`: it swings away at a left
    // fork). City street: the whole width.
    strip(bufs.asphalt, P, i0, i1, MED_C, ROAD_R, Y.road, fw);
    strip(bufs.asphalt, P, i0, i1, ROAD_L, ROAD_R, Y.road, st);
    // Our carriageway's dashed lane lines (its edge lines are in `Rails`).
    for (const l of [-LANE_W, 0, LANE_W]) strip(bufs.white, P, i0, i1, l - 0.08, l + 0.08, Y.mark, dash);
    // City street: the opposite lanes.
    for (const l of [-14.8, -18.4, -22]) strip(bufs.white, P, i0, i1, l - 0.08, l + 0.08, Y.mark, (i) => st(i) && dash(i));
    // Freeway: our planted verge.
    strip(bufs.verge, P, i0, i1, ROAD_R, ROAD_R + 6, Y.verge, fw, 6);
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

  // Lamps on the sidewalks (the freeway's, on the median barrier, are in `Rails`).
  const lamps: { m: THREE.Matrix4; double: boolean }[] = [];
  const p = new THREE.Vector3();
  const q = new THREE.Quaternion();
  const one = new THREE.Vector3(1, 1, 1);
  const up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i < P.n; i += 25) {
    const h = pointAt(P, i * STEP_M, 0, p);
    if (!P.fwy[i]) {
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
  return { group, lamps };
}

/**
 * A stretch of the path (sample indices, inclusive) where a connected road joins or leaves on one side
 * (+1 right, -1 left). The barrier on that side is left open there: the guard rail on the right; on the left the
 * far-side barrier, and the median barrier too when `median` (a branch leaving from our own carriageway).
 */
export interface RailGap {
  from: number;
  to: number;
  side: 1 | -1;
  median?: boolean;
  /** A left branch that never meets the other carriageway (it swung away, or the branch crosses it on a bridge):
   * the far-side barrier stays. */
  keepFar?: boolean;
}

/** Largest angle (deg) between a road and the path where they meet for the road to join or leave it (a road
 * meeting it more steeply crosses it, on a bridge or below, and the barriers stay). */
export const JUNCTION_MAX_DEG = 40;
/** How far along the joining road (m) the opening follows it while it is still beside the path. */
const JUNCTION_REACH_M = 250;
/** Farther than this from the path (m), the joining road has left it. */
const JUNCTION_NEAR_M = 60;
/** Extra opening (samples) before and after the stretch where the road is beside the path. */
const JUNCTION_PAD = 8;

/**
 * The opening a road needs where it meets the path, or null when it only crosses it, never comes near, or stays
 * alongside it (OSM's own lines of the freeway run along the edge of the drawn road and are no junction): the road
 * must really move away, farther than JUNCTION_NEAR_M within JUNCTION_REACH_M (unless `known`, for a branch the
 * planner itself drew, which may peel away more slowly).
 * `pts` (x, z) start where the road meets the path's corridor and go away from it.
 */
export function junctionGap(cor: Corridor, P: Path, pts: [number, number][], known = false): RailGap | null {
  // Resample every ~5 m, so sparse OSM rings are followed closely.
  const dense: [number, number][] = [];
  let walked = 0;
  for (let k = 0; k < pts.length - 1 && walked <= JUNCTION_REACH_M; k++) {
    const [ax, az] = pts[k];
    const [bx, bz] = pts[k + 1];
    const len = Math.hypot(bx - ax, bz - az);
    const n = Math.max(1, Math.ceil(len / 5));
    for (let j = 0; j < n && walked <= JUNCTION_REACH_M; j++) {
      dense.push([ax + ((bx - ax) * j) / n, az + ((bz - az) * j) / n]);
      walked += len / n;
    }
  }
  if (pts.length && walked <= JUNCTION_REACH_M) dense.push(pts[pts.length - 1]);
  let lo = Infinity;
  let hi = -Infinity;
  let first = -1;
  let lat = 0;
  let count = 0;
  let leaves = false;
  for (const [x, z] of dense) {
    const q = cor.query(x, z);
    if (!q || q.d > JUNCTION_NEAR_M) {
      leaves = true;
      break;
    }
    if (first < 0) first = q.i;
    lo = Math.min(lo, q.i);
    hi = Math.max(hi, q.i);
    lat = q.lat;
    count++;
  }
  if ((!leaves && !known) || count < 3 || first < 0) return null;
  // The road's heading over its first ~40 m against the path's where they meet.
  const a = dense[0];
  const b = dense[Math.min(8, count - 1)];
  const dx = b[0] - a[0];
  const dz = b[1] - a[1];
  const len = Math.hypot(dx, dz);
  if (len < 1) return null;
  const cos = Math.abs(dx * P.tx[first] + dz * P.tz[first]) / len;
  if (cos < Math.cos((JUNCTION_MAX_DEG * Math.PI) / 180)) return null;
  return { from: Math.max(0, lo - JUNCTION_PAD), to: Math.min(P.n - 1, hi + JUNCTION_PAD), side: lat > 0 ? 1 : -1 };
}

/** Length (m) of the opening along a ramp the server detected (`/route/buildings` ramps): its gore and merge. */
export const RAMP_GAP_M = 150;

/** The opening at a ramp of the server's list, at `s` m along the path: an off-ramp opens after the point where it
 * leaves, an on-ramp before the point where it joins. */
export function rampGap(P: Path, s: number, kind: 'on' | 'off', side: 1 | -1): RailGap {
  const from = kind === 'off' ? s - 20 : s - RAMP_GAP_M;
  const to = kind === 'off' ? s + RAMP_GAP_M : s + 20;
  return { from: Math.max(0, Math.floor(from / STEP_M)), to: Math.min(P.n - 1, Math.ceil(to / STEP_M)), side };
}

/** Per sample: 1 where a gap opens the barrier of `which`. */
function gapMask(n: number, gaps: RailGap[], which: 'right' | 'median' | 'far'): Uint8Array {
  const m = new Uint8Array(n);
  for (const g of gaps) {
    const open = which === 'right' ? g.side === 1 : which === 'far' ? g.side === -1 && !g.keepFar : g.side === -1 && !!g.median;
    if (!open) continue;
    for (let i = Math.max(0, g.from); i <= Math.min(n - 1, g.to); i++) m[i] = 1;
  }
  return m;
}

/** Their barrier stands apart from ours where the other carriageway has swung farther than this (m). */
const SPLIT_M = 0.6;

/**
 * The parts of the road that change where a connected road joins or leaves, as merged meshes per 400 m segment:
 * the edge lines, the freeway's concrete median barrier, guard rail on the right (with its posts every 4 m), concrete
 * barrier on the far side and lamps on the median, and its other carriageway with its lanes and verge.
 * `update(gaps, swing)` opens the barriers and dashes the edge lines where roads join or leave, and moves the other
 * carriageway `swing[i]` m (negative: to the left) away from ours, which widens the median (a grass strip, a
 * barrier on each side); only the segments whose openings or swing changed are rebuilt.
 */
export class Rails {
  readonly group = new THREE.Group();
  /** Guard-rail posts and median lamps (instanced by the caller); refreshed by `update`. */
  posts: THREE.Matrix4[] = [];
  lamps: THREE.Matrix4[] = [];
  private readonly segs = new Map<number, { key: string; meshes: THREE.Mesh[] }>();

  constructor(
    private readonly P: Path,
    private readonly mats: RoadMats,
  ) {}

  /** Opens the barriers at `gaps` and swings the other carriageway; returns whether anything changed. */
  update(gaps: RailGap[], swing?: Float32Array): boolean {
    const P = this.P;
    const right = gapMask(P.n, gaps, 'right');
    const median = gapMask(P.n, gaps, 'median');
    const far = gapMask(P.n, gaps, 'far');
    const sw = swing && swing.length === P.n ? swing : new Float32Array(P.n);
    const theirs = (lat: number) => (i: number) => lat + sw[i];
    let changed = false;
    for (let i0 = 0; i0 < P.n - 1; i0 += SEG) {
      const i1 = Math.min(i0 + SEG, P.n - 1);
      let key = '';
      for (let i = i0; i <= i1; i++) {
        if (right[i] || median[i] || far[i] || sw[i] !== 0) key += `${i}:${right[i]}${median[i]}${far[i]}${Math.round(sw[i] * 20)},`;
      }
      const old = this.segs.get(i0);
      if (old && old.key === key) continue;
      changed = true;
      if (old) for (const m of old.meshes) {
        m.geometry.dispose();
        this.group.remove(m);
      }
      const fw = (i: number) => P.fwy[i] === 1 && P.fwy[Math.min(i + 1, P.n - 1)] === 1;
      const wide = (i: number) => fw(i) && Math.min(sw[i], sw[Math.min(i + 1, P.n - 1)]) < -0.01;
      const apart = (i: number) => fw(i) && Math.max(sw[i], sw[Math.min(i + 1, P.n - 1)]) < -SPLIT_M;
      const bufs: Record<'concrete' | 'steel' | 'white' | 'yellow' | 'asphalt' | 'verge', GeoBuf> = {
        concrete: new GeoBuf(),
        steel: new GeoBuf(),
        white: new GeoBuf(),
        yellow: new GeoBuf(),
        asphalt: new GeoBuf(),
        verge: new GeoBuf(),
      };
      // Edge lines of both carriageways, dashed where a road leaves or joins (the lanes split there).
      const dash = (i: number) => i % 6 < 2;
      strip(bufs.white, P, i0, i1, EDGE_R - 0.2, EDGE_R, Y.mark, (i) => !right[i] || dash(i));
      strip(bufs.white, P, i0, i1, theirs(EDGE_L), theirs(EDGE_L + 0.2), Y.mark, (i) => !far[i] || dash(i));
      strip(bufs.yellow, P, i0, i1, MED_L, MED_L + 0.15, Y.mark, (i) => fw(i) && (!median[i] || dash(i)));
      // The freeway's other carriageway: surface, lanes, yellow edge line and verge; the median between them.
      strip(bufs.asphalt, P, i0, i1, theirs(ROAD_L), theirs(MED_C), Y.road, fw);
      for (const l of [-14.8, -18.4, -22]) strip(bufs.white, P, i0, i1, theirs(l - 0.08), theirs(l + 0.08), Y.mark, (i) => fw(i) && dash(i));
      strip(bufs.yellow, P, i0, i1, theirs(MED_R - 0.15), theirs(MED_R), Y.mark, fw);
      strip(bufs.verge, P, i0, i1, theirs(ROAD_L - 10), theirs(ROAD_L), Y.verge, fw, 6);
      strip(bufs.verge, P, i0, i1, theirs(MED_C), MED_C, Y.verge, wide, 6);
      // Barriers: ours on the median, theirs once the median has widened, the far one, the guard rail.
      const onRoad = (prof: [number, number][]) => prof.map(([l, y]) => [l, y + Y.road] as [number, number]);
      extrude(bufs.concrete, P, i0, i1, onRoad(jersey(MED_C)), (i) => fw(i) && !median[i], 2);
      extrude(bufs.concrete, P, i0, i1, onRoad(jersey(MED_C)), apart, 2, (i) => sw[i]);
      extrude(bufs.concrete, P, i0, i1, onRoad(jersey(ROAD_L - 0.3)), (i) => fw(i) && !far[i], 2, (i) => sw[i]);
      extrude(bufs.steel, P, i0, i1, onRoad(wbeam(ROAD_R + 0.4)), (i) => fw(i) && !right[i], 2);
      const meshes: THREE.Mesh[] = [];
      for (const [k, buf] of Object.entries(bufs) as [keyof typeof bufs, GeoBuf][]) {
        const g = buf.geometry();
        if (!g) continue;
        const m = new THREE.Mesh(g, this.mats[k]);
        m.receiveShadow = true;
        m.castShadow = k === 'concrete' || k === 'steel';
        meshes.push(m);
        this.group.add(m);
      }
      this.segs.set(i0, { key, meshes });
    }
    if (changed || (!this.posts.length && !this.lamps.length)) {
      const p = new THREE.Vector3();
      const q = new THREE.Quaternion();
      const one = new THREE.Vector3(1, 1, 1);
      const up = new THREE.Vector3(0, 1, 0);
      this.posts = [];
      for (let i = 0; i < P.n; i += 2) {
        if (!P.fwy[i] || right[i]) continue;
        const h = pointAt(P, i * STEP_M, ROAD_R + 0.5, p);
        p.y = Y.road;
        this.posts.push(new THREE.Matrix4().compose(p, q.setFromAxisAngle(up, h), one));
      }
      // Double-armed lamps on the median barrier, where it is single and closed.
      this.lamps = [];
      for (let i = 0; i < P.n; i += 25) {
        if (!P.fwy[i] || median[i] || sw[i] < -SPLIT_M) continue;
        const h = pointAt(P, i * STEP_M, MED_C, p);
        p.y = Y.road + 0.81;
        this.lamps.push(new THREE.Matrix4().compose(p, q.setFromAxisAngle(up, h), one));
      }
    }
    return changed;
  }
}

/** Half width (m) of a drawn alternative branch with its verges: buildings and trees inside it are hidden. */
export const BRANCH_CLEAR_M = 13;

/** Vertical wall `lat` m right of the path, from `top(i)` down to `bot(i)`, facing right (out = 1) or left (-1). */
function wall(buf: GeoBuf, P: Path, i0: number, i1: number, lat: number, top: (i: number) => number, bot: (i: number) => number, keep: SegMask, out: 1 | -1, tile = 4): void {
  const base = buf.count;
  for (let i = i0; i <= i1; i++) {
    const x = P.x[i] - P.tz[i] * lat;
    const z = P.z[i] + P.tx[i] * lat;
    const u = (i * STEP_M) / tile;
    buf.vert(x, top(i), z, u, top(i) / tile);
    buf.vert(x, bot(i), z, u, bot(i) / tile);
  }
  for (let i = i0; i < i1; i++) {
    if (!keep(i)) continue;
    const a = base + (i - i0) * 2;
    if (out > 0) buf.idx.push(a, a + 1, a + 2, a + 2, a + 1, a + 3);
    else buf.idx.push(a, a + 2, a + 1, a + 2, a + 3, a + 1);
  }
}

/** Above this lift (m) a branch is on its ramp or bridge: parapets and walls instead of verges and guard rail. */
const UP_M = 0.3;
/** Depth (m) of a bridge deck; below DECK_FILL_M of lift the walls go down to the ground (a ramp on fill). */
export const DECK_M = 1.2;
const DECK_FILL_M = 3.5;
/** Height (m) of a pier's cap (the cross beam under the deck). */
export const PIER_CAP_M = 1.0;

/**
 * An alternative route where it leaves the trip road, drawn as a freeway like the main road: four lanes (dashed
 * lane lines, solid edge lines), shoulders, planted verges, a guard rail with posts on the right, a concrete barrier
 * on the left and lamps every 50 m. The surface lies just below the main road's, so where the two overlap at the fork
 * the main road shows; verges, barriers, posts and lamps are only placed where `clear(x, z)` says the spot is off the
 * main road. `lift(i)` raises the branch: a little to draw it over the main road's other carriageway where it crosses
 * it at grade (a city street), or onto a ramp and bridge (a flyover): there it has concrete parapets on both sides,
 * lamps on the right one, a deck with side walls (down to the ground while low, as on fill) and piers every 30 m
 * where `pierOk(x, z)` (never on a carriageway; the caller instances `piers`, scaled to their height, and `caps`).
 * `edges(i)` narrows the surface (m left and right of the centre line, at most 8.5) where the branch grows out of our
 * road's edge; the edge lines follow it and lane lines outside it are left out. Samples `start..end` of `B`.
 */
export function buildBranch(
  B: Path,
  start: number,
  end: number,
  mats: RoadMats,
  clear: (x: number, z: number) => boolean,
  lift: (i: number) => number = () => 0,
  pierOk: (x: number, z: number) => boolean = () => true,
  edges: (i: number) => [number, number] = () => [-8.5, 8.5],
): { group: THREE.Group; posts: THREE.Matrix4[]; lamps: THREE.Matrix4[]; piers: THREE.Matrix4[]; caps: THREE.Matrix4[] } {
  const group = new THREE.Group();
  const y = Y.road - 0.04;
  const L = (i: number) => lift(Math.min(i, B.n - 1));
  const up = (i: number) => L(i) > UP_M || L(i + 1) > UP_M;
  const ground = (i: number) => !up(i);
  const at = (dy: number) => (i: number) => y + L(i) + dy;
  const dash = (i: number) => i % 6 < 2;
  const all = () => true;
  // Are the barrier (8.9 m) and the verge (11 m) on each side off the main road? (Asked once per sample: `clear`
  // may be slow.)
  const offR = new Uint8Array(end - start + 2);
  const offL = new Uint8Array(end - start + 2);
  const clearAt = (i: number, lat: number) => clear(B.x[i] - B.tz[i] * lat, B.z[i] + B.tx[i] * lat);
  for (let i = start; i <= Math.min(end + 1, B.n - 1); i++) {
    offR[i - start] = clearAt(i, 11) && clearAt(i, 8.9) ? 1 : 0;
    offL[i - start] = clearAt(i, -11) && clearAt(i, -8.9) ? 1 : 0;
  }
  // Roadside things only off the main road, and where the surface has fully opened out on that side.
  const open = (i: number, k: 0 | 1) => Math.abs(edges(i)[k]) >= 8.49 && Math.abs(edges(Math.min(i + 1, end))[k]) >= 8.49;
  const right = (i: number) => offR[i - start] === 1 && offR[Math.min(i + 1, end) - start] === 1 && open(i, 1);
  const left = (i: number) => offL[i - start] === 1 && offL[Math.min(i + 1, end) - start] === 1 && open(i, 0);
  const bufs = { asphalt: new GeoBuf(), white: new GeoBuf(), concrete: new GeoBuf(), steel: new GeoBuf(), verge: new GeoBuf() };
  const top = at(-0.02);
  const bottom = (i: number) => (L(i) < DECK_FILL_M ? Y.ground - 0.1 : y + L(i) - DECK_M);
  const span = (i: number) => L(i) >= DECK_FILL_M && L(i + 1) >= DECK_FILL_M;
  for (let i0 = start; i0 < end; i0 += SEG) {
    const i1 = Math.min(i0 + SEG, end);
    const eL = (i: number) => edges(i)[0];
    const eR = (i: number) => edges(i)[1];
    strip(bufs.asphalt, B, i0, i1, eL, eR, at(0), all);
    strip(bufs.white, B, i0, i1, (i) => eR(i) - 1.5, (i) => eR(i) - 1.3, at(0.01), all);
    strip(bufs.white, B, i0, i1, (i) => eL(i) + 1.3, (i) => eL(i) + 1.5, at(0.01), all);
    const inside = (l: number) => (i: number) => l - 0.08 > Math.max(eL(i), eL(i + 1)) + 1.5 && l + 0.08 < Math.min(eR(i), eR(i + 1)) - 1.5;
    for (const l of [-LANE_W, 0, LANE_W]) strip(bufs.white, B, i0, i1, l - 0.08, l + 0.08, at(0.01), (i) => dash(i) && inside(l)(i));
    // On the ground: verges, guard rail, barrier.
    strip(bufs.verge, B, i0, i1, 8.5, 14, Y.verge, (i) => right(i) && ground(i), 6);
    strip(bufs.verge, B, i0, i1, -14, -8.5, Y.verge, (i) => left(i) && ground(i), 6);
    extrude(bufs.steel, B, i0, i1, wbeam(8.9).map(([l, h]) => [l, h + y]), (i) => right(i) && ground(i), 2);
    extrude(bufs.concrete, B, i0, i1, jersey(-8.9).map(([l, h]) => [l, h + y]), (i) => left(i) && ground(i), 2);
    // Ramp and bridge: parapets, the deck's side walls and its underside.
    extrude(bufs.concrete, B, i0, i1, jersey(8.9).map(([l, h]) => [l, h + y]), up, 2, undefined, L);
    extrude(bufs.concrete, B, i0, i1, jersey(-8.9).map(([l, h]) => [l, h + y]), up, 2, undefined, L);
    wall(bufs.concrete, B, i0, i1, 9.2, top, bottom, up, 1);
    wall(bufs.concrete, B, i0, i1, -9.2, top, bottom, up, -1);
    strip(bufs.concrete, B, i0, i1, 9.2, -9.2, at(-DECK_M), span, 4);
  }
  // Where the drawn branch starts or ends up in the air (it crosses a carriageway right there), an abutment closes it,
  // if it can stand there (never on a carriageway: then the deck just ends).
  for (const [i, dir] of [
    [start, -1],
    [end, 1],
  ] as [number, 1 | -1][]) {
    if (L(i) <= UP_M || start >= end) continue;
    const nx = -B.tz[i];
    const nz = B.tx[i];
    if (![-9.2, 0, 9.2].every((l) => pierOk(B.x[i] + nx * l, B.z[i] + nz * l))) continue;
    const yTop = y + L(i);
    const yBot = Y.ground - 0.1;
    const c = bufs.concrete;
    const a = c.vert(B.x[i] - nx * 9.2, yTop, B.z[i] - nz * 9.2, 0, yTop / 4);
    c.vert(B.x[i] + nx * 9.2, yTop, B.z[i] + nz * 9.2, 18.4 / 4, yTop / 4);
    c.vert(B.x[i] - nx * 9.2, yBot, B.z[i] - nz * 9.2, 0, yBot / 4);
    c.vert(B.x[i] + nx * 9.2, yBot, B.z[i] + nz * 9.2, 18.4 / 4, yBot / 4);
    if (dir < 0) c.idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
    else c.idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
  }
  for (const [k, b] of Object.entries(bufs) as [keyof typeof bufs, GeoBuf][]) {
    const g = b.geometry();
    if (!g) continue;
    const m = new THREE.Mesh(g, mats[k]);
    m.receiveShadow = true;
    m.castShadow = k === 'concrete' || k === 'steel';
    group.add(m);
  }
  const posts: THREE.Matrix4[] = [];
  const lamps: THREE.Matrix4[] = [];
  const piers: THREE.Matrix4[] = [];
  const caps: THREE.Matrix4[] = [];
  const p = new THREE.Vector3();
  const q = new THREE.Quaternion();
  const one = new THREE.Vector3(1, 1, 1);
  const upV = new THREE.Vector3(0, 1, 0);
  for (let i = start; i <= end; i += 2) {
    const lamp = (i - start) % 26 === 0;
    if (up(i)) {
      if (lamp) {
        const h = pointAt(B, i * STEP_M, 8.9, p);
        p.y = y + L(i) + 0.81;
        lamps.push(new THREE.Matrix4().compose(p, q.setFromAxisAngle(upV, h + Math.PI), one));
      }
      const pierTop = y + L(i) - DECK_M - PIER_CAP_M;
      if ((i - start) % 15 === 0 && L(i) >= DECK_FILL_M && pierTop > 1) {
        const h = pointAt(B, i * STEP_M, 0, p);
        if (pierOk(p.x, p.z)) {
          q.setFromAxisAngle(upV, h);
          piers.push(new THREE.Matrix4().compose(new THREE.Vector3(p.x, Y.ground, p.z), q, new THREE.Vector3(1, pierTop - Y.ground, 1)));
          caps.push(new THREE.Matrix4().compose(new THREE.Vector3(p.x, pierTop, p.z), q, one));
        }
      }
      continue;
    }
    if (!right(i)) continue;
    const h = pointAt(B, i * STEP_M, 9.0, p);
    p.y = y;
    posts.push(new THREE.Matrix4().compose(p, q.setFromAxisAngle(upV, h), one));
    if (lamp) {
      pointAt(B, i * STEP_M, 10.2, p);
      p.y = Y.verge;
      lamps.push(new THREE.Matrix4().compose(p, q.setFromAxisAngle(upV, h + Math.PI), one));
    }
  }
  return { group, posts, lamps, piers, caps };
}

/**
 * Is a branch centred at (x, z) entirely over the main road's other carriageway (left of our lanes), so that drawn
 * below the main road it would stay hidden and look detached from our lanes?
 */
export function overOtherCarriageway(cor: Corridor, x: number, z: number): boolean {
  const q = cor.query(x, z);
  return !!q && q.d < 60 && q.lat <= MED_L - 8.5 && q.lat >= ROAD_L - 8.5;
}

/** An area kept free of buildings and trees (a drawn branch with its verges), with its bounding box. */
export interface KeepOut {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  inside(x: number, z: number): boolean;
}

/** The strip `half` m to each side of samples `start..end` of `B`. */
export function stripKeepOut(B: Path, start: number, end: number, half: number): KeepOut {
  const cor = new Corridor(B);
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (let i = start; i <= end; i++) {
    minX = Math.min(minX, B.x[i] - half);
    maxX = Math.max(maxX, B.x[i] + half);
    minZ = Math.min(minZ, B.z[i] - half);
    maxZ = Math.max(maxZ, B.z[i] + half);
  }
  return {
    minX,
    maxX,
    minZ,
    maxZ,
    inside: (x, z) => {
      if (x < minX || x > maxX || z < minZ || z > maxZ) return false;
      const qq = cor.query(x, z);
      return !!qq && qq.i >= start && qq.i <= end && Math.abs(qq.lat) <= half && qq.d <= half + 2;
    },
  };
}

/** Widest gore (m between the two roads' edge lines) drawn; beyond it the verge and barriers take over. */
export const GORE_MAX_M = 10;

/**
 * The gore where a branch leaves (or joins) our road on `side` (+1 right, -1 left): the paved triangle between our
 * edge line and the branch's near edge line, hatched with white chevrons every 8 m and outlined in solid white on
 * our side, and the place of the crash cushion at its nose (where it reaches `maxW`). Branch samples are
 * walked from `from` towards `to` (either direction), starting where the branch begins to separate.
 */
export function buildGore(
  P: Path,
  cor: Corridor,
  B: Path,
  from: number,
  to: number,
  side: 1 | -1,
  mats: RoadMats,
  maxW = GORE_MAX_M,
): { group: THREE.Group; cushion: THREE.Matrix4 | null } {
  const group = new THREE.Group();
  const step = to >= from ? 1 : -1;
  const pts: { inner: [number, number]; outer: [number, number]; w: number }[] = [];
  let nose: { x: number; z: number; tx: number; tz: number } | null = null;
  for (let i = from; step > 0 ? i <= to : i >= to; i += step) {
    const q = cor.query(B.x[i], B.z[i]);
    if (!q) continue;
    const w = side * q.lat - 2 * EDGE_R; // our edge at side*EDGE_R, the branch's near edge EDGE_R back from its centre
    if (w < 0.2) {
      if (pts.length) break;
      continue;
    }
    const pi = q.i;
    const inner: [number, number] = [P.x[pi] - P.tz[pi] * side * EDGE_R, P.z[pi] + P.tx[pi] * side * EDGE_R];
    const outer: [number, number] = [B.x[i] + B.tz[i] * side * EDGE_R, B.z[i] - B.tx[i] * side * EDGE_R];
    if (w >= maxW) {
      nose = { x: (inner[0] + outer[0]) / 2, z: (inner[1] + outer[1]) / 2, tx: B.tx[i] * step, tz: B.tz[i] * step };
      break;
    }
    pts.push({ inner, outer, w });
  }
  if (pts.length < 2) return { group, cushion: null };
  const paving = new GeoBuf();
  const white = new GeoBuf();
  // Flat quad a-b-c-d at height y, its triangles wound to face up whatever the order of the corners.
  const quad = (buf: GeoBuf, a: [number, number], b: [number, number], c: [number, number], d: [number, number], y: number) => {
    const k = buf.vert(a[0], y, a[1], 0, 0);
    buf.vert(b[0], y, b[1], 1, 0);
    buf.vert(c[0], y, c[1], 1, 1);
    buf.vert(d[0], y, d[1], 0, 1);
    const up = (p: [number, number], q: [number, number], r: [number, number]) => (q[1] - p[1]) * (r[0] - p[0]) - (q[0] - p[0]) * (r[1] - p[1]) > 0;
    buf.idx.push(...(up(a, b, c) ? [k, k + 1, k + 2] : [k, k + 2, k + 1]), ...(up(a, c, d) ? [k, k + 2, k + 3] : [k, k + 3, k + 2]));
  };
  const yPave = Y.road - 0.02;
  const yMark = Y.mark + 0.02;
  for (let k = 0; k + 1 < pts.length; k++) {
    const a = pts[k];
    const b = pts[k + 1];
    quad(paving, a.inner, b.inner, b.outer, a.outer, yPave);
    // Solid line along our side of the gore.
    const nx = a.outer[0] - a.inner[0];
    const nz = a.outer[1] - a.inner[1];
    const nl = Math.hypot(nx, nz) || 1;
    const ox = (nx / nl) * 0.2;
    const oz = (nz / nl) * 0.2;
    quad(white, a.inner, b.inner, [b.inner[0] + ox, b.inner[1] + oz], [a.inner[0] + ox, a.inner[1] + oz], yMark);
  }
  // Chevrons: from the branch's edge back to our edge 6 m further along, every 8 m (4 samples), 0.45 m wide.
  for (let k = 0; k + 3 < pts.length; k += 4) {
    const a = pts[k].outer;
    const b = pts[k + 3].inner;
    const dx = b[0] - a[0];
    const dz = b[1] - a[1];
    const l = Math.hypot(dx, dz) || 1;
    const px = (-dz / l) * 0.225;
    const pz = (dx / l) * 0.225;
    quad(white, [a[0] - px, a[1] - pz], [b[0] - px, b[1] - pz], [b[0] + px, b[1] + pz], [a[0] + px, a[1] + pz], yMark);
  }
  for (const [buf, mat] of [
    [paving, mats.asphalt],
    [white, mats.white],
  ] as [GeoBuf, THREE.Material][]) {
    const g = buf.geometry();
    if (g) group.add(Object.assign(new THREE.Mesh(g, mat), { receiveShadow: true }));
  }
  let cushion: THREE.Matrix4 | null = null;
  if (nose) {
    // Facing the traffic that reaches the nose (against `step`'s direction for a split, with it for a merge).
    const yaw = Math.atan2(-nose.tz, nose.tx);
    cushion = new THREE.Matrix4().compose(
      new THREE.Vector3(nose.x, Y.road, nose.z),
      new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), yaw),
      new THREE.Vector3(1, 1, 1),
    );
  }
  return { group, cushion };
}

