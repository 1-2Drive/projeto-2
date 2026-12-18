/**
 * Left forks off a freeway, as real interchanges build them: the other carriageway swings away so the median
 * widens, and the branch leaves our lanes at a short gore, climbs in the widened median and crosses the other
 * carriageway on a bridge (or, when it stays near our road, runs on the ground in the widened median).
 *
 * Any other stretch of a branch that passes over a carriageway (a road crossing ours at an interchange) goes over it
 * on a bridge too (`crossingHeights`).
 *
 * Pure functions on numbers, so they can be tested without a scene: `leftBranch` gives the branch's heights and
 * the swing the other carriageway needs, `taperedSwing` turns those needs into a smooth swing along our path,
 * `swingKeepOut` is the land the swung carriageway now covers (no buildings or trees there), `groundMask` and
 * `crossingHeights` raise what crosses a carriageway.
 */
import { CORRIDOR, Corridor, EDGE_R, GORE_MAX_M, KeepOut, MED_C, Path, ROAD_L, ROAD_R, STEP_M } from './scene-road';

/** Height (m) of a flyover's deck above the road. */
export const FLY_H = 7;
/** Height (m) the deck must have reached wherever it may be over the other carriageway (4.6 m clear under it). */
export const FLY_CLEAR = 5.8;
/** Length (m) of the climb, and of the way down. */
export const FLY_RAMP_M = 140;
/** A left branch that gets farther than this (m) from our path crosses the other carriageway on a bridge; one that
 * stays nearer runs on the ground in the widened median. */
export const FLY_REACH_M = 45;
/** Width (m) of the gore where a left flyover starts to climb; its crash cushion stands there. */
export const FLY_NOSE_W = 4;
/** Half width (m) of a branch with its barriers, and the room kept between it and the other carriageway's barrier. */
const BRANCH_HALF_M = 9.2;
const ROOM_M = 0.6;
/** Half width of a concrete barrier (m). */
const BARRIER_HALF_M = 0.3;
/** The swing tapers in and out over at least this length (m), and at most 1 m sideways per SWING_RATE m along. */
const SWING_MIN_TAPER_M = 150;
const SWING_RATE = 12;

/** A branch sample seen from our road: the nearest sample `i` of our path and the offset `lat` (m right of it);
 * i = -1 where the branch is far from our road. */
export interface Seen {
  i: number;
  lat: number;
}

const smooth = (t: number) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));

/**
 * A branch that leaves our road on the left, its samples listed from the junction outward (`seen`). Returns the
 * height of its deck at each of them (`h`), how far the other carriageway must swing (`need`: our path's sample ->
 * metres, negative = to the left) so that the branch never meets it below FLY_CLEAR, the index in `seen` of the
 * gore's nose (-1 if the branch never gets that far from our lanes) and whether it is a flyover (`fly`: it gets
 * FLY_REACH_M away; otherwise it stays on the ground in the widened median). `n` is our path's sample count.
 */
export function leftBranch(seen: Seen[], n: number): { h: Float32Array; need: Map<number, number>; nose: number; fly: boolean } {
  const h = new Float32Array(seen.length);
  const need = new Map<number, number>();
  const require = (k: number) => {
    const sv = seen[k];
    if (sv.i < 0) return;
    // Their barrier (at MED_C + swing) must stay left of the branch's left barrier.
    const s = sv.lat - BRANCH_HALF_M - ROOM_M - BARRIER_HALF_M - MED_C;
    if (s < 0) need.set(sv.i, Math.min(need.get(sv.i) ?? 0, s));
  };
  const fly = seen.some((sv) => sv.i < 0 || sv.lat < -FLY_REACH_M);
  const width = (sv: Seen) => -sv.lat - 2 * EDGE_R; // between our left edge line and the branch's right one
  const nose = seen.findIndex((sv) => sv.i >= 0 && width(sv) >= (fly ? FLY_NOSE_W : GORE_MAX_M));
  if (!fly || nose < 0) {
    for (let k = 0; k < seen.length; k++) require(k);
    return { h, need, nose, fly: false };
  }
  // Climb from the nose; the other carriageway keeps away until the deck is high enough to pass over it.
  const ramp = FLY_RAMP_M / STEP_M;
  let k = 0;
  for (; k < seen.length; k++) {
    h[k] = FLY_H * smooth((k - nose) / ramp);
    if (h[k] >= FLY_CLEAR) break;
    require(k);
  }
  // Up there until it is clear of the swung carriageway and its far verge (or far from our road), then down.
  const sw = taperedSwing(n, need);
  const top = nose + Math.ceil(ramp);
  let down = -1;
  for (k = top; k < seen.length; k++) {
    const sv = seen[k];
    if (sv.i < 0 || sv.lat + BRANCH_HALF_M + 2 < ROAD_L - 10 + sw[sv.i]) {
      down = k;
      break;
    }
  }
  for (k = Math.max(nose, 0); k < seen.length; k++) {
    if (k < top) h[k] = Math.max(h[k], FLY_H * smooth((k - nose) / ramp));
    else h[k] = down < 0 || k < down ? FLY_H : FLY_H * (1 - smooth((k - down) / ramp));
  }
  return { h, need, nose, fly: true };
}

/**
 * The swing (m, negative = left) of the other carriageway at each of our path's `n` samples: at least what `need`
 * asks at its samples, tapering in and out smoothly (cosine) over SWING_RATE m per metre of swing (at least
 * SWING_MIN_TAPER_M), so the carriageway bends at most about 1:8. With `fwy` (our path's freeway mask) it stays 0
 * where the road is a city street: only a freeway has a separate other carriageway to move.
 */
export function taperedSwing(n: number, need: Iterable<[number, number]>, fwy?: Uint8Array): Float32Array {
  const sw = new Float32Array(n);
  for (const [i, s] of need) {
    if (!(s < 0)) continue;
    const len = Math.max(SWING_MIN_TAPER_M, SWING_RATE * -s) / STEP_M;
    const lo = Math.max(0, Math.floor(i - len));
    const hi = Math.min(n - 1, Math.ceil(i + len));
    for (let k = lo; k <= hi; k++) {
      const d = Math.abs(k - i) / len;
      if (d >= 1) continue;
      const v = (s * (1 + Math.cos(Math.PI * d))) / 2;
      if (v < sw[k] && (!fwy || fwy[k])) sw[k] = v;
    }
  }
  return sw;
}

/** Where the swing is more than this (m), the land under the swung carriageway is cleared. */
const CLEAR_FROM_M = 1;

/**
 * The land the other carriageway and its far verge cover where they swung away (beyond our road's corridor), and the
 * widened median: no buildings or trees there. `cor` must reach far enough (a coarse corridor, ~150 m cells).
 */
export function swingKeepOut(P: Path, cor: Corridor, sw: Float32Array): KeepOut | null {
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (let i = 0; i < P.n; i++) {
    if (sw[i] >= -CLEAR_FROM_M) continue;
    const r = -sw[i] - ROAD_L + 14;
    minX = Math.min(minX, P.x[i] - r);
    maxX = Math.max(maxX, P.x[i] + r);
    minZ = Math.min(minZ, P.z[i] - r);
    maxZ = Math.max(maxZ, P.z[i] + r);
  }
  if (minX > maxX) return null;
  return {
    minX,
    maxX,
    minZ,
    maxZ,
    inside: (x, z) => {
      if (x < minX || x > maxX || z < minZ || z > maxZ) return false;
      const q = cor.query(x, z);
      return !!q && q.d < 250 && sw[q.i] < -CLEAR_FROM_M && q.lat < CORRIDOR[0] + 1 && q.lat > ROAD_L - 12 + sw[q.i];
    },
  };
}

/** A branch that comes back towards our path by this much (m) before its gore has opened is turning back over our
 * road (OSM lines wiggle by less). */
const TURN_BACK_M = 4;
/** A branch this close to our path (m) and this well aligned with it runs on our own road (the shared part). */
const SHARED_LAT_M = 4;
const SHARED_COS = Math.cos((25 * Math.PI) / 180);

/**
 * Samples of a branch (`seen`, in drawing order) that must stay on the ground: where it is our own road (close and
 * aligned, `cos[k]` = |cos| of the angle between the two), and from each end where it meets our lanes at a shallow
 * junction (`ends`: side +1 right / -1 left, or 0 for none, for the first and last sample) up to the gore's nose
 * (`noseW`: the gore's width there for each end). A branch that turns back towards our road before its gore has
 * opened, or gets to the other side of it, leaves the ground there: it crosses our road, so it goes over it.
 */
export function groundMask(seen: Seen[], cos: number[], ends: [number, number], noseW: [number, number]): Uint8Array {
  const g = new Uint8Array(seen.length);
  seen.forEach((sv, k) => {
    if (sv.i >= 0 && Math.abs(sv.lat) < SHARED_LAT_M && cos[k] > SHARED_COS) g[k] = 1;
  });
  ends.forEach((side, e) => {
    if (!side) return;
    let farthest = -Infinity;
    for (let j = 0; j < seen.length; j++) {
      const k = e === 0 ? j : seen.length - 1 - j;
      const sv = seen[k];
      if (sv.i < 0) break;
      const out = side * sv.lat; // how far out on its side
      if (out - 2 * EDGE_R >= noseW[e] || out < -EDGE_R || (farthest > SHARED_LAT_M && out < farthest - TURN_BACK_M)) break;
      farthest = Math.max(farthest, out);
      g[k] = 1;
    }
  });
  return g;
}

/**
 * Heights that carry a branch over every carriageway it crosses (ours, or the other one where it swung by `swing`)
 * outside the `ground` samples: FLY_H over them, with ramps of FLY_RAMP_M on either side, steeper where the ground
 * part comes sooner (the ramp never rises inside it). A branch that starts or ends over a carriageway starts or ends
 * up there (the caller closes it with an abutment where that stands clear). Where there is no room to get high
 * enough before a carriageway, the branch stays on the ground across it (drawn under our road, hidden, like the
 * start of any fork) and climbs beyond it. With `fwy` (our path's freeway mask), only freeway carriageways count: a
 * city street is crossed at grade.
 */
export function crossingHeights(seen: Seen[], swing: Float32Array | null, ground: Uint8Array, fwy?: Uint8Array): Float32Array {
  let g = ground;
  let h = heightsOnce(seen, swing, g, fwy);
  // Carriageway samples it cannot clear join the ground, until none is left (each pass moves the ramp past them).
  for (let pass = 0; pass < 20; pass++) {
    const over = overCarriageway(seen, swing, g, fwy);
    const low = over.some((o, k) => o === 1 && h[k] < FLY_CLEAR);
    if (!low) break;
    g = Uint8Array.from(g, (v, k) => (v || (over[k] && h[k] < FLY_CLEAR) ? 1 : 0));
    h = heightsOnce(seen, swing, g, fwy);
  }
  return h;
}

/** Per sample: 1 where the branch (with its barriers) is over a freeway carriageway, outside the ground samples. */
function overCarriageway(seen: Seen[], swing: Float32Array | null, ground: Uint8Array, fwy?: Uint8Array): Uint8Array {
  const need = new Uint8Array(seen.length);
  seen.forEach((sv, k) => {
    if (sv.i < 0 || ground[k] || (fwy && !fwy[sv.i])) return;
    const s = swing ? swing[sv.i] : 0;
    const lo = sv.lat - BRANCH_HALF_M;
    const hi = sv.lat + BRANCH_HALF_M;
    const ours = lo < ROAD_R + 0.5 && hi > MED_C + 0.3;
    const theirs = lo < MED_C + s - 0.3 && hi > ROAD_L + s - 0.5;
    if (ours || theirs) need[k] = 1;
  });
  return need;
}

/** One pass of `crossingHeights` for the given ground samples. */
function heightsOnce(seen: Seen[], swing: Float32Array | null, ground: Uint8Array, fwy?: Uint8Array): Float32Array {
  const n = seen.length;
  const h = new Float32Array(n);
  const need = overCarriageway(seen, swing, ground, fwy);
  if (!need.some((v) => v === 1)) return h;
  const dist = (mask: Uint8Array) => {
    const d = new Float32Array(n).fill(Infinity);
    for (let k = 0, last = -Infinity; k < n; k++) {
      if (mask[k]) last = k;
      d[k] = k - last;
    }
    for (let k = n - 1, last = Infinity; k >= 0; k--) {
      if (mask[k]) last = k;
      d[k] = Math.min(d[k], last - k);
    }
    return d;
  };
  const dNeed = dist(need);
  const dGround = dist(ground);
  const ramp = FLY_RAMP_M / STEP_M;
  let room = Infinity;
  for (let k = 0; k < n; k++) if (need[k]) room = Math.min(room, dGround[k]);
  const up = Math.max(10, Math.min(ramp, room * 0.9));
  for (let k = 0; k < n; k++) h[k] = Math.min(FLY_H * (1 - smooth(dNeed[k] / ramp)), FLY_H * smooth(dGround[k] / up));
  return h;
}

