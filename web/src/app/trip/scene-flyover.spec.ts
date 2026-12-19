import { Corridor, GORE_MAX_M, MED_C, ROAD_L, ROAD_R, STEP_M, samplePath } from './scene-road';
import { FLY_CLEAR, FLY_H, FLY_NOSE_W, Seen, crossingHeights, groundMask, leftBranch, swingKeepOut, taperedSwing } from './scene-flyover';
import { StreetPath } from './trip.model';

/** Our path: 4 km straight along +x, 2 m samples (the right-hand side is +z, lat = z). */
const N = 2001;

/**
 * A branch seen from our path: on our lanes for 60 m from x = 600 m, then leaving to the left at `deg` degrees;
 * `back` makes it return parallel once `maxLat` m away (a road that stays near), else it goes on away.
 */
function branch(deg: number, maxLat = Infinity): Seen[] {
  const out: Seen[] = [];
  const a = (deg * Math.PI) / 180;
  let x = 600;
  let lat = 0;
  for (let k = 0; k < 900; k++) {
    if (k >= 30 && -lat < maxLat) {
      x += STEP_M * Math.cos(a);
      lat -= STEP_M * Math.sin(a);
    } else x += STEP_M;
    const i = Math.round(x / STEP_M);
    out.push(i < N && -lat < 100 ? { i, lat } : { i: -1, lat: 0 });
  }
  return out;
}

describe('leftBranch', () => {
  it('climbs from a short gore and only crosses the swung carriageway high enough', () => {
    const seen = branch(10);
    const f = leftBranch(seen, N);
    expect(f.fly).toBe(true);
    expect(f.nose).toBeGreaterThan(30);
    expect(-seen[f.nose].lat - 14.4).toBeGreaterThanOrEqual(FLY_NOSE_W);
    for (let k = 0; k <= f.nose; k++) expect(f.h[k]).toBe(0);
    expect(Math.max(...f.h)).toBeCloseTo(FLY_H, 5);
    const sw = taperedSwing(N, f.need);
    expect(Math.min(...sw)).toBeLessThan(-10);
    seen.forEach((sv, k) => {
      if (sv.i < 0) return;
      // Wherever the branch (with its barriers) overlaps the other carriageway's surface or barrier, it is high.
      const overlaps = sv.lat - 9.2 < MED_C + sw[sv.i] + 0.3 && sv.lat + 9.2 > ROAD_L + sw[sv.i];
      if (overlaps) expect(f.h[k]).toBeGreaterThanOrEqual(FLY_CLEAR);
    });
    // It comes down again once well away.
    expect(f.h[seen.length - 1]).toBe(0);
  });

  it('keeps a branch that stays near our road on the ground in the widened median', () => {
    const seen = branch(6, 30);
    const f = leftBranch(seen, N);
    expect(f.fly).toBe(false);
    expect(Math.max(...f.h)).toBe(0);
    const sw = taperedSwing(N, f.need);
    for (const sv of seen) if (sv.i >= 0) expect(sv.lat - 9.2).toBeGreaterThanOrEqual(MED_C + sw[sv.i] + 0.3 - 1e-6);
  });
});

describe('taperedSwing', () => {
  it('meets each need and bends at most about 1:8, nothing far away', () => {
    const sw = taperedSwing(N, [[1000, -30]]);
    expect(sw[1000]).toBeCloseTo(-30, 5);
    let steepest = 0;
    for (let i = 1; i < N; i++) steepest = Math.max(steepest, Math.abs(sw[i] - sw[i - 1]) / STEP_M);
    expect(steepest).toBeLessThan(1 / 7.5);
    expect(sw[1000 - 200]).toBe(0);
    expect(sw[1000 + 200]).toBe(0);
  });

  it('stays 0 where our road is a city street (no separate other carriageway to move)', () => {
    const fwy = new Uint8Array(N).fill(1);
    fwy.fill(0, 1050, N); // the freeway ends 100 m after the need
    const sw = taperedSwing(N, [[1000, -30]], fwy);
    expect(sw[1000]).toBeCloseTo(-30, 5);
    expect(sw[1049]).toBeLessThan(0);
    for (let i = 1050; i < 1200; i++) expect(sw[i]).toBe(0);
  });
});

describe('swingKeepOut', () => {
  it('covers the land of the swung carriageway beyond our corridor only', () => {
    const P = samplePath({ points: [[0, 0], [4, 0]], cum_m: [0, 4000], length_m: 4000, streets: [{ from_m: 0, name: 'Ventura Freeway', ref: 'US 101' }] } as StreetPath);
    const sw = taperedSwing(P.n, [[1000, -30]]);
    const ko = swingKeepOut(P, new Corridor(P, 150), sw)!;
    expect(ko).not.toBeNull();
    expect(ko.inside(2000, -50)).toBe(true); // under their swung lanes
    expect(ko.inside(2000, -20)).toBe(false); // in our own corridor (kept free anyway)
    expect(ko.inside(2000, 30)).toBe(false); // on our right
    expect(ko.inside(2000, -90)).toBe(false); // beyond their verge
    expect(ko.inside(500, -50)).toBe(false); // where nothing swung
  });
});

/** A branch from (x0, lat0) heading `deg` degrees to the left of our path, `shared` samples along our road first. */
function crossing(lat0: number, deg: number, shared = 0): { seen: Seen[]; cos: number[] } {
  const seen: Seen[] = [];
  const cos: number[] = [];
  const a = (deg * Math.PI) / 180;
  let x = 1000;
  let lat = lat0;
  for (let k = 0; k < 600; k++) {
    const turning = k >= shared;
    if (turning) {
      x += STEP_M * Math.cos(a);
      lat -= STEP_M * Math.sin(a);
    } else x += STEP_M;
    seen.push({ i: Math.round(x / STEP_M), lat });
    cos.push(turning ? Math.cos(a) : 1);
  }
  return { seen, cos };
}

/** Does a branch sample with its barriers overlap a freeway carriageway (ours, or the other one, not swung)? */
const overCarriageway = (lat: number) => (lat - 9.2 < ROAD_R && lat + 9.2 > MED_C + 0.3) || (lat - 9.2 < MED_C - 0.3 && lat + 9.2 > ROAD_L);

describe('crossingHeights', () => {
  const fwy = new Uint8Array(N).fill(1);

  it('carries a road that crosses ours at an interchange over both carriageways, then down', () => {
    const { seen, cos } = crossing(11, 50);
    const ground = groundMask(seen, cos, [0, 0], [GORE_MAX_M, GORE_MAX_M]);
    const h = crossingHeights(seen, null, ground, fwy);
    expect(h[0]).toBeCloseTo(FLY_H, 5); // starts up there: it crosses right away
    seen.forEach((sv, k) => {
      if (overCarriageway(sv.lat)) expect(h[k]).toBeGreaterThanOrEqual(FLY_CLEAR);
    });
    expect(h[seen.length - 1]).toBe(0);
  });

  it('keeps a branch that turns straight off our road across it hidden on the ground: no room to climb', () => {
    const { seen, cos } = crossing(0, 60, 80);
    const ground = groundMask(seen, cos, [0, 0], [GORE_MAX_M, GORE_MAX_M]);
    const h = crossingHeights(seen, null, ground, fwy);
    for (let k = 0; k < 80; k++) expect(h[k]).toBe(0);
    // Never part way up over a carriageway (a ramp with its parapets on our lanes): flat there, or high enough.
    seen.forEach((sv, k) => {
      if (overCarriageway(sv.lat)) expect(h[k] === 0 || h[k] >= FLY_CLEAR).toBe(true);
    });
  });

  it('bridges a branch that goes out far enough to climb before it turns back over our road', () => {
    // Out to the right at 10 degrees for 400 m (some 70 m out), then back to the left at 30 degrees across.
    const seen: Seen[] = [];
    const cos: number[] = [];
    let x = 1000;
    let lat = 0;
    for (let k = 0; k < 600; k++) {
      const a = k < 30 ? 0 : k < 230 ? (-10 * Math.PI) / 180 : (30 * Math.PI) / 180;
      x += STEP_M * Math.cos(a);
      lat -= STEP_M * Math.sin(a);
      seen.push({ i: Math.round(x / STEP_M), lat });
      cos.push(Math.cos(a));
    }
    const h = crossingHeights(seen, null, groundMask(seen, cos, [1, 0], [GORE_MAX_M, GORE_MAX_M]), fwy);
    let crossed = 0;
    seen.forEach((sv, k) => {
      if (k > 230 && overCarriageway(sv.lat)) {
        crossed++;
        expect(h[k]).toBeGreaterThanOrEqual(FLY_CLEAR);
      }
    });
    expect(crossed).toBeGreaterThan(10);
  });

  it('leaves a crossing of a city street at grade', () => {
    const { seen, cos } = crossing(11, 50);
    const h = crossingHeights(seen, null, groundMask(seen, cos, [0, 0], [GORE_MAX_M, GORE_MAX_M]), new Uint8Array(N));
    expect(Math.max(...h)).toBe(0);
  });
});

describe('groundMask', () => {
  it('never puts a low ramp on our lanes when a right branch turns back over our road', () => {
    // Out to the right at 10 degrees for 60 m, then back to the left at 40 degrees across our road.
    const seen: Seen[] = [];
    const cos: number[] = [];
    let x = 1000;
    let lat = 0;
    for (let k = 0; k < 400; k++) {
      const a = k < 30 ? 0 : k < 60 ? (-10 * Math.PI) / 180 : (40 * Math.PI) / 180;
      x += STEP_M * Math.cos(a);
      lat -= STEP_M * Math.sin(a);
      seen.push({ i: Math.round(x / STEP_M), lat });
      cos.push(Math.cos(a));
    }
    const fwy = new Uint8Array(N).fill(1);
    const ground = groundMask(seen, cos, [1, 0], [GORE_MAX_M, GORE_MAX_M]);
    const h = crossingHeights(seen, null, ground, fwy);
    // It turns back about 10 m out, with some 20 m left before our lanes: no room to climb, so it stays flat
    // (hidden under our road) across it; never a low ramp with parapets on our lanes.
    for (let k = 0; k < 30; k++) expect(ground[k]).toBe(1);
    seen.forEach((sv, k) => {
      if (overCarriageway(sv.lat)) expect(h[k] === 0 || h[k] >= FLY_CLEAR).toBe(true);
    });
  });

  it('keeps a right fork on the ground from the junction to its gore nose only', () => {
    const { seen, cos } = crossing(0, -8, 30); // leaves to the right at 8 degrees
    const g = groundMask(seen, cos, [1, 0], [GORE_MAX_M, GORE_MAX_M]);
    const nose = seen.findIndex((sv) => sv.lat - 14.4 >= GORE_MAX_M);
    expect(nose).toBeGreaterThan(30);
    for (let k = 0; k < nose; k++) expect(g[k]).toBe(1);
    for (let k = nose; k < seen.length; k++) expect(g[k]).toBe(0);
  });
});

