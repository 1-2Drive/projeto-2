import * as THREE from 'three';

import { Corridor, GORE_MAX_M, Path, RailGap, Rails, RoadMats, STEP_M, Y, buildGore, junctionGap, rampGap, samplePath } from './scene-road';
import { StreetPath } from './trip.model';

/** A straight freeway 2 km long, driven towards +x (the right-hand side is +z). */
function straightFreeway(): StreetPath {
  const pts: [number, number][] = [];
  for (let i = 0; i <= 200; i++) pts.push([i * 0.01, 0]);
  const cum = pts.map((_, i) => i * 10);
  return { points: pts, cum_m: cum, length_m: cum[cum.length - 1], streets: [{ from_m: 0, name: 'Hollywood Freeway', ref: 'US 101' }] } as StreetPath;
}

/** A road starting at (x0, z0) and heading `deg` degrees off the path's direction (towards +z when positive). */
function roadFrom(x0: number, z0: number, deg: number, lengthM = 300): [number, number][] {
  const a = (deg * Math.PI) / 180;
  const pts: [number, number][] = [];
  for (let t = 0; t <= lengthM; t += 20) pts.push([x0 + t * Math.cos(a), z0 + t * Math.sin(a)]);
  return pts;
}

const mats = {
  concrete: new THREE.MeshBasicMaterial(),
  steel: new THREE.MeshBasicMaterial(),
  white: new THREE.MeshBasicMaterial(),
  yellow: new THREE.MeshBasicMaterial(),
  asphalt: new THREE.MeshBasicMaterial(),
  verge: new THREE.MeshBasicMaterial(),
} as unknown as RoadMats;

/** Number of guard-rail posts between two distances along the path. */
function postsBetween(P: Path, rails: Rails, fromM: number, toM: number): number {
  const p = new THREE.Vector3();
  return rails.posts.filter((m) => {
    p.setFromMatrixPosition(m);
    return p.x >= fromM && p.x <= toM;
  }).length;
}

describe('junctionGap', () => {
  it('opens the right side where an off-ramp leaves at a shallow angle', () => {
    const P = samplePath(straightFreeway());
    const gap = junctionGap(new Corridor(P), P, roadFrom(1000, 12, 12));
    expect(gap).not.toBeNull();
    expect(gap!.side).toBe(1);
    expect(gap!.from * STEP_M).toBeLessThanOrEqual(1000);
    expect(gap!.to * STEP_M).toBeGreaterThan(1150);
  });

  it('opens the far side where a road joins the other carriageway', () => {
    const P = samplePath(straightFreeway());
    const gap = junctionGap(new Corridor(P), P, roadFrom(800, -32, -10));
    expect(gap?.side).toBe(-1);
  });

  it('leaves the barriers where a road only runs alongside (OSM lines of the freeway itself)', () => {
    const P = samplePath(straightFreeway());
    const alongside: [number, number][] = [];
    for (let x = 1000; x <= 1400; x += 20) alongside.push([x, 13 + 3 * Math.sin(x / 40)]);
    expect(junctionGap(new Corridor(P), P, alongside)).toBeNull();
    // ...unless it is a branch the planner drew, which may peel away slowly.
    expect(junctionGap(new Corridor(P), P, alongside, true)?.side).toBe(1);
  });

  it('opens the gore of a ramp from the server list, after an off-ramp and before an on-ramp', () => {
    const P = samplePath(straightFreeway());
    const off = rampGap(P, 1000, 'off', 1);
    const on = rampGap(P, 1000, 'on', -1);
    expect(off.from * STEP_M).toBeLessThanOrEqual(980);
    expect(off.to * STEP_M).toBeGreaterThanOrEqual(1150);
    expect(on.from * STEP_M).toBeLessThanOrEqual(850);
    expect(on.to * STEP_M).toBeLessThanOrEqual(1022);
    expect(on.side).toBe(-1);
  });

  it('leaves the barriers where a road only crosses the freeway (a bridge)', () => {
    const P = samplePath(straightFreeway());
    expect(junctionGap(new Corridor(P), P, roadFrom(1000, 12, 90))).toBeNull();
  });
});

describe('Rails', () => {
  it('has no guard-rail posts where a gap opens the right side, and keeps them elsewhere', () => {
    const P = samplePath(straightFreeway());
    const rails = new Rails(P, mats);
    rails.update([]);
    const all = rails.posts.length;
    expect(postsBetween(P, rails, 1000, 1200)).toBeGreaterThan(40);

    const gap: RailGap = { from: 500, to: 600, side: 1 };
    expect(rails.update([gap])).toBe(true);
    expect(postsBetween(P, rails, 1004, 1196)).toBe(0);
    expect(postsBetween(P, rails, 200, 900)).toBeGreaterThan(150);
    expect(rails.posts.length).toBeLessThan(all);
  });

  it('rebuilds nothing when the gaps have not changed', () => {
    const P = samplePath(straightFreeway());
    const rails = new Rails(P, mats);
    const gaps: RailGap[] = [{ from: 300, to: 380, side: -1, median: true }];
    expect(rails.update(gaps)).toBe(true);
    const meshes = rails.group.children.length;
    expect(rails.update(gaps)).toBe(false);
    expect(rails.group.children.length).toBe(meshes);
  });
});

/** Number of drawn edge-line segments (white mesh triangles at mark height) between two distances along the path. */
function edgeLineTriangles(rails: Rails, fromM: number, toM: number): number {
  let n = 0;
  rails.group.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh || m.material !== mats.white) return;
    const pos = m.geometry.getAttribute('position');
    const idx = m.geometry.index!;
    for (let k = 0; k < idx.count; k += 3) {
      const x = (pos.getX(idx.getX(k)) + pos.getX(idx.getX(k + 1)) + pos.getX(idx.getX(k + 2))) / 3;
      const z = (pos.getZ(idx.getX(k)) + pos.getZ(idx.getX(k + 1)) + pos.getZ(idx.getX(k + 2))) / 3;
      if (x >= fromM && x <= toM && z > 0) n++; // right-hand edge line only
    }
  });
  return n;
}

describe('Rails edge lines', () => {
  it('dashes our right edge line where a road leaves on the right', () => {
    const P = samplePath(straightFreeway());
    const rails = new Rails(P, mats);
    rails.update([]);
    const solid = edgeLineTriangles(rails, 1000, 1200);
    rails.update([{ from: 500, to: 600, side: 1 }]);
    const dashed = edgeLineTriangles(rails, 1004, 1196);
    expect(solid).toBeGreaterThan(150);
    expect(dashed).toBeGreaterThan(0);
    expect(dashed).toBeLessThan(solid * 0.5);
  });
});

describe('buildGore', () => {
  /** A branch that follows the freeway to x = 900 m and then bends away to the right (+z) at about 8 degrees. */
  function branch(): Path {
    const pts: [number, number][] = [];
    for (let i = 0; i <= 90; i++) pts.push([i * 0.01, 0]);
    for (let i = 1; i <= 60; i++) pts.push([0.9 + i * 0.01, -(i * 0.01) * Math.tan((8 * Math.PI) / 180)]);
    const cum = pts.map((_, i) => i * 10);
    return samplePath({ points: pts, cum_m: cum, length_m: cum[cum.length - 1], streets: [{ from_m: 0, name: 'Ventura Freeway', ref: 'US 101' }] } as StreetPath);
  }

  it('hatches the gore where the branch splits off and puts a crash cushion at its nose', () => {
    const P = samplePath(straightFreeway());
    const B = branch();
    const g = buildGore(P, new Corridor(P), B, 400, B.n - 1, 1, mats);
    expect(g.group.children.length).toBe(2); // paving and white marks
    expect(g.cushion).not.toBeNull();
    const p = new THREE.Vector3().setFromMatrixPosition(g.cushion!);
    // The nose is midway between our edge line (7.2 m) and the branch's, once they are GORE_MAX_M apart.
    expect(p.z).toBeGreaterThan(7.2 + GORE_MAX_M / 2 - 1);
    expect(p.z).toBeLessThan(7.2 + GORE_MAX_M / 2 + 1);
    expect(p.x).toBeGreaterThan(900);
    expect(p.y).toBeCloseTo(Y.road, 5);
  });

  it('draws nothing where the branch never leaves our road', () => {
    const P = samplePath(straightFreeway());
    const g = buildGore(P, new Corridor(P), P, 0, 500, 1, mats);
    expect(g.group.children.length).toBe(0);
    expect(g.cushion).toBeNull();
  });
});

/** Lateral offsets (z) of the drawn triangles' vertices of one material's meshes, around x = `atM`. */
function drawnZ(rails: Rails, mat: THREE.Material, atM: number): number[] {
  const out: number[] = [];
  rails.group.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh || m.material !== mat) return;
    const pos = m.geometry.getAttribute('position');
    const idx = m.geometry.index!;
    for (let k = 0; k < idx.count; k++) {
      const v = idx.getX(k);
      if (Math.abs(pos.getX(v) - atM) < 3) out.push(pos.getZ(v));
    }
  });
  return out;
}

describe('Rails with the other carriageway swung away', () => {
  it('moves the other carriageway, its barrier and lanes, widens the median with a barrier on each side', () => {
    const P = samplePath(straightFreeway());
    const swing = new Float32Array(P.n);
    for (let i = 400; i <= 600; i++) swing[i] = -30;
    const rails = new Rails(P, mats);
    rails.update([], swing);
    const near = (zs: number[], z: number) => zs.some((v) => Math.abs(v - z) < 0.35);
    // Their surface from -58.6 to -39.2; the far barrier 30 m farther out; theirs on the median, 30 m from ours.
    expect(near(drawnZ(rails, mats.asphalt, 1000), -58.6)).toBe(true);
    expect(near(drawnZ(rails, mats.asphalt, 1000), -28.6)).toBe(false);
    const concrete = drawnZ(rails, mats.concrete, 1000);
    expect(near(concrete, -58.9)).toBe(true);
    expect(near(concrete, -28.9)).toBe(false);
    expect(near(concrete, -9.2)).toBe(true);
    expect(near(concrete, -39.2)).toBe(true);
    const verge = drawnZ(rails, mats.verge, 1000);
    expect(near(verge, -39.2) && near(verge, -9.2)).toBe(true); // the grass median between the two barriers
    // Elsewhere nothing moved.
    expect(near(drawnZ(rails, mats.concrete, 300), -28.9)).toBe(true);
    // No median lamps where the median is wide.
    const p = new THREE.Vector3();
    const lampXs = rails.lamps.map((m) => p.setFromMatrixPosition(m).x);
    expect(lampXs.some((x) => x > 810 && x < 1190)).toBe(false);
    expect(lampXs.some((x) => x < 700)).toBe(true);
  });

  it('opens only our median barrier at a left fork that keeps the far barrier', () => {
    const P = samplePath(straightFreeway());
    const rails = new Rails(P, mats);
    rails.update([{ from: 450, to: 550, side: -1, median: true, keepFar: true }]);
    const concrete = drawnZ(rails, mats.concrete, 1000);
    expect(concrete.some((z) => Math.abs(z + 9.2) < 0.35)).toBe(false);
    expect(concrete.some((z) => Math.abs(z + 28.9) < 0.35)).toBe(true);
  });
});

