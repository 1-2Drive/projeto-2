import * as THREE from 'three';

import { ChunkBuilder, ChunkMaterials, ChunkOptions } from './scene-buildings';
import { Corridor, RoadMats, Y, buildBranch, overOtherCarriageway, samplePath, stripKeepOut } from './scene-road';
import { Building, SideRoad, StreetPath } from './trip.model';

/** A straight freeway 3 km long, driven towards +x (scene z = -north, so the right-hand side is +z). */
function straightFreeway(): StreetPath {
  const pts: [number, number][] = [];
  for (let i = 0; i <= 300; i++) pts.push([i * 0.01, 0]);
  const cum = pts.map((_, i) => i * 10);
  return { points: pts, cum_m: cum, length_m: cum[cum.length - 1], streets: [{ from_m: 0, name: 'Hollywood Freeway', ref: 'US 101' }] } as StreetPath;
}

/** A square footprint of side `w` m centred at scene (x, z), in the server's km plan (north = -z). */
function square(x: number, z: number, w: number): Building {
  const h = w / 2;
  const ring = [
    [x - h, z - h],
    [x + h, z - h],
    [x + h, z + h],
    [x - h, z + h],
    [x - h, z - h],
  ].map(([px, pz]) => [px / 1000, -pz / 1000] as [number, number]);
  return { height: 10, ring };
}

/** A street from scene (x, z0) to (x, z1). */
function street(x: number, z0: number, z1: number, kind = 'secondary'): SideRoad {
  return { kind, ring: [[x / 1000, -z0 / 1000], [x / 1000, -z1 / 1000]] };
}

const anyMat = new THREE.MeshBasicMaterial();
const chunkMats: ChunkMaterials = {
  facades: new Proxy({}, { get: () => anyMat }) as Record<string, THREE.Material>,
  sideAsphalt: anyMat,
  paving: anyMat,
  yellow: anyMat,
};

function build(buildings: Building[], roads: SideRoad[], opts: ChunkOptions = {}): ChunkBuilder {
  const P = samplePath(straightFreeway());
  const b = new ChunkBuilder({ buildings, roads }, new Corridor(P), P, 0, 1500, chunkMats, [], opts);
  while (!b.done) b.step(1000);
  return b;
}

describe('ChunkBuilder buildings', () => {
  it('leaves out footprints over a side street or reaching onto the route, and keeps the others', () => {
    const b = build(
      [
        square(1000, 200, 20), // on the side street
        square(1100, 200, 20), // beside it
        square(1500, 25, 40), // its centre is off the route, but it reaches onto the road
        square(1500, 120, 20), // clear of everything
      ],
      [street(1000, 60, 400)],
    );
    expect(b.standing).toBe(2);
  });

  it('keeps a building that only touches the edge of an alley', () => {
    // A service alley 4.5 m wide; the footprint's edge is 2 m from its centre line (inside the ribbon's half width
    // of 2.25 m, but not over the street itself).
    const b = build([square(1000 + 2 + 10, 200, 20)], [street(1000, 60, 400, 'service')]);
    expect(b.standing).toBe(1);
  });

  it('hides the buildings and trees a branch drawn later runs over, without rebuilding the chunk', () => {
    const b = build([square(1100, 200, 20), square(1300, 200, 20)], []);
    const meshesBefore = b.group.children.length;
    const B = samplePath({ ...straightFreeway(), points: straightFreeway().points.map(([x]) => [x, -0.2]) });
    const ko = stripKeepOut(B, 500, 600, 13); // x 1000..1200 m, z 200 m
    b.clearOf(ko);
    expect(b.standing).toBe(1);
    expect(b.group.children.length).toBe(meshesBefore);
    expect(b.trees.every((t) => !ko.inside(t.x, t.z))).toBe(true);
  });
});

describe('ChunkBuilder options (surroundings of a branch)', () => {
  /** A row of 40 buildings 60 m right of the road, every 30 m from x = 100 m. */
  const row = (): Building[] => Array.from({ length: 40 }, (_, k) => square(100 + 30 * k, 60, 12));

  it('builds about the requested share of buildings and trees', () => {
    const full = build(row(), []);
    const half = build(row(), [], { density: 0.5 });
    expect(full.standing).toBe(40);
    expect(half.standing).toBeGreaterThan(10);
    expect(half.standing).toBeLessThan(30);
    expect(half.trees.length).toBeLessThan(full.trees.length * 0.75);
  });

  it('keeps buildings and trees beside the chosen part of the path only', () => {
    const b = build(row(), [], { range: [250, 400] }); // x 500..800 m
    expect(b.standing).toBeGreaterThan(5);
    expect(b.standing).toBeLessThan(15);
    for (const t of b.trees) expect(t.x).toBeGreaterThan(480);
    for (const t of b.trees) expect(t.x).toBeLessThan(820);
  });

  it('leaves out what another chunk already shows', () => {
    const bs = row();
    const seen = new Set(bs.slice(0, 10));
    expect(build(bs, [], { skipBuilding: (x) => seen.has(x) }).standing).toBe(30);
  });
});

describe('stripKeepOut', () => {
  it('covers the strip beside the chosen samples only', () => {
    const P = samplePath(straightFreeway());
    const ko = stripKeepOut(P, 500, 600, 13);
    expect(ko.inside(1100, 0)).toBe(true);
    expect(ko.inside(1100, 12)).toBe(true);
    expect(ko.inside(1100, 20)).toBe(false);
    expect(ko.inside(1300, 0)).toBe(false);
  });
});

describe('buildBranch', () => {
  const mats = new Proxy({}, { get: () => anyMat }) as unknown as RoadMats;

  it('draws a full freeway: surface, markings, verges, rail and barrier, posts and lamps', () => {
    const P = samplePath(straightFreeway());
    const r = buildBranch(P, 0, 700, mats, () => true);
    expect(r.group.children.length).toBe(5);
    expect(r.posts.length).toBeGreaterThan(300);
    expect(r.lamps.length).toBeGreaterThan(20);
  });

  it('puts no roadside things where the branch is still on our road', () => {
    const P = samplePath(straightFreeway());
    const r = buildBranch(P, 0, 700, mats, (x) => x > 1000);
    const p = new THREE.Vector3();
    expect(r.posts.length).toBeGreaterThan(0);
    for (const m of [...r.posts, ...r.lamps]) expect(p.setFromMatrixPosition(m).x).toBeGreaterThan(990);
  });

  it('draws a branch crossing our other carriageway over it, so it reaches our lanes', () => {
    const P = samplePath(straightFreeway());
    // Heights of the asphalt's drawn triangles (the first mesh; strips write every sample's vertices but only the
    // kept segments' triangles).
    const ys = (r: ReturnType<typeof buildBranch>) => {
      const out = new Set<number>();
      const g = (r.group.children[0] as THREE.Mesh).geometry;
      const pos = g.getAttribute('position');
      const idx = g.index!;
      for (let k = 0; k < idx.count; k++) out.add(Math.round(pos.getY(idx.getX(k)) * 1000) / 1000);
      return out;
    };
    const flat = buildBranch(P, 0, 300, mats, () => true);
    const crossing = buildBranch(P, 0, 300, mats, () => true, (i) => (i >= 100 && i <= 200 ? 0.07 : 0));
    expect([...ys(flat)].some((y) => y > Y.road)).toBe(false);
    expect([...ys(crossing)].some((y) => y > Y.mark)).toBe(true);
  });

  it('grows out of our road where its surface is narrowed, with no barrier until it has opened out', () => {
    const P = samplePath(straightFreeway());
    // Left edge 2 m right of the centre line for the first 100 m, then the full 8.5 m to the left.
    const r = buildBranch(P, 0, 300, mats, () => true, () => 0, () => true, (i) => [i < 50 ? 2 : -8.5, 8.5]);
    const drawn = (mesh: THREE.Mesh) => {
      const pos = mesh.geometry.getAttribute('position');
      const idx = mesh.geometry.index!;
      const out: [number, number][] = [];
      for (let k = 0; k < idx.count; k++) out.push([pos.getX(idx.getX(k)), pos.getZ(idx.getX(k))]);
      return out;
    };
    const asphalt = drawn(r.group.children[0] as THREE.Mesh);
    expect(asphalt.filter(([x]) => x < 98).every(([, z]) => z >= 1.99)).toBe(true);
    expect(asphalt.some(([x, z]) => x > 102 && z < -8)).toBe(true);
    const concrete = r.group.children.map((c) => c as THREE.Mesh).filter((m) => m.material === anyMat);
    for (const m of concrete) for (const [x, z] of drawn(m)) if (z < -8.6) expect(x).toBeGreaterThanOrEqual(98);
  });

  it('draws a raised stretch as a bridge: parapets instead of rail and verges, lamps on it, piers only where allowed', () => {
    const P = samplePath(straightFreeway());
    // Up from sample 100 to 7 m by sample 170, down again from 400 to 470.
    const lift = (i: number) => (i < 100 ? 0 : i < 170 ? ((i - 100) / 70) * 7 : i < 400 ? 7 : i < 470 ? ((470 - i) / 70) * 7 : 0);
    const p = new THREE.Vector3();
    const r = buildBranch(P, 0, 700, mats, () => true, lift, (x) => x < 500 || x > 600);
    // No guard-rail posts on the ramps and the bridge.
    for (const m of r.posts) {
      const x = p.setFromMatrixPosition(m).x;
      expect(x < 220 || x > 920).toBe(true);
    }
    // Piers every 30 m where the deck is high enough, none where not allowed, each reaching up to its cap.
    expect(r.piers.length).toBeGreaterThan(5);
    expect(r.caps.length).toBe(r.piers.length);
    r.piers.forEach((m, k) => {
      const at = p.setFromMatrixPosition(m).clone();
      expect(at.x < 500 || at.x > 600).toBe(true);
      const height = new THREE.Vector3().setFromMatrixScale(m).y;
      expect(at.y + height).toBeCloseTo(new THREE.Vector3().setFromMatrixPosition(r.caps[k]).y, 5);
    });
    // Lamps on the bridge stand on its parapet.
    expect(r.lamps.some((m) => p.setFromMatrixPosition(m).y > 7)).toBe(true);
  });
});

describe('overOtherCarriageway', () => {
  it('is true only where a branch lies wholly over our other carriageway', () => {
    const P = samplePath(straightFreeway());
    const cor = new Corridor(P);
    expect(overOtherCarriageway(cor, 1000, -20)).toBe(true); // left of our lanes, on the other carriageway
    expect(overOtherCarriageway(cor, 1000, -5)).toBe(false); // over our own lanes
    expect(overOtherCarriageway(cor, 1000, 20)).toBe(false); // right of our road
    expect(overOtherCarriageway(cor, 1000, -60)).toBe(false); // beyond our road
  });
});

