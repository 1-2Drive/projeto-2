import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

import { buildingBoxes } from '../../scene/camera-occlusion';
import { toV3 } from '../../scene/coords';
import { QuadBatch } from '../../scene/look/quad-batch';
import { ASPHALT_TILE, KERB_TOP, KERB_W, PAVE_TILE, PAVE_TOP, RoadMaterials, stdMat, worldBoxUV } from '../../scene/look/textures';
import { BuiltMap, SignalHead } from '../../scene/built-map';
import { citySignalLanes } from '../city-map';
import { lightState } from '../sim';
import { JUNCTION_HALF, LANE_W, ROAD_HALF, SimCity, mulberry32 } from '../sim';
import { buildArchitecture } from './architecture';
import { SIDEWALK, planBuildings } from './buildings';
import { buildingMaterials } from './facades';
import { FurnitureItem, planStreetFurniture } from './furniture';

// The synthetic city of the live sandbox drawn as the prototype draws it (public/demo/main.js:
// buildStaticCity, the traffic lights, the street furniture, the trees and the buildings), with the
// same seeds, sizes and colours.

/** Height of the road surface (the ground plane sits just below it). */
export const ROAD_Y = 0.02;
const SLAB_TOP = 0.15; // building base, flush with the sidewalk
const LIGHT_COLORS = { red: '#ff3b30', yellow: '#ffb300', green: '#22c55e' } as const;

interface TreeItem extends FurnitureItem {
  scale: number;
}

export function buildCityMap(city: SimCity, renderer: THREE.WebGLRenderer, m: RoadMaterials): BuiltMap {
  const group = new THREE.Group();
  group.name = 'sandbox-city';
  const ownMaterials: THREE.Material[] = [];
  const mat = <T extends THREE.Material>(material: T): T => (ownMaterials.push(material), material);
  const parkTrees: TreeItem[] = [];

  group.add(roads(city, m), markings(city, m), sidewalks(city, m));
  group.add(parks(city, parkTrees, mat));
  const heads = trafficLights(city, group, mat);
  furnitureAndTrees(city, parkTrees, group, mat);
  const buildings = buildingsGroup(city, renderer);
  ownMaterials.push(...buildings.materials);
  group.add(buildings.group);

  // Sidewalk height inside each block's kerb, the road everywhere else (the city is flat).
  const kerbRects = city.blocks.map((b) => ({ x0: b.x0 + ROAD_HALF, x1: b.x1 - ROAD_HALF, y0: b.y0 + ROAD_HALF, y1: b.y1 - ROAD_HALF }));
  return {
    group,
    minZ: ROAD_Y,
    heads,
    occluders: buildingBoxes(buildings.tops),
    heightAt: (x, y) => (kerbRects.some((r) => x > r.x0 && x < r.x1 && y > r.y0 && y < r.y1) ? PAVE_TOP : ROAD_Y),
    dispose() {
      group.traverse((o) => (o as THREE.Mesh).geometry?.dispose());
      for (const material of ownMaterials) {
        for (const value of Object.values(material)) if (value instanceof THREE.Texture) value.dispose();
        material.dispose();
      }
    },
  };
}

/** Roads: one merged mesh, UVs from world position, so where two roads overlap at a junction they show the same texture. */
function roads(city: SimCity, m: RoadMaterials): THREE.Mesh {
  const geos = city.roads.map(([a, b]) => {
    const horiz = a.y === b.y;
    const len = Math.hypot(b.x - a.x, b.y - a.y) + ROAD_HALF * 2;
    const g = new THREE.PlaneGeometry(horiz ? len : ROAD_HALF * 2, horiz ? ROAD_HALF * 2 : len).rotateX(-Math.PI / 2);
    g.translate((a.x + b.x) / 2, ROAD_Y, -(a.y + b.y) / 2);
    const pos = g.attributes['position'];
    for (let i = 0; i < pos.count; i++) g.attributes['uv'].setXY(i, pos.getX(i) / ASPHALT_TILE, -pos.getZ(i) / ASPHALT_TILE);
    return g;
  });
  const mesh = new THREE.Mesh(mergeGeometries(geos), m.asphalt);
  for (const g of geos) g.dispose();
  mesh.name = 'roads';
  mesh.receiveShadow = true;
  return mesh;
}

/** Centre and edge lines, zebra crossings at every junction approach, stop bars. */
function markings(city: SimCity, m: RoadMaterials): THREE.Group {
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
    for (const [p, sg] of [[a, 1], [b, -1]] as const) {
      const c0 = ROAD_HALF + 0.5;
      const c1 = JUNCTION_HALF - 0.7;
      const mid = (c0 + c1) / 2;
      const mx = p.x + ux * sg * mid;
      const my = p.y + uy * sg * mid;
      for (let k = -3; k <= 3; k++) white.add(mx + nx * k * 1.2, my + ny * k * 1.2, c1 - c0, 0.6, ang, 0.035);
    }
  }
  for (const lane of city.lanes) {
    if (lane.kind !== 'road' || !lane.dir) continue;
    const e = lane.pts[lane.pts.length - 1];
    white.add(e.x - lane.dir.x * 0.2, e.y - lane.dir.y * 0.2, 0.45, LANE_W - 0.3, Math.atan2(lane.dir.y, lane.dir.x), 0.036);
  }
  const g = new THREE.Group();
  g.name = 'markings';
  g.add(white.mesh(m.markWhite), yellow.mesh(m.markYellow));
  return g;
}

/** Concrete flags inside a granite kerb ring on every block; the flags start square at each block's south-west kerb corner. */
function sidewalks(city: SimCity, m: RoadMaterials): THREE.Group {
  const tops: THREE.BufferGeometry[] = [];
  const kerbs: THREE.BufferGeometry[] = [];
  for (const bl of city.blocks) {
    const x0 = bl.x0 + ROAD_HALF;
    const x1 = bl.x1 - ROAD_HALF;
    const y0 = bl.y0 + ROAD_HALF;
    const y1 = bl.y1 - ROAD_HALF;
    const top = new THREE.PlaneGeometry(x1 - x0 - 2 * KERB_W, y1 - y0 - 2 * KERB_W).rotateX(-Math.PI / 2);
    top.translate((x0 + x1) / 2, PAVE_TOP, -(y0 + y1) / 2);
    const pos = top.attributes['position'];
    for (let i = 0; i < pos.count; i++) {
      top.attributes['uv'].setXY(i, (pos.getX(i) - x0 - KERB_W) / PAVE_TILE, (-pos.getZ(i) - y0 - KERB_W) / PAVE_TILE);
    }
    tops.push(top);
    const w = x1 - x0;
    const d = y1 - y0 - 2 * KERB_W;
    const runs: [number, 'x' | 'y', number, number][] = [
      [w, 'x', (x0 + x1) / 2, y0 + KERB_W / 2],
      [w, 'x', (x0 + x1) / 2, y1 - KERB_W / 2],
      [d, 'y', x0 + KERB_W / 2, (y0 + y1) / 2],
      [d, 'y', x1 - KERB_W / 2, (y0 + y1) / 2],
    ];
    for (const [len, along, cx, cy] of runs) {
      const k = along === 'x' ? new THREE.BoxGeometry(len, KERB_TOP, KERB_W) : new THREE.BoxGeometry(KERB_W, KERB_TOP, len);
      kerbs.push(worldBoxUV(k.translate(cx, KERB_TOP / 2, -cy), 0.8));
    }
  }
  const pave = new THREE.Mesh(mergeGeometries(tops), m.paving);
  const kerb = new THREE.Mesh(mergeGeometries(kerbs), m.kerb);
  for (const g of [...tops, ...kerbs]) g.dispose();
  pave.receiveShadow = kerb.receiveShadow = true;
  const g = new THREE.Group();
  g.name = 'sidewalks';
  g.add(pave, kerb);
  return g;
}

/** Lawns on the park blocks, with 16 trees each (drawn with the street trees). */
function parks(city: SimCity, parkTrees: TreeItem[], mat: <T extends THREE.Material>(m: T) => T): THREE.Group {
  const g = new THREE.Group();
  g.name = 'parks';
  const grassMat = mat(stdMat('#5a7a41'));
  const rand = mulberry32(5);
  for (const bl of city.blocks) {
    if (!bl.park) continue;
    const w = bl.x1 - bl.x0 - 2 * ROAD_HALF;
    const d = bl.y1 - bl.y0 - 2 * ROAD_HALF;
    const cx = (bl.x0 + bl.x1) / 2;
    const cy = (bl.y0 + bl.y1) / 2;
    const grass = new THREE.Mesh(new THREE.BoxGeometry(w - 8, 0.1, d - 8), grassMat);
    grass.position.copy(toV3(cx, cy, 0.2));
    grass.receiveShadow = true;
    g.add(grass);
    for (let k = 0; k < 16; k++) {
      parkTrees.push({ x: cx + (rand() - 0.5) * (w - 14), y: cy + (rand() - 0.5) * (d - 14), rot: rand() * Math.PI * 2, scale: 1.25 + rand() * 0.45 });
    }
  }
  return g;
}

/**
 * One head per approach, as in Portugal: on a pole on the right-hand sidewalk, just before the stop
 * line (on this side of the junction, not across it), facing incoming traffic. Keyed by the lane id
 * the sandbox records the signal states with.
 */
/** White rim and the word STOP, drawn once on a canvas (the red octagon behind it is the mesh). */
function stopTexture(): THREE.Texture | null {
  if (typeof document === 'undefined') return null;
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const g = c.getContext('2d');
  if (!g) return null;
  g.strokeStyle = '#ffffff';
  g.lineWidth = 12;
  g.beginPath();
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4 + Math.PI / 8;
    g[i ? 'lineTo' : 'moveTo'](128 + 118 * Math.cos(a), 128 + 118 * Math.sin(a));
  }
  g.closePath();
  g.stroke();
  g.fillStyle = '#ffffff';
  g.font = 'bold 74px Arial, Helvetica, sans-serif';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText('STOP', 128, 134);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function trafficLights(city: SimCity, group: THREE.Group, mat: <T extends THREE.Material>(m: T) => T): SignalHead[] {
  const poleMat = mat(stdMat('#3b3f45', { metalness: 0.5, roughness: 0.5 }));
  const boxMat = mat(stdMat('#16181b'));
  const lampGeo = new THREE.SphereGeometry(0.12, 12, 8);
  const poleGeo = new THREE.CylinderGeometry(0.08, 0.1, 3.4, 8);
  const headGeo = new THREE.BoxGeometry(0.36, 1.05, 0.36);
  const heads: SignalHead[] = [];
  const octGeo = new THREE.CylinderGeometry(0.42, 0.42, 0.04, 8);
  octGeo.rotateX(Math.PI / 2);
  octGeo.rotateZ(Math.PI / 8);
  const stopMat = mat(stdMat('#c4161c', { roughness: 0.5 }));
  const stopMap = stopTexture();
  const stopFaceMat = mat(new THREE.MeshBasicMaterial({ map: stopMap, transparent: true }));
  const stopFaceGeo = new THREE.PlaneGeometry(0.8, 0.8);
  // Poles and housings never change: merged into two meshes (80 signals would be 160 draw calls).
  const metal: THREE.BufferGeometry[] = [];
  const housings: THREE.BufferGeometry[] = [];
  const placed = (geo: THREE.BufferGeometry, pos: THREE.Vector3, rotY = 0) =>
    geo.clone().applyMatrix4(new THREE.Matrix4().compose(pos, new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), rotY), new THREE.Vector3(1, 1, 1)));
  for (const lane of citySignalLanes(city)) {
    if (!lane.dir) continue;
    const stop = lane.pts[lane.pts.length - 1];
    const { x: dx, y: dy } = lane.dir;
    const rx = dy;
    const ry = -dx;
    // 0.3 m before the stop line, 0.5 m into the sidewalk (clear of the corner hydrant).
    const px = stop.x - dx * 0.3 + rx * (LANE_W / 2 + 1.4);
    const py = stop.y - dy * 0.3 + ry * (LANE_W / 2 + 1.4);
    metal.push(placed(poleGeo, toV3(px, py, 1.7)));
    if (lightState(city, lane.approachKey!, 0) === 'stop') {
      // Stop sign: a red octagon with a white rim on the pole, facing the oncoming cars.
      const sx = px - dx * 0.12;
      const sy = py - dy * 0.12;
      const face = new THREE.Mesh(octGeo, stopMat);
      face.position.copy(toV3(sx - dx * 0.03, sy - dy * 0.03, 2.7));
      if (stopMap) {
        const label = new THREE.Mesh(stopFaceGeo, stopFaceMat);
        label.position.z = 0.025;
        face.add(label);
      }
      face.lookAt(toV3(sx - dx * 5, sy - dy * 5, 2.7));
      group.add(face);
      continue;
    }
    // The head sits on the pole's upstream side, lamps towards the oncoming cars.
    const hx = px - dx * 0.3;
    const hy = py - dy * 0.3;
    const hz = 2.9;
    housings.push(placed(headGeo, toV3(hx, hy, hz)));
    const lamps = {} as SignalHead['lamps'];
    for (const [k, dz] of [['red', 0.33], ['yellow', 0], ['green', -0.33]] as const) {
      const lampMat = mat(new THREE.MeshStandardMaterial({ color: '#202020', emissive: LIGHT_COLORS[k], emissiveIntensity: 0.05 }));
      const lamp = new THREE.Mesh(lampGeo, lampMat);
      lamp.position.copy(toV3(hx - dx * 0.19, hy - dy * 0.19, hz + dz));
      group.add(lamp);
      lamps[k] = lampMat;
    }
    heads.push({ laneId: lane.id, lamps });
  }
  for (const [parts, material, name] of [[metal, poleMat, 'signal-poles'], [housings, boxMat, 'signal-heads']] as const) {
    const mesh = new THREE.Mesh(mergeGeometries(parts), material);
    for (const p of parts) p.dispose();
    mesh.name = name;
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
  }
  for (const g of [poleGeo, headGeo]) g.dispose();
  return heads;
}

/**
 * Benches, lamps, hydrants, bins and tree pits from furniture.js, one InstancedMesh per model part
 * (local x along the item, +z its front, y up, base at 0); then the street and park trees.
 */
function furnitureAndTrees(city: SimCity, parkTrees: TreeItem[], group: THREE.Group, mat: <T extends THREE.Material>(m: T) => T): void {
  const box = (w: number, h: number, d: number, x: number, y: number, z: number) => new THREE.BoxGeometry(w, h, d).translate(x, y, z);
  const cyl = (rTop: number, rBot: number, h: number, x: number, y: number, z: number, seg = 10) =>
    new THREE.CylinderGeometry(rTop, rBot, h, seg).translate(x, y, z);
  const merge = (parts: THREE.BufferGeometry[]) => {
    const g = mergeGeometries(parts);
    for (const p of parts) p.dispose();
    return g;
  };
  const bench = {
    wood: merge([
      ...[-0.13, 0, 0.13].map((z) => box(1.8, 0.035, 0.12, 0, 0.45, z)), // seat slats
      box(1.8, 0.1, 0.03, 0, 0.62, -0.24), // backrest slats, leaning back
      box(1.8, 0.1, 0.03, 0, 0.77, -0.27),
    ]),
    metal: merge(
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
    metal: merge([cyl(0.17, 0.2, 0.5, 0, 0.25, 0), cyl(0.065, 0.1, 7, 0, 3.5, 0, 12), box(1.7, 0.07, 0.07, 0.85, 7, 0), box(0.6, 0.14, 0.28, 1.75, 6.95, 0)]),
    lens: box(0.48, 0.02, 0.2, 1.75, 6.87, 0),
  };
  const hydrant = merge([
    cyl(0.15, 0.17, 0.06, 0, 0.03, 0),
    cyl(0.11, 0.12, 0.5, 0, 0.31, 0),
    cyl(0.14, 0.14, 0.05, 0, 0.56, 0),
    new THREE.SphereGeometry(0.12, 10, 6, 0, Math.PI * 2, 0, Math.PI / 2).translate(0, 0.58, 0),
    cyl(0.035, 0.035, 0.06, 0, 0.73, 0, 6),
    new THREE.CylinderGeometry(0.045, 0.045, 0.3, 8).rotateZ(Math.PI / 2).translate(0, 0.42, 0), // side outlets
    new THREE.CylinderGeometry(0.06, 0.06, 0.16, 8).rotateX(Math.PI / 2).translate(0, 0.4, 0.1), // pumper outlet
  ]);
  const bin = merge([cyl(0.27, 0.24, 0.85, 0, 0.425, 0, 14), cyl(0.29, 0.29, 0.05, 0, 0.86, 0, 14)]);
  const pit = box(0.95, 0.02, 0.95, 0, 0.01, 0);
  const mats = {
    wood: mat(stdMat('#8a5a35', { roughness: 0.75 })),
    metal: mat(stdMat('#2b2f33', { metalness: 0.6, roughness: 0.45 })),
    lens: mat(new THREE.MeshStandardMaterial({ color: '#fff4dc', emissive: '#ffe2a8', emissiveIntensity: 0.6 })),
    hydrant: mat(stdMat('#b22d22', { roughness: 0.5, metalness: 0.2 })),
    bin: mat(stdMat('#2e4a3c', { roughness: 0.6, metalness: 0.3 })),
    pit: mat(stdMat('#3a332c', { roughness: 1 })),
  };
  const f = planStreetFurniture(city, { rand: mulberry32(9), roadHalf: ROAD_HALF, parkPavement: 4 });
  const mtx = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const up = new THREE.Vector3(0, 1, 0);
  const s = new THREE.Vector3();
  const instanced = (geometry: THREE.BufferGeometry, material: THREE.Material, items: FurnitureItem[], cast = true) => {
    const im = new THREE.InstancedMesh(geometry, material, items.length);
    items.forEach((it, i) => im.setMatrixAt(i, mtx.compose(toV3(it.x, it.y, PAVE_TOP), q.setFromAxisAngle(up, it.rot), s.setScalar(it.scale ?? 1))));
    im.computeBoundingSphere();
    im.castShadow = cast;
    im.receiveShadow = true;
    return im;
  };
  group.add(
    instanced(bench.wood, mats.wood, f.benches),
    instanced(bench.metal, mats.metal, f.benches),
    instanced(lamp.metal, mats.metal, f.lamps),
    instanced(lamp.lens, mats.lens, f.lamps, false),
    instanced(hydrant, mats.hydrant, f.hydrants),
    instanced(bin, mats.bin, f.bins),
    instanced(pit, mats.pit, f.trees.map((t) => ({ ...t, scale: 1 })), false),
  );

  // Street trees in their pits plus the park trees, all from one model, tinted per tree.
  const trees = [...f.trees, ...parkTrees];
  const parts = treeModel();
  for (const material of [parts.bark, parts.coreMat, parts.leafMat, parts.leafDepth]) mat(material);
  const tint = new THREE.Color();
  const tr = mulberry32(17);
  const layers: [THREE.BufferGeometry, THREE.Material, THREE.Material | null][] = [
    [parts.wood, parts.bark, null],
    [parts.core, parts.coreMat, null],
    [parts.leaves, parts.leafMat, parts.leafDepth],
  ];
  for (const [geometry, material, depth] of layers) {
    const im = instanced(geometry, material, trees);
    if (depth) im.customDepthMaterial = depth; // shadows through the gaps between leaves
    if (geometry !== parts.wood) {
      // Near-white tints (they multiply the leaves): yellower or bluer greens, lighter or darker.
      trees.forEach((_, i) => im.setColorAt(i, tint.setHSL(0.18 + tr() * 0.14, 0.2 + tr() * 0.25, 0.78 + tr() * 0.14)));
    }
    group.add(im);
  }
}

/**
 * A deciduous street tree (local frame, base at 0, metres at scale 1): a tapered trunk forking into
 * four limbs, and a canopy of leaf cards around a dark core that hides the gaps. The cards get
 * normals pointing out from the canopy centre, so the crown shades like one volume.
 */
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

  const cards: THREE.BufferGeometry[] = [];
  const e = new THREE.Euler();
  const n = new THREE.Vector3();
  for (let k = 0; k < 64; k++) {
    // Uniform direction, radius biased towards the surface of the crown.
    const u = rand() * 2 - 1;
    const phi = rand() * Math.PI * 2;
    const r = 0.45 + 0.55 * Math.sqrt(rand());
    const sn = Math.sqrt(1 - u * u);
    const pos = new THREE.Vector3(sn * Math.cos(phi) * R.x * r, u * R.y * r, sn * Math.sin(phi) * R.z * r).add(C);
    const size = 1.3 + rand() * 0.6;
    const quad = new THREE.PlaneGeometry(size, size).applyMatrix4(
      new THREE.Matrix4().makeRotationFromEuler(e.set(rand() * Math.PI, rand() * Math.PI, rand() * Math.PI)),
    );
    quad.translate(pos.x, pos.y, pos.z);
    const back = quad.clone();
    back.setIndex([...quad.index!.array].reverse()); // the other face, wound the other way
    for (const g of [quad, back]) {
      const p = g.attributes['position'];
      for (let i = 0; i < p.count; i++) {
        n.set(p.getX(i) - C.x, (p.getY(i) - C.y) * 1.3, p.getZ(i) - C.z).normalize();
        g.attributes['normal'].setXYZ(i, n.x, n.y, n.z);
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

/** A cluster of leaves on a transparent canvas: small ellipses in varied greens, densest in the middle, each with a lighter midrib. */
function leafTexture(): THREE.CanvasTexture {
  const S = 256;
  const c = document.createElement('canvas');
  c.width = c.height = S;
  const x = c.getContext('2d')!;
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

/** Buildings from buildings.js / architecture.js / facades.js: one merged mesh per material (ten draw calls). */
function buildingsGroup(city: SimCity, renderer: THREE.WebGLRenderer) {
  const specs = planBuildings(city.blocks, { rand: mulberry32(7), inset: ROAD_HALF + SIDEWALK });
  const c = new THREE.Color();
  const { buckets, tops } = buildArchitecture(specs, { base: SLAB_TOP, rand: mulberry32(8), color: (hex) => c.set(hex).toArray() });
  const mats = buildingMaterials(renderer);
  const group = new THREE.Group();
  group.name = 'buildings';
  for (const [key, b] of Object.entries(buckets)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(b.position, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(b.normal, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(b.uv, 2));
    g.setAttribute('color', new THREE.Float32BufferAttribute(b.color, 3));
    g.setIndex(b.index);
    g.computeBoundingSphere();
    const mesh = new THREE.Mesh(g, mats[key]);
    mesh.name = `buildings:${key}`;
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
  }
  return { group, materials: Object.values(mats) as THREE.Material[], tops };
}
