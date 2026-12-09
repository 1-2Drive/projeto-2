import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

import { clamp } from '../coords';
import { stdMat } from './textures';

// Vehicle models of the prototype (public/demo/main.js): normalizeModel, the low-poly placeholder
// car, and the wheel rigs that turn the front wheels with the curvature and spin them with the
// distance driven (rigUrus for the ego, rigSplitWheels + findWheelRig for the Clio and its clones).

/** Length of the ego model (Lamborghini Urus), metres. */
export const EGO_LENGTH = 5.11;
/** Length and width of the Clio, the model of every other vehicle. */
export const NPC_LENGTH = 4.06;
export const NPC_WIDTH = 1.73;

export interface NormalizedModel {
  /** Model re-centred on the ground, scaled to the target length, facing +x of the group. */
  group: THREE.Group;
  dims: { L: number; W: number; H: number };
  /** -1 when the driver sits on the vehicle's left (-z in the vehicle frame), 1 on the right. */
  side: number;
}

/**
 * Re-centres, re-orients and scales a glTF car so that it stands on y = 0, faces +x and is
 * `targetLen` metres long. `frontRe` names a part in the front half of the car (engine bay,
 * headlights); the seat belts tell the driver's side.
 */
export function normalizeModel(root: THREE.Object3D, targetLen: number, frontRe = /Engine/i): NormalizedModel {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  const lengthAxis: 'x' | 'z' = size.z >= size.x ? 'z' : 'x';
  const partCenter = (re: RegExp) => {
    const b = new THREE.Box3();
    root.traverse((o) => {
      if (!(o as THREE.Mesh).isMesh) return;
      for (let p: THREE.Object3D | null = o; p; p = p.parent) {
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
    const b = belt
      .clone()
      .sub(new THREE.Vector3(center.x, box.min.y, center.z))
      .multiplyScalar(s)
      .applyEuler(rot.rotation);
    side = Math.sign(b.z) || -1;
  }
  return { group: rot, dims: { L: targetLen, W: size[lengthAxis === 'z' ? 'x' : 'z'] * s, H: size.y * s }, side };
}

/** Loads a glTF car and normalizes it (see normalizeModel); its meshes cast shadows. */
export function loadCarModel(
  url: string,
  targetLen: number,
  onProgress: (fraction: number | null) => void,
  frontRe?: RegExp,
): Promise<NormalizedModel> {
  return new Promise((resolve, reject) => {
    new GLTFLoader().load(
      url,
      (gltf) => {
        const n = normalizeModel(gltf.scene, targetLen, frontRe);
        n.group.traverse((o) => {
          const mesh = o as THREE.Mesh;
          if (mesh.isMesh) {
            mesh.castShadow = true;
            mesh.receiveShadow = false;
          }
        });
        resolve(n);
      },
      (xhr) => onProgress(xhr.total ? xhr.loaded / xhr.total : null),
      reject,
    );
  });
}

// ------------------------------------------------------------------------------- drive state

/** Steering (rad at the road wheels) and distance driven (m), for the wheel animation. */
export interface DriveState {
  steer?: number;
  dist?: number;
}

const MAX_STEER = 0.6; // rad at the road wheels
/** Steering-wheel angle / road-wheel angle, limited to +-180 degrees of steering-wheel rotation. */
const STEER_RATIO = 7.5;
const MAX_WHEEL_ROT = Math.PI;

/**
 * Bicycle model: road-wheel angle = atan(wheelbase * curvature), lightly low-passed in real time;
 * the distance grows with the speed over simulated time (and shrinks when time runs backwards).
 */
export function updateDrive(state: DriveState, kappa: number, v: number, simDt: number, realDt: number, wheelbase: number): DriveState {
  const target = clamp(Math.atan(wheelbase * kappa), -MAX_STEER, MAX_STEER);
  state.steer = state.steer === undefined ? target : state.steer + (target - state.steer) * (1 - Math.exp(-realDt * 10));
  state.dist = (state.dist || 0) + v * simDt;
  return state;
}

// ------------------------------------------------------------------------------- low-poly car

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

/** The prototype's low-poly car, shown while the glTF models load (or if they fail). */
export function makeCar(len: number, wid: number, colorIdx: number): THREE.Group {
  const g = new THREE.Group();
  // Side profile (x forward, y up, unit length), extruded across the width: sloped hood, windscreen and tail.
  const shape = (pts: [number, number][]): THREE.Shape => {
    const sh = new THREE.Shape();
    pts.forEach(([x, y], i) => (i ? sh.lineTo(x * len, y) : sh.moveTo(x * len, y)));
    return sh;
  };
  const extrude = (sh: THREE.Shape, w: number): THREE.BufferGeometry => {
    const geo = new THREE.ExtrudeGeometry(sh, { depth: w, bevelEnabled: true, bevelSize: 0.05, bevelThickness: 0.05, bevelSegments: 2 });
    geo.translate(0, 0, -w / 2);
    return geo;
  };
  const body = new THREE.Mesh(
    extrude(shape([[-0.5, 0.38], [-0.5, 0.92], [-0.28, 1.0], [0.3, 1.0], [0.5, 0.88], [0.5, 0.38]]), wid - 0.1),
    paint[colorIdx % paint.length],
  );
  const cabin = new THREE.Mesh(extrude(shape([[-0.3, 1.0], [-0.2, 1.46], [0.08, 1.46], [0.26, 1.0]]), wid - 0.3), glassMat);
  body.castShadow = cabin.castShadow = true;
  g.add(body, cabin);
  const lamp = (x: number, color: string) => {
    for (const sz of [-1, 1]) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.12, 0.28), new THREE.MeshBasicMaterial({ color }));
      m.position.set(x * len, 0.8, sz * (wid / 2 - 0.3));
      g.add(m);
    }
  };
  lamp(0.505, '#fff4d6');
  lamp(-0.505, '#b3201a');
  const wheels: { mesh: THREE.Mesh; front: boolean }[] = [];
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const w = new THREE.Mesh(carGeo.wheel, wheelMat);
      w.position.set(sx * 0.33 * len, 0.34, sz * (wid / 2 - 0.1));
      g.add(w);
      wheels.push({ mesh: w, front: sx > 0 });
    }
  }
  g.userData = { wheels, wheelbase: 0.66 * len, radius: 0.34, lowPoly: true };
  return g;
}

export function poseLowPolyWheels(obj: THREE.Object3D, state: DriveState): void {
  const { wheels, radius } = obj.userData as { wheels: { mesh: THREE.Mesh; front: boolean }[]; radius: number };
  for (const w of wheels) w.mesh.rotation.set(0, w.front ? state.steer || 0 : 0, -(state.dist || 0) / radius);
}

// ------------------------------------------------------------------------------- glTF wheel rigs

export interface Wheel {
  key: string;
  steer: THREE.Object3D;
  spin: THREE.Object3D;
  front: boolean;
}

export interface WheelRig {
  wheels: Wheel[];
  radius: number;
  wheelbase: number;
  steering?: { pivot: THREE.Group; axis: THREE.Vector3; triangles: number } | null;
}

const WHEEL_KEYS = ['FL', 'FR', 'RL', 'RR'] as const;

/**
 * The Urus steering wheel, measured on the model (vehicle frame: x forward, y up, z right; m):
 * the cylinder that selects its parts, its tilted column axis and the centre of the rim.
 */
const STEER = {
  center: new THREE.Vector3(0.397, 1.065, -0.395),
  pivot: new THREE.Vector3(0.4145, 1.1075, -0.395),
  axis: new THREE.Vector3(-0.925, 0.381, 0).normalize(),
  radius: 0.245,
  hMin: -0.07,
  hMax: 0.07,
};

/**
 * Urus: its wheels are separate meshes under "Wheels" (brake calipers separate), grouped by
 * quadrant under steer (yaw) and spin (roll) pivots. The steering wheel is merged into the
 * interior mesh, so whole mesh islands inside the column cylinder are cut out onto a pivot.
 */
export function rigUrus(root: THREE.Object3D): WheelRig {
  root.updateWorldMatrix(true, true);
  const toRoot = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const rig: WheelRig = { wheels: [], steering: null, radius: 0.395, wheelbase: 3.0 };

  const parts: Record<string, THREE.Mesh[]> = { FL: [], FR: [], RL: [], RR: [] };
  const calipers: Record<string, THREE.Mesh[]> = { FL: [], FR: [], RL: [], RR: [] };
  const c = new THREE.Vector3();
  const others: THREE.Mesh[] = [];
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    let wheel = false;
    let caliper = false;
    for (let p: THREE.Object3D | null = o; p && p !== root; p = p.parent) {
      if (/^Wheels/i.test(p.name)) wheel = true;
      if (/Caliper/i.test(p.name)) caliper = true;
    }
    if (!wheel && !caliper) {
      others.push(mesh);
      return;
    }
    new THREE.Box3().setFromObject(o).getCenter(c).applyMatrix4(toRoot);
    const key = (c.x > 0 ? 'F' : 'R') + (c.z < 0 ? 'L' : 'R');
    (caliper ? calipers : parts)[key].push(mesh);
  });
  const centres: Record<string, THREE.Vector3> = {};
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
  if (centres['FL'] && centres['RL']) rig.wheelbase = centres['FL'].x - centres['RL'].x;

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
    const pos = g.attributes['position'];
    if (!pos) continue;
    const M = new THREE.Matrix4().multiplyMatrices(toRoot, o.matrixWorld);
    const inside = new Uint8Array(pos.count);
    const weldKey: string[] = new Array(pos.count);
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
    const corner = (t: number, k: number) => (idx ? idx[3 * t + k] : 3 * t + k);

    // Union-find over vertices welded by position (UV/normal seams split vertices, not parts).
    const weldId = new Int32Array(pos.count);
    const ids = new Map<string, number>();
    for (let i = 0; i < pos.count; i++) {
      let id = ids.get(weldKey[i]);
      if (id === undefined) {
        id = ids.size;
        ids.set(weldKey[i], id);
      }
      weldId[i] = id;
    }
    const parent = new Int32Array(ids.size).map((_, i) => i);
    const find = (x: number) => {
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
    const total = new Map<number, number>();
    const hits = new Map<number, number>();
    for (let i = 0; i < pos.count; i++) {
      const island = find(weldId[i]);
      total.set(island, (total.get(island) || 0) + 1);
      if (inside[i]) hits.set(island, (hits.get(island) || 0) + 1);
    }
    const take = new Set<number>();
    for (const [island, n] of hits) if (n / total.get(island)! >= 0.6) take.add(island);
    if (!take.size) continue;

    const keep: number[] = [];
    const cut: number[] = [];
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

/** Copy of `g` with only the triangles in `tris` (vertex indices into `g`) and the vertices they use. */
function subGeometry(g: THREE.BufferGeometry, tris: number[]): THREE.BufferGeometry {
  const remap = new Map<number, number>();
  const used: number[] = [];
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
  const get = ['getX', 'getY', 'getZ', 'getW'] as const;
  for (const [name, attr] of Object.entries(g.attributes) as [string, THREE.BufferAttribute][]) {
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

/**
 * Splits meshes that hold all four wheels in one geometry (the Clio) into per-wheel meshes under
 * named steer and spin pivots, so that clones of `root` can find their own (findWheelRig).
 */
export function rigSplitWheels(root: THREE.Object3D, res: { spin: RegExp; steer: RegExp; tyre: RegExp }): WheelRig {
  root.updateWorldMatrix(true, true);
  const toRoot = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const matches = (o: THREE.Object3D, re: RegExp) => {
    for (let p: THREE.Object3D | null = o; p && p !== root; p = p.parent) if (re.test(p.name)) return true;
    return false;
  };
  const parts: { o: THREE.Mesh; spin: boolean; tyre: boolean }[] = [];
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    const spin = matches(o, res.spin);
    if (spin || matches(o, res.steer)) parts.push({ o: mesh, spin, tyre: matches(o, res.tyre) });
  });
  const tyreBox = Object.fromEntries(WHEEL_KEYS.map((k) => [k, new THREE.Box3()]));
  const anyBox = Object.fromEntries(WHEEL_KEYS.map((k) => [k, new THREE.Box3()]));
  const pieces: { key: string; spin: boolean; geometry: THREE.BufferGeometry; material: THREE.Material | THREE.Material[]; M: THREE.Matrix4; name: string }[] = [];
  const v = new THREE.Vector3();
  for (const { o, spin, tyre } of parts) {
    const g = o.geometry;
    const pos = g.attributes['position'];
    const M = new THREE.Matrix4().multiplyMatrices(toRoot, o.matrixWorld);
    const P = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) v.fromBufferAttribute(pos, i).applyMatrix4(M).toArray(P, 3 * i);
    const idx = g.index ? g.index.array : null;
    const triCount = (idx ? idx.length : pos.count) / 3;
    const lists: Record<string, number[]> = Object.fromEntries(WHEEL_KEYS.map((k) => [k, []]));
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
  const rig: WheelRig = { wheels: [], radius: 0.3, wheelbase: 2.5 };
  const centres: Record<string, THREE.Vector3> = {};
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
  if (centres['FL'] && centres['RL']) rig.wheelbase = centres['FL'].x - centres['RL'].x;
  return rig;
}

/** Finds the wheel pivots of a clone of a model rigged by rigSplitWheels. */
export function findWheelRig(obj: THREE.Object3D, template: WheelRig): WheelRig {
  const wheels: Wheel[] = [];
  for (const key of WHEEL_KEYS) {
    const steer = obj.getObjectByName(`wheel-steer:${key}`);
    const spin = steer?.getObjectByName(`wheel-spin:${key}`);
    if (steer && spin) wheels.push({ key, steer, spin, front: key[0] === 'F' });
  }
  return { wheels, radius: template.radius, wheelbase: template.wheelbase };
}

export function poseRig(rig: WheelRig, state: DriveState): void {
  for (const w of rig.wheels) {
    w.spin.rotation.z = -(state.dist || 0) / rig.radius;
    w.steer.rotation.y = w.front ? state.steer || 0 : 0;
  }
  if (rig.steering) {
    const rot = clamp((state.steer || 0) * STEER_RATIO, -MAX_WHEEL_ROT, MAX_WHEEL_ROT);
    rig.steering.pivot.quaternion.setFromAxisAngle(rig.steering.axis, rot);
  }
}
