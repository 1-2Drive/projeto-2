import * as THREE from 'three';

import { Scenario, Track } from '../models/scenario.model';
import { toV3 } from './coords';
import { SUIT_TONES, WALK, addWalk, walkDrop } from './look/pedestrian-walk';
import { mulberry32 } from './look/random';
import { stdMat } from './look/textures';
import { DriveState, WheelRig, makeCar, poseLowPolyWheels, poseRig, updateDrive } from './look/vehicle-rig';
import { SceneRenderer } from './scene-renderer';
import { STEP_SECONDS, curvatureAt, poseAt } from './track-pose';
import { VehicleFactory } from './vehicle-factory';

type AgentKind = 'ego' | 'vehicle' | 'cyclist' | 'other';

/**
 * Vehicles farther than this from the ego are drawn as the low-poly car. Waymo scenes have up to
 * ~140 vehicles and each Clio clone has 161k triangles (the Urus 242k); within 50 m there are about
 * as many Clios as in the prototype (32).
 */
export const LOD_DISTANCE = 50;
/** Paint of the far stand-ins: the prototype's dark grey, close to the Clio's colour. */
const FAR_PAINT = 1;

interface VehicleAgent {
  kind: AgentKind;
  track: Track;
  object: THREE.Object3D;
  /** Low-poly stand-in shown beyond LOD_DISTANCE (vehicles with a glTF model only). */
  far?: THREE.Object3D;
  rig: WheelRig | null;
  lowPoly: boolean;
  wheelbase: number;
  drive: DriveState;
}

interface Pedestrian {
  track: Track;
  index: number; // instance index in the crowd (or capsule index)
  phase: number;
}

const HIDDEN = new THREE.Matrix4().makeScale(0, 0, 0);
const UP = new THREE.Vector3(0, 1, 0);
const ONE = new THREE.Vector3(1, 1, 1);

/**
 * Every track of the scenario in the scene, at its interpolated pose (agents-layer of README_UI_3D.md,
 * B3): the ego (the Urus, in the renderer's focus group the cameras follow), vehicles (Clio clones),
 * cyclists, other objects and the pedestrian crowd. Agents disappear while their state is invalid.
 */
export class AgentsLayer {
  private readonly group = new THREE.Group();
  private scenario: Scenario | null = null;
  private vehicles: VehicleAgent[] = [];
  private pedestrians: Pedestrian[] = [];
  private crowd: { mesh: THREE.InstancedMesh; walk: THREE.InstancedBufferAttribute } | null = null;
  private capsules: THREE.Mesh[] = [];
  private lastT: number | null = null;
  /** Objects made here and owned by this layer (not the factory's shared models). */
  private readonly owned: THREE.Material[] = [];
  private readonly pedCapsule = new THREE.CapsuleGeometry(0.24, 1.0, 4, 8);
  private readonly pedCapsuleMat = stdMat('#d97706');
  private readonly cyclistMats = { frame: stdMat('#2b2f33', { metalness: 0.6, roughness: 0.45 }), rider: stdMat('#2f5d8a') };
  private readonly otherMat = stdMat('#9aa1a6');

  constructor(
    private readonly renderer: SceneRenderer,
    private readonly factory: VehicleFactory,
  ) {
    this.group.name = 'agents';
    renderer.scene.add(this.group);
  }

  setScenario(scenario: Scenario | null): void {
    this.scenario = scenario;
    this.rebuild();
  }

  /** Recreates every agent object (new scenario, or a model has arrived). */
  rebuild(): void {
    this.clear();
    const s = this.scenario;
    if (!s) return;
    let colorIdx = 0;
    for (const track of s.tracks) {
      const first = track.states[track.firstStep]!;
      if (track.isSdc) {
        const ego = this.factory.makeEgo(first.length, first.width);
        this.renderer.focus.add(ego.object);
        this.vehicles.push({ kind: 'ego', track, ...ego, drive: {} });
      } else if (track.type === 'VEHICLE') {
        const v = this.factory.makeVehicle(first.length, first.width, first.height, colorIdx);
        this.group.add(v.object);
        let far: THREE.Object3D | undefined;
        if (!v.lowPoly) {
          far = makeCar(first.length, first.width, FAR_PAINT);
          far.traverse((o) => (o.castShadow = false)); // too far for its shadow to matter
          far.visible = false;
          this.group.add(far);
        }
        colorIdx++;
        this.vehicles.push({ kind: 'vehicle', track, ...v, far, drive: {} });
      } else if (track.type === 'CYCLIST') {
        const obj = this.makeCyclist(first.length);
        this.group.add(obj);
        this.vehicles.push({ kind: 'cyclist', track, object: obj, rig: null, lowPoly: false, wheelbase: 1, drive: {} });
      } else if (track.type === 'PEDESTRIAN') {
        this.pedestrians.push({ track, index: this.pedestrians.length, phase: this.pedestrians.length * 2.4 });
      } else {
        const box = new THREE.Mesh(new THREE.BoxGeometry(first.length, first.height, first.width), this.otherMat);
        box.position.y = first.height / 2;
        box.castShadow = true;
        const obj = new THREE.Group().add(box);
        this.group.add(obj);
        this.vehicles.push({ kind: 'other', track, object: obj, rig: null, lowPoly: false, wheelbase: 1, drive: {} });
      }
    }
    this.makePedestrians();
    this.lastT = null;
  }

  /** t: scenario time in steps; realDt: real seconds since the last frame. */
  update(t: number, realDt: number): void {
    if (!this.scenario) return;
    const simDt = this.lastT === null ? 0 : (t - this.lastT) * STEP_SECONDS;
    this.lastT = t;
    const pos = new THREE.Vector3();
    const ego = poseAt(this.scenario.sdc, t);

    for (const a of this.vehicles) {
      const pose = poseAt(a.track, t);
      const near = !a.far || !ego || !pose || Math.hypot(pose.x - ego.x, pose.y - ego.y) < LOD_DISTANCE;
      const shown = near ? a.object : a.far!;
      const target = a.kind === 'ego' ? this.renderer.focus : shown;
      a.object.visible = pose !== null && near;
      if (a.far) a.far.visible = pose !== null && !near;
      if (!pose) continue;
      // Waymo z is the centre of the box: stand the model on the ground.
      toV3(pose.x, pose.y, pose.z - pose.height / 2, target.position);
      target.rotation.y = pose.heading;
      if (a.kind === 'vehicle' || a.kind === 'ego') {
        const kappa = curvatureAt(a.track, t);
        updateDrive(a.drive, kappa, pose.speed, simDt, realDt, a.wheelbase);
        if (!near) poseLowPolyWheels(a.far!, a.drive);
        else if (a.rig) poseRig(a.rig, a.drive);
        else if (a.lowPoly) poseLowPolyWheels(a.object, a.drive);
      }
    }

    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    for (const p of this.pedestrians) {
      const pose = poseAt(p.track, t);
      if (pose) p.phase += ((pose.speed * simDt) / WALK.stride) * Math.PI * 2;
      if (this.crowd) {
        if (!pose) {
          this.crowd.mesh.setMatrixAt(p.index, HIDDEN);
          continue;
        }
        const feet = pose.z - pose.height / 2 - walkDrop(p.phase);
        // The model faces +z; rotation.y = heading + 90 degrees turns +z onto the heading.
        m.compose(toV3(pose.x, pose.y, feet, pos), q.setFromAxisAngle(UP, pose.heading + Math.PI / 2), ONE);
        this.crowd.mesh.setMatrixAt(p.index, m);
        this.crowd.walk.setXY(p.index, p.phase, pose.speed > 0.2 ? 1 : 0);
      } else {
        const capsule = this.capsules[p.index];
        capsule.visible = pose !== null;
        if (pose) toV3(pose.x, pose.y, pose.z - pose.height / 2 + 0.74, capsule.position);
      }
    }
    if (this.crowd) {
      this.crowd.mesh.instanceMatrix.needsUpdate = true;
      this.crowd.walk.needsUpdate = true;
    }
  }

  /** Number of agent objects by kind (for debugging and tests). */
  counts(): Record<string, number> {
    const out: Record<string, number> = { pedestrian: this.pedestrians.length, crowd: this.crowd ? 1 : 0 };
    for (const a of this.vehicles) out[a.kind] = (out[a.kind] ?? 0) + 1;
    out['lowPoly'] = this.vehicles.filter((a) => a.lowPoly).length;
    return out;
  }

  private makePedestrians(): void {
    const n = this.pedestrians.length;
    if (!n) return;
    const geo = this.factory.personGeometry;
    if (!geo) {
      for (let i = 0; i < n; i++) {
        const capsule = new THREE.Mesh(this.pedCapsule, this.pedCapsuleMat);
        capsule.castShadow = true;
        this.group.add(capsule);
        this.capsules.push(capsule);
      }
      return;
    }
    // One instanced mesh for the whole crowd, with per-person stride phase and suit tone.
    const crowdGeo = geo.clone(); // the factory's geometry stays as loaded, for the next scenario
    const walk = new THREE.InstancedBufferAttribute(new Float32Array(n * 2), 2).setUsage(THREE.DynamicDrawUsage);
    const tone = new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3);
    const rand = mulberry32(13);
    const c = new THREE.Color();
    for (let i = 0; i < n; i++) {
      c.set(SUIT_TONES[Math.floor(rand() * SUIT_TONES.length)]);
      tone.setXYZ(i, c.r, c.g, c.b);
    }
    crowdGeo.setAttribute('aWalk', walk);
    crowdGeo.setAttribute('aSuitColor', tone);
    const material = addWalk(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7 }));
    const depth = addWalk(new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking })); // shadows walk too
    this.owned.push(material, depth);
    const mesh = new THREE.InstancedMesh(crowdGeo, material, n);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.customDepthMaterial = depth;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false; // people move across the whole map
    for (let i = 0; i < n; i++) mesh.setMatrixAt(i, HIDDEN);
    this.group.add(mesh);
    this.crowd = { mesh, walk };
  }

  /** Cyclist: a dark frame with two wheels and a rider (box + capsule), scaled to the track length. */
  private makeCyclist(length: number): THREE.Group {
    const g = new THREE.Group();
    const L = Math.max(1.2, length);
    const frame = new THREE.Mesh(new THREE.BoxGeometry(L * 0.7, 0.08, 0.06), this.cyclistMats.frame);
    frame.position.y = 0.55;
    const wheelGeo = new THREE.TorusGeometry(0.33, 0.035, 6, 16);
    const front = new THREE.Mesh(wheelGeo, this.cyclistMats.frame);
    front.position.set(L * 0.35, 0.36, 0);
    const back = new THREE.Mesh(wheelGeo, this.cyclistMats.frame);
    back.position.set(-L * 0.35, 0.36, 0);
    const rider = new THREE.Mesh(new THREE.CapsuleGeometry(0.2, 0.65, 4, 8), this.cyclistMats.rider);
    rider.position.set(-0.05, 1.15, 0);
    rider.rotation.z = -0.35; // leaning forward
    for (const o of [frame, front, back, rider]) o.castShadow = true;
    g.add(frame, front, back, rider);
    return g;
  }

  private clear(): void {
    for (const a of this.vehicles) {
      a.object.removeFromParent();
      a.far?.removeFromParent();
      if (a.kind === 'cyclist' || a.kind === 'other') a.object.traverse((o) => (o as THREE.Mesh).geometry?.dispose());
    }
    this.vehicles = [];
    for (const c of this.capsules) c.removeFromParent();
    this.capsules = [];
    if (this.crowd) {
      this.crowd.mesh.removeFromParent();
      this.crowd.mesh.geometry.dispose();
      this.crowd.mesh.dispose();
      this.crowd = null;
    }
    for (const m of this.owned.splice(0)) m.dispose();
    this.pedestrians = [];
  }

  dispose(): void {
    this.clear();
    this.group.removeFromParent();
    this.pedCapsule.dispose();
    for (const m of [this.pedCapsuleMat, this.cyclistMats.frame, this.cyclistMats.rider, this.otherMat]) m.dispose();
  }
}
