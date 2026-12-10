import { ChangeDetectionStrategy, Component, DestroyRef, ElementRef, afterNextRender, inject, input, output, signal, viewChild } from '@angular/core';
import * as THREE from 'three';

import { buildingMaterials } from '../sandbox/city3d/facades.js';
import { createLights, followWithSun } from '../scene/look/lights';
import { FOG_FAR, FOG_NEAR, applySky } from '../scene/look/sky';
import { createRoadMaterials } from '../scene/look/textures';
import { DriveState, EGO_LENGTH, WheelRig, loadCarModel, makeCar, poseLowPolyWheels, poseRig, rigUrus, updateDrive } from '../scene/look/vehicle-rig';
import { MODEL_URLS } from '../scene/vehicle-factory';
import { ChunkBuilder, ChunkMaterials, TreeSpot } from './scene-buildings';
import { TripClock } from './scene-motion';
import {
  carGeometry,
  concreteTexture,
  groundTexture,
  lampGeometry,
  messageSign,
  palmGeometry,
  postGeometry,
  rearLampGeometry,
  shrubGeometry,
  treeGeometry,
  truckGeometry,
  vergeTexture,
  warningSign,
  warningTriangle,
} from './scene-props';
import { CORRIDOR, Corridor, EGO_LANE, LANES, Path, STEP_M, Y, buildRoad, curvatureAt, pointAt, samplePath } from './scene-road';
import { LC_TIME, TrafficCar, TrafficEnv, TrafficSim, idmAccel } from './scene-traffic';
import { AGENT_RANGE_M, DecisionPlanPoint, Histories, Pose, SAMPLE_S, WaymoStatus, observation, planSpeed, speedToHold } from './scene-waymo';
import { BUILDING_CHUNK_M, CarState, Incident, StreetPath } from './trip.model';
import { TripService } from './trip.service';

/** How each incident kind is announced on the roadside message sign; unknown kinds show their name. */
const INCIDENT_TEXT: Record<string, string[]> = {
  congestion: ['CONGESTION'],
  slowdown: ['SUDDEN', 'SLOWDOWN'],
  accident: ['ACCIDENT'],
  roadworks: ['ROADWORK'],
};
/** Plausible LA car colours (white, black, silver and grey dominate), linear RGB. */
const NPC_PAINT = [0xe9e9e6, 0xf2f1ec, 0x1b1c1f, 0x26282c, 0xa9adb1, 0xc4c7ca, 0x6c7176, 0x4a4f55, 0x1d3557, 0x2f5d8a, 0x8c1c13, 0xb02a24, 0x5b6b4e, 0xc9b99a, 0x7a2e3b, 0x3a4a5c];
const TRUCK_PAINT = [0xf4f4f2, 0xeeeeea, 0xd9dcdf, 0x1f4e8c, 0xb22f25, 0x2b6b3f];
const EGO_LAT = LANES[EGO_LANE].off;
const NPC_MAX = 320;
const TRUCK_MAX = 48;
const WINDOW_BACK_M = 150;
const WINDOW_AHEAD_M = 650;
const HAZARD_BEFORE_M = 220;
const HAZARD_AFTER_M = 30;
const CHASE_BACK = 7.6;
const CHASE_UP = 2.7;
const CHASE_AHEAD = 22;
const INTRO_S = 5;
const CAMERA_YAW_RATE = 4;
const CAR_YAW_RATE = 12;
const ZOOM_RATE = 1.5;
const TREE_KINDS = 3;
const MAX_SIM_DT = 0.2;
/** Seconds between two decisions of the Waymo models, a plan's useful life, and the ego/replay gap that re-syncs it. */
const DECIDE_EVERY_S = 0.3;
const PLAN_TTL_S = 1.5;
const RESYNC_M = 120;
const EGO_WIDTH = 2.0;
const KIND_WIDTH = [1.85, 2.0, 2.5];

const angleTo = (a: number, b: number) => a + ((((b - a) % (2 * Math.PI)) + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
const smooth = (t: number) => t * t * (3 - 2 * t);

function instanced(geo: THREE.BufferGeometry, mat: THREE.Material, max: number, shadow = true): THREE.InstancedMesh {
  const m = new THREE.InstancedMesh(geo, mat, max);
  m.count = 0;
  m.frustumCulled = false;
  m.castShadow = shadow;
  m.receiveShadow = true;
  return m;
}

interface Chunk {
  builder: ChunkBuilder | null;
  group: THREE.Group;
}

interface Fleet {
  len: number;
  paint: THREE.InstancedMesh;
  rest: THREE.InstancedMesh;
  lamps: THREE.InstancedMesh;
  n: number;
  max: number;
}

interface IncidentProps {
  group: THREE.Group;
  beacon: THREE.Mesh;
  at: number;
}

/**
 * The trip in 3D on the real street: the route's actual road (OpenStreetMap, matched through the sensors), the real
 * building footprints and side streets beside it, the car placed where the backend says it is, and traffic whose
 * speed is the speed the sensors measure there (Intelligent Driver Model per lane). Trees, lamps, rails and facade
 * textures are decoration only.
 */
@Component({
  selector: 'app-trip-scene',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `<canvas #canvas aria-label="3D view of the trip"></canvas>
    @if (!ready()) {
      <p class="loading">{{ error() ?? 'Loading the real street…' }}</p>
    }`,
  styles: `
    :host {
      position: absolute;
      inset: 0;
      display: block;
    }
    canvas {
      width: 100%;
      height: 100%;
      display: block;
    }
    .loading {
      position: absolute;
      top: 50%;
      left: 50%;
      transform: translate(-50%, -50%);
      margin: 0;
      padding: 10px 16px;
      border-radius: 12px;
      background: rgba(42, 11, 58, 0.8);
      color: #fff;
      font-weight: 700;
    }
  `,
})
export class TripScene {
  /** Sensor nodes of the route being driven (the real street path is built through them). */
  readonly nodes = input.required<string[]>();
  /** 0..1 along the route, from the backend's remaining distance (used until the street anchors are known). */
  readonly fraction = input<number>(0);
  readonly incidents = input<Incident[]>([]);
  readonly car = input<CarState | null>(null);
  /** While the planner re-plans, the camera pulls back and up over the road. */
  readonly zoomOut = input(false);
  /** Name of the real street under the car (OpenStreetMap). */
  readonly street = output<string>();
  /** What the Waymo decision models are doing with the ego (null while they have not answered). */
  readonly waymo = output<WaymoStatus | null>();

  protected readonly ready = signal(false);
  protected readonly error = signal<string | null>(null);
  private readonly service = inject(TripService);
  private readonly canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');

  constructor() {
    const destroyRef = inject(DestroyRef);
    afterNextRender(() => destroyRef.onDestroy(this.start()));
  }

  private start(): () => void {
    const canvas = this.canvas().nativeElement;
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.AgXToneMapping;
    renderer.toneMappingExposure = 1.25;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    const scene = new THREE.Scene();
    applySky(scene, renderer);
    const fog = scene.fog as THREE.Fog;
    const camera = new THREE.PerspectiveCamera(60, 1, 1, 2500);
    const { sun } = createLights(scene);

    const disposables: { dispose(): void }[] = [];
    const keep = <T extends { dispose(): void }>(d: T): T => {
      disposables.push(d);
      return d;
    };

    // Ground: dry grass and dust, tiled every 40 m.
    const groundTex = keep(groundTexture(renderer));
    groundTex.wrapS = groundTex.wrapT = THREE.RepeatWrapping;
    groundTex.repeat.set(2000, 2000);
    const ground = new THREE.Mesh(keep(new THREE.PlaneGeometry(80000, 80000)), keep(new THREE.MeshStandardMaterial({ map: groundTex, roughness: 1 })));
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = Y.ground;
    ground.receiveShadow = true;
    scene.add(ground);

    // Materials shared by the road and the chunks (City's asphalt, paving, kerbs, markings and facades).
    const roadMats = createRoadMaterials(renderer);
    const concreteTex = keep(concreteTexture(renderer));
    concreteTex.wrapS = concreteTex.wrapT = THREE.RepeatWrapping;
    const vergeTex = keep(vergeTexture(renderer));
    vergeTex.wrapS = vergeTex.wrapT = THREE.RepeatWrapping;
    for (const t of [roadMats.asphalt.map, roadMats.paving.map, roadMats.paving.normalMap, roadMats.kerb.map]) {
      if (t) t.wrapS = t.wrapT = THREE.RepeatWrapping;
    }
    const mats = {
      asphalt: roadMats.asphalt,
      white: roadMats.markWhite,
      yellow: roadMats.markYellow,
      concrete: keep(new THREE.MeshStandardMaterial({ map: concreteTex, roughness: 0.85 })),
      steel: keep(new THREE.MeshStandardMaterial({ color: '#b5bbc0', roughness: 0.35, metalness: 0.6 })),
      paving: roadMats.paving,
      kerb: roadMats.kerb,
      verge: keep(new THREE.MeshStandardMaterial({ map: vergeTex, roughness: 1 })),
    };
    for (const m of Object.values(roadMats)) keep(m);
    const sideAsphalt = keep(roadMats.asphalt.clone());
    sideAsphalt.color.set('#cfcfcf');
    const chunkMats: ChunkMaterials = { facades: buildingMaterials(renderer), sideAsphalt, paving: roadMats.paving, yellow: roadMats.markYellow };
    for (const m of Object.values(chunkMats.facades)) keep(m);
    const propMat = keep(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8 }));
    const foliageMat = keep(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9, side: THREE.DoubleSide }));
    const treeGeos = [keep(palmGeometry()), keep(treeGeometry()), keep(shrubGeometry())];

    // The ego: the low-poly car until the Urus model arrives.
    const carRoot = new THREE.Group();
    const low = makeCar(EGO_LENGTH, 2, 3);
    carRoot.add(low);
    scene.add(carRoot);
    let rig: WheelRig | null = null;
    const drive: DriveState = {};
    let disposed = false;
    void loadCarModel(MODEL_URLS.ego, EGO_LENGTH, () => undefined)
      .then((m) => {
        if (disposed) return;
        const g = new THREE.Group();
        g.add(m.group);
        rig = rigUrus(g);
        carRoot.remove(low);
        carRoot.add(g);
      })
      .catch(() => undefined);

    const resize = new ResizeObserver(() => {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      renderer.setSize(w, h, false);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
    });
    resize.observe(canvas);

    // ------------------------------------------------------------------ the street
    const street = new THREE.Group();
    scene.add(street);
    const postGeo = keep(postGeometry());
    const lampGeos = [keep(lampGeometry(false)), keep(lampGeometry(true))];
    const chunks = new Map<number, Chunk>();
    let P: Path | null = null;
    let corridor: Corridor | null = null;
    let path: StreetPath | null = null;
    let nodesKey = '';
    let nodesLoaded: string[] = [];
    let loadToken = 0;
    let overview = { c: new THREE.Vector3(), r: 500 };
    const clock = new TripClock();

    // Each sensor node of the route is anchored to its point on the real street, so the backend's progress
    // (edge + fraction between two sensors) maps exactly onto the street path.
    let edgeIds: string[] = [];
    let edgeLenM: number[] = [];
    let anchors: number[] = [];
    let edgeScale: number[] = [];
    const anchorRoute = (nodes: string[], sm: Path) => {
      const net = this.service.network();
      const pos = new Map((net?.nodes ?? []).map((n) => [n.id, n]));
      const lens = new Map((net?.edges ?? []).map((e) => [e.id, e.length_km * 1000]));
      edgeIds = nodes.slice(1).map((b, i) => `${nodes[i]}>${b}`);
      edgeLenM = edgeIds.map((id) => lens.get(id) ?? 0);
      anchors = [0];
      let from = 0;
      for (let k = 1; k < nodes.length - 1; k++) {
        const n = pos.get(nodes[k]);
        const until = Math.min(sm.n, from + Math.ceil((edgeLenM[k - 1] * 2.5 + 800) / STEP_M));
        let best = from;
        let bestD = Infinity;
        if (n) {
          const tx = n.x * 1000;
          const tz = -n.y * 1000;
          for (let i = from; i < until; i++) {
            const d = (sm.x[i] - tx) ** 2 + (sm.z[i] - tz) ** 2;
            if (d < bestD) {
              bestD = d;
              best = i;
            }
          }
        }
        anchors.push(best * STEP_M);
        from = best;
      }
      anchors.push(sm.length);
      edgeScale = edgeIds.map((_, k) => {
        const span = anchors[k + 1] - anchors[k];
        return edgeLenM[k] > 0 ? Math.min(Math.max(span / edgeLenM[k], 0.3), 3) : 1;
      });
    };
    const edgeAt = (dist: number): number => {
      let k = 0;
      while (k < anchors.length - 2 && anchors[k + 1] <= dist) k++;
      return k;
    };
    /** Street distance of the backend's position (null while the shown street is not the route being driven). */
    const progress = (): number | null => {
      const st = this.service.state();
      if (!st || !path || !P || anchors.length < 2 || this.nodes().join(',') !== nodesLoaded.join(',')) return null;
      const k = edgeIds.indexOf(st.car.edge);
      if (k < 0) return Math.min(Math.max(this.fraction(), 0), 1) * P.length;
      return anchors[k] + (st.edge_frac ?? 0) * (anchors[k + 1] - anchors[k]);
    };
    let speedOf = new Map<string, { v: number; free: number }>();
    let speedSrc: unknown = null;
    /** Measured speed (street m per trip second) at `dist`, and free-flow speed there. */
    const speedAt = (dist: number): { v: number; free: number } => {
      const st = this.service.state();
      if (st && speedSrc !== st.edges) {
        speedSrc = st.edges;
        speedOf = new Map(st.edges.map((e) => [e.id, { v: e.speed_kmh / 3.6, free: e.free_kmh / 3.6 }]));
      }
      if (!edgeIds.length) return { v: 25, free: 28 };
      const k = edgeAt(dist);
      const e = speedOf.get(edgeIds[k]);
      const sc = edgeScale[k] ?? 1;
      return e ? { v: e.v * sc, free: e.free * sc } : { v: 25, free: 28 };
    };

    // ------------------------------------------------------------------ traffic
    const sim = new TrafficSim(LANES, NPC_MAX + TRUCK_MAX, 11);
    const truckColors = TRUCK_PAINT.map((c) => new THREE.Color(c));
    // Three fleets (sedans, SUVs, trucks), each drawn as paint + rest + rear lamps instanced meshes.
    const paintMat = keep(new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.32, metalness: 0.15 }));
    const lampMat = keep(new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false, side: THREE.DoubleSide }));
    const fleet = (geo: { paint: THREE.BufferGeometry; rest: THREE.BufferGeometry; len: number }, lamps: THREE.BufferGeometry, max: number): Fleet => {
      const f: Fleet = {
        len: geo.len,
        paint: instanced(keep(geo.paint), paintMat, max),
        rest: instanced(keep(geo.rest), propMat, max),
        lamps: instanced(keep(lamps), lampMat, max, false),
        n: 0,
        max,
      };
      scene.add(f.paint, f.rest, f.lamps);
      return f;
    };
    const sedan = carGeometry('sedan');
    const suv = carGeometry('suv');
    const fleets = [
      fleet(sedan, rearLampGeometry(sedan.len + 0.14, 0.72, 0.6), NPC_MAX),
      fleet(suv, rearLampGeometry(suv.len + 0.14, 0.9, 0.66), NPC_MAX / 2),
      fleet({ ...truckGeometry(), len: 14 }, rearLampGeometry(14.1, 1.0, 1.05), TRUCK_MAX),
    ];
    const npcColors = NPC_PAINT.map((c) => new THREE.Color(c));
    const LAMP_TAIL = new THREE.Color(0.45, 0.02, 0.01);
    const LAMP_BRAKE = new THREE.Color(1.6, 0.05, 0.02);
    const LAMP_HAZARD = new THREE.Color(1.8, 0.75, 0.05);

    // ------------------------------------------------------------------ incidents
    const incidentGroup = new THREE.Group();
    scene.add(incidentGroup);
    let incidentKey = '';
    let incidentProps: IncidentProps[] = [];
    let hazards: [number, number][] = [];

    const disposeTree = (g: THREE.Object3D) =>
      g.traverse((o) => {
        const m = o as THREE.Mesh;
        if (m.geometry && !m.geometry.userData['shared']) m.geometry.dispose();
        if ((m as unknown as THREE.InstancedMesh).isInstancedMesh) (m as unknown as THREE.InstancedMesh).dispose();
        const mat = m.material as THREE.Material | undefined;
        if (mat && g === incidentGroup) {
          (mat as THREE.MeshBasicMaterial).map?.dispose();
          mat.dispose();
        }
      });
    const clearIncidents = () => {
      disposeTree(incidentGroup);
      incidentGroup.clear();
      incidentProps = [];
      hazards = [];
    };
    const dropChunk = (k: number) => {
      const c = chunks.get(k);
      if (!c) return;
      c.builder?.dispose();
      disposeTree(c.group);
      street.remove(c.group);
      chunks.delete(k);
    };
    const clearStreet = () => {
      for (const k of [...chunks.keys()]) dropChunk(k);
      for (const o of [...street.children]) {
        disposeTree(o);
        street.remove(o);
      }
    };

    let streetName = '';
    const emitStreet = (s: number) => {
      if (!path?.streets.length) return;
      let name = '';
      for (const st of path.streets) {
        if (st.from_m > s) break;
        name = st.name || st.ref || name;
      }
      if (name && name !== streetName) {
        streetName = name;
        this.street.emit(name);
      }
    };

    const fillInstances = (geo: THREE.BufferGeometry, ms: THREE.Matrix4[]): THREE.InstancedMesh => {
      const out = new THREE.InstancedMesh(geo, propMat, Math.max(ms.length, 1));
      ms.forEach((m, i) => out.setMatrixAt(i, m));
      out.count = ms.length;
      out.frustumCulled = false;
      out.receiveShadow = true;
      return out;
    };

    let placed = false;
    let started = 0;
    const loadStreet = (nodes: string[]) => {
      const token = ++loadToken;
      this.error.set(null);
      this.service
        .streets(nodes)
        .then((p) => {
          if (disposed || token !== loadToken) return;
          clearStreet();
          clearIncidents();
          path = p;
          P = samplePath(p);
          corridor = new Corridor(P);
          nodesLoaded = nodes;
          anchorRoute(nodes, P);
          const road = buildRoad(P, mats);
          street.add(road.group);
          street.add(fillInstances(postGeo, road.posts));
          [false, true].forEach((d, i) => street.add(fillInstances(lampGeos[i], road.lamps.filter((l) => l.double === d).map((l) => l.m))));
          const box = new THREE.Box3();
          for (let i = 0; i < P.n; i += 20) box.expandByPoint(new THREE.Vector3(P.x[i], 0, P.z[i]));
          overview = { c: box.getCenter(new THREE.Vector3()), r: Math.max(box.getSize(new THREE.Vector3()).length() * 0.6, 400) };
          const st = this.service.state();
          const at = progress() ?? 0;
          clock.reset(st?.t_s ?? 0, at);
          sim.reset();
          egoS = -1;
          // Only the first street of the trip gets the overview intro; a reroute continues the drive seamlessly.
          if (!placed) started = performance.now();
          placed = true;
          incidentKey = '';
          streetName = '';
          this.ready.set(true);
        })
        .catch((err: unknown) => {
          if (token === loadToken) this.error.set(`The street could not be loaded (${err instanceof Error ? err.message : 'error'})`);
        });
    };

    const m4 = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const up = new THREE.Vector3(0, 1, 0);
    const one = new THREE.Vector3(1, 1, 1);
    const scl = new THREE.Vector3();
    const tmp = new THREE.Vector3();

    const treeMeshes = (spots: TreeSpot[]): THREE.InstancedMesh[] => {
      const out: THREE.InstancedMesh[] = [];
      for (let k = 0; k < TREE_KINDS; k++) {
        const mine = spots.filter((t) => t.kind === k);
        if (!mine.length) continue;
        const mesh = new THREE.InstancedMesh(treeGeos[k], foliageMat, mine.length);
        mine.forEach((t, i) => {
          q.setFromAxisAngle(up, t.yaw);
          mesh.setMatrixAt(i, m4.compose(tmp.set(t.x, Y.ground, t.z), q, scl.setScalar(t.scale)));
        });
        mesh.castShadow = k !== 2;
        mesh.receiveShadow = true;
        mesh.computeBoundingSphere();
        out.push(mesh);
      }
      return out;
    };

    const loadChunk = (c: number) => {
      if (chunks.has(c) || !P || !corridor || c < 0 || c * BUILDING_CHUNK_M > P.length) return;
      const chunk: Chunk = { builder: null, group: new THREE.Group() };
      chunks.set(c, chunk);
      street.add(chunk.group);
      const token = loadToken;
      const sp = P;
      const cor = corridor;
      this.service
        .buildings(nodesLoaded, c)
        .then((data) => {
          if (disposed || token !== loadToken || chunks.get(c) !== chunk) return;
          chunk.builder = new ChunkBuilder(data, cor, sp, c, BUILDING_CHUNK_M, chunkMats);
        })
        .catch(() => undefined); // keep the (empty) chunk so a failed look-up is not retried every frame
    };
    /** Builds one pending chunk a few milliseconds per frame (the nearest first). */
    const buildChunks = () => {
      const pending = [...chunks.entries()].filter(([, c]) => c.builder && !c.builder.done).sort((a, b) => a[0] - b[0]);
      const next = pending[0]?.[1];
      if (!next?.builder) return;
      next.builder.step(5);
      if (next.builder.done) {
        next.group.add(next.builder.group, ...treeMeshes(next.builder.trees));
      }
    };

    const placeIncidents = () => {
      const incs = this.incidents();
      const key = incs.map((i) => `${i.id}:${i.kind}:${Math.round(i.speed_kmh ?? -1)}`).join(',');
      if (!P || key === incidentKey) return;
      incidentKey = key;
      clearIncidents();
      for (const inc of incs) {
        let best = 0;
        let bestD = Infinity;
        const ix = inc.x * 1000;
        const iz = -inc.y * 1000;
        for (let i = 0; i < P.n; i++) {
          const d = (P.x[i] - ix) ** 2 + (P.z[i] - iz) ** 2;
          if (d < bestD) {
            bestD = d;
            best = i;
          }
        }
        if (bestD > 150 * 150) continue; // not on this route's street path
        const at = best * STEP_M;
        hazards.push([at - HAZARD_BEFORE_M, at + HAZARD_AFTER_M]);
        const kmh = Math.round(inc.speed_kmh ?? (speedOf.get(inc.edge)?.v ?? speedAt(at).v / (edgeScale[edgeAt(at)] ?? 1)) * 3.6);
        const text = INCIDENT_TEXT[inc.kind] ?? [String(inc.kind).toUpperCase()];
        const group = new THREE.Group();
        const fwy = P.fwy[best] === 1;
        // A diamond warning sign well before, a message trailer on the shoulder, a triangle at the queue's tail.
        const sign = warningSign(['SLOW', 'TRAFFIC', 'AHEAD']);
        let h = pointAt(P, Math.max(at - HAZARD_BEFORE_M - 180, 0), fwy ? 12.5 : 11.6, sign.position);
        sign.position.y = fwy ? Y.verge : 0.17;
        sign.rotation.y = h - Math.PI / 2;
        const cms = messageSign();
        cms.draw([...text, `${kmh} KM/H`]);
        h = pointAt(P, Math.max(at - HAZARD_BEFORE_M - 60, 0), fwy ? 13 : 12, cms.group.position);
        cms.group.position.y = fwy ? Y.verge : 0.17;
        cms.group.rotation.y = h + Math.PI - 0.3;
        const tri = warningTriangle();
        const triRoot = new THREE.Group();
        triRoot.add(tri);
        h = pointAt(P, Math.max(at - HAZARD_BEFORE_M + 10, 0), 8.7, triRoot.position);
        triRoot.position.y = Y.road;
        triRoot.rotation.y = h;
        group.add(sign, cms.group, triRoot);
        incidentGroup.add(group);
        incidentProps.push({ group, beacon: cms.beacon, at });
      }
    };

    /** Lateral offset of a car (m right of the path), easing across a lane change, and its yaw offset. */
    const laneOf = (c: TrafficCar): { lat: number; yawOff: number } => {
      const ln = LANES[c.lane];
      if (c.change >= 1) return { lat: ln.off, yawOff: 0 };
      const from = LANES[c.from].off;
      const latRate = ((ln.off - from) * 6 * c.change * (1 - c.change)) / LC_TIME;
      return { lat: from + (ln.off - from) * smooth(c.change), yawOff: Math.max(Math.min(Math.atan(latRate / Math.max(c.v, 2)), 0.25), -0.25) };
    };

    const drawTraffic = (flash: boolean) => {
      for (const f of fleets) f.n = 0;
      const p = tmp;
      for (const c of sim.cars) {
        const f = fleets[Math.min(c.kind, 2)];
        if (f.n >= f.max) continue;
        const ln = LANES[c.lane];
        const { lat, yawOff } = laneOf(c);
        const h = pointAt(P!, Math.min(Math.max(c.s, 0), P!.length), lat, p);
        p.y = Y.road;
        q.setFromAxisAngle(up, ln.dir > 0 ? h - yawOff : h + Math.PI + yawOff);
        const lamp = c.hazard ? (flash ? LAMP_HAZARD : LAMP_TAIL) : c.acc < -1 || c.v < 0.8 ? LAMP_BRAKE : LAMP_TAIL;
        m4.compose(p, q, scl.set(c.len / f.len, 1, 1));
        f.paint.setMatrixAt(f.n, m4);
        f.rest.setMatrixAt(f.n, m4);
        f.lamps.setMatrixAt(f.n, m4);
        f.paint.setColorAt(f.n, (c.kind === 2 ? truckColors : npcColors)[c.color % (c.kind === 2 ? truckColors.length : npcColors.length)]);
        f.lamps.setColorAt(f.n, lamp);
        f.n++;
      }
      for (const f of fleets) {
        for (const m of [f.paint, f.rest, f.lamps]) {
          m.count = f.n;
          m.instanceMatrix.needsUpdate = true;
          if (m.instanceColor) m.instanceColor.needsUpdate = true;
        }
      }
    };

    // ------------------------------------------------------------------ Waymo driving
    // The ego's own position along the street: it follows the speed plan of the Waymo models (/decide, as in City),
    // whose speed to hold is the measured road speed plus what keeps it with the real replay's position.
    const hist = new Histories();
    const sizes = new Map<number, { len: number; width: number }>();
    const wp = new THREE.Vector3();
    let egoS = -1;
    let egoV = 0;
    let sampleT = 0;
    let decideT = 0;
    let inFlight = 0;
    let gen = 0;
    let plan: DecisionPlanPoint[] = [];
    let planAt = -1e9;
    let offlineUntil = 0;
    const pose = (dist: number, lat: number, v: number, back: boolean): Pose => {
      const h = pointAt(P!, Math.min(Math.max(dist, 0), P!.length), lat, wp) + (back ? Math.PI : 0);
      return [wp.x, -wp.z, v * Math.cos(h), v * Math.sin(h), h];
    };
    const sample = () => {
      const cars = new Map<number, Pose>();
      for (const c of sim.cars) {
        if (LANES[c.lane].dir < 0 || Math.abs(c.s - egoS) > AGENT_RANGE_M) continue;
        cars.set(c.id, pose(c.s, laneOf(c).lat, c.v, false));
        sizes.set(c.id, { len: c.len, width: KIND_WIDTH[Math.min(c.kind, 2)] });
      }
      hist.push(pose(egoS, EGO_LAT, egoV, false), cars);
    };
    const leadCar = (): TrafficCar | null => {
      let lead: TrafficCar | null = null;
      for (const c of sim.cars) {
        if ((c.lane !== EGO_LANE && c.from !== EGO_LANE) || LANES[c.lane].dir < 0 || c.s <= egoS) continue;
        if (!lead || c.s < lead.s) lead = c;
      }
      return lead;
    };
    const leadGap = (): number | null => {
      const c = leadCar();
      const gap = c ? c.s - egoS - (c.len + EGO_LENGTH) / 2 : Infinity;
      return gap < 150 ? Math.max(Math.round(gap), 0) : null;
    };
    const decide = (now: number, hold: number, roadV: number) => {
      const ahead = Math.max(90, egoV * 5 + 40);
      const lane: [number, number][] = [];
      for (let d = 0; d <= ahead; d += 2) {
        pointAt(P!, Math.min(egoS + d, P!.length), EGO_LAT, wp);
        lane.push([wp.x, -wp.z]);
      }
      const obs = observation(hist, sizes, { len: EGO_LENGTH, width: EGO_WIDTH }, lane, hold);
      const mine = gen;
      inFlight = now;
      this.service
        .decide(obs)
        .then((d) => {
          inFlight = 0;
          if (mine !== gen || disposed) return;
          plan = d.plan;
          planAt = now;
          const v = planSpeed(plan, 0) ?? egoV;
          this.waymo.emit({
            planKmh: Math.round(Math.max(...plan.map((p) => p.v).slice(0, 11)) * 3.6),
            roadKmh: Math.round(roadV * 3.6),
            mlAgents: d.ml_agents,
            egoKmh: Math.round(egoV * 3.6),
            gapM: leadGap(),
            braking: plan.length > 1 && plan[Math.min(10, plan.length - 1)].v < v - 0.5,
            ms: Math.round(Object.values(d.timing_ms).reduce((a, b) => a + b, 0)),
          });
        })
        .catch(() => {
          inFlight = 0;
          offlineUntil = now + 3000;
          plan = [];
          this.waymo.emit(null);
        });
    };

    // ------------------------------------------------------------------ frame loop
    const env: TrafficEnv = {
      ego: { s: 0, v: 0, lane: EGO_LANE, len: EGO_LENGTH },
      lo: 0,
      hi: 0,
      desired: (s, dir) => {
        const sp = speedAt(s);
        return dir > 0 ? Math.max(sp.v, 1.2) : Math.max(sp.free * 0.9, 8);
      },
      hazards,
    };
    const p = new THREE.Vector3();
    const ahead = new THREE.Vector3();
    const eye = new THREE.Vector3();
    const look = new THREE.Vector3();
    const top = new THREE.Vector3();
    const chaseEye = new THREE.Vector3();
    let carYaw = 0;
    let camYaw = 0;
    let zoom = 0;
    let camInit = false;
    let lastState: unknown = null;
    let last = performance.now();
    let raf = 0;
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const dt = Math.min((now - last) / 1000, 0.1);
      last = now;
      const key = this.nodes().join(',');
      if (key && key !== nodesKey) {
        nodesKey = key;
        loadStreet(this.nodes());
      }
      if (path && P) {
        const st = this.service.state();
        if (st && st !== lastState) {
          const at = progress();
          if (at !== null) {
            lastState = st;
            clock.push(st.t_s, at, now / 1000);
          }
        }
        const tripDt = Math.min(clock.update(dt), 0.6);
        const replayS = Math.min(Math.max(clock.s, 0), P.length);
        if (egoS < 0 || Math.abs(egoS - replayS) > RESYNC_M) {
          egoS = replayS;
          egoV = Math.max(clock.tripSpeed, speedAt(replayS).v);
          hist.clear();
          plan = [];
          gen++;
        }
        const road = speedAt(egoS);
        const hold = speedToHold(road.v, road.free, replayS, egoS);
        const age = (now - planAt) / 1000;
        const target = age < PLAN_TTL_S ? (planSpeed(plan, age) ?? hold) : hold;
        // Safety envelope under the Waymo plan (which arrives ~0.35 s late): never close in on the car ahead in the lane.
        const lead = leadCar();
        let acc = Math.min(Math.max((target - egoV) / Math.max(tripDt, 1e-3), -8), 4);
        if (lead) acc = Math.max(Math.min(acc, idmAccel(egoV, target, lead.s - egoS - (lead.len + EGO_LENGTH) / 2, egoV - lead.v)), -9);
        egoV = Math.max(egoV + acc * tripDt, 0);
        egoS = Math.min(egoS + egoV * tripDt, P.length);
        const s = egoS;
        sampleT += tripDt;
        if (sampleT >= SAMPLE_S) {
          sampleT = Math.min(sampleT - SAMPLE_S, SAMPLE_S);
          sample();
        }
        decideT += tripDt;
        if (inFlight && now - inFlight > 4000) inFlight = 0;
        if (decideT >= DECIDE_EVERY_S && !inFlight && now > offlineUntil && hist.ready() && tripDt > 0) {
          decideT = 0;
          decide(now, hold, road.v);
        }
        placeIncidents();
        emitStreet(s);
        const c = Math.floor(s / BUILDING_CHUNK_M);
        loadChunk(c);
        loadChunk(c + 1);
        if (s - c * BUILDING_CHUNK_M > BUILDING_CHUNK_M * 0.5) loadChunk(c + 2);
        for (const k of [...chunks.keys()]) if (k < c - 1) dropChunk(k);
        buildChunks();

        // Traffic in trip time (the replay may run faster than real time), sub-stepped for stability.
        env.ego = { s, v: egoV, lane: EGO_LANE, len: EGO_LENGTH, pace: hold };
        env.lo = Math.max(s - WINDOW_BACK_M, 0);
        env.hi = Math.min(s + WINDOW_AHEAD_M, P.length);
        env.hazards = hazards;
        const n = Math.ceil(tripDt / MAX_SIM_DT);
        for (let i = 0; i < n; i++) sim.step(tripDt / n, env);
        const flash = Math.floor(now / 400) % 2 === 0;
        drawTraffic(flash);
        for (const ip of incidentProps) ((ip.beacon.material as THREE.MeshBasicMaterial).color as THREE.Color).setRGB(flash ? 2 : 0.15, flash ? 1.1 : 0.08, 0);

        // The ego sits in its lane on the smoothed street centre line; its yaw follows the lane's tangent.
        const h = pointAt(P, s, EGO_LAT, p);
        p.y = Y.road;
        if (!camInit) carYaw = camYaw = h;
        carYaw = angleTo(carYaw, h);
        carYaw += (h - carYaw) * Math.min(CAR_YAW_RATE * dt, 1);
        carRoot.position.copy(p);
        carRoot.rotation.y = carYaw;
        updateDrive(drive, curvatureAt(P, s), egoV, dt, dt, 3.0);
        if (rig) poseRig(rig, drive);
        else poseLowPolyWheels(low, drive);
        followWithSun(sun, p);

        // GTA-style chase camera: behind the car on a lazily turning yaw, looking at the road ahead.
        zoom += ((this.zoomOut() ? 1 : 0) - zoom) * Math.min(ZOOM_RATE * dt, 1);
        camYaw = angleTo(camYaw, carYaw);
        camYaw += (carYaw - camYaw) * Math.min(CAMERA_YAW_RATE * dt, 1);
        const back = CHASE_BACK + Math.min(egoV, 60) * 0.05 + zoom * 70;
        chaseEye.set(p.x - Math.cos(camYaw) * back, CHASE_UP + zoom * 60, p.z + Math.sin(camYaw) * back);
        pointAt(P, Math.min(s + CHASE_AHEAD + zoom * 90, P.length), EGO_LAT * 0.5, ahead);
        ahead.y = 1.3;
        const k = Math.min((now - started) / 1000 / INTRO_S, 1);
        const e = smooth(k);
        top.copy(overview.c).add(tmp.set(0, overview.r, overview.r * 0.6));
        eye.lerpVectors(top, chaseEye, e);
        look.lerpVectors(overview.c, ahead, e);
        camInit = true;
        camera.position.copy(eye);
        camera.lookAt(look);
        fog.near = FOG_NEAR + 6000 * (1 - e) + zoom * 250;
        fog.far = FOG_FAR + 150 + 30000 * (1 - e) + zoom * 700;
        const far = fog.far + 200;
        const near = e < 1 ? Math.max(0.5, (1 - e) * 20) : 0.5;
        if (Math.abs(camera.far - far) > 1 || camera.near !== near) {
          camera.far = far;
          camera.near = near;
          camera.updateProjectionMatrix();
        }
      }
      renderer.render(scene, camera);
    };
    raf = requestAnimationFrame(frame);

    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      resize.disconnect();
      clearStreet();
      clearIncidents();
      for (const f of fleets) for (const m of [f.paint, f.rest, f.lamps]) m.dispose();
      for (const d of disposables) d.dispose();
      scene.environment?.dispose();
      (scene.background as THREE.Texture | null)?.dispose();
      renderer.dispose();
    };
  }
}
