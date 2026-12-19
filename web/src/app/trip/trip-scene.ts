import { ChangeDetectionStrategy, Component, DestroyRef, ElementRef, afterNextRender, inject, input, output, signal, viewChild } from '@angular/core';
import * as THREE from 'three';

import { buildingMaterials } from '../sandbox/city3d/facades.js';
import { createLights, followWithSun } from '../scene/look/lights';
import { FOG_FAR, FOG_NEAR, applySky } from '../scene/look/sky';
import { createRoadMaterials } from '../scene/look/textures';
import { DriveState, EGO_LENGTH, WheelRig, loadCarModel, makeCar, poseLowPolyWheels, poseRig, rigUrus, updateDrive } from '../scene/look/vehicle-rig';
import { MODEL_URLS } from '../scene/vehicle-factory';
import { ChunkBuilder, ChunkMaterials, TreeSpot } from './scene-buildings';
import { FLY_NOSE_W, Seen, crossingHeights, groundMask, leftBranch, swingKeepOut, taperedSwing } from './scene-flyover';
import { TripClock } from './scene-motion';
import {
  carGeometry,
  concreteTexture,
  groundTexture,
  lampGeometry,
  messageSign,
  palmGeometry,
  postGeometry,
  cushionGeometry,
  pierCapGeometry,
  pierGeometry,
  rearLampGeometry,
  shrubGeometry,
  treeGeometry,
  truckGeometry,
  vergeTexture,
  warningSign,
  warningTriangle,
} from './scene-props';
import { PLAN_COLOR, PREDICTION_COLORS, Ribbon, fadingRibbons, labelSprite } from './scene-guides';
import { CORRIDOR, Corridor, EGO_LANE, GORE_MAX_M, GeoBuf, LANES, BRANCH_CLEAR_M, KeepOut, MED_C, Path, ROAD_L, ROAD_R, RailGap, Rails, STEP_M, Y, buildBranch, buildGore, overOtherCarriageway, buildRoad, junctionGap, rampGap, stripKeepOut, curvatureAt, fromRaw, pointAt, samplePath, strip, toRaw } from './scene-road';
import { IDM, LC_TIME, MERGE_TIME, RAMP_SHIFT_M, RampFlow, TrafficCar, TrafficEnv, TrafficSim, egoLanes, idmAccel } from './scene-traffic';
import { AGENT_RANGE_M, Decision, DecisionPlanPoint, Histories, Pose, SAMPLE_S, WaymoStatus, observation, planSpeed, speedToHold } from './scene-waymo';
import { TRAFFIC_COLORS } from './trip-geo';
import { BUILDING_CHUNK_M, CarState, Incident, JAM_RATIO, SLOW_RATIO, SceneAlt, StreetPath } from './trip.model';
import { TripService } from './trip.service';

/** How each incident kind is announced on the roadside message sign; unknown kinds show their name. */
const INCIDENT_TEXT: Record<string, string[]> = {
  congestion: ['CONGESTION'],
  slowdown: ['SUDDEN', 'SLOWDOWN'],
  accident: ['ACCIDENT'],
  roadworks: ['ROADWORK'],
  hazard: ['HAZARD'],
};
/** Plausible LA car colours (white, black, silver and grey dominate), linear RGB. */
const NPC_PAINT = [0xe9e9e6, 0xf2f1ec, 0x1b1c1f, 0x26282c, 0xa9adb1, 0xc4c7ca, 0x6c7176, 0x4a4f55, 0x1d3557, 0x2f5d8a, 0x8c1c13, 0xb02a24, 0x5b6b4e, 0xc9b99a, 0x7a2e3b, 0x3a4a5c];
const TRUCK_PAINT = [0xf4f4f2, 0xeeeeea, 0xd9dcdf, 0x1f4e8c, 0xb22f25, 0x2b6b3f];
/** Same-direction lanes, rightmost first (index 0 is the right lane). */
const OUR_LANES = LANES.map((l, i) => (l.dir > 0 ? i : -1)).filter((i) => i >= 0);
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
const RESYNC_M = 300;
const EGO_WIDTH = 2.0;
const KIND_WIDTH = [1.85, 2.0, 2.5];
/** The models weigh a lane change every LANE_EVAL_S (trip s); it needs this much faster a plan (m/s), and a pause between two. */
const LANE_EVAL_S = 1.2;
const LANE_GAIN = 0.7;
const KEEP_RIGHT = 0.4;
const LANE_PAUSE_S = 5;
/** How long the HUD keeps the last lane change's reason (trip s). */
const LANE_MSG_S = 10;
/** Where the route moves to another road with a real turn, the ego heads for that side's lane this far before it. */
const EXIT_PREP_M = 800;
/** Behind the replay by this much (m), the cars ahead of the ego keep the measured pace. */
const CATCH_UP_M = 30;
/** Traffic a real ramp carries at least / at most (veh/h): assumed when its sensors' difference does not show it. */
const RAMP_FLOOR_VPH = 150;
const RAMP_MAX_VPH = 1500;
/** The ego leaves the lane an on-ramp joins this far before it (m). */
const RAMP_YIELD_M = 300;
const EXIT_TURN_M = 18;
const EXIT_PAUSE_S = 2.5;
/** The route ribbon ahead of the ego (m) and the length of each alternative's branch road. */
const GUIDE_M = 600;
const GUIDE_STEP_M = 4;
const BRANCH_M = 1400;
/** Share of the buildings and trees drawn around an alternative branch (the trip road gets all of them). */
const ALT_DENSITY = 0.5;
/** Longest stretch of an alternative drawn off our road (one that has not joined again is drawn BRANCH_M). */
const MAX_BRANCH_M = 12000;
/** Links of an alternative taken after the fork (the map draws all of it). */
const MAX_BRANCH_EDGES = 40;
/** Our road's chunks hold every OSM footprint and street within this distance of it (BUILDING_RADIUS_M of the
 * server's streets.py), and its trees stand within ~95 m (placeTrees: up to 73 m right, 93 m left): a branch's
 * surroundings stay beyond. */
const OUR_RADIUS_M = 135;
const OUR_TREES_M = 95;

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
  /** Instanced trees of the built chunk (rebuilt when a drawn branch clears some). */
  trees: THREE.InstancedMesh[];
  /** Real ramps of this stretch (street m along the path). */
  ramps: { s: number; kind: 'on' | 'off'; side: 1 | -1 }[];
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
  /** Alternative routes of the last re-plan, drawn as branch roads at their forks. */
  readonly alternatives = input<SceneAlt[]>([]);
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

    // Ground: dry grass and dust, tiled every 40 m. Cut into 625 m squares: as two triangles 80 km wide, the depth
    // of the ground near the camera came out decimetres off after clipping (the road, 0.25 m above it, vanished
    // under it in places).
    const groundTex = keep(groundTexture(renderer));
    groundTex.wrapS = groundTex.wrapT = THREE.RepeatWrapping;
    groundTex.repeat.set(2000, 2000);
    const ground = new THREE.Mesh(keep(new THREE.PlaneGeometry(80000, 80000, 128, 128)), keep(new THREE.MeshStandardMaterial({ map: groundTex, roughness: 1 })));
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
    const roadGroup = new THREE.Group();
    street.add(roadGroup);
    const postGeo = keep(postGeometry());
    const cushionGeo = keep(cushionGeometry());
    const pierGeo = keep(pierGeometry());
    const pierCapGeo = keep(pierCapGeometry());
    // The freeway barriers and guard rail, opened where a ramp, a connected road or a drawn alternative joins or
    // leaves the route; rebuilt (only the segments whose openings changed) when one of those appears or goes.
    let rails: Rails | null = null;
    let railPosts: THREE.InstancedMesh | null = null;
    let railLamps: THREE.InstancedMesh | null = null;
    let altGaps: RailGap[] = [];
    // How far the other carriageway swings away from ours (m, negative = left) at each sample, around the drawn
    // left forks (it makes room for the branch to leave on the left and cross over it); null: nowhere.
    let swing: Float32Array | null = null;
    let swingNeed = new Map<number, number>();
    // The drawn branches with their verges: buildings and trees there are hidden (chunks built later skip them).
    let keepOuts: KeepOut[] = [];
    /** Buildings, streets and trees around the drawn branches (half the density of the trip road's). */
    let altBuilders: ChunkBuilder[] = [];
    /** Hides what stands on a branch just drawn, in every chunk already loaded. */
    const clearForBranch = (ko: KeepOut) => {
      keepOuts.push(ko);
      for (const c of chunks.values()) {
        if (!c.builder) continue;
        if (c.builder.clearOf(ko) && c.builder.done) {
          for (const t of c.trees) {
            c.group.remove(t);
            t.dispose();
          }
          c.trees = treeMeshes(c.builder.trees);
          c.group.add(...c.trees);
        }
      }
    };
    let railsDirty = false;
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
    const anchorRoute = (nodes: string[], sm: Path, given?: number[]) => {
      const net = this.service.network();
      const pos = new Map((net?.nodes ?? []).map((n) => [n.id, n]));
      const lens = new Map((net?.edges ?? []).map((e) => [e.id, e.length_km * 1000]));
      edgeIds = nodes.slice(1).map((b, i) => `${nodes[i]}>${b}`);
      edgeLenM = edgeIds.map((id) => lens.get(id) ?? 0);
      // The server knows where each sensor sits on the stitched path; otherwise search for the nearest sample.
      anchors = given && given.length === nodes.length ? given.map((a) => fromRaw(sm, a)) : [];
      if (anchors.length) anchors[anchors.length - 1] = sm.length;
      else anchors = [0];
      for (let k = anchors.length; k < nodes.length - 1; k++) {
        const from = Math.round(anchors[k - 1] / STEP_M);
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
      }
      if (anchors.length < nodes.length) anchors.push(sm.length);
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
    let flowOf = new Map<string, { vph: number; lanes: number; net: number }>();
    let speedSrc: unknown = null;
    const refreshEdges = () => {
      const st = this.service.state();
      if (st && speedSrc !== st.edges) {
        speedSrc = st.edges;
        speedOf = new Map(st.edges.map((e) => [e.id, { v: e.speed_kmh / 3.6, free: e.free_kmh / 3.6 }]));
        flowOf = new Map(st.edges.filter((e) => e.flow_vph && e.lanes).map((e) => [e.id, { vph: e.flow_vph!, lanes: e.lanes!, net: e.net_vph ?? 0 }]));
      }
    };
    /** Measured flow of the link at `dist` (PeMS: veh/h over all its real lanes); null when not known. */
    const flowAt = (dist: number) => {
      refreshEdges();
      return edgeIds.length ? (flowOf.get(edgeIds[edgeAt(dist)]) ?? null) : null;
    };
    /**
     * Mean front-to-front spacing (street m) of the cars in one lane at `dist`: the lane's density is
     * flow / (lanes x speed), measured flow over the measured speed (on the street's scale, as the speeds).
     */
    const headwayAt = (dist: number): number | null => {
      const f = flowAt(dist);
      if (!f || f.vph < 30) return null;
      return Math.min(Math.max((f.lanes * speedAt(dist).v * 3600) / f.vph, 7), 600);
    };
    /**
     * Ramps of the loaded stretches with how many cars use them (veh per trip second): the flow the link's
     * end sensor counts minus its start sensor (joining minus leaving), shared by its ramps of that kind, never
     * under RAMP_FLOOR_VPH (a ramp the two sensors' difference does not show still carries some traffic).
     */
    let rampsKey: unknown = null;
    let rampFlows: RampFlow[] = [];
    const rampsNow = (): RampFlow[] => {
      refreshEdges();
      if (rampsKey === speedSrc) return rampFlows;
      rampsKey = speedSrc;
      const all = [...chunks.values()].flatMap((c) => c.ramps);
      const edgeOf = all.map((r) => edgeAt(r.s));
      rampFlows = all.map((r, i) => {
        const f = flowOf.get(edgeIds[edgeOf[i]]);
        const same = all.filter((o, j) => o.kind === r.kind && edgeOf[j] === edgeOf[i]).length;
        const vph = f ? Math.max((r.kind === 'on' ? f.net : -f.net) / same, 0) : 0;
        return { ...r, rate: Math.min(Math.max(vph, RAMP_FLOOR_VPH), RAMP_MAX_VPH) / 3600 };
      });
      return rampFlows;
    };
    /** Measured speed (street m per trip second) at `dist`, and free-flow speed there. */
    const speedAt = (dist: number): { v: number; free: number } => {
      refreshEdges();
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
      if (c.builder?.gaps.length) railsDirty = true;
      c.builder?.dispose();
      disposeTree(c.group);
      street.remove(c.group);
      chunks.delete(k);
    };
    const clearRoad = () => {
      for (const o of [...roadGroup.children]) {
        disposeTree(o);
        roadGroup.remove(o);
      }
      rails = null;
      railPosts = null;
      railLamps = null;
    };
    const clearStreet = () => {
      for (const k of [...chunks.keys()]) dropChunk(k);
      clearRoad();
    };

    /**
     * The interchanges of the route: where the street name changes and the road really turns off (the centre line
     * 250 m on is EXIT_TURN_M+ to one side), the connector leaves from that side's lane, as on a real freeway.
     */
    let exits: { s: number; side: 'left' | 'right'; name: string }[] = [];
    const findExits = (sp: StreetPath) => {
      exits = [];
      if (!P) return;
      const c = new THREE.Vector3();
      const r = new THREE.Vector3();
      const far = new THREE.Vector3();
      let prev = '';
      for (const st of sp.streets) {
        const name = st.name || st.ref;
        const at = fromRaw(P, st.from_m);
        if (prev && name && name !== prev && at > 120 && at < P.length - 50) {
          pointAt(P, at - 60, 0, c);
          pointAt(P, at - 60, 10, r);
          r.sub(c).multiplyScalar(0.1);
          pointAt(P, Math.min(at + 250, P.length), 0, far);
          far.sub(c);
          const lat = far.x * r.x + far.z * r.z;
          if (Math.abs(lat) > EXIT_TURN_M) exits.push({ s: at, side: lat > 0 ? 'right' : 'left', name });
        }
        if (name) prev = name;
      }
      debug.exits = exits.length;
    };
    let streetName = '';
    const emitStreet = (s: number) => {
      if (!path?.streets.length || !P) return;
      const raw = toRaw(P, s);
      let name = '';
      for (const st of path.streets) {
        if (st.from_m > raw) break;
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

    /** Opens the barriers at the junctions known now (chunks built for the current path, drawn alternatives) and
     * swings the other carriageway away at the drawn left forks. */
    const rebuildRails = () => {
      railsDirty = false;
      if (!rails || !P) return;
      const gaps = [...altGaps];
      // Chunks kept across a reroute lie before the fork, where the new path has the same samples.
      for (const c of chunks.values()) {
        if (c.builder) gaps.push(...c.builder.gaps);
        for (const r of c.ramps) gaps.push(rampGap(P, r.s, r.kind, r.side));
      }
      if (!rails.update(gaps, swing ?? undefined) && railPosts) return;
      for (const m of [railPosts, railLamps]) {
        if (!m) continue;
        roadGroup.remove(m);
        m.dispose();
      }
      railPosts = fillInstances(postGeo, rails.posts);
      railLamps = fillInstances(lampGeos[1], rails.lamps);
      roadGroup.add(railPosts, railLamps);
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
          // A reroute that keeps the stretch the ego is on continues the drive: same traffic, same place, the
          // buildings already built before the fork stay; only the road beyond the fork changes.
          let common = 0;
          while (common < Math.min(nodes.length, nodesLoaded.length) && nodes[common] === nodesLoaded[common]) common++;
          const forkOld = P && common >= 2 ? anchors[common - 1] : -1;
          const continuous = placed && egoS >= 0 && forkOld > egoS + 20;
          const kOld = continuous ? edgeAt(egoS) : 0;
          const fracOld = continuous ? (egoS - anchors[kOld]) / Math.max(anchors[kOld + 1] - anchors[kOld], 1e-3) : 0;
          clearRoad();
          clearIncidents();
          clearAlts();
          if (continuous) {
            const forkRaw = P ? toRaw(P, forkOld) : forkOld;
            for (const [k, c] of [...chunks.entries()]) if (!c.builder || (k + 1) * BUILDING_CHUNK_M > forkRaw) dropChunk(k);
          } else {
            for (const k of [...chunks.keys()]) dropChunk(k);
          }
          path = p;
          P = samplePath(p);
          corridor = new Corridor(P);
          nodesLoaded = nodes;
          anchorRoute(nodes, P, p.anchors_m);
          findExits(p);
          const road = buildRoad(P, mats);
          roadGroup.add(road.group);
          rails = new Rails(P, mats);
          roadGroup.add(rails.group);
          rebuildRails();
          roadGroup.add(fillInstances(lampGeos[0], road.lamps.map((l) => l.m)));
          const box = new THREE.Box3();
          for (let i = 0; i < P.n; i += 20) box.expandByPoint(new THREE.Vector3(P.x[i], 0, P.z[i]));
          overview = { c: box.getCenter(new THREE.Vector3()), r: Math.max(box.getSize(new THREE.Vector3()).length() * 0.6, 400) };
          const st = this.service.state();
          const at = progress() ?? 0;
          clock.reset(st?.t_s ?? 0, at);
          debug.reloads++;
          if (continuous) {
            debug.continuous++;
            const sNew = anchors[kOld] + fracOld * (anchors[kOld + 1] - anchors[kOld]);
            const delta = sNew - egoS;
            const fork = anchors[common - 1];
            for (const c of sim.cars) c.s += delta;
            sim.cars.splice(0, sim.cars.length, ...sim.cars.filter((c) => c.s < fork));
            egoS = sNew;
          } else {
            sim.reset();
            egoS = -1;
            egoLane = egoFrom = EGO_LANE;
            egoChange = 1;
            laneChange = null;
          }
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
      if (chunks.has(c) || !P || !corridor || c < 0 || c * BUILDING_CHUNK_M > P.raw[P.n - 1]) return;
      const chunk: Chunk = { builder: null, group: new THREE.Group(), trees: [], ramps: [] };
      chunks.set(c, chunk);
      street.add(chunk.group);
      const token = loadToken;
      const sp = P;
      const cor = corridor;
      this.service
        .buildings(nodesLoaded, c)
        .then((data) => {
          if (disposed || token !== loadToken || chunks.get(c) !== chunk) return;
          chunk.builder = new ChunkBuilder(data, cor, sp, c, BUILDING_CHUNK_M, chunkMats, [...keepOuts]);
          chunk.ramps = (data.ramps ?? []).map((r) => ({ s: fromRaw(sp, r.s_m), kind: r.kind, side: r.side }));
          rampsKey = null;
          if (chunk.builder.gaps.length) railsDirty = true;
        })
        .catch(() => undefined); // keep the (empty) chunk so a failed look-up is not retried every frame
    };
    /** Builds one pending chunk a few milliseconds per frame (the nearest first). */
    const buildChunks = () => {
      const pending = [...chunks.entries()].filter(([, c]) => c.builder && !c.builder.done).sort((a, b) => a[0] - b[0]);
      const next = pending[0]?.[1];
      if (!next?.builder) {
        // The trip road's chunks are built: then the surroundings of the drawn branches, a few ms per frame.
        const alt = altBuilders.find((b) => !b.done);
        if (alt) {
          alt.step(3);
          if (alt.done) altGroup.add(alt.group, ...treeMeshes(alt.trees));
        }
        return;
      }
      next.builder.step(5);
      if (next.builder.done) {
        next.trees = treeMeshes(next.builder.trees);
        next.group.add(next.builder.group, ...next.trees);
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
        // The slowdown the sensors measure, painted on our carriageway: where the queue is and how long it is.
        const zone = new GeoBuf();
        const i0 = Math.max(Math.floor((at - HAZARD_BEFORE_M) / STEP_M), 0);
        const i1 = Math.min(Math.ceil((at + 30) / STEP_M), P.n - 1);
        if (i1 > i0) strip(zone, P, i0, i1, -7.2, 7.2, Y.mark + 0.02, () => true);
        const zoneGeo = zone.geometry();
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
        if (zoneGeo) group.add(Object.assign(new THREE.Mesh(zoneGeo, new THREE.MeshBasicMaterial({ color: '#ff2d2d', transparent: true, opacity: 0.18, depthWrite: false, toneMapped: false })), { renderOrder: 1 }));
        incidentGroup.add(group);
        incidentProps.push({ group, beacon: cms.beacon, at });
      }
    };

    /** Lateral offset of a car (m right of the path), easing across a lane change, and its yaw offset. */
    const laneOf = (c: TrafficCar): { lat: number; yawOff: number } => {
      const ln = LANES[c.lane];
      // Joining from an on-ramp / leaving by an off-ramp: it comes in from (or drifts out to) the ramp's side.
      if (c.merge < 1 || c.leave > 0) {
        const k = c.merge < 1 ? 1 - c.merge : c.leave;
        const dk = c.merge < 1 ? -1 / MERGE_TIME : 1 / MERGE_TIME;
        const shift = c.rampSide * RAMP_SHIFT_M;
        const latRate = shift * 6 * k * (1 - k) * dk;
        return { lat: ln.off + shift * smooth(k), yawOff: Math.max(Math.min(Math.atan(latRate / Math.max(c.v, 2)), 0.25), -0.25) };
      }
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
        let { lat, yawOff } = laneOf(c);
        if (swing && ln.dir < 0) {
          // The other carriageway swung away around a left fork: its cars follow it.
          const k = Math.min(Math.max(Math.round(c.s / STEP_M), 1), swing.length - 2);
          lat += swing[k];
          yawOff -= Math.atan((swing[k + 1] - swing[k - 1]) / (2 * STEP_M));
        }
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

    // ------------------------------------------------------------------ lines on the road (as in City)
    const glowMat = keep(new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, toneMapped: false, side: THREE.DoubleSide }));
    const planRibbon = new Ribbon(40, glowMat);
    const routeRibbon = new Ribbon(Math.ceil(GUIDE_M / GUIDE_STEP_M) + 2, glowMat);
    disposables.push(planRibbon, routeRibbon);
    const predMesh = new THREE.Mesh(new THREE.BufferGeometry(), glowMat);
    predMesh.frustumCulled = false;
    predMesh.renderOrder = 2;
    scene.add(planRibbon.mesh, routeRibbon.mesh, predMesh);
    const ringGeo = keep(new THREE.RingGeometry(2.2, 2.55, 32).rotateX(-Math.PI / 2));
    const ringMat = keep(new THREE.MeshBasicMaterial({ color: PREDICTION_COLORS['ml'], transparent: true, opacity: 0.75, depthWrite: false, toneMapped: false }));
    const rings = instanced(ringGeo, ringMat, 64, false);
    rings.receiveShadow = false;
    rings.renderOrder = 2;
    scene.add(rings);
    let predicted = new Set<number>();
    const planCol = new THREE.Color(PLAN_COLOR);
    const brakeCol = new THREE.Color('#ff8a3d');
    const statusCol = { free: new THREE.Color(TRAFFIC_COLORS.free), slow: new THREE.Color(TRAFFIC_COLORS.slow), jam: new THREE.Color(TRAFFIC_COLORS.jam) };
    /** The trajectory the models predicted for every car they were sent, fading over the 3 s horizon. */
    const drawPredictions = (d: Decision | null) => {
      predMesh.geometry.dispose();
      predicted = new Set();
      const lines: { pts: [number, number][]; color: THREE.Color }[] = [];
      for (const [id, pr] of Object.entries(d?.predictions ?? {})) {
        if (pr.points.length < 2) continue;
        predicted.add(Number(id));
        lines.push({ pts: pr.points.map(([x, y]) => [x, -y] as [number, number]), color: new THREE.Color(PREDICTION_COLORS[pr.source] ?? PREDICTION_COLORS['ml']) });
      }
      predMesh.geometry = fadingRibbons(lines, 0.3, Y.mark + 0.05);
    };
    /**
     * The ego's plan as City's cyan ribbon (glued to the car: as far as the plan drives in its 3 s, orange when it
     * brakes), then the route ahead coloured by the speed the sensors measure on it (green / amber / red).
     */
    const drawGuides = (s: number, now: number) => {
      const age = (now - planAt) / 1000;
      let planLen = 0;
      if (P && plan.length > 1 && age < PLAN_TTL_S + 1) {
        const k0 = Math.min(Math.floor(age / SAMPLE_S), plan.length - 1);
        const s0 = plan[k0].s;
        const n = plan.length - k0;
        planLen = Math.max(plan[plan.length - 1].s - s0, 0);
        const braking = plan[plan.length - 1].v < plan[k0].v - 1;
        planRibbon.update(n, Y.mark + 0.07, (i, o) => {
          const d = Math.max(plan[k0 + i].s - s0, 0) + 2.5;
          pointAt(P!, Math.min(s + d, P!.length), egoLat(d), wp);
          const c = braking && i > n / 2 ? brakeCol : planCol;
          o.x = wp.x;
          o.z = wp.z;
          o.hw = 0.75;
          o.r = c.r;
          o.g = c.g;
          o.b = c.b;
          o.a = 0.85;
        });
      } else planRibbon.clear();
      if (!P) return routeRibbon.clear();
      const from = planLen + 4;
      const n = Math.max(Math.min(Math.floor((Math.min(GUIDE_M, P.length - s) - from) / GUIDE_STEP_M), 200), 0);
      routeRibbon.update(n, Y.mark + 0.06, (i, o) => {
        const d = from + i * GUIDE_STEP_M;
        pointAt(P!, Math.min(s + d, P!.length), egoLat(d), wp);
        const sp = speedAt(s + d);
        const r = sp.free > 0 ? sp.v / sp.free : 1;
        const c = r < JAM_RATIO ? statusCol.jam : r < SLOW_RATIO ? statusCol.slow : statusCol.free;
        o.x = wp.x;
        o.z = wp.z;
        o.hw = 0.45;
        o.r = c.r;
        o.g = c.g;
        o.b = c.b;
        o.a = 0.55 * Math.min(1, (n - i) / 25) * Math.min(1, i / 3 + 0.3);
      });
    };
    const drawRings = () => {
      let n = 0;
      for (const c of sim.cars) {
        if (n >= 64 || !predicted.has(c.id)) continue;
        pointAt(P!, Math.min(Math.max(c.s, 0), P!.length), laneOf(c).lat, tmp);
        tmp.y = Y.mark + 0.04;
        rings.setMatrixAt(n++, m4.compose(tmp, q.identity(), scl.set(c.len / 4.6, 1, c.len / 4.6)));
      }
      rings.count = n;
      rings.instanceMatrix.needsUpdate = true;
    };

    // ------------------------------------------------------------------ alternatives at their forks
    // Each alternative the planner compared is drawn where it leaves the route: its real road (the same stitched
    // street geometry) for the first ~1.4 km, a ribbon in its colour, and a label with what it saves or costs.
    const altGroup = new THREE.Group();
    scene.add(altGroup);
    let altKey = '';
    let altToken = 0;
    const clearAlts = () => {
      if (altGaps.length || swing) railsDirty = true;
      altGaps = [];
      swing = null;
      swingNeed = new Map();
      keepOuts = [];
      altBuilders = [];
      altKey = '';
      altToken++;
      // The branches share the road's materials and the posts' and lamps' geometries: only what they own goes.
      altGroup.traverse((o) => {
        const m = o as THREE.Mesh;
        if (m.geometry && !m.geometry.userData['shared']) m.geometry.dispose();
        if ((m as unknown as THREE.InstancedMesh).isInstancedMesh) (m as unknown as THREE.InstancedMesh).dispose();
        const mat = m.material as THREE.Material | undefined;
        if (mat?.userData['alt']) {
          (mat as THREE.SpriteMaterial).map?.dispose();
          mat.dispose();
        }
      });
      altGroup.clear();
    };
    const placeAlts = () => {
      if (!P || !corridor) return;
      const alts = this.alternatives();
      const key = `${nodesLoaded.join(',')}|${JSON.stringify(alts)}`;
      if (key === altKey) return;
      clearAlts();
      altKey = key;
      const token = altToken;
      const cor = corridor;
      const mainP = P;
      const labelled = new Set<number>();
      // Our road's chunks draw every footprint and street within OUR_RADIUS_M of it (and trees within OUR_TREES_M)
      // when the ego gets there, so a branch's surroundings only add what lies farther away: nothing twice.
      const far = new Corridor(mainP, 150);
      const awayFromOurs = (ring: [number, number][], m: number) =>
        ring.every(([x, y]) => {
          const q = far.query(x * 1000, -y * 1000);
          return !q || q.d > m;
        });
      const nearOurs: KeepOut = {
        minX: -Infinity,
        maxX: Infinity,
        minZ: -Infinity,
        maxZ: Infinity,
        inside: (x, z) => {
          const q = far.query(x, z);
          return !!q && q.d < OUR_TREES_M;
        },
      };
      for (const alt of alts) {
        const k0 = edgeIds.indexOf(alt.edges[0]);
        if (k0 < 0) continue;
        let j = 0;
        while (j < alt.edges.length && edgeIds[k0 + j] === alt.edges[j]) j++;
        if (j >= alt.edges.length) continue;
        // The alternative as the map shows it, over MAX_BRANCH_EDGES links: it may leave our road, come back to it
        // (often on the next sensors of the same freeway) and leave again.
        const take = alt.edges.slice(Math.max(j - 1, 0), Math.max(j - 1, 0) + MAX_BRANCH_EDGES);
        const nodes = [take[0].split('>')[0], ...take.map((e) => e.split('>')[1])];
        this.service
          .streets(nodes)
          .then((sp) => {
            if (disposed || token !== altToken || P !== mainP) return;
            const B = samplePath(sp);
            const away = (i: number) => {
              const qq = cor.query(B.x[i], B.z[i]);
              return !qq || qq.d > 40 || qq.lat > CORRIDOR[1] + 3 || qq.lat < CORRIDOR[0] - 3;
            };
            // Every stretch where it is physically off our road: from where it leaves to where it is back for good
            // (25 samples in a row inside our corridor); `open` when it has not come back within what was taken.
            const stretches: { a: number; b: number; open: boolean }[] = [];
            let a = -1;
            let last = -1;
            for (let i = 0; i < B.n; i++) {
              if (away(i)) {
                if (a < 0) a = i;
                last = i;
              } else if (a >= 0 && i - last >= 25) {
                if (last - a >= 10) stretches.push({ a, b: last, open: false });
                a = -1;
              }
            }
            if (a >= 0 && last - a >= 10) stretches.push({ a, b: last, open: true });
            const bCor = new Corridor(B);
            stretches.forEach(({ a, b, open }, n) => {
              const start = Math.max(a - 30, 0);
              const end = Math.min(open ? a + Math.round(BRANCH_M / STEP_M) : b + 30, B.n - 1, start + Math.round(MAX_BRANCH_M / STEP_M));
              const joins = !open && b + 30 <= end;
              // Openings in our barriers where it leaves and where it joins again (right: guard rail; left: median
              // and far barrier).
              const leavePts: [number, number][] = [];
              for (let i = start; i <= end; i++) leavePts.push([B.x[i], B.z[i]]);
              const joinPts = joins ? [...leavePts].reverse() : [];
              const gaps = (joins ? [leavePts, joinPts] : [leavePts]).map((pts) => junctionGap(cor, mainP, pts, true));
              const sides: (1 | -1)[] = gaps.map((g) => g?.side ?? 1);
              // Left forks off the freeway (where it leaves, where it joins again): the other carriageway swings
              // away; the branch climbs in the widened median and crosses it on a bridge, or stays in the median
              // when it never gets far from our road.
              const seen: Seen[] = [];
              for (let i = start; i <= end; i++) {
                const q = far.query(B.x[i], B.z[i]);
                seen.push(q && q.d < 250 ? { i: q.i, lat: q.lat } : { i: -1, lat: 0 });
              }
              const lift = new Float32Array(B.n);
              const leftFwy = [false, false];
              const fly = [false, false];
              const noses = [-1, -1]; // our path's sample at each gore's nose
              gaps.forEach((g, k) => {
                if (!g || g.side !== -1 || !mainP.fwy[Math.round((g.from + g.to) / 2)]) return;
                leftFwy[k] = true;
                const order = k === 0 ? seen : [...seen].reverse();
                const f = leftBranch(order, mainP.n);
                f.h.forEach((v, j) => {
                  const i = k === 0 ? start + j : end - j;
                  lift[i] = Math.max(lift[i], v);
                });
                for (const [i, need] of f.need) swingNeed.set(i, Math.min(swingNeed.get(i) ?? 0, need));
                fly[k] = f.fly;
                noses[k] = f.nose >= 0 ? order[f.nose].i : -1;
              });
              if (leftFwy[0] || leftFwy[1]) {
                swing = taperedSwing(mainP.n, swingNeed, mainP.fwy);
                const ko = swingKeepOut(mainP, far, swing);
                if (ko) clearForBranch(ko);
                railsDirty = true;
              }
              // Wherever else it passes over a freeway carriageway (a road crossing ours at an interchange), it goes
              // over on a bridge; it stays on the ground where it is our own road and from each junction to its gore.
              const cosB = seen.map((sv, k) => (sv.i < 0 ? 0 : Math.abs(B.tx[start + k] * mainP.tx[sv.i] + B.tz[start + k] * mainP.tz[sv.i])));
              const ground = groundMask(seen, cosB, [gaps[0]?.side ?? 0, joins ? (gaps[1]?.side ?? 0) : 0], [fly[0] ? FLY_NOSE_W : GORE_MAX_M, fly[1] ? FLY_NOSE_W : GORE_MAX_M]);
              crossingHeights(seen, swing, ground, mainP.fwy).forEach((v, k) => (lift[start + k] = Math.max(lift[start + k], v)));
              // A left turn off a city street crosses its other carriageway at grade: drawn just above it.
              for (let i = start; i <= end; i++) {
                const sv = seen[i - start];
                if (lift[i] === 0 && sv.i >= 0 && !mainP.fwy[sv.i] && overOtherCarriageway(cor, B.x[i], B.z[i])) lift[i] = 0.07;
              }
              // Openings in our barriers where it leaves and where it joins again (right: guard rail; left: median,
              // and the far barrier unless the other carriageway swung away). Our median barrier closes again
              // after a left gore's nose: the branch runs beyond it.
              gaps.forEach((g, k) => {
                if (!g) return;
                const gap: RailGap = { ...g, median: g.side === -1, keepFar: leftFwy[k] };
                if (noses[k] >= 0 && k === 0) gap.to = Math.max(gap.from, Math.min(gap.to, noses[k] + 6));
                if (noses[k] >= 0 && k === 1) gap.from = Math.min(gap.to, Math.max(gap.from, noses[k] - 6));
                altGaps.push(gap);
                railsDirty = true;
              });
              // The branch as a freeway like ours; roadside things only off our road (with its swung carriageway);
              // bridge piers never on a carriageway.
              const sw = swing;
              const near = (x: number, z: number) => {
                const q = far.query(x, z);
                return q && q.d < 250 ? { lat: q.lat, s: sw ? sw[q.i] : 0 } : null;
              };
              const onMain = (x: number, z: number) => {
                const q = near(x, z);
                return !!q && q.lat > CORRIDOR[0] + q.s - 2 && q.lat < CORRIDOR[1] + 2;
              };
              const pierOk = (x: number, z: number) => {
                const q = near(x, z);
                return !q || !((q.lat > MED_C - 1.5 && q.lat < ROAD_R + 1.5) || (q.lat > ROAD_L + q.s - 1.5 && q.lat < MED_C + q.s + 1.5));
              };
              // Where it meets our lanes at a junction it grows out of our road's edge (1:7), so no square end of it
              // shows beside our road.
              const edgeL = new Float32Array(B.n).fill(-8.5);
              const edgeR = new Float32Array(B.n).fill(8.5);
              gaps.forEach((g, k) => {
                const first = seen[k === 0 ? 0 : end - start];
                if (!g || first.i < 0) return;
                // Our edge (m right of the branch's centre line) at its drawn end; from there the far edge opens.
                const e0 = g.side < 0 ? Math.min(MED_C - first.lat, 6.5) : Math.max(ROAD_R - first.lat, -6.5);
                for (let j = 0; j <= end - start; j++) {
                  const i = k === 0 ? start + j : end - j;
                  const grow = j * STEP_M * 0.15;
                  if (g.side < 0 ? e0 - grow <= -8.5 : e0 + grow >= 8.5) break;
                  if (g.side < 0) edgeL[i] = Math.max(edgeL[i], e0 - grow);
                  else edgeR[i] = Math.min(edgeR[i], e0 + grow);
                }
              });
              const branch = buildBranch(B, start, end, mats, (x, z) => !onMain(x, z), (i) => lift[i], pierOk, (i) => [edgeL[i], edgeR[i]]);
              altGroup.add(branch.group);
              if (branch.posts.length) altGroup.add(fillInstances(postGeo, branch.posts));
              if (branch.lamps.length) altGroup.add(fillInstances(lampGeos[0], branch.lamps));
              if (branch.piers.length) altGroup.add(fillInstances(pierGeo, branch.piers), fillInstances(pierCapGeo, branch.caps));
              // The gores: hatched where it splits off (with a crash cushion at the nose) and where it joins again
              // (a left flyover's gore ends where it starts to climb).
              const split = buildGore(mainP, cor, B, start, end, sides[0], mats, fly[0] ? FLY_NOSE_W : undefined);
              altGroup.add(split.group);
              if (split.cushion) altGroup.add(fillInstances(cushionGeo, [split.cushion]));
              if (joins) altGroup.add(buildGore(mainP, cor, B, end, start, sides[1], mats, fly[1] ? FLY_NOSE_W : undefined).group);
              // Buildings and trees on it go (where it is still on our road nothing stands anyway).
              const clearFrom = Math.max(a - 5, start);
              const clearTo = open ? end : Math.min(b + 5, end);
              if (clearTo > clearFrom) clearForBranch(stripKeepOut(B, clearFrom, clearTo, BRANCH_CLEAR_M));
              // Its real surroundings (OSM), thinner than along the trip road: one chunk at a time.
              const queue: number[] = [];
              for (let c = Math.floor(B.raw[clearFrom] / BUILDING_CHUNK_M); c <= Math.floor(B.raw[clearTo] / BUILDING_CHUNK_M); c++) queue.push(c);
              const fetchNext = () => {
                const c = queue.shift();
                if (c === undefined || disposed || token !== altToken || P !== mainP) return;
                this.service
                  .buildings(nodes, c)
                  .then((data) => {
                    if (disposed || token !== altToken || P !== mainP) return;
                    altBuilders.push(
                      new ChunkBuilder({ buildings: data.buildings, roads: data.roads }, bCor, B, c, BUILDING_CHUNK_M, chunkMats, [nearOurs], {
                        density: ALT_DENSITY,
                        range: [clearFrom, clearTo],
                        skipBuilding: (bd) => !awayFromOurs(bd.ring, OUR_RADIUS_M),
                        skipRoad: (r) => !awayFromOurs(r.ring, OUR_RADIUS_M),
                      }),
                    );
                  })
                  .catch(() => undefined) // a branch without surroundings is still drawn
                  .finally(fetchNext);
              };
              fetchNext();
              // The ribbon in the alternative's colour; it fades out where the branch ends without joining.
              const glow = new GeoBuf();
              const c = new THREE.Color(alt.color);
              for (let i = start; i <= end; i++) {
                const nx = -B.tz[i];
                const nz = B.tx[i];
                const al = 0.85 * (joins ? 1 : Math.min(1, (end - i) / 60));
                // On the branch's centre line, or within its visible surface where it grows out of our road.
                const mid = Math.min(Math.max(0, edgeL[i] + 1.8), edgeR[i] - 1.8);
                glow.vert(B.x[i] + nx * (mid - 1.1), Y.mark + 0.05 + lift[i], B.z[i] + nz * (mid - 1.1), 0, 0);
                glow.vert(B.x[i] + nx * (mid + 1.1), Y.mark + 0.05 + lift[i], B.z[i] + nz * (mid + 1.1), 0, 0);
                glow.col.push(c.r, c.g, c.b, al, c.r, c.g, c.b, al);
              }
              for (let i = 0; i < end - start; i++) glow.idx.push(2 * i, 2 * i + 1, 2 * i + 3, 2 * i, 2 * i + 3, 2 * i + 2);
              const glowGeo = glow.geometry();
              if (glowGeo) {
                glowGeo.setAttribute('color', new THREE.Float32BufferAttribute(glow.col, 4));
                const gm = glowMat.clone();
                gm.userData['alt'] = true;
                altGroup.add(Object.assign(new THREE.Mesh(glowGeo, gm), { renderOrder: 2 }));
              }
              // Labels where it first leaves: what the alternative saves or costs, and our route.
              if (n > 0) return;
              const label = labelSprite(alt.title, alt.sub, alt.color);
              label.material.userData['alt'] = true;
              pointAt(B, Math.min((a + 35) * STEP_M, B.length), 0, label.position);
              label.position.y = 9 + lift[Math.min(a + 35, B.n - 1)];
              altGroup.add(label);
              const forkAt = cor.query(B.x[a], B.z[a])?.i ?? 0;
              const fk = Math.round((forkAt * STEP_M) / 50);
              if (!labelled.has(fk)) {
                labelled.add(fk);
                const mine = labelSprite('Your route', streetName || 'stay on this road', '#ff3d81');
                mine.material.userData['alt'] = true;
                pointAt(mainP, Math.min(forkAt * STEP_M + 70, mainP.length), LANES[OUR_LANES[1]].off, mine.position);
                mine.position.y = 9;
                altGroup.add(mine);
              }
            });
          })
          .catch(() => undefined);
      }
    };

    // ------------------------------------------------------------------ Waymo driving
    // The ego's own position along the street: it follows the speed plan of the Waymo models (/decide, as in City),
    // whose speed to hold is the measured road speed plus what keeps it with the real replay's position. The same
    // models choose its lane: every LANE_EVAL_S the ego's plan is also made along each neighbouring lane, and it
    // moves over when a lane's plan is clearly faster and the gaps there are safe.
    const hist = new Histories();
    const sizes = new Map<number, { len: number; width: number }>();
    const wp = new THREE.Vector3();
    let egoS = -1;
    let egoV = 0;
    let egoLane = EGO_LANE;
    let egoFrom = EGO_LANE;
    let egoChange = 1;
    let lastChangeT = -1e9;
    let tripT = 0;
    let laneEvalT = 0;
    let laneChange: WaymoStatus['laneChange'] = null;
    let signalLane: number | null = null;
    let sampleT = 0;
    let decideT = 0;
    let inFlight = 0;
    let gen = 0;
    let plan: DecisionPlanPoint[] = [];
    let planAt = -1e9;
    let offlineUntil = 0;
    let lastDecision: Decision | null = null;
    const debug = { overlaps: 0, laneChanges: 0, decisions: 0, decideMs: 0, egoS: 0, reloads: 0, continuous: 0, exits: 0, exitIn: -1, lanePlans: [] as number[], replayS: 0, resyncs: 0, roadV: 0, holdV: 0, flowV: 0, egoV: 0, lead: -1, plan: '', replayV: 0, rate: 0 };
    (globalThis as Record<string, unknown>)['__tripDebug'] = debug;
    const blend = (from: number, to: number, k: number) => LANES[from].off + (LANES[to].off - LANES[from].off) * smooth(Math.min(Math.max(k, 0), 1));
    /** The ego's lateral offset now, and `d` m further on (where a lane change in progress will have got to). */
    const egoLat = (d = 0) => (egoChange >= 1 ? LANES[egoLane].off : blend(egoFrom, egoLane, egoChange + d / Math.max(egoV, 3) / LC_TIME));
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
      hist.push(pose(egoS, egoLat(), egoV, false), cars);
    };
    const inLane = (c: TrafficCar, l: number) => c.lane === l || (c.change < 1 && c.from === l);
    const leadCar = (): TrafficCar | null => {
      let lead: TrafficCar | null = null;
      const mine = egoChange < 1 ? [egoLane, egoFrom] : [egoLane];
      for (const c of sim.cars) {
        if (!mine.some((l) => inLane(c, l)) || LANES[c.lane].dir < 0 || c.s <= egoS) continue;
        if (!lead || c.s < lead.s) lead = c;
      }
      return lead;
    };
    const leadGap = (): number | null => {
      const c = leadCar();
      const gap = c ? c.s - egoS - (c.len + EGO_LENGTH) / 2 : Infinity;
      return gap < 150 ? Math.max(Math.round(gap), 0) : null;
    };
    /**
     * The path the models plan along: the ego's own (easing across a lane change in progress), or lane `l` beside it,
     * as if the ego were there (the same speed planner, the same predictions: only the cars in that lane differ).
     */
    const lanePath = (l: number | null): [number, number][] => {
      const ahead = Math.max(90, egoV * 5 + 40);
      const out: [number, number][] = [];
      const lat0 = egoLat();
      const run = Math.max(egoV * LC_TIME * 1.5, 45);
      for (let d = 0; d <= ahead; d += 2) {
        const lat = l === null ? egoLat(d) : lat0 + (LANES[l].off - lat0) * smooth(Math.min(d / run, 1));
        pointAt(P!, Math.min(egoS + d, P!.length), lat, wp);
        out.push([wp.x, -wp.z]);
      }
      return out;
    };
    const laneNumber = () => OUR_LANES.length - OUR_LANES.indexOf(egoLane);
    /** Measured flow where the ego is, its density per lane and the next ramp (for the HUD). */
    const trafficNow = (): WaymoStatus['traffic'] => {
      const f = flowAt(egoS);
      if (!f) return null;
      const h = headwayAt(egoS);
      const next = rampFlows.find((r) => r.s > egoS && r.s - egoS < 1000);
      const span = Math.max(env.hi - env.lo, 1);
      const sameDir = sim.cars.filter((c) => LANES[c.lane].dir > 0 && c.s >= env.lo && c.s <= env.hi).length;
      return {
        vph: Math.round(f.vph / 10) * 10,
        lanes: f.lanes,
        perKm: h ? Math.round(1000 / h) : 0,
        shown: Math.round((sameDir * 1000) / span / OUR_LANES.length),
        ramp: next ? `${next.kind === 'on' ? 'on-ramp' : 'off-ramp'} in ${Math.round((next.s - egoS) / 10) * 10} m` : null,
      };
    };
    const status = (d: Decision, roadV: number): WaymoStatus => {
      const v = planSpeed(plan, 0) ?? egoV;
      return {
        planKmh: Math.round(Math.max(...plan.map((p) => p.v).slice(0, 11)) * 3.6),
        roadKmh: Math.round(roadV * 3.6),
        mlAgents: d.ml_agents,
        egoKmh: Math.round(egoV * 3.6),
        gapM: leadGap(),
        braking: plan.length > 1 && plan[Math.min(10, plan.length - 1)].v < v - 0.5,
        ms: Math.round(Object.values(d.timing_ms).reduce((a, b) => a + b, 0)),
        lane: laneNumber(),
        lanes: OUR_LANES.length,
        laneChange,
        traffic: trafficNow(),
      };
    };
    const decide = (now: number, hold: number, roadV: number, side: number[], behind: number) => {
      const obs = observation(hist, sizes, { len: EGO_LENGTH, width: EGO_WIDTH }, lanePath(null), hold);
      // The lanes beside the ego go in the same request: the server plans along each with the same predictions.
      const asked = side.length ? { ...obs, alt_paths: side.map((l) => lanePath(l)) } : obs;
      const mine = gen;
      inFlight = now;
      this.service
        .decide(asked)
        .then((d) => {
          inFlight = 0;
          if (mine !== gen || disposed) return;
          plan = d.plan;
          planAt = now;
          lastDecision = d;
          debug.decisions++;
          debug.decideMs = Math.round(Object.values(d.timing_ms).reduce((a, b) => a + b, 0));
          debug.plan = `${d.feasible ? 'ok' : 'INF'} md=${d.min_distance} v=${d.plan.slice(0, 31).filter((_, i) => i % 10 === 0).map((p) => p.v.toFixed(1)).join(',')} hold=${hold.toFixed(1)} lat=${egoLat().toFixed(1)} l=${egoLane}`;
          drawPredictions(d);
          if (side.length && d.alternatives?.length === side.length) chooseLane(d, side, behind);
          this.waymo.emit(status(d, roadV));
        })
        .catch(() => {
          inFlight = 0;
          offlineUntil = now + 3000;
          plan = [];
          lastDecision = null;
          drawPredictions(null);
          this.waymo.emit(null);
        });
    };
    /** Mean speed of a plan over its 3 s (m/s); an infeasible plan or one passing too close to a car scores nothing. */
    const planScore = (p: { feasible: boolean; mean_v: number; min_distance: number | null }): number =>
      !p.feasible || (p.min_distance !== null && p.min_distance < 2) ? -Infinity : p.mean_v;
    /** Room for the ego in lane `l` beside it: a gap ahead and behind, and the car behind would not have to brake hard. */
    const laneSafe = (l: number): { ok: boolean; lead: TrafficCar | null } => {
      const { lead, follow } = sim.neighbours(l, egoS);
      const ahead = lead ? lead.s - egoS - (lead.len + EGO_LENGTH) / 2 : Infinity;
      const behind = follow ? egoS - follow.s - (follow.len + EGO_LENGTH) / 2 : Infinity;
      if (ahead < IDM.s0 + 3 + egoV * 0.3 || behind < IDM.s0 + 2 + (follow?.v ?? 0) * 0.3) return { ok: false, lead };
      if (follow && idmAccel(follow.v, follow.v, behind, follow.v - egoV) < -4) return { ok: false, lead };
      return { ok: true, lead };
    };
    /** The lanes beside the ego for the next decision, when it may change lanes. */
    const sideLanes = (): number[] => {
      if (egoChange < 1 || egoV < 3 || tripT - lastChangeT < LANE_PAUSE_S || tripT - laneEvalT < LANE_EVAL_S) return [];
      laneEvalT = tripT;
      const i = OUR_LANES.indexOf(egoLane);
      return [OUR_LANES[i - 1], OUR_LANES[i + 1]].filter((l): l is number => l !== undefined);
    };
    const startChange = (l: number, why: string) => {
      laneChange = { dir: LANES[l].off > LANES[egoLane].off ? 'right' : 'left', why };
      egoFrom = egoLane;
      egoLane = l;
      egoChange = 0;
      lastChangeT = tripT;
      debug.laneChanges++;
    };
    /** The interchange ahead the ego must get ready for, and the lane the connector leaves from. */
    const routeLane = (): { exit: (typeof exits)[number]; target: number } | null => {
      const exit = exits.find((e) => e.s > egoS - 20 && e.s - egoS <= EXIT_PREP_M);
      if (!exit) return null;
      return { exit, target: exit.side === 'right' ? OUR_LANES[0] : OUR_LANES[OUR_LANES.length - 1] };
    };
    /** Following the route: one lane at a time towards the interchange's side, when the gap there is safe. */
    const steerToRoute = () => {
      const r = routeLane();
      debug.exitIn = r ? Math.round(r.exit.s - egoS) : -1;
      signalLane = null;
      if (!r || egoLane === r.target || egoChange < 1) return;
      const i = OUR_LANES.indexOf(egoLane);
      const next = OUR_LANES[i + (OUR_LANES.indexOf(r.target) > i ? 1 : -1)];
      // Indicate first: the car behind in that lane lets the ego in.
      signalLane = next;
      if (egoV < 1 || tripT - lastChangeT < EXIT_PAUSE_S || !laneSafe(next).ok) return;
      signalLane = null;
      startChange(next, `route: ${r.exit.name} in ${Math.max(Math.round((r.exit.s - egoS) / 10) * 10, 0)} m, leaves from the ${r.exit.side} lane`);
    };
    /** The on-ramp ahead joining the ego's carriageway within RAMP_YIELD_M, and the lane its traffic joins. */
    const rampAhead = (): { r: RampFlow; lane: number } | null => {
      const r = rampFlows.find((o) => o.kind === 'on' && o.s - egoS > 30 && o.s - egoS < RAMP_YIELD_M);
      return r ? { r, lane: sim.edgeLane(r.side) } : null;
    };
    /** Moving over, when safe, from the lane an on-ramp's traffic is about to join (as drivers are taught to). */
    const yieldToRamp = () => {
      const a = rampAhead();
      if (!a || egoLane !== a.lane || egoChange < 1 || egoV < 3 || tripT - lastChangeT < LANE_PAUSE_S) return;
      const r = routeLane();
      if (r && r.target === egoLane) return; // its own exit is on that side: it stays
      const i = OUR_LANES.indexOf(egoLane);
      const next = OUR_LANES[i + (a.r.side > 0 ? 1 : -1)];
      if (next === undefined || !laneSafe(next).ok) return;
      startChange(next, `on-ramp in ${Math.round((a.r.s - egoS) / 10) * 10} m: ~${Math.round(a.r.rate * 3600 / 10) * 10} veh/h joining (PeMS flow), making room`);
    };
    const chooseLane = (d: Decision, side: number[], behind: number) => {
      if (egoChange < 1 || tripT - lastChangeT < LANE_PAUSE_S) return;
      // Behind the replay (stuck in a slow lane): a smaller edge is enough to pass.
      const need = behind > 25 ? LANE_GAIN / 2 : LANE_GAIN;
      const r = routeLane();
      const cur = planScore({ feasible: d.feasible, mean_v: d.plan.reduce((a, p) => a + p.v, 0) / Math.max(d.plan.length, 1), min_distance: d.min_distance });
      let best = -1;
      let bestGain = -Infinity;
      let bestScore = 0;
      let bestRight = false;
      d.alternatives!.forEach((alt, k) => {
        const l = side[k];
        const right = LANES[l].off > LANES[egoLane].off;
        // The gap beside the ego is laneSafe's job; the plan says how fast that lane lets it go once there.
        const sc = alt.mean_v;
        const gain = sc - cur;
        debug.lanePlans = [Math.round(cur * 10) / 10, ...d.alternatives!.map((a) => Math.round(a.mean_v * 10) / 10)];
        // Not into the lane an on-ramp just ahead is feeding.
        if (l === rampAhead()?.lane) return;
        // Near an interchange only moves towards its side are worth it.
        if (r && Math.abs(OUR_LANES.indexOf(l) - OUR_LANES.indexOf(r.target)) > Math.abs(OUR_LANES.indexOf(egoLane) - OUR_LANES.indexOf(r.target))) return;
        // Faster by LANE_GAIN to move left; back to the right when that lane flows (almost) as fast.
        if (!(gain >= (right ? 0 : need)) || gain + (right ? KEEP_RIGHT : 0) <= bestGain || !laneSafe(l).ok) return;
        best = l;
        bestGain = gain + (right ? KEEP_RIGHT : 0);
        bestScore = sc;
        bestRight = right;
      });
      if (best < 0) return;
      const lead = leadCar();
      const gap = lead ? lead.s - egoS - (lead.len + EGO_LENGTH) / 2 : Infinity;
      const slow = gap < 80 ? ` · slower car ${Math.max(Math.round(gap), 0)} m ahead` : '';
      const why =
        !bestRight || bestScore > cur + 0.5 || !Number.isFinite(cur)
          ? `Waymo plan ${Math.round(bestScore * 3.6)} km/h there vs ${Number.isFinite(cur) ? Math.round(cur * 3.6) : 0} km/h here${slow}`
          : `keep right: that lane flows as fast (${Math.round(bestScore * 3.6)} km/h)`;
      startChange(best, why);
    };

    /** Heading offset while changing lanes (the car points slightly towards the lane it moves to). */
    const laneYaw = () => {
      if (egoChange >= 1) return 0;
      const k = Math.min(Math.max(egoChange, 0), 1);
      const dLat = (LANES[egoLane].off - LANES[egoFrom].off) * 6 * k * (1 - k);
      return Math.atan2(dLat, Math.max(egoV, 3) * LC_TIME);
    };
    /** A same-direction car drawn on top of the ego (should never happen; counted for the tests). */
    let overlapping = new Set<number>();
    const countOverlaps = (s: number) => {
      const lat = egoLat();
      const now = new Set<number>();
      for (const c of sim.cars) {
        if (LANES[c.lane].dir < 0) continue;
        const w = KIND_WIDTH[Math.min(c.kind, 2)];
        if (Math.abs(c.s - s) < (c.len + EGO_LENGTH) / 2 - 0.2 && Math.abs(laneOf(c).lat - lat) < (w + EGO_WIDTH) / 2 - 0.1) now.add(c.id);
      }
      for (const id of now) if (!overlapping.has(id)) debug.overlaps++;
      overlapping = now;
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
      headway: headwayAt,
      ramps: [],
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
        debug.replayS = Math.round(replayS);
        debug.replayV = Math.round(clock.tripSpeed * 10) / 10;
        debug.rate = Math.round(clock.rate * 100) / 100;
        if (egoS < 0 || Math.abs(egoS - replayS) > RESYNC_M) {
          if (egoS >= 0) debug.resyncs++;
          egoS = replayS;
          egoV = Math.max(clock.tripSpeed, speedAt(replayS).v);
          egoChange = 1;
          egoFrom = egoLane;
          hist.clear();
          plan = [];
          drawPredictions(null);
          gen++;
          sim.clearAround({ s: egoS, v: egoV, lane: egoLane, len: EGO_LENGTH });
        }
        const road = speedAt(egoS);
        const hold = speedToHold(road.v, road.free, replayS, egoS);
        debug.roadV = Math.round(road.v * 10) / 10;
        debug.holdV = Math.round(hold * 10) / 10;
        {
          const near = sim.cars.filter((c) => LANES[c.lane].dir > 0 && Math.abs(c.s - egoS) < 200);
          debug.flowV = Math.round((near.reduce((a, c) => a + c.v, 0) / Math.max(near.length, 1)) * 10) / 10;
        }
        const age = (now - planAt) / 1000;
        // An infeasible plan (a car predicted too close, often one behind or merging) would stop the car on the freeway and
        // keep it stopped; it falls back to the measured pace, still under the safety envelope below.
        const target = age < PLAN_TTL_S && lastDecision?.feasible !== false ? (planSpeed(plan, age) ?? hold) : hold;
        // Safety envelope under the Waymo plan (which arrives ~0.35 s late): never close in on the car ahead in the lane.
        const lead = leadCar();
        let acc = Math.min(Math.max((target - egoV) / Math.max(tripDt, 1e-3), -8), 4);
        if (lead) acc = Math.max(Math.min(acc, idmAccel(egoV, Math.max(target, hold), lead.s - egoS - (lead.len + EGO_LENGTH) / 2, egoV - lead.v)), -9);
        egoV = Math.max(egoV + acc * tripDt, 0);
        egoS = Math.min(egoS + egoV * tripDt, P.length);
        if (egoChange < 1) egoChange = Math.min(egoChange + tripDt / LC_TIME, 1);
        if (laneChange && egoChange >= 1 && tripT - lastChangeT > LANE_MSG_S) laneChange = null;
        tripT += tripDt;
        const s = egoS;
        debug.egoS = Math.round(s);
        debug.egoV = Math.round(egoV * 10) / 10;
        debug.lead = lead ? Math.round(lead.s - egoS) : -1;
        sampleT += tripDt;
        if (sampleT >= SAMPLE_S) {
          sampleT = Math.min(sampleT - SAMPLE_S, SAMPLE_S);
          sample();
        }
        decideT += tripDt;
        if (inFlight && now - inFlight > 4000) inFlight = 0;
        if (decideT >= DECIDE_EVERY_S && !inFlight && now > offlineUntil && hist.ready() && tripDt > 0) {
          decideT = 0;
          decide(now, hold, road.v, sideLanes(), replayS - egoS);
        }
        steerToRoute();
        yieldToRamp();
        placeIncidents();
        emitStreet(s);
        // Building chunks are cut along the server's street, whose distances differ from the path's at rounded corners.
        const sRaw = toRaw(P, s);
        const c = Math.floor(sRaw / BUILDING_CHUNK_M);
        loadChunk(c);
        loadChunk(c + 1);
        if (sRaw - c * BUILDING_CHUNK_M > BUILDING_CHUNK_M * 0.5) loadChunk(c + 2);
        for (const k of [...chunks.keys()]) if (k < c - 1) dropChunk(k);
        buildChunks();

        // Traffic in trip time (the replay may run faster than real time), sub-stepped for stability.
        env.ego = { s, v: egoV, lane: egoLane, from: egoFrom, change: egoChange, len: EGO_LENGTH, pace: hold, signal: signalLane, catchUp: replayS - s > CATCH_UP_M };
        env.lo = Math.max(s - WINDOW_BACK_M, 0);
        env.hi = Math.min(s + WINDOW_AHEAD_M, P.length);
        env.hazards = hazards;
        env.ramps = rampsNow();
        const n = Math.ceil(tripDt / MAX_SIM_DT);
        for (let i = 0; i < n; i++) sim.step(tripDt / n, env);
        const flash = Math.floor(now / 400) % 2 === 0;
        drawTraffic(flash);
        countOverlaps(s);
        drawGuides(s, now);
        drawRings();
        placeAlts();
        if (railsDirty) rebuildRails();
        for (const ip of incidentProps) ((ip.beacon.material as THREE.MeshBasicMaterial).color as THREE.Color).setRGB(flash ? 2 : 0.15, flash ? 1.1 : 0.08, 0);

        // The ego sits in its lane on the smoothed street centre line; its yaw follows the lane's tangent.
        const lat = egoLat();
        const h = pointAt(P, s, lat, p) - laneYaw();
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
        pointAt(P, Math.min(s + CHASE_AHEAD + zoom * 90, P.length), lat * 0.5, ahead);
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
      clearAlts();
      predMesh.geometry.dispose();
      for (const f of fleets) for (const m of [f.paint, f.rest, f.lamps]) m.dispose();
      for (const d of disposables) d.dispose();
      scene.environment?.dispose();
      (scene.background as THREE.Texture | null)?.dispose();
      renderer.dispose();
    };
  }
}
