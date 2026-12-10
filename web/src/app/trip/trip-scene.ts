import { ChangeDetectionStrategy, Component, DestroyRef, ElementRef, afterNextRender, inject, input, signal, viewChild } from '@angular/core';
import * as THREE from 'three';

import { EGO_LENGTH, NPC_LENGTH, NPC_WIDTH, loadCarModel, makeCar } from '../scene/look/vehicle-rig';
import { MODEL_URLS } from '../scene/vehicle-factory';
import { BUILDING_CHUNK_M, Building, CarState, Incident, IncidentKind, SideRoad, StreetPath } from './trip.model';
import { TripService } from './trip.service';

const SKY = 0xf2b894;
const INCIDENT_COLOR: Record<IncidentKind, number> = { accident: 0xff3b4e, roadworks: 0xffb020, congestion: 0xffd23f };
const ROAD_W = 14;
const LANE_W = ROAD_W / 4;
/** Lane centres across the road, + is right of the travel direction. Lane 0 is the ego's. */
const LANES = [
  { off: LANE_W * 1.5, dir: 1 as const },
  { off: LANE_W * 0.5, dir: 1 as const },
  { off: -LANE_W * 0.5, dir: -1 as const },
  { off: -LANE_W * 1.5, dir: -1 as const },
];
const EGO_LANE = 0;
const WINDOW_BACK_M = 120;
const WINDOW_AHEAD_M = 420;
const NPC_GAP_S = 2.2;
const NPC_MIN_GAP_M = 10;
const NPC_BUMPER_M = 7;
const SIDEWALK_W = 2.6;
const CHASE_BACK = 9;
const CHASE_UP = 3.4;
const CHASE_AHEAD = 30;
const NPC_URL = MODEL_URLS.vehicle;
const INTRO_S = 5;
const STEP_M = 2;
const DEFAULT_BUILDING_M = 9;
const CATCH_UP_PER_S = 1.2;
const WALLS = [0xd8cbb8, 0xc9b79c, 0xb9aea1, 0xe0d4c0, 0xa89c92, 0xcfc2ae];

interface Npc {
  obj: THREE.Object3D;
  s: number;
  lane: number;
}

interface Samples {
  x: Float32Array;
  z: Float32Array;
  n: number;
}

/** The path resampled every STEP_M metres, in scene coordinates (x east, z south). */
function resample(path: StreetPath): Samples {
  const n = Math.max(2, Math.floor(path.length_m / STEP_M) + 1);
  const x = new Float32Array(n);
  const z = new Float32Array(n);
  let j = 0;
  for (let i = 0; i < n; i++) {
    const s = Math.min(i * STEP_M, path.length_m);
    while (j < path.cum_m.length - 2 && path.cum_m[j + 1] < s) j++;
    const span = path.cum_m[j + 1] - path.cum_m[j] || 1;
    const t = Math.min(Math.max((s - path.cum_m[j]) / span, 0), 1);
    x[i] = (path.points[j][0] + (path.points[j + 1][0] - path.points[j][0]) * t) * 1000;
    z[i] = -(path.points[j][1] + (path.points[j + 1][1] - path.points[j][1]) * t) * 1000;
  }
  return { x, z, n };
}

function ribbon(smp: Samples, offset: number, width: number, y: number, material: THREE.Material, dash?: [number, number]): THREE.Mesh {
  const pos: number[] = [];
  const idx: number[] = [];
  for (let i = 0; i < smp.n; i++) {
    const a = Math.max(i - 1, 0);
    const b = Math.min(i + 1, smp.n - 1);
    const dx = smp.x[b] - smp.x[a];
    const dz = smp.z[b] - smp.z[a];
    const len = Math.hypot(dx, dz) || 1;
    const nx = -dz / len;
    const nz = dx / len;
    const lo = offset - width / 2;
    const hi = offset + width / 2;
    pos.push(smp.x[i] + nx * lo, y, smp.z[i] + nz * lo, smp.x[i] + nx * hi, y, smp.z[i] + nz * hi);
    if (i > 0 && (!dash || (i - 1) % (dash[0] + dash[1]) < dash[0])) idx.push(2 * i - 2, 2 * i, 2 * i - 1, 2 * i - 1, 2 * i, 2 * i + 1);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return new THREE.Mesh(geo, material);
}

function labelSprite(text: string): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 128;
  const g = canvas.getContext('2d');
  if (g) {
    g.font = '800 60px Nunito, system-ui, sans-serif';
    g.textAlign = 'center';
    g.lineWidth = 12;
    g.strokeStyle = '#2a0b3a';
    g.strokeText(text, 256, 84);
    g.fillStyle = '#fff';
    g.fillText(text, 256, 84);
  }
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(canvas), depthTest: false, transparent: true }));
  sprite.scale.set(36, 9, 1);
  sprite.renderOrder = 10;
  return sprite;
}

const SIDE_ROAD_W: Record<string, number> = { motorway: 12, trunk: 11, primary: 10, secondary: 8, tertiary: 7, minor: 6, service: 4 };

/** A street beside the route: a flat ribbon along the polyline (scene coordinates, no resampling needed). */
function sideRoadMesh(r: SideRoad, material: THREE.Material): THREE.Mesh | null {
  const n = r.ring.length;
  if (n < 2) return null;
  const smp: Samples = { x: new Float32Array(n), z: new Float32Array(n), n };
  r.ring.forEach(([x, y], i) => {
    smp.x[i] = x * 1000;
    smp.z[i] = -y * 1000;
  });
  return ribbon(smp, 0, SIDE_ROAD_W[r.kind] ?? 6, 0.01, material);
}

/** A roadside warning sign (orange diamond with an exclamation mark) on a pole. */
function warningSign(): THREE.Group {
  const g = new THREE.Group();
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const c = canvas.getContext('2d');
  if (c) {
    c.translate(64, 64);
    c.rotate(Math.PI / 4);
    c.fillStyle = '#ff8a00';
    c.fillRect(-42, -42, 84, 84);
    c.strokeStyle = '#111';
    c.lineWidth = 6;
    c.strokeRect(-42, -42, 84, 84);
    c.rotate(-Math.PI / 4);
    c.fillStyle = '#111';
    c.font = '900 64px sans-serif';
    c.textAlign = 'center';
    c.fillText('!', 0, 22);
  }
  const board = new THREE.Mesh(new THREE.PlaneGeometry(2.4, 2.4), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(canvas), transparent: true, side: THREE.DoubleSide }));
  board.position.y = 3.4;
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 3.4, 8), new THREE.MeshLambertMaterial({ color: 0x777777 }));
  pole.position.y = 1.7;
  g.add(pole, board);
  return g;
}

function buildingMesh(b: Building, index: number): THREE.Mesh | null {
  if (b.ring.length < 4) return null;
  const shape = new THREE.Shape(b.ring.map(([x, y]) => new THREE.Vector2(x * 1000, y * 1000)));
  const geo = new THREE.ExtrudeGeometry(shape, { depth: b.height ?? DEFAULT_BUILDING_M, bevelEnabled: false });
  geo.rotateX(-Math.PI / 2);
  return new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ color: WALLS[index % WALLS.length] }));
}

/**
 * The trip in 3D on the real street: the route's actual road path and the buildings beside it come from
 * OpenStreetMap (through the backend), the car drives along that path and the camera follows it.
 * It shares nothing with the City sandbox.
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
  /** 0..1 along the route, from the backend's remaining distance. */
  readonly fraction = input<number>(0);
  readonly incidents = input<Incident[]>([]);
  readonly car = input<CarState | null>(null);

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
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(SKY);
    scene.fog = new THREE.Fog(SKY, 120, 560);
    const camera = new THREE.PerspectiveCamera(62, 1, 0.5, 40000);
    scene.add(new THREE.HemisphereLight(0xfff1e0, 0x6d5560, 1.6));
    const sun = new THREE.DirectionalLight(0xffe2c0, 2.4);
    sun.position.set(-300, 500, 200);
    scene.add(sun);

    const ground = new THREE.Mesh(new THREE.PlaneGeometry(80000, 80000), new THREE.MeshLambertMaterial({ color: 0x6f7468 }));
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.05;
    scene.add(ground);

    const carRoot = new THREE.Group();
    const low = makeCar(EGO_LENGTH, 2, 3);
    carRoot.add(low);
    scene.add(carRoot);
    let disposed = false;
    void loadCarModel(MODEL_URLS.ego, EGO_LENGTH, () => undefined)
      .then((m) => {
        if (disposed) return;
        carRoot.remove(low);
        carRoot.add(m.group);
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

    const asphalt = new THREE.MeshLambertMaterial({ color: 0x34343b, side: THREE.DoubleSide });
    const curb = new THREE.MeshLambertMaterial({ color: 0xb9b4ad, side: THREE.DoubleSide });
    const paint = new THREE.MeshBasicMaterial({ color: 0xf6f1e4, side: THREE.DoubleSide });
    const sideAsphalt = new THREE.MeshLambertMaterial({ color: 0x3f3f46, side: THREE.DoubleSide });
    const yellow = new THREE.MeshBasicMaterial({ color: 0xf1b72b, side: THREE.DoubleSide });

    const street = new THREE.Group();
    scene.add(street);
    const chunks = new Map<number, THREE.Group>();
    let samples: Samples | null = null;
    let nodesKey = '';
    let nodesLoaded: string[] = [];
    let path: StreetPath | null = null;
    let s = 0;
    let started = 0;
    let loadToken = 0;
    const incidentGroup = new THREE.Group();
    scene.add(incidentGroup);
    let incidentKey = '';
    let overview = { c: new THREE.Vector3(), r: 500 };

    // Ambient traffic: vehicles on the street, each driving at the speed the real sensor reports for its road
    // segment (headway grows with that speed, so slow sensors show up as dense, slow traffic).
    const npcs: Npc[] = [];
    let npcTemplate: THREE.Object3D | null = null;
    let spawned = 0;
    let routeKm: { ids: string[]; cum: number[] } | null = null;
    let speedOf = new Map<string, number>();
    let speedSrc: unknown = null;
    void loadCarModel(NPC_URL, NPC_LENGTH, () => undefined, /^FARI_ANTERIORI/)
      .then((m) => {
        npcTemplate = m.group;
      })
      .catch(() => undefined);
    const spawnNpc = (lane: number, dist: number) => {
      const obj = npcTemplate ? npcTemplate.clone(true) : makeCar(NPC_LENGTH, NPC_WIDTH, spawned % 6);
      spawned++;
      scene.add(obj);
      npcs.push({ obj, s: dist, lane });
    };
    const removeNpc = (n: Npc) => {
      scene.remove(n.obj);
      npcs.splice(npcs.indexOf(n), 1);
    };
    const clearNpcs = () => {
      while (npcs.length) removeNpc(npcs[0]);
    };
    const speedAt = (dist: number): number => {
      const net = this.service.network();
      const state = this.service.state();
      if (!path || !net || !state) return 0;
      if (!routeKm) {
        const lens = new Map(net.edges.map((e) => [e.id, e.length_km]));
        const ids: string[] = [];
        const cum = [0];
        for (let i = 0; i + 1 < nodesLoaded.length; i++) {
          const id = `${nodesLoaded[i]}>${nodesLoaded[i + 1]}`;
          ids.push(id);
          cum.push(cum[i] + (lens.get(id) ?? 0));
        }
        routeKm = { ids, cum };
      }
      if (speedSrc !== state.edges) {
        speedSrc = state.edges;
        speedOf = new Map(state.edges.map((e) => [e.id, e.speed_kmh]));
      }
      const total = routeKm.cum[routeKm.cum.length - 1];
      if (total <= 0) return 0;
      const km = (Math.min(Math.max(dist / path.length_m, 0), 1) * total);
      let k = 0;
      while (k < routeKm.ids.length - 1 && routeKm.cum[k + 1] < km) k++;
      return Math.max(speedOf.get(routeKm.ids[k]) ?? 0, 3);
    };
    const headway = (dist: number, jitter: number): number => Math.max((speedAt(dist) / 3.6) * NPC_GAP_S, NPC_MIN_GAP_M) * (0.8 + 0.7 * jitter);
    const jitterOf = (): number => {
      const v = Math.sin((spawned + 1) * 12.9898) * 43758.5453;
      return v - Math.floor(v);
    };

    const stepTraffic = (egoS: number, egoMps: number, dt: number) => {
      if (!path) return;
      const len = path.length_m;
      LANES.forEach((ln, li) => {
        const inLane = npcs.filter((n) => n.lane === li).sort((a, b) => a.s - b.s);
        const forward = ln.dir === 1;
        const lo = Math.max(egoS - WINDOW_BACK_M, 0);
        const hi = Math.min(egoS + WINDOW_AHEAD_M, len);
        // Cars in the ego's own lane only keep their distance behind it; they never overlap it.
        for (let i = 0; i < inLane.length; i++) {
          const n = inLane[i];
          let v = speedAt(n.s) / 3.6;
          const leader = forward ? inLane[i + 1] : inLane[i - 1];
          const leaderS = leader ? leader.s : li === EGO_LANE && n.s < egoS ? egoS : null;
          if (leaderS !== null) {
            const gap = forward ? leaderS - n.s : n.s - leaderS;
            v = Math.min(v, Math.max(gap - NPC_BUMPER_M - 4.1, 0));
          }
          n.s += (forward ? v : -v) * dt;
        }
        for (const n of inLane) {
          const tooClose = li === EGO_LANE && n.s > egoS - 9 && n.s < egoS + 14;
          if (n.s < lo - 40 || n.s > hi + 40 || n.s < 0 || n.s > len || tooClose) removeNpc(n);
        }
        const live = npcs.filter((n) => n.lane === li).sort((a, b) => a.s - b.s);
        const empty = live.length === 0;
        const front = empty ? lo : live[live.length - 1].s;
        const back = empty ? hi : live[0].s;
        if (empty) {
          for (let d = lo + 25; d < hi; d += headway(d, jitterOf())) {
            if (li !== EGO_LANE || d < egoS - 20 || d > egoS + 40) spawnNpc(li, d);
          }
          return;
        }
        // New traffic enters at the end the lane flows from (or the trailing end when the ego outruns it).
        const frontD = front + headway(front, jitterOf());
        const egoClear = (d: number) => li !== EGO_LANE || d < egoS - 20 || d > egoS + 40;
        if (frontD <= hi && egoClear(frontD)) spawnNpc(li, frontD);
        else if (forward && speedAt(back) / 3.6 >= egoMps) {
          const backD = back - headway(back, jitterOf());
          if (backD >= lo && egoClear(backD)) spawnNpc(li, backD);
        }
      });
    };

    const clearStreet = () => {
      street.traverse((o) => (o as THREE.Mesh).geometry?.dispose());
      street.clear();
      chunks.clear();
    };

    const loadStreet = (nodes: string[]) => {
      const token = ++loadToken;
      this.error.set(null);
      this.service
        .streets(nodes)
        .then((p) => {
          if (disposed || token !== loadToken) return;
          clearStreet();
          path = p;
          samples = resample(p);
          nodesLoaded = nodes;
          street.add(ribbon(samples, 0, ROAD_W + 1.2, 0.02, curb));
          street.add(ribbon(samples, 0, ROAD_W, 0.06, asphalt));
          for (const side of [-1, 1]) street.add(ribbon(samples, side * (ROAD_W / 2 + SIDEWALK_W / 2), SIDEWALK_W, 0.18, curb));
          for (const side of [-1, 1]) street.add(ribbon(samples, side * (ROAD_W / 2 - 0.35), 0.18, 0.09, paint));
          street.add(ribbon(samples, -0.14, 0.12, 0.09, yellow));
          street.add(ribbon(samples, 0.14, 0.12, 0.09, yellow));
          for (const side of [-1, 1]) street.add(ribbon(samples, side * LANE_W, 0.14, 0.09, paint, [2, 4]));
          const box = new THREE.Box3();
          for (let i = 0; i < samples.n; i += 20) box.expandByPoint(new THREE.Vector3(samples.x[i], 0, samples.z[i]));
          overview = { c: box.getCenter(new THREE.Vector3()), r: Math.max(box.getSize(new THREE.Vector3()).length() * 0.6, 400) };
          s = Math.min(Math.max(this.fraction(), 0), 1) * p.length_m;
          started = performance.now();
          clearNpcs();
          routeKm = null;
          incidentKey = '';
          this.ready.set(true);
        })
        .catch((err: unknown) => {
          if (token === loadToken) this.error.set(`The street could not be loaded (${err instanceof Error ? err.message : 'error'})`);
        });
    };

    const loadChunk = (c: number) => {
      if (chunks.has(c) || !path || c < 0 || c * BUILDING_CHUNK_M > path.length_m) return;
      const group = new THREE.Group();
      chunks.set(c, group);
      street.add(group);
      const token = loadToken;
      this.service
        .buildings(nodesLoaded, c)
        .then(({ buildings, roads }) => {
          if (disposed || token !== loadToken || !chunks.has(c)) return;
          for (const r of roads) {
            const mesh = sideRoadMesh(r, sideAsphalt);
            if (mesh) group.add(mesh);
          }
          buildings.forEach((b, i) => {
            const mesh = buildingMesh(b, i);
            if (mesh) group.add(mesh);
          });
        })
        .catch(() => undefined); // keep the (empty) chunk so a failed look-up is not retried every frame
    };

    const p0 = new THREE.Vector3();
    const placeIncidents = () => {
      const incs = this.incidents();
      const key = incs.map((i) => i.id).join(',');
      if (!samples || key === incidentKey) return;
      incidentKey = key;
      incidentGroup.clear();
      for (const inc of incs) {
        let best = 0;
        let bestD = Infinity;
        for (let i = 0; i < samples.n; i++) {
          const d = Math.hypot(samples.x[i] - inc.x * 1000, samples.z[i] + inc.y * 1000);
          if (d < bestD) {
            bestD = d;
            best = i;
          }
        }
        if (bestD > 150) continue; // not on this route's street path
        const at = best * STEP_M;
        const label = `${inc.kind === 'accident' ? 'Accident' : inc.kind === 'roadworks' ? 'Roadworks' : 'Congestion'} · ${Math.round(speedAt(at))} km/h`;
        // Warning signs on the right shoulder: one at the spot and one 250 m before it.
        for (const back of [0, 250]) {
          const sign = warningSign();
          const h = pose(Math.max(at - back, 0), p0, ROAD_W / 2 + 1.6);
          sign.position.copy(p0);
          sign.rotation.y = h + Math.PI / 2;
          incidentGroup.add(sign);
        }
        const tag = labelSprite(label);
        pose(at, p0, ROAD_W / 2 + 1.6);
        tag.position.set(p0.x, 9, p0.z);
        incidentGroup.add(tag);
      }
    };

    /** Point `lat` metres right of the path at `dist` metres along it; returns the path heading. */
    const pose = (dist: number, out: THREE.Vector3, lat = 0): number => {
      const sm = samples!;
      const f = Math.min(Math.max(dist / STEP_M, 0), sm.n - 1.001);
      const i = Math.floor(f);
      const t = f - i;
      const dx = sm.x[i + 1] - sm.x[i];
      const dz = sm.z[i + 1] - sm.z[i];
      const len = Math.hypot(dx, dz) || 1;
      out.set(sm.x[i] + dx * t - (dz / len) * lat, 0, sm.z[i] + dz * t + (dx / len) * lat);
      return Math.atan2(-dz, dx);
    };

    const p = new THREE.Vector3();
    const ahead = new THREE.Vector3();
    const eye = new THREE.Vector3();
    const look = new THREE.Vector3();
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
      if (path && samples) {
        const car = this.car();
        // Advance by the speed and drift toward the backend's progress, so the car never jumps.
        const target = Math.min(Math.max(this.fraction(), 0), 1) * path.length_m;
        s += ((car?.speed_kmh ?? 0) / 3.6) * dt + (target - s) * Math.min(CATCH_UP_PER_S * dt, 1);
        s = Math.min(Math.max(s, 0), path.length_m);
        placeIncidents();
        const c = Math.floor(s / BUILDING_CHUNK_M);
        loadChunk(c);
        loadChunk(c + 1);
        for (const [k, g] of chunks) {
          if (k < c - 1) {
            g.traverse((o) => (o as THREE.Mesh).geometry?.dispose());
            street.remove(g);
            chunks.delete(k);
          }
        }
        const egoLat = LANES[EGO_LANE].off;
        stepTraffic(s, (car?.speed_kmh ?? 0) / 3.6, dt);
        const tmp = new THREE.Vector3();
        for (const n of npcs) {
          const ln = LANES[n.lane];
          const h = pose(n.s, tmp, ln.off);
          n.obj.position.copy(tmp);
          n.obj.rotation.y = ln.dir === 1 ? h : h + Math.PI;
        }
        const heading = pose(s, p, egoLat);
        carRoot.position.copy(p);
        carRoot.rotation.y = heading;
        const dir = new THREE.Vector3(Math.cos(heading), 0, -Math.sin(heading));
        const chaseEye = p.clone().addScaledVector(dir, -CHASE_BACK).setY(CHASE_UP);
        pose(Math.min(s + CHASE_AHEAD, path.length_m), ahead, egoLat);
        const chaseLook = ahead.setY(1.6);
        const k = Math.min((performance.now() - started) / 1000 / INTRO_S, 1);
        const e = k * k * (3 - 2 * k);
        const top = overview.c.clone().add(new THREE.Vector3(0, overview.r, overview.r * 0.6));
        eye.lerpVectors(top, chaseEye, e);
        look.lerpVectors(overview.c, chaseLook, e);
        camera.position.copy(eye);
        camera.lookAt(look);
        scene.fog = new THREE.Fog(SKY, 120 + 6000 * (1 - e), 560 + 30000 * (1 - e));
      }
      renderer.render(scene, camera);
    };
    raf = requestAnimationFrame(frame);

    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      resize.disconnect();
      clearNpcs();
      clearStreet();
      renderer.dispose();
    };
  }
}
