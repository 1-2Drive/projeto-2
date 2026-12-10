import { ChangeDetectionStrategy, Component, DestroyRef, ElementRef, afterNextRender, inject, input, viewChild } from '@angular/core';
import * as THREE from 'three';

import { EGO_LENGTH, loadCarModel, makeCar } from '../scene/look/vehicle-rig';
import { MODEL_URLS } from '../scene/vehicle-factory';
import { CarState, EdgeTraffic, Incident, IncidentKind, RoadKind, RoadNetwork } from './trip.model';

/** The scene is in metres: x east, z south, y up (the trip's plane is km, x east, y north). */
const KM = 1000;
const ROAD_WIDTH: Record<RoadKind, number> = { motorway: 12, primary: 9, secondary: 7 };
const STATUS_COLOR = { free: 0x19e6c1, slow: 0xffb020, jam: 0xff3b4e } as const;
const ROUTE_COLOR = 0xff3d81;
const SKY = 0xf6b98f;
const INCIDENT_COLOR: Record<IncidentKind, number> = { accident: 0xff3b4e, roadworks: 0xffb020, congestion: 0xffd23f };
/** Chase camera behind the car (m) and the seconds the opening shot takes to come down from the overview. */
const CHASE_BACK = 22;
const CHASE_UP = 9;
const CHASE_AHEAD = 60;
const INTRO_S = 4;

function label(text: string): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 128;
  const g = canvas.getContext('2d')!;
  g.font = '800 64px Nunito, system-ui, sans-serif';
  g.textAlign = 'center';
  g.lineWidth = 12;
  g.strokeStyle = '#3a0d4a';
  g.strokeText(text, 256, 84);
  g.fillStyle = '#fff';
  g.fillText(text, 256, 84);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(canvas), depthTest: false, transparent: true }));
  sprite.scale.set(900, 225, 1);
  sprite.renderOrder = 10;
  return sprite;
}

/**
 * The trip in 3D, built from the dataset's own road network (the METR-LA graph): every road is a ribbon
 * coloured by the traffic the replay shows, the chosen route glows, incidents stand as beacons and the
 * car drives along it. It shares nothing with the City sandbox.
 */
@Component({
  selector: 'app-trip-scene',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `<canvas #canvas aria-label="3D view of the trip"></canvas>`,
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
  `,
})
export class TripScene {
  readonly network = input.required<RoadNetwork>();
  readonly traffic = input<EdgeTraffic[] | null>(null);
  readonly routeEdges = input<string[]>([]);
  readonly incidents = input<Incident[]>([]);
  /** Read every frame (the trip interpolates the car between its 1 s updates). */
  readonly car = input<CarState | null>(null);

  private readonly canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');

  constructor() {
    const destroyRef = inject(DestroyRef);
    afterNextRender(() => {
      const stop = this.start();
      destroyRef.onDestroy(stop);
    });
  }

  private start(): () => void {
    const canvas = this.canvas().nativeElement;
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(SKY);
    scene.fog = new THREE.Fog(SKY, 2500, 16000);
    const camera = new THREE.PerspectiveCamera(55, 1, 1, 60000);
    scene.add(new THREE.HemisphereLight(0xfff1e0, 0x7a4a6a, 1.5));
    const sun = new THREE.DirectionalLight(0xffe2c0, 2.2);
    sun.position.set(-4000, 6000, 3000);
    scene.add(sun);

    const ground = new THREE.Mesh(new THREE.PlaneGeometry(400000, 400000), new THREE.MeshLambertMaterial({ color: 0x8d5a7e }));
    ground.rotation.x = -Math.PI / 2;
    scene.add(ground);

    const net = this.network();
    const world = (x: number, y: number, h = 0) => new THREE.Vector3(x * KM, h, -y * KM);

    // Roads: one ribbon per edge, a dark casing under a coloured top.
    const tops = new Map<string, THREE.Mesh>();
    const ribbon = (pts: THREE.Vector3[], width: number, y: number, material: THREE.Material) => {
      const pos: number[] = [];
      const idx: number[] = [];
      pts.forEach((p, i) => {
        const a = pts[Math.max(i - 1, 0)];
        const b = pts[Math.min(i + 1, pts.length - 1)];
        const dx = b.x - a.x;
        const dz = b.z - a.z;
        const len = Math.hypot(dx, dz) || 1;
        const nx = (-dz / len) * (width / 2);
        const nz = (dx / len) * (width / 2);
        pos.push(p.x + nx, y, p.z + nz, p.x - nx, y, p.z - nz);
        if (i > 0) idx.push(2 * i - 2, 2 * i - 1, 2 * i, 2 * i - 1, 2 * i + 1, 2 * i);
      });
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      geo.setIndex(idx);
      geo.computeVertexNormals();
      return new THREE.Mesh(geo, material);
    };
    const casing = new THREE.MeshBasicMaterial({ color: 0x2a0b3a, side: THREE.DoubleSide });
    const lines = new Map<string, THREE.Vector3[]>();
    for (const e of net.edges) {
      const pts = e.path.map(([x, y]) => world(x, y));
      lines.set(e.id, pts);
      const w = ROAD_WIDTH[e.kind] ?? 14;
      scene.add(ribbon(pts, w + 2, 0.5, casing));
      const top = ribbon(pts, w, 1.0, new THREE.MeshBasicMaterial({ color: STATUS_COLOR.free, side: THREE.DoubleSide }));
      tops.set(e.id, top);
      scene.add(top);
    }

    for (const n of net.nodes.filter((n) => n.kind === 'city')) {
      const s = label(n.name);
      s.position.copy(world(n.x, n.y, 260));
      scene.add(s);
    }

    // The chosen route, glowing over the roads; incident beacons; the car and its beacon.
    const routeGroup = new THREE.Group();
    scene.add(routeGroup);
    const routeMat = new THREE.MeshBasicMaterial({ color: ROUTE_COLOR, side: THREE.DoubleSide });
    const incidentGroup = new THREE.Group();
    scene.add(incidentGroup);
    const beacon = new THREE.Mesh(new THREE.CylinderGeometry(6, 6, 400, 12), new THREE.MeshBasicMaterial({ color: ROUTE_COLOR, transparent: true, opacity: 0.35 }));
    scene.add(beacon);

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

    // Rebuilt only when their inputs change.
    let routeKey = '';
    let incidentKey = '';
    let overview = { c: new THREE.Vector3(), r: 5000 };
    const rebuild = () => {
      const edges = this.routeEdges();
      const key = edges.join(',');
      if (key !== routeKey) {
        routeKey = key;
        routeGroup.clear();
        const box = new THREE.Box3();
        for (const id of edges) {
          const pts = lines.get(id);
          if (!pts) continue;
          const kind = net.edges.find((e) => e.id === id)?.kind ?? 'primary';
          routeGroup.add(ribbon(pts, (ROAD_WIDTH[kind] ?? 8) * 0.5, 1.6, routeMat));
          pts.forEach((p) => box.expandByPoint(p));
        }
        if (!box.isEmpty()) {
          const size = box.getSize(new THREE.Vector3());
          overview = { c: box.getCenter(new THREE.Vector3()), r: Math.max(size.x, size.z, 3000) };
        }
      }
      const incs = this.incidents();
      const ik = incs.map((i) => i.id).join(',');
      if (ik !== incidentKey) {
        incidentKey = ik;
        incidentGroup.clear();
        for (const i of incs) {
          const pillar = new THREE.Mesh(
            new THREE.CylinderGeometry(10, 10, 220, 10),
            new THREE.MeshBasicMaterial({ color: INCIDENT_COLOR[i.kind], transparent: true, opacity: 0.7 }),
          );
          pillar.position.copy(world(i.x, i.y, 110));
          incidentGroup.add(pillar);
        }
      }
      const traffic = this.traffic();
      if (traffic) {
        for (const t of traffic) ((tops.get(t.id)?.material as THREE.MeshBasicMaterial | undefined))?.color.setHex(STATUS_COLOR[t.status]);
      }
    };

    const started = performance.now();
    const eye = new THREE.Vector3();
    const look = new THREE.Vector3();
    let raf = 0;
    const frame = () => {
      raf = requestAnimationFrame(frame);
      rebuild();
      const car = this.car();
      const t = (performance.now() - started) / 1000;
      if (car) {
        const heading = (car.heading_deg * Math.PI) / 180;
        const p = world(car.x, car.y);
        carRoot.position.copy(p);
        carRoot.rotation.y = heading;
        beacon.position.set(p.x, 200, p.z);
        const dir = new THREE.Vector3(Math.cos(heading), 0, -Math.sin(heading));
        const chaseEye = p.clone().addScaledVector(dir, -CHASE_BACK).setY(CHASE_UP);
        const chaseLook = p.clone().addScaledVector(dir, CHASE_AHEAD).setY(2);
        // Opening shot: the whole route from above, then down behind the car.
        const k = Math.min(t / INTRO_S, 1);
        const e = k * k * (3 - 2 * k);
        const topEye = overview.c.clone().add(new THREE.Vector3(0, overview.r * 0.9, overview.r * 0.55));
        eye.lerpVectors(topEye, chaseEye, e);
        look.lerpVectors(overview.c, chaseLook, e);
        camera.position.copy(eye);
        camera.lookAt(look);
      } else {
        camera.position.copy(overview.c).add(new THREE.Vector3(0, overview.r * 0.9, overview.r * 0.55));
        camera.lookAt(overview.c);
      }
      renderer.render(scene, camera);
    };
    frame();

    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      resize.disconnect();
      scene.traverse((o) => {
        const m = o as THREE.Mesh;
        m.geometry?.dispose();
      });
      renderer.dispose();
    };
  }
}
