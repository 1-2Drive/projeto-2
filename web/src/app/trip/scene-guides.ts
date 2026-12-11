import * as THREE from 'three';

/**
 * Lines on the road of the 3D trip, as in City: the Waymo plan of the ego (cyan ribbon), the trajectory the ML
 * model predicts for every car around (green ribbons fading out over the 3 s horizon), the route ahead coloured by
 * the speed the sensors measure, and the labels of the alternative routes at their forks.
 */

export const PLAN_COLOR = '#22d3ee';
export const PREDICTION_COLORS: Record<string, string> = { ml: '#10b981', cv: '#f97316' };

/** A ribbon along a polyline in the ground plane (x, z), rewritten in place (fixed capacity, no per-frame allocation). */
export class Ribbon {
  readonly mesh: THREE.Mesh;
  private readonly pos: Float32Array;
  private readonly col: Float32Array;
  private readonly geo = new THREE.BufferGeometry();

  constructor(
    private readonly max: number,
    material: THREE.Material,
  ) {
    this.pos = new Float32Array(max * 6);
    this.col = new Float32Array(max * 8);
    const idx: number[] = [];
    for (let i = 0; i < max - 1; i++) idx.push(2 * i, 2 * i + 1, 2 * i + 3, 2 * i, 2 * i + 3, 2 * i + 2);
    this.geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute('color', new THREE.BufferAttribute(this.col, 4).setUsage(THREE.DynamicDrawUsage));
    this.geo.setIndex(idx);
    this.geo.setDrawRange(0, 0);
    this.mesh = new THREE.Mesh(this.geo, material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;
  }

  /** Draws points 0..n-1 given by `at(i, out)` (x, z, half width, colour r g b a), `y` above the ground. */
  update(n: number, y: number, at: (i: number, out: RibbonPoint) => void): void {
    n = Math.min(n, this.max);
    const p = RP;
    const xs = XS.length >= n ? XS : (XS = new Float32Array(n * 2));
    const zs = ZS.length >= n ? ZS : (ZS = new Float32Array(n * 2));
    for (let i = 0; i < n; i++) {
      at(i, p);
      xs[i] = p.x;
      zs[i] = p.z;
      this.col.set([p.r, p.g, p.b, p.a, p.r, p.g, p.b, p.a], i * 8);
      HW[i] = p.hw;
    }
    for (let i = 0; i < n; i++) {
      const a = Math.max(i - 1, 0);
      const b = Math.min(i + 1, n - 1);
      const dx = xs[b] - xs[a];
      const dz = zs[b] - zs[a];
      const l = Math.hypot(dx, dz) || 1;
      const nx = (-dz / l) * HW[i];
      const nz = (dx / l) * HW[i];
      this.pos.set([xs[i] - nx, y, zs[i] - nz, xs[i] + nx, y, zs[i] + nz], i * 6);
    }
    (this.geo.attributes['position'] as THREE.BufferAttribute).needsUpdate = true;
    (this.geo.attributes['color'] as THREE.BufferAttribute).needsUpdate = true;
    this.geo.setDrawRange(0, n > 1 ? (n - 1) * 6 : 0);
  }

  clear(): void {
    this.geo.setDrawRange(0, 0);
  }

  dispose(): void {
    this.geo.dispose();
  }
}

export interface RibbonPoint {
  x: number;
  z: number;
  hw: number;
  r: number;
  g: number;
  b: number;
  a: number;
}
const RP: RibbonPoint = { x: 0, z: 0, hw: 0, r: 0, g: 0, b: 0, a: 0 };
let XS = new Float32Array(512);
let ZS = new Float32Array(512);
const HW = new Float32Array(4096);

/** Several polylines (x, z) as one geometry of ribbons whose colour fades out along each line. */
export function fadingRibbons(lines: { pts: [number, number][]; color: THREE.Color }[], halfWidth: number, y: number): THREE.BufferGeometry {
  const pos: number[] = [];
  const col: number[] = [];
  for (const { pts, color } of lines) {
    for (let i = 0; i + 1 < pts.length; i++) {
      const [ax, az] = pts[i];
      const [bx, bz] = pts[i + 1];
      const l = Math.hypot(bx - ax, bz - az);
      if (l < 1e-3) continue;
      const nx = (-(bz - az) / l) * halfWidth;
      const nz = ((bx - ax) / l) * halfWidth;
      const fa = 0.9 * (1 - i / pts.length);
      const fb = 0.9 * (1 - (i + 1) / pts.length);
      pos.push(ax - nx, y, az - nz, bx - nx, y, bz - nz, bx + nx, y, bz + nz, ax - nx, y, az - nz, bx + nx, y, bz + nz, ax + nx, y, az + nz);
      for (const f of [fa, fb, fb, fa, fb, fa]) col.push(color.r, color.g, color.b, f);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 4));
  return g;
}

/** Billboard label (title + subtitle) with a coloured bar, readable from far away (not fogged). */
export function labelSprite(title: string, sub: string, color: string): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 640;
  canvas.height = 180;
  const c = canvas.getContext('2d');
  if (c) {
    c.fillStyle = 'rgba(12, 14, 24, 0.86)';
    c.beginPath();
    c.roundRect(4, 4, 632, 172, 28);
    c.fill();
    c.fillStyle = color;
    c.beginPath();
    c.roundRect(4, 4, 26, 172, [28, 0, 0, 28]);
    c.fill();
    c.fillStyle = '#ffffff';
    c.font = '800 60px Inter, Arial, sans-serif';
    c.fillText(title, 56, 82, 560);
    c.fillStyle = color;
    c.font = '700 44px Inter, Arial, sans-serif';
    c.fillText(sub, 56, 146, 560);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, fog: false, depthWrite: false, toneMapped: false }));
  s.scale.set(21, 5.9, 1);
  s.renderOrder = 3;
  return s;
}
