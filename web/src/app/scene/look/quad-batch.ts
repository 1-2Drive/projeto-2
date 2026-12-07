import * as THREE from 'three';

/**
 * Flat rectangles merged into one mesh, for road markings (QuadBatch in the prototype).
 * Positions are in Waymo coordinates (x east, y north), heights in metres.
 */
export class QuadBatch {
  private readonly pos: number[] = [];

  get size(): number {
    return this.pos.length / 18;
  }

  /** Rectangle centred at (cx, cy), `len` along the angle `ang`, `wid` across, at height h. */
  add(cx: number, cy: number, len: number, wid: number, ang: number, h: number): void {
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    const P = [
      [-len / 2, -wid / 2],
      [len / 2, -wid / 2],
      [len / 2, wid / 2],
      [-len / 2, wid / 2],
    ].map(([u, v]) => [cx + u * c - v * s, h, -(cy + u * s + v * c)]);
    this.pos.push(...P[0], ...P[1], ...P[2], ...P[0], ...P[2], ...P[3]);
  }

  mesh(material: THREE.Material): THREE.Mesh {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.computeVertexNormals();
    const m = new THREE.Mesh(g, material);
    m.receiveShadow = true;
    return m;
  }
}
