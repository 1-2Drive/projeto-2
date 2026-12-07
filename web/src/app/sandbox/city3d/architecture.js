// SANDBOX COPY of public/demo/architecture.js (README_UI_3D.md, part D): the live sandbox draws the
// prototype's city with it. The demo keeps the original.
// Building geometry for the 3D demo, from the specs of buildings.js. Pure logic (no DOM, no
// three.js): it returns flat vertex arrays per material, already in three.js axes (x east, y up,
// z south), ready for BufferGeometry, plus the boxes the jet must clear.
//
// Each building is built from a few parts:
// - walls: one quad per tier side, textured with a facade tile (4 bays x 4 floors) repeated so that
//   bays and floors land on whole windows;
// - a ground floor: one quad per bay, each showing one shopfront or lobby bay from an atlas;
// - party walls: blank brick where the building backs onto its neighbour;
// - trim: band courses, cornices, parapets and awnings;
// - roofs, with water tanks, stair bulkheads and plant on the low buildings and penthouses,
//   masts, spires or a pyramid on the towers.
// Facade materials take a per-building tint from the vertex colour, which the facade texture masks
// (see facades.js): brick, stone and glass take the tint, window frames and glass in walls do not.

export const TILE = { bays: 4, floors: 4 }; // windows per facade texture tile
export const STYLE_BAY = { brick: 3.0, stone: 3.3, office: 3.0, deco: 2.7, glass: 1.6 }; // m per bay
const SHOP_BAY = 4.5; // m per shopfront bay
// Ground-floor atlas: 4 bays per row; shops in the top half of the texture, lobbies in the bottom.
const SHOP = { display: 0, shutter: 1, door: 2, cafe: 3 };
const ATLAS_PAD = 1 / 512;
const BLANK_TILE = 6.4; // m per repeat of the party-wall brick
const ROOF_TILE = 8;

const TINTS = {
  // Face brick: reds and browns, a few buff and tan.
  brick: ['#a5563f', '#934a37', '#b4694e', '#7e4031', '#c49a78', '#a3654f', '#6f4a3d', '#b8a084', '#8c5a45'],
  // Limestone, sandstone and brownstone.
  stone: ['#d8ccb4', '#cbbd9f', '#c2b9aa', '#ddd2bf', '#b9a586', '#aea698', '#8a6a55', '#cdb998'],
  office: ['#d2d0ca', '#bdb9b0', '#aaa79f', '#d8d0c0', '#9ca2a8', '#c6c0b4'],
  deco: ['#d0c2a6', '#bfb092', '#b4a891', '#d6cbb6', '#ac9a7e', '#c4b7a0'],
  // Glass: blue-grey, green-grey, bronze, silver (the sky adds the rest).
  glass: ['#9fb3c6', '#a7bab5', '#b8ad9c', '#b9c2ca', '#8ea5bb', '#aeb9c0', '#9cada8'],
};
// Party walls: common brick, darker and browner than face brick.
const PARTY_TINTS = ['#8e5443', '#7f4c3d', '#9a6a55', '#74493b', '#a07d66', '#86604f', '#6f5548'];
const SHOP_TINTS = ['#2f4a3a', '#6a2422', '#1f2d44', '#262626', '#6b4a2b', '#40464d', '#8a3a22', '#e3dccd', '#24524f', '#4a2d4f'];
const AWNING_TINTS = ['#2f5d3a', '#8c2a22', '#1f3557', '#1d1d1d', '#6b2140', '#b8862b', '#d9d2c3', '#2c6d6a', '#c45a2a'];
const CORNICE_TINTS = ['#d8d0c0', '#2f3a33', '#4b4b4b', '#e8e4da', '#5a4636', '#c9c2b4'];
const ROOF_TINTS = ['#6c6d6c', '#5e5f60', '#77746d', '#55585b', '#83817a', '#6a6660'];
const METAL_TINTS = ['#8f9499', '#a3a7ab', '#7b8086', '#b4b6b6'];
const WOOD_TINTS = ['#6e5038', '#7d5b3e', '#5e4632', '#866446'];

const SIDES = [
  { key: 's', nx: 0, ny: -1 },
  { key: 'e', nx: 1, ny: 0 },
  { key: 'n', nx: 0, ny: 1 },
  { key: 'w', nx: -1, ny: 0 },
];
// A side of a rectangle as a run from left to right, as seen from outside.
function sideRun(r, key) {
  if (key === 's') return [{ x: r.x0, y: r.y0 }, { x: r.x1, y: r.y0 }];
  if (key === 'e') return [{ x: r.x1, y: r.y0 }, { x: r.x1, y: r.y1 }];
  if (key === 'n') return [{ x: r.x1, y: r.y1 }, { x: r.x0, y: r.y1 }];
  return [{ x: r.x0, y: r.y1 }, { x: r.x0, y: r.y0 }];
}
// Does side `key` of tier rect `t` lie on the same side of the base rect `b`?
function onBase(t, b, key) {
  const e = 1e-6;
  return key === 's' ? Math.abs(t.y0 - b.y0) < e : key === 'n' ? Math.abs(t.y1 - b.y1) < e : key === 'w' ? Math.abs(t.x0 - b.x0) < e : Math.abs(t.x1 - b.x1) < e;
}

// Vertex arrays per material key. Points come in sim coordinates (x east, y north, z up).
class Buckets {
  constructor(color) {
    this.out = {};
    this.color = color;
  }
  get(key) {
    return (this.out[key] ||= { position: [], normal: [], uv: [], color: [], index: [] });
  }
  // Quad P0..P3, counter-clockwise seen from the front; normal from the winding.
  quad(key, P, uv, rgb) {
    const [a, b, , d] = P;
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = d[0] - a[0], vy = d[1] - a[1], vz = d[2] - a[2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz);
    if (l < 1e-9) return;
    nx /= l;
    ny /= l;
    nz /= l;
    const B = this.get(key);
    const i0 = B.position.length / 3;
    for (let i = 0; i < 4; i++) {
      B.position.push(P[i][0], P[i][2], -P[i][1]);
      B.normal.push(nx, nz, -ny);
      B.uv.push(uv[i][0], uv[i][1]);
      B.color.push(rgb[0], rgb[1], rgb[2]);
    }
    B.index.push(i0, i0 + 1, i0 + 2, i0, i0 + 2, i0 + 3);
  }
  tri(key, P, rgb) {
    this.quad(key, [P[0], P[1], P[2], P[2]], [[0, 0], [0, 0], [0, 0], [0, 0]], rgb);
  }
  // Vertical wall over the run a -> b (left to right seen from outside), from z0 to z1.
  wall(key, a, b, z0, z1, [u0, u1, v0, v1], rgb) {
    this.quad(key, [[a.x, a.y, z0], [b.x, b.y, z0], [b.x, b.y, z1], [a.x, a.y, z1]], [[u0, v0], [u1, v0], [u1, v1], [u0, v1]], rgb);
  }
  // Axis-aligned box; UVs in metres / `tile` (for textured materials).
  box(key, x0, y0, x1, y1, z0, z1, rgb, tile = 1, bottom = true) {
    if (x1 - x0 < 1e-3 || y1 - y0 < 1e-3 || z1 - z0 < 1e-3) return;
    const r = { x0, y0, x1, y1 };
    for (const { key: k } of SIDES) {
      const [a, b] = sideRun(r, k);
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      this.wall(key, a, b, z0, z1, [0, len / tile, z0 / tile, z1 / tile], rgb);
    }
    const uv = (x, y) => [x / tile, y / tile];
    this.quad(key, [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [uv(x0, y0), uv(x1, y0), uv(x1, y1), uv(x0, y1)], rgb);
    if (bottom) this.quad(key, [[x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0]], [uv(x0, y1), uv(x1, y1), uv(x1, y0), uv(x0, y0)], rgb);
  }
  // Vertical cylinder or cone frustum (flat-shaded sides), with a top cap when r1 > 0.
  cylinder(key, cx, cy, z0, z1, r0, r1, seg, rgb) {
    for (let i = 0; i < seg; i++) {
      const a0 = (i / seg) * Math.PI * 2;
      const a1 = ((i + 1) / seg) * Math.PI * 2;
      const P = (a, r, z) => [cx + Math.cos(a) * r, cy + Math.sin(a) * r, z];
      if (r1 > 1e-4) this.quad(key, [P(a0, r0, z0), P(a1, r0, z0), P(a1, r1, z1), P(a0, r1, z1)], [[0, 0], [1, 0], [1, 1], [0, 1]], rgb);
      else this.tri(key, [P(a0, r0, z0), P(a1, r0, z0), [cx, cy, z1]], rgb);
      if (r1 > 1e-4) this.tri(key, [[cx, cy, z1], P(a0, r1, z1), P(a1, r1, z1)], rgb);
    }
  }
}

/**
 * @param specs  from planBuildings()
 * @param opts   { base: height of the building base (m), rand: () => [0, 1), color: (hex) => [r, g, b] }
 *               `color` converts an sRGB hex colour into the vertex colour space (linear).
 * @returns      { buckets: { [material]: { position, normal, uv, color, index } }, tops: [{ x, y, hx, hy, top }] }
 */
export function buildArchitecture(specs, { base, rand, color }) {
  const B = new Buckets(color);
  const tops = [];
  const R = (a, b) => a + rand() * (b - a);
  const pick = (list) => list[Math.floor(rand() * list.length)];
  const C = (hex) => color(hex);
  for (const sp of specs) {
    const low = sp.kind === 'rowhouse' || sp.kind === 'walkup' || sp.kind === 'midrise';
    const look = {
      tint: Object.fromEntries(Object.keys(TINTS).map((s) => [s, C(pick(TINTS[s]))])),
      party: C(pick(PARTY_TINTS)),
      shop: C(pick(SHOP_TINTS)),
      awning: rand() < 0.55 ? C(pick(AWNING_TINTS)) : null,
      cornice: C(pick(CORNICE_TINTS)),
      roof: C(pick(ROOF_TINTS)),
      metal: C(pick(METAL_TINTS)),
      wood: C(pick(WOOD_TINTS)),
      uOff: Math.floor(rand() * TILE.bays) / TILE.bays,
      vOff: Math.floor(rand() * TILE.floors) / TILE.floors,
    };
    // Stone buildings get a cornice in a matching stone; the trim on towers is stone or metal.
    if (sp.tiers[0].style !== 'brick') look.cornice = look.tint[sp.tiers[0].style].map((c) => Math.min(1, c * 1.08));
    const zG = base + sp.groundH;

    // Ground floor.
    for (const side of SIDES) {
      const [a, b] = sideRun(sp.rect, side.key);
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      const blank = sp.party[side.key] || (!sp.street[side.key] && sp.ground !== 'lobby');
      if (blank) {
        B.wall('blank', a, b, base, zG, [0, len / BLANK_TILE, base / BLANK_TILE, zG / BLANK_TILE], look.party);
        continue;
      }
      const n = Math.max(1, Math.round(len / SHOP_BAY));
      const rx = (b.x - a.x) / len;
      const ry = (b.y - a.y) / len;
      for (let i = 0; i < n; i++) {
        const p = { x: a.x + (rx * len * i) / n, y: a.y + (ry * len * i) / n };
        const q = { x: a.x + (rx * len * (i + 1)) / n, y: a.y + (ry * len * (i + 1)) / n };
        let variant;
        if (sp.ground === 'door') variant = SHOP.door;
        else if (sp.ground === 'lobby') variant = rand() < 0.2 ? 1 : rand() < 0.25 ? 2 : 0;
        else variant = [SHOP.display, SHOP.display, SHOP.cafe, SHOP.shutter, SHOP.door][Math.floor(rand() * 5)];
        const lobby = sp.ground === 'lobby';
        const v0 = lobby ? ATLAS_PAD : 0.5 + ATLAS_PAD;
        const v1 = lobby ? 0.5 - ATLAS_PAD : 1 - ATLAS_PAD;
        const tint = lobby ? look.tint[sp.tiers[0].style] : look.shop;
        B.wall('street', p, q, base, zG, [variant / 4 + ATLAS_PAD, (variant + 1) / 4 - ATLAS_PAD, v0, v1], tint);
        if (!lobby && look.awning && (variant === SHOP.display || variant === SHOP.cafe)) awning(B, p, q, side, zG, look.awning);
      }
    }
    // Band course over the ground floor, on every side that is not a party wall.
    ring(B, 'trim', sp.rect, zG - 0.35, zG, sp.party, 0.15, 0, look.cornice);

    // Tiers.
    let floor = 0;
    for (const [k, t] of sp.tiers.entries()) {
      const z0 = zG + floor * sp.floorH;
      const z1 = z0 + t.floors * sp.floorH;
      const last = k === sp.tiers.length - 1;
      const party = {};
      for (const side of SIDES) {
        const [a, b] = sideRun(t.rect, side.key);
        const len = Math.hypot(b.x - a.x, b.y - a.y);
        party[side.key] = sp.party[side.key] && onBase(t.rect, sp.rect, side.key);
        if (party[side.key]) {
          B.wall('blank', a, b, z0, z1, [0, len / BLANK_TILE, z0 / BLANK_TILE, z1 / BLANK_TILE], look.party);
          continue;
        }
        const bays = Math.max(1, Math.round(len / STYLE_BAY[t.style]));
        const u0 = look.uOff;
        const v0 = look.vOff + floor / TILE.floors;
        B.wall(t.style, a, b, z0, z1, [u0, u0 + bays / TILE.bays, v0, v0 + t.floors / TILE.floors], look.tint[t.style]);
      }
      // Roof and the edge around it: a deep cornice on the low buildings, a parapet on towers.
      const r = t.rect;
      B.quad('roof', [[r.x0, r.y0, z1], [r.x1, r.y0, z1], [r.x1, r.y1, z1], [r.x0, r.y1, z1]], [[r.x0 / ROOF_TILE, r.y0 / ROOF_TILE], [r.x1 / ROOF_TILE, r.y0 / ROOF_TILE], [r.x1 / ROOF_TILE, r.y1 / ROOF_TILE], [r.x0 / ROOF_TILE, r.y1 / ROOF_TILE]], look.roof);
      let edgeTop = z1 + 1.1;
      if (low) {
        ring(B, 'trim', r, z1 - 0.5, z1 + 0.25, party, 0.45, 0.25, look.cornice); // projecting cornice
        ring(B, 'trim', r, z1 + 0.25, edgeTop, party, 0.05, 0.25, look.cornice); // parapet
      } else {
        edgeTop = z1 + (last ? 1.4 : 1.1);
        ring(B, 'trim', r, z1, edgeTop, party, 0.12, 0.3, t.style === 'glass' ? look.metal : look.cornice);
      }
      tops.push({ x: (r.x0 + r.x1) / 2, y: (r.y0 + r.y1) / 2, hx: (r.x1 - r.x0) / 2, hy: (r.y1 - r.y0) / 2, top: edgeTop });
      floor += t.floors;
      if (last && low) {
        const zTop = roofscape(B, sp, r, z1, look, R, rand);
        if (zTop > edgeTop) tops.push({ ...tops[tops.length - 1], top: zTop });
      } else if (last) crown(B, sp, r, z1, look, R, tops);
    }
  }
  return { buckets: B.out, tops };
}

// Four boxes around the edge of `r`, from z0 to z1: `out` metres proud of the wall (none on party
// sides, which back onto the neighbour) and `inn` metres in over the roof.
function ring(B, key, r, z0, z1, party, out, inn, rgb) {
  const o = (k) => (party[k] ? 0 : out);
  B.box(key, r.x0 - o('w'), r.y0 - o('s'), r.x1 + o('e'), r.y0 + inn, z0, z1, rgb);
  B.box(key, r.x0 - o('w'), r.y1 - inn, r.x1 + o('e'), r.y1 + o('n'), z0, z1, rgb);
  B.box(key, r.x0 - o('w'), r.y0 + inn, r.x0 + inn, r.y1 - inn, z0, z1, rgb);
  B.box(key, r.x1 - inn, r.y0 + inn, r.x1 + o('e'), r.y1 - inn, z0, z1, rgb);
}

// A fabric awning over a shop bay p -> q: sloping down and out from under the sign, with a
// valance at the front and cheeks at the sides.
function awning(B, p, q, side, zG, rgb) {
  const len = Math.hypot(q.x - p.x, q.y - p.y);
  const rx = (q.x - p.x) / len;
  const ry = (q.y - p.y) / len;
  const w = len * 0.42;
  const mx = (p.x + q.x) / 2;
  const my = (p.y + q.y) / 2;
  const out = 1.2;
  const zHi = zG - 1.3;
  const zLo = zHi - 0.65;
  const zVal = zLo - 0.25;
  const L = { x: mx - rx * w, y: my - ry * w };
  const Rr = { x: mx + rx * w, y: my + ry * w };
  const at = (pt, o, z) => [pt.x + side.nx * o, pt.y + side.ny * o, z];
  const both = (P) => {
    B.quad('trim', P, [[0, 0], [1, 0], [1, 1], [0, 1]], rgb);
    B.quad('trim', [P[3], P[2], P[1], P[0]], [[0, 0], [1, 0], [1, 1], [0, 1]], rgb);
  };
  both([at(L, out, zLo), at(Rr, out, zLo), at(Rr, 0, zHi), at(L, 0, zHi)]); // slope
  both([at(L, out, zVal), at(Rr, out, zVal), at(Rr, out, zLo), at(L, out, zLo)]); // valance
  for (const pt of [L, Rr]) {
    B.tri('trim', [at(pt, 0, zHi), at(pt, out, zLo), at(pt, out, zVal)], rgb);
    B.tri('trim', [at(pt, out, zVal), at(pt, out, zLo), at(pt, 0, zHi)], rgb);
  }
}

// Roof clutter on the low buildings: a wooden water tank on a steel stand, a stair bulkhead, plant.
// Returns the highest point.
function roofscape(B, sp, r, z, look, R, rand) {
  const w = r.x1 - r.x0;
  const d = r.y1 - r.y0;
  let top = z;
  const taken = [];
  const free = (x0, y0, x1, y1) => taken.every((t) => x1 < t.x0 - 0.6 || x0 > t.x1 + 0.6 || y1 < t.y0 - 0.6 || y0 > t.y1 + 0.6);
  const place = (sx, sy) => {
    for (let k = 0; k < 6; k++) {
      const x0 = r.x0 + 1 + rand() * (w - 2 - sx);
      const y0 = r.y0 + 1 + rand() * (d - 2 - sy);
      if (w - 2 - sx > 0 && d - 2 - sy > 0 && free(x0, y0, x0 + sx, y0 + sy)) {
        taken.push({ x0, y0, x1: x0 + sx, y1: y0 + sy });
        return { x0, y0, x1: x0 + sx, y1: y0 + sy };
      }
    }
    return null;
  };
  const tankChance = { rowhouse: 0.1, walkup: 0.45, midrise: 0.6 }[sp.kind];
  if (rand() < tankChance) {
    const rad = R(1.5, 2.2);
    const s = place(2 * rad + 0.4, 2 * rad + 0.4);
    if (s) {
      const cx = (s.x0 + s.x1) / 2;
      const cy = (s.y0 + s.y1) / 2;
      const legs = R(2.2, 3.2);
      const h = R(3, 4.2);
      const lw = 0.16;
      for (const [ox, oy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        const lx = cx + ox * rad * 0.62;
        const ly = cy + oy * rad * 0.62;
        B.box('metal', lx - lw, ly - lw, lx + lw, ly + lw, z, z + legs, look.metal);
      }
      B.box('metal', cx - rad * 0.8, cy - rad * 0.8, cx + rad * 0.8, cy + rad * 0.8, z + legs - 0.2, z + legs, look.metal);
      B.cylinder('trim', cx, cy, z + legs, z + legs + h, rad, rad, 12, look.wood);
      for (const f of [0.25, 0.7]) B.cylinder('metal', cx, cy, z + legs + h * f, z + legs + h * f + 0.08, rad + 0.03, rad + 0.03, 12, look.metal);
      B.cylinder('trim', cx, cy, z + legs + h, z + legs + h + rad * 0.55, rad + 0.12, 0, 12, look.wood.map((c) => c * 0.7));
      top = Math.max(top, z + legs + h + rad * 0.55);
    }
  }
  if (rand() < (sp.kind === 'rowhouse' ? 0.35 : 0.75)) {
    const s = place(R(2.4, 3.6), R(2.8, 4.2));
    if (s) {
      const h = R(2.6, 3.4);
      B.box('blank', s.x0, s.y0, s.x1, s.y1, z, z + h, look.party, BLANK_TILE, false);
      B.box('trim', s.x0 - 0.12, s.y0 - 0.12, s.x1 + 0.12, s.y1 + 0.12, z + h, z + h + 0.2, look.cornice);
      top = Math.max(top, z + h + 0.2);
    }
  }
  for (let k = Math.floor(rand() * 4); k > 0; k--) {
    const s = place(R(1, 2.4), R(1, 1.8));
    if (s) {
      const h = R(0.9, 1.7);
      B.box('metal', s.x0, s.y0, s.x1, s.y1, z, z + h, look.metal, 1, false);
      top = Math.max(top, z + h);
    }
  }
  return top;
}

// Tops of the towers: mechanical penthouse, plus a mast, a stepped spire or a pyramid. Adds what
// it builds to `tops` as boxes, so the thin needles do not count as a whole floor plate.
function crown(B, sp, r, z, look, R, tops) {
  const box = (hx, hy, top) => tops.push({ x: (r.x0 + r.x1) / 2, y: (r.y0 + r.y1) / 2, hx, hy, top });
  const cx = (r.x0 + r.x1) / 2;
  const cy = (r.y0 + r.y1) / 2;
  const w = r.x1 - r.x0;
  const d = r.y1 - r.y0;
  const c = sp.crown;
  const trim = look.cornice;
  if (c.type === 'pyramid') {
    const copper = [0.16, 0.33, 0.27];
    const apex = [cx, cy, z + c.h];
    const P = [[r.x0, r.y0, z + 1.4], [r.x1, r.y0, z + 1.4], [r.x1, r.y1, z + 1.4], [r.x0, r.y1, z + 1.4]];
    for (let i = 0; i < 4; i++) B.tri('trim', [P[i], P[(i + 1) % 4], apex], copper);
    B.cylinder('metal', cx, cy, z + c.h - 0.5, z + c.h + 6, 0.35, 0.05, 8, look.metal);
    box(w / 2, d / 2, z + c.h);
    box(1, 1, z + c.h + 6);
    return;
  }
  if (c.type === 'spire') {
    // Three stepped drums, then the needle.
    let zz = z;
    let s = Math.min(w, d) * 0.36;
    for (let k = 0; k < 3; k++) {
      const h = 4.5 - k;
      B.box('trim', cx - s, cy - s, cx + s, cy + s, zz, zz + h, trim);
      box(s, s, zz + h);
      zz += h;
      s *= 0.7;
    }
    B.cylinder('metal', cx, cy, zz, zz + c.h, s * 0.8, 0.04, 10, look.metal);
    box(1, 1, zz + c.h);
    return;
  }
  // Penthouse (and an antenna mast).
  const ix = Math.min(w * 0.22, 5);
  const iy = Math.min(d * 0.22, 5);
  const ph = R(5, 7);
  B.box('trim', r.x0 + ix, r.y0 + iy, r.x1 - ix, r.y1 - iy, z, z + ph, trim.map((v) => v * 0.82), 1, false);
  B.box('trim', r.x0 + ix - 0.2, r.y0 + iy - 0.2, r.x1 - ix + 0.2, r.y1 - iy + 0.2, z + ph, z + ph + 0.6, trim);
  const top = z + ph + 0.6;
  box(w / 2 - ix + 0.2, d / 2 - iy + 0.2, top);
  if (c.type === 'antenna') {
    B.cylinder('metal', cx, cy, top, top + c.h, 0.55, 0.12, 8, look.metal);
    B.cylinder('metal', cx, cy, top + c.h * 0.45, top + c.h * 0.45 + 0.3, 1.2, 1.2, 8, look.metal);
    box(1.2, 1.2, top + c.h);
  }
}
