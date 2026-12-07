// SANDBOX COPY of public/demo/facades.js (README_UI_3D.md, part D): the live sandbox draws the
// prototype's city with it. The demo keeps the original. Changed: mulberry32 comes from ../sim.js.
// Facade textures and materials for the procedural buildings (see architecture.js), drawn once on
// canvases at start-up. Each facade tile is 4 bays x 4 floors, 128 px per bay and per floor, and
// tiles seamlessly. Three canvases are drawn together:
// - colour (sRGB);
// - height, turned into a normal map, so sills, lintels and piers stand out and windows sit back;
// - "ORM": R = how much of the building's tint a pixel takes (1 on brick and stone, 0 on window
//   frames and on glass set in a wall), G = roughness, B = metalness.
// The tint is the vertex colour; the materials patch three.js so the R channel masks it.
import * as THREE from 'three';
import { mulberry32 } from '../sim.js';

const CELL = 128;

// Surface presets for the ORM canvas: t = tint mask, r = roughness, m = metalness.
const WALL = { t: 1, r: 0.9, m: 0 };
const MORTAR = { t: 0.55, r: 0.95, m: 0 };
const STONE = { t: 0, r: 0.8, m: 0 };
const PAINT = { t: 0, r: 0.5, m: 0 };
const TINTED_PAINT = { t: 1, r: 0.45, m: 0 };
const GLASS = { t: 0, r: 0.07, m: 0.6 };
const INSIDE = { t: 0, r: 0.12, m: 0.3 }; // blinds, curtains, lit rooms: seen through glass
const METAL = { t: 0, r: 0.4, m: 0.75 };
const WOOD = { t: 0, r: 0.6, m: 0 };

class Painter {
  constructor(w, h, seed) {
    this.w = w;
    this.h = h;
    this.rand = mulberry32(seed);
    const mk = () => {
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      return c.getContext('2d');
    };
    this.col = mk();
    this.hgt = mk();
    this.orm = mk();
  }
  // Fill a rectangle on the canvases given: c = CSS colour, h = height 0..1, s = surface preset.
  rect(x, y, w, h, { c, h: height, s }) {
    if (c) {
      this.col.fillStyle = c;
      this.col.fillRect(x, y, w, h);
    }
    if (height !== undefined) {
      const g = Math.round(height * 255);
      this.hgt.fillStyle = `rgb(${g},${g},${g})`;
      this.hgt.fillRect(x, y, w, h);
    }
    if (s) {
      this.orm.fillStyle = `rgb(${Math.round(s.t * 255)},${Math.round(s.r * 255)},${Math.round(s.m * 255)})`;
      this.orm.fillRect(x, y, w, h);
    }
  }
  // Vertical gradient, row by row, between two [r, g, b] colours.
  gradient(x, y, w, h, top, bottom, height, s) {
    this.rect(x, y, w, h, { h: height, s });
    for (let k = 0; k < h; k++) {
      const t = h > 1 ? k / (h - 1) : 0;
      const c = top.map((v, i) => Math.round(v + (bottom[i] - v) * t));
      this.col.fillStyle = `rgb(${c})`;
      this.col.fillRect(x, y + k, w, 1);
    }
  }
  // Running-bond brick (courses of 4 px, bricks 7 + 1 px) over a rectangle, in a light neutral that
  // the tint colours.
  brick(x0, y0, w, h) {
    this.rect(x0, y0, w, h, { c: '#d2cdc5', h: 0.35, s: MORTAR });
    for (let y = y0; y < y0 + h; y += 4) {
      const off = ((y - y0) / 4) % 2 ? 4 : 0;
      for (let x = x0 - off; x < x0 + w; x += 8) {
        const v = 212 + (this.rand() - 0.5) * 36;
        const warm = (this.rand() - 0.5) * 10;
        const bx = Math.max(x, x0);
        const bw = Math.min(x + 7, x0 + w) - bx;
        if (bw > 0) this.rect(bx, y, bw, 3, { c: `rgb(${v + warm},${v},${v - warm})`, h: 0.6 + this.rand() * 0.12, s: WALL });
      }
    }
  }
  // Glass in a window: dark, with a cooler top; sometimes blinds, curtains or a lit room behind.
  pane(x, y, w, h, { tone = [[98, 114, 132], [44, 54, 66]], room = true } = {}) {
    const r = this.rand();
    this.gradient(x, y, w, h, tone[0], tone[1], 0.08, GLASS);
    if (!room) return;
    if (r < 0.22) {
      const f = Math.round(h * (0.2 + this.rand() * 0.7));
      this.rect(x, y, w, f, { c: '#d6d0c2', s: INSIDE });
      for (let k = 2; k < f; k += 3) this.rect(x, y + k, w, 1, { c: '#b9b3a6' });
    } else if (r < 0.36) {
      const cc = ['#c9b48a', '#a64d3a', '#e8e1d0', '#6d7b8a', '#8c8f5e'][Math.floor(this.rand() * 5)];
      const cw = Math.round(w * (0.18 + this.rand() * 0.15));
      this.rect(x, y, cw, h, { c: cc, s: INSIDE });
      this.rect(x + w - cw, y, cw, h, { c: cc, s: INSIDE });
    } else if (r < 0.41) {
      this.gradient(x, y, w, h, [214, 180, 118], [150, 112, 70], 0.08, INSIDE);
    }
    this.rect(x, y, w, 3, { c: 'rgba(0,0,0,0.35)' }); // shadow of the head of the opening
  }
  // Normal map from the height canvas, plus fine grain on the tinted wall (height and colour).
  finish({ strength = 2.5, grain = 0.06, colorGrain = 0.07 } = {}) {
    const { w, h, rand } = this;
    const H = this.hgt.getImageData(0, 0, w, h).data;
    const O = this.orm.getImageData(0, 0, w, h).data;
    const colImg = this.col.getImageData(0, 0, w, h);
    const Cd = colImg.data;
    const hv = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const wall = O[i * 4] / 255;
      hv[i] = H[i * 4] / 255 + (rand() - 0.5) * grain * wall;
      const k = 1 + (rand() - 0.5) * colorGrain * (0.3 + wall);
      for (let j = 0; j < 3; j++) Cd[i * 4 + j] = Math.min(255, Cd[i * 4 + j] * k);
    }
    this.col.putImageData(colImg, 0, 0);
    const nc = document.createElement('canvas');
    nc.width = w;
    nc.height = h;
    const nctx = nc.getContext('2d');
    const img = nctx.createImageData(w, h);
    const wrap = (v, n) => ((v % n) + n) % n;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dx = (hv[y * w + wrap(x + 1, w)] - hv[y * w + wrap(x - 1, w)]) * strength;
        const dy = (hv[wrap(y + 1, h) * w + x] - hv[wrap(y - 1, h) * w + x]) * strength;
        const len = Math.hypot(dx, dy, 1);
        img.data.set([(-dx / len) * 127.5 + 127.5, (dy / len) * 127.5 + 127.5, (1 / len) * 127.5 + 127.5, 255], (y * w + x) * 4); // canvas rows run down, v runs up
      }
    }
    nctx.putImageData(img, 0, 0);
    return { map: this.col.canvas, normalMap: nc, orm: this.orm.canvas };
  }
}

// ---------------------------------------------------------------- facade styles (one cell = bay x floor)
function brickFacade() {
  const p = new Painter(512, 512, 31);
  p.brick(0, 0, 512, 512);
  for (let j = 0; j < 4; j++) {
    for (let i = 0; i < 4; i++) {
      const cx = i * CELL;
      const cy = j * CELL;
      const W = 48;
      const H = 74;
      const x = cx + 40;
      const y = cy + CELL - 36 - H;
      p.rect(x - 6, y - 9, W + 12, 9, { c: '#d8d1c4', h: 0.9, s: STONE }); // lintel
      p.rect(x - 6, y - 9, W + 12, 1, { c: '#efeae0', h: 0.95 });
      p.rect(x - 5, y + H, W + 10, 6, { c: '#d3ccbf', h: 0.95, s: STONE }); // sill
      p.rect(x - 5, y + H + 6, W + 10, 2, { c: 'rgba(0,0,0,0.25)' });
      p.rect(x, y, W, H, { c: '#ece9e2', h: 0.3, s: PAINT }); // sash frame
      const half = H / 2;
      p.pane(x + 4, y + 4, W - 8, half - 6);
      p.pane(x + 4, y + half + 2, W - 8, half - 6, { room: false });
      p.rect(x + W / 2 - 1, y + 4, 2, H - 8, { c: '#e4e1da', h: 0.3, s: PAINT }); // muntins: 2 over 2
      if (p.rand() < 0.12) {
        // window air conditioner in the lower sash
        p.rect(x + 10, y + H - 18, 28, 13, { c: '#c3c3bd', h: 0.85, s: { t: 0, r: 0.55, m: 0.3 } });
        for (let k = 0; k < 4; k++) p.rect(x + 12, y + H - 15 + k * 3, 24, 1, { c: '#8d8d88' });
      }
    }
  }
  return p.finish();
}

function stoneFacade() {
  const p = new Painter(512, 512, 32);
  p.rect(0, 0, 512, 512, { c: '#a9a49c', h: 0.5, s: MORTAR });
  for (let y = 0; y < 512; y += 16) {
    const off = (y / 16) % 2 ? 16 : 0;
    for (let x = -off; x < 512; x += 32) {
      const v = 212 + (p.rand() - 0.5) * 16;
      const bx = Math.max(x, 0);
      p.rect(bx, y, Math.min(x + 31, 512) - bx, 15, { c: `rgb(${v},${v - 3},${v - 7})`, h: 0.72, s: WALL });
    }
  }
  for (let j = 0; j < 4; j++) {
    const cy = j * CELL;
    p.rect(0, cy + CELL - 24, 512, 5, { c: '#dfdbd4', h: 0.9, s: WALL }); // string course
    for (let i = 0; i < 4; i++) {
      const cx = i * CELL;
      const W = 54;
      const H = 80;
      const x = cx + 37;
      const y = cy + CELL - 30 - H;
      p.rect(x - 7, y - 7, W + 14, H + 7, { c: '#dcd8d1', h: 0.85, s: WALL }); // surround
      p.rect(x - 11, y - 16, W + 22, 8, { c: '#e2ded7', h: 1, s: WALL }); // hood
      p.rect(x - 11, y - 8, W + 22, 2, { c: 'rgba(0,0,0,0.3)' });
      p.rect(x - 9, y + H, W + 18, 6, { c: '#dfdbd4', h: 1, s: WALL }); // sill
      p.rect(x, y, W, H, { c: '#3a3631', h: 0.3, s: PAINT }); // dark bronze frame
      p.pane(x + 3, y + 3, W - 6, H / 2 - 4);
      p.pane(x + 3, y + H / 2 + 1, W - 6, H / 2 - 4, { room: false });
    }
  }
  return p.finish({ strength: 2 });
}

function officeFacade() {
  const p = new Painter(512, 512, 33);
  for (let j = 0; j < 4; j++) {
    for (let i = 0; i < 4; i++) {
      const cx = i * CELL;
      const cy = j * CELL;
      p.rect(cx, cy, CELL, CELL, { c: '#d6d4cf', h: 0.8, s: { t: 1, r: 0.75, m: 0 } }); // precast panels
      p.rect(cx, cy + 92, CELL, 1, { c: '#b7b4ae', h: 0.6 });
      p.rect(cx, cy, 1, CELL, { c: '#c4c1bb', h: 0.6 });
      p.rect(cx, cy + 10, CELL, 82, { h: 0.4 });
      for (const [x0, w] of [[cx, 64], [cx + 64, 64]]) {
        p.pane(x0 + 2, cy + 12, w - 4, 78, { tone: [[128, 146, 150], [62, 76, 78]] });
      }
      for (const x of [cx, cx + 63, cx + 126]) p.rect(x, cy + 10, 3, 82, { c: '#2f3338', h: 0.55, s: METAL }); // mullions
      p.rect(cx, cy + 10, CELL, 2, { c: '#2f3338', h: 0.55, s: METAL });
      p.rect(cx, cy + 90, CELL, 2, { c: '#2f3338', h: 0.55, s: METAL });
    }
  }
  return p.finish({ grain: 0.03 });
}

function decoFacade() {
  const p = new Painter(512, 512, 34);
  for (let j = 0; j < 4; j++) {
    for (let i = 0; i < 4; i++) {
      const cx = i * CELL;
      const cy = j * CELL;
      p.rect(cx, cy, CELL, CELL, { c: '#cfcac2', h: 0.55, s: WALL });
      for (const x of [cx, cx + CELL - 16]) {
        p.rect(x, cy, 16, CELL, { c: '#d8d4cd', h: 1, s: WALL }); // piers
        p.rect(x + (x === cx ? 1 : 13), cy, 2, CELL, { c: '#cfcac1', h: 0.85 }); // flutes
      }
      // bronze spandrels with a chevron, and the window between them
      const bronze = { c: '#4b3c2b', h: 0.5, s: { t: 0, r: 0.45, m: 0.55 } };
      p.rect(cx + 18, cy, 92, 10, bronze);
      p.rect(cx + 18, cy + 100, 92, 28, bronze);
      for (let k = 0; k < 92; k += 2) {
        const yy = cy + 106 + Math.abs(((k / 2) % 12) - 6) * 2;
        p.rect(cx + 18 + k, yy, 2, 3, { c: '#8a6d45', h: 0.6 });
      }
      p.rect(cx + 18, cy + 10, 92, 90, { c: '#3a2f24', h: 0.3, s: { t: 0, r: 0.45, m: 0.5 } }); // frame
      p.pane(cx + 21, cy + 13, 42, 18, { room: false }); // transom lights
      p.pane(cx + 65, cy + 13, 42, 18, { room: false });
      p.pane(cx + 21, cy + 34, 42, 63);
      p.pane(cx + 65, cy + 34, 42, 63);
    }
  }
  return p.finish({ strength: 2.2 });
}

function glassFacade() {
  const p = new Painter(512, 512, 35);
  for (let j = 0; j < 4; j++) {
    for (let i = 0; i < 4; i++) {
      const cx = i * CELL;
      const cy = j * CELL;
      const k = 0.94 + p.rand() * 0.12; // panel-to-panel variation in reflection
      const g = (c) => c.map((v) => Math.round(v * k));
      p.gradient(cx, cy, CELL, 98, g([214, 220, 228]), g([186, 196, 206]), 0.45, { t: 1, r: 0.05, m: 0.95 }); // vision glass
      if (p.rand() < 0.15) p.rect(cx, cy, CELL, Math.round(20 + p.rand() * 50), { c: g([150, 156, 160]), s: { t: 1, r: 0.12, m: 0.7 } }); // blinds behind
      p.gradient(cx, cy + 98, CELL, 30, g([120, 130, 142]), g([108, 118, 130]), 0.45, { t: 1, r: 0.1, m: 0.8 }); // spandrel
      p.rect(cx, cy, 3, CELL, { c: '#c2c6c9', h: 0.85, s: { t: 0, r: 0.35, m: 0.9 } });
      p.rect(cx + 125, cy, 3, CELL, { c: '#c2c6c9', h: 0.85, s: { t: 0, r: 0.35, m: 0.9 } });
      p.rect(cx, cy + 97, CELL, 3, { c: '#c2c6c9', h: 0.85, s: { t: 0, r: 0.35, m: 0.9 } });
      p.rect(cx, cy + 126, CELL, 2, { c: '#aeb3b7', h: 0.85, s: { t: 0, r: 0.35, m: 0.9 } });
    }
  }
  return p.finish({ grain: 0, colorGrain: 0.02 });
}

function blankBrick() {
  const p = new Painter(256, 256, 36);
  p.brick(0, 0, 256, 256);
  // patches of repointing and weathering
  for (let k = 0; k < 7; k++) {
    const x = Math.floor(p.rand() * 220);
    const y = Math.floor(p.rand() * 220);
    p.col.fillStyle = `rgba(${p.rand() < 0.5 ? '0,0,0' : '255,255,255'},${0.04 + p.rand() * 0.05})`;
    p.col.fillRect(x, y, 20 + p.rand() * 60, 12 + p.rand() * 40);
  }
  return p.finish();
}

// Ground floors: 4 shop bays (top half) and 4 lobby bays (bottom half).
function streetAtlas() {
  const p = new Painter(512, 256, 37);
  const frame = { c: '#d4d4d4', h: 0.5, s: TINTED_PAINT };
  for (let i = 0; i < 4; i++) {
    const x = i * CELL;
    // ---- shops (canvas rows 0..127)
    p.rect(x, 0, CELL, CELL, { c: '#cfc8bb', h: 0.9, s: STONE });
    p.rect(x, 0, CELL, 8, { c: '#ddd7cb', h: 1, s: STONE });
    if (i !== 2) {
      p.rect(x + 9, 8, 110, 24, { c: '#e4e4e4', h: 0.75, s: TINTED_PAINT }); // sign board
      const n = 5 + Math.floor(p.rand() * 5);
      const lx = x + 64 - n * 4;
      for (let k = 0; k < n; k++) p.rect(lx + k * 8, 15, 6, 10, { c: p.rand() < 0.5 ? '#f3ecd8' : '#e9c46a', h: 0.85, s: PAINT });
    }
    if (i === 0) {
      // display window and a glazed door
      p.rect(x + 9, 112, 82, 16, { c: '#cfcfcf', h: 0.7, s: TINTED_PAINT });
      p.rect(x + 9, 32, 82, 80, frame);
      p.pane(x + 13, 36, 74, 14, { room: false });
      p.pane(x + 13, 53, 74, 56, { tone: [[96, 108, 120], [52, 58, 64]], room: false });
      for (let k = 0; k < 9; k++) p.rect(x + 16 + p.rand() * 60, 80 + p.rand() * 22, 6 + p.rand() * 8, 5 + p.rand() * 6, { c: `hsl(${p.rand() * 360},35%,${45 + p.rand() * 20}%)`, s: INSIDE }); // goods
      p.rect(x + 91, 32, 28, 96, frame);
      p.pane(x + 95, 38, 20, 86, { tone: [[70, 80, 92], [30, 36, 42]], room: false });
      p.rect(x + 111, 80, 2, 10, { c: '#c9a227', h: 0.9, s: METAL });
    } else if (i === 1) {
      // roll-down shutter
      p.rect(x + 9, 32, 110, 96, { c: '#9aa0a5', h: 0.55, s: { t: 0, r: 0.5, m: 0.6 } });
      p.rect(x + 9, 32, 110, 7, { c: '#7d8388', h: 0.7, s: METAL });
      for (let y = 42; y < 128; y += 4) p.rect(x + 9, y, 110, 1, { c: '#80868b', h: 0.45 });
      const ctx = p.col;
      ctx.lineWidth = 3;
      ctx.lineCap = 'round';
      for (let k = 0; k < 3; k++) {
        ctx.strokeStyle = ['#d94a64', '#2c7be5', '#f2c14e', '#1d1d1d', '#3fb68b'][Math.floor(p.rand() * 5)];
        ctx.beginPath();
        let gx = x + 20 + p.rand() * 70;
        let gy = 70 + p.rand() * 40;
        ctx.moveTo(gx, gy);
        for (let s = 0; s < 5; s++) {
          gx += 4 + p.rand() * 6;
          gy += (p.rand() - 0.5) * 18;
          ctx.quadraticCurveTo(gx - 3, gy - 10, gx, gy);
        }
        ctx.stroke();
      }
    } else if (i === 2) {
      // a front door with a transom, and a barred window
      for (let y = 8; y < 128; y += 12) p.rect(x, y, CELL, 1, { c: '#aaa293', h: 0.7 });
      p.rect(x + 15, 20, 44, 6, { c: '#e3ddd1', h: 1, s: STONE });
      p.rect(x + 18, 26, 38, 102, { c: '#3a2a1f', h: 0.3, s: WOOD });
      p.pane(x + 20, 28, 34, 10, { room: false });
      p.rect(x + 20, 40, 34, 88, { c: '#5a3e2b', h: 0.35, s: WOOD });
      for (const [px, py] of [[23, 46], [39, 46], [23, 88], [39, 88]]) p.rect(x + px, py, 12, 34, { c: '#664a35', h: 0.45, s: WOOD });
      p.rect(x + 49, 84, 3, 3, { c: '#c9a227', h: 0.9, s: METAL });
      p.rect(x + 68, 40, 42, 54, { c: '#ebe8e0', h: 0.3, s: PAINT });
      p.pane(x + 71, 43, 36, 48);
      for (let k = 0; k < 6; k++) p.rect(x + 73 + k * 6, 40, 2, 54, { c: '#1f1f1f', h: 0.8, s: METAL });
      p.rect(x + 64, 94, 50, 5, { c: '#e3ddd1', h: 1, s: STONE });
    } else {
      // café: full-height glazing with a lit room
      p.rect(x + 9, 32, 110, 96, frame);
      for (const [px, pw] of [[13, 32], [49, 30], [83, 32]]) {
        p.gradient(x + px, 36, pw, 88, [226, 190, 130], [130, 92, 60], 0.08, INSIDE);
        p.rect(x + px, 36, pw, 3, { c: 'rgba(0,0,0,0.3)' });
      }
      for (let k = 0; k < 6; k++) p.rect(x + 16 + p.rand() * 90, 96 + p.rand() * 16, 8, 14, { c: '#3b2a20', s: INSIDE }); // chairs
    }
    for (const px of [x, x + CELL - 9]) p.rect(px, 8, 9, 120, { c: '#cfc8bb', h: 0.95, s: STONE }); // piers

    // ---- lobbies (canvas rows 128..255): 6 m tall glass walls
    const y0 = CELL;
    p.rect(x, y0, CELL, 10, { c: '#e6e2da', h: 1, s: WALL });
    p.gradient(x, y0 + 10, CELL, 110, [168, 176, 182], [104, 112, 120], 0.15, { t: 0, r: 0.06, m: 0.55 });
    p.gradient(x, y0 + 46, CELL, 74, [222, 214, 196], [150, 142, 128], 0.15, INSIDE); // lit lobby
    const mullion = { c: '#3a3f44', h: 0.6, s: METAL };
    const step = i === 3 ? 64 : 42;
    for (let mx = 0; mx <= CELL; mx += step) p.rect(x + Math.min(mx, CELL - 3), y0 + 10, 3, 110, mullion);
    p.rect(x, y0 + 44, CELL, 3, mullion);
    if (i === 1) {
      p.rect(x + 34, y0 + 66, 60, 6, { c: '#2b2f33', h: 0.9, s: METAL }); // revolving door
      p.rect(x + 40, y0 + 72, 48, 48, { c: '#5a4a32', h: 0.5, s: METAL });
      p.pane(x + 44, y0 + 76, 40, 44, { tone: [[120, 128, 134], [70, 76, 82]], room: false });
      p.rect(x + 63, y0 + 76, 2, 44, { c: '#5a4a32', h: 0.6 });
    }
    if (i === 2) for (const px of [x, x + CELL - 22]) p.rect(px, y0 + 10, 22, 110, { c: '#ebe7e0', h: 1, s: WALL }); // stone piers
    p.rect(x, y0 + 120, CELL, 8, { c: '#3d3d40', h: 0.9, s: { t: 0, r: 0.3, m: 0 } }); // granite base
  }
  return p.finish({ grain: 0.03 });
}

// Roofing: gravel and membrane, with tar seams (tinted per building by the vertex colour).
function roofTexture() {
  const N = 256;
  const rand = mulberry32(38);
  const c = document.createElement('canvas');
  c.width = c.height = N;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(N, N);
  for (let i = 0; i < N * N; i++) {
    const v = 190 + (rand() - 0.5) * 50 + (rand() < 0.04 ? -50 : 0);
    img.data.set([v, v, v * 0.98, 255], i * 4);
  }
  ctx.putImageData(img, 0, 0);
  ctx.fillStyle = 'rgba(30,30,30,0.35)';
  for (let k = 0; k < 6; k++) ctx.fillRect(0, Math.floor(rand() * N), N, 2);
  for (let k = 0; k < 5; k++) {
    ctx.fillStyle = `rgba(0,0,0,${0.05 + rand() * 0.08})`;
    ctx.beginPath();
    ctx.ellipse(rand() * N, rand() * N, 10 + rand() * 40, 8 + rand() * 30, rand() * 3, 0, Math.PI * 2);
    ctx.fill();
  }
  return c;
}

// The tint (vertex colour) applies where the ORM texture's red channel says so.
function maskTint(shader) {
  shader.fragmentShader = shader.fragmentShader.replace(
    '#include <color_fragment>',
    `#if defined( USE_COLOR )
      diffuseColor.rgb *= mix( vec3( 1.0 ), vColor, texture2D( roughnessMap, vRoughnessMapUv ).r );
    #endif`,
  );
}

/** Materials keyed like the buckets of buildArchitecture(). */
export function buildingMaterials(renderer) {
  const aniso = renderer.capabilities.getMaxAnisotropy();
  const tex = (canvas, srgb) => {
    const t = new THREE.CanvasTexture(canvas);
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.anisotropy = aniso;
    return t;
  };
  const facade = ({ map, normalMap, orm }, normalScale = 1) => {
    const ormTex = tex(orm, false); // roughness (G) and metalness (B) share it, and the tint mask (R)
    const m = new THREE.MeshStandardMaterial({
      map: tex(map, true),
      normalMap: tex(normalMap, false),
      normalScale: new THREE.Vector2(normalScale, normalScale),
      roughnessMap: ormTex,
      metalnessMap: ormTex,
      roughness: 1,
      metalness: 1,
      vertexColors: true,
    });
    m.onBeforeCompile = maskTint;
    return m;
  };
  const street = facade(streetAtlas());
  street.map.wrapT = street.normalMap.wrapT = street.roughnessMap.wrapT = THREE.ClampToEdgeWrapping;
  return {
    brick: facade(brickFacade()),
    stone: facade(stoneFacade()),
    office: facade(officeFacade()),
    deco: facade(decoFacade()),
    glass: facade(glassFacade(), 0.4),
    blank: facade(blankBrick()),
    street,
    roof: new THREE.MeshStandardMaterial({ map: tex(roofTexture(), true), roughness: 0.95, vertexColors: true }),
    trim: new THREE.MeshStandardMaterial({ roughness: 0.85, vertexColors: true }),
    metal: new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.6, vertexColors: true }),
  };
}
