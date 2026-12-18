// Synthetic city + traffic simulation for the Predict-to-Plan 3D demo.
// Pure logic (no DOM, no three.js) so it can be unit-tested in Node.
//
// SANDBOX COPY of public/demo/sim.js. The demo keeps the original. Added:
// - world.egoControl: when set, it gives the ego's acceleration (the autopilot following the A*
//   plan); when it returns null, the ego falls back to the demo's IDM;
// - desiredSpeed(V) and stopLineAhead(V): the speed limit and the stop line the IDM uses;
// - egoStopTarget(V, { lights }): where the ego must stop (a red light counts until the ego's centre
//   has crossed the line, because that is when a violation is counted). The autopilot asks with
//   lights: false: the planner gets the lights as stop lines that hold while they are red
//   (src/sandbox/live_decision.py, signal_constraints);
// - stats.egoRedLightViolations.
// Coordinates follow the Waymo convention: x = east, y = north, metres, heading in radians.

export const LANE_W = 3.6;
export const ROAD_HALF = 4.5;
export const SPACING = 70;
export const JUNCTION_HALF = 8.5;
const GRID = [-2, -1, 0, 1, 2];
/** Distance from the centre to the outermost roads, and to the edge of the outer blocks (m). */
export const GRID_EXTENT = Math.max(...GRID) * SPACING;
export const CITY_EDGE = GRID_EXTENT + 60;
export const IDM = { a: 1.6, b: 2.2, s0: 2.2, T: 1.3 };
export const LIGHT = { green: 5, yellow: 3, allRed: 1.5 };
// Every non-ego vehicle is a Renault Clio IV in the 3D view, so the sim uses its footprint (metres).
export const NPC_LENGTH = 4.06;
export const NPC_WIDTH = 1.73;

const APPROACH_ORDER = ['E', 'N', 'W', 'S'];
export const LIGHT_LONG = { green: 10, yellow: 3, allRed: 2 };

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A STOP is served by standing (up to STOP_SPEED) for STOP_SECONDS within STOP_WINDOW metres of the line. */
export const STOP_WINDOW = 6;
export const STOP_SPEED = 0.3;
export const STOP_SECONDS = 2;
/** Times a pedestrian plans a new way round a car before just waiting for it to move. */
const MAX_REPLANS = 4;

function travelDir(ux, uy) {
  if (Math.abs(ux) > Math.abs(uy)) return ux > 0 ? 'E' : 'W';
  return uy > 0 ? 'N' : 'S';
}

function withLengths(obj) {
  const cum = [0];
  for (let i = 1; i < obj.pts.length; i++) {
    const a = obj.pts[i - 1];
    const b = obj.pts[i];
    cum.push(cum[i - 1] + Math.hypot(b.x - a.x, b.y - a.y));
  }
  obj.cum = cum;
  obj.length = cum[cum.length - 1];
  return obj;
}

/** Position and heading at arc length s along a polyline ({pts, cum, length}). */
export function pointAt(path, s) {
  const { pts, cum, length } = path;
  const ss = Math.min(Math.max(s, 0), length);
  let lo = 0;
  let hi = cum.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (cum[mid] <= ss) lo = mid;
    else hi = mid;
  }
  const a = pts[lo];
  const b = pts[hi];
  const seg = cum[hi] - cum[lo] || 1e-9;
  const t = (ss - cum[lo]) / seg;
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, heading: Math.atan2(b.y - a.y, b.x - a.x) };
}

/** 5x5 grid of signalised intersections, one lane per direction, right-hand traffic. */
export function buildCity({ extended = false } = {}) {
  const inters = [];
  const interMap = new Map();
  for (const i of GRID) {
    for (const j of GRID) {
      const it = { id: `${i},${j}`, i, j, x: i * SPACING, y: j * SPACING, approaches: [], offset: (i + 1) * 7 + (j + 1) * 4, stop: extended && (i * 3 + j * 5 + 40) % 3 === 1, main: null };
      // Priority junction: no light, the main axis flows and the cross street has a stop sign.
      if (extended && !it.stop && (i * 7 + j * 3 + 50) % 2 === 1) it.main = (i + j) % 2 ? 'EW' : 'NS';
      inters.push(it);
      interMap.set(it.id, it);
    }
  }

  const roads = [];
  for (const a of inters) {
    for (const b of inters) {
      if ((b.i === a.i + 1 && b.j === a.j) || (b.j === a.j + 1 && b.i === a.i)) roads.push([a, b]);
    }
  }

  const lanes = [];
  const addLane = (lane) => {
    lane.id = lanes.length;
    lane.next = [];
    lane.prev = [];
    withLengths(lane);
    lanes.push(lane);
    return lane;
  };

  // Road lanes: one per direction, offset to the right of the centre line.
  for (const [a, b] of roads) {
    for (const [p, q] of [[a, b], [b, a]]) {
      const dx = q.x - p.x;
      const dy = q.y - p.y;
      const len = Math.hypot(dx, dy);
      const ux = dx / len;
      const uy = dy / len;
      const rx = uy;
      const ry = -ux;
      const off = LANE_W / 2;
      const sx = p.x + ux * JUNCTION_HALF + rx * off;
      const sy = p.y + uy * JUNCTION_HALF + ry * off;
      const ex = q.x - ux * JUNCTION_HALF + rx * off;
      const ey = q.y - uy * JUNCTION_HALF + ry * off;
      const n = Math.max(2, Math.ceil((len - 2 * JUNCTION_HALF) / 5));
      const pts = [];
      for (let k = 0; k <= n; k++) {
        const t = k / n;
        pts.push({ x: sx + (ex - sx) * t, y: sy + (ey - sy) * t });
      }
      const travel = travelDir(ux, uy);
      addLane({ kind: 'road', pts, from: p.id, to: q.id, dir: { x: ux, y: uy }, travel, approachKey: `${q.id}:${travel}`, speedLimit: 12.5 });
    }
  }

  // Connector lanes inside each junction (straight, left, right; no U-turns).
  for (const it of inters) {
    const incoming = lanes.filter((l) => l.kind === 'road' && l.to === it.id);
    const outgoing = lanes.filter((l) => l.kind === 'road' && l.from === it.id);
    it.approaches = APPROACH_ORDER.filter((d) => incoming.some((l) => l.travel === d));
    for (const lin of incoming) {
      for (const lout of outgoing) {
        if (lout.to === lin.from) continue;
        const dot = lin.dir.x * lout.dir.x + lin.dir.y * lout.dir.y;
        const cross = lin.dir.x * lout.dir.y - lin.dir.y * lout.dir.x;
        const turn = dot > 0.5 ? 'straight' : cross > 0 ? 'left' : 'right';
        const p0 = lin.pts[lin.pts.length - 1];
        const p3 = lout.pts[0];
        const d = Math.hypot(p3.x - p0.x, p3.y - p0.y);
        const k = turn === 'straight' ? d / 3 : d * 0.39; // 0.39 * chord ~ circular arc for 90 degrees
        const p1 = { x: p0.x + lin.dir.x * k, y: p0.y + lin.dir.y * k };
        const p2 = { x: p3.x - lout.dir.x * k, y: p3.y - lout.dir.y * k };
        const pts = [];
        for (let m = 0; m <= 24; m++) {
          const t = m / 24;
          const u = 1 - t;
          pts.push({
            x: u * u * u * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t * t * t * p3.x,
            y: u * u * u * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t * t * t * p3.y,
          });
        }
        const c = addLane({ kind: 'connector', pts, inter: it.id, turn, speedLimit: turn === 'straight' ? 11 : turn === 'left' ? 7 : 5.5 });
        lin.next.push(c.id);
        c.prev.push(lin.id);
        c.next.push(lout.id);
        lout.prev.push(c.id);
      }
    }
  }

  // City blocks (for buildings / sidewalks) and pedestrian loops around the inner blocks.
  // Inner blocks have a road on all four sides; the outer ring runs out to CITY_EDGE.
  const edges = [-CITY_EDGE, ...GRID.map((g) => g * SPACING), CITY_EDGE];
  const n = edges.length - 1;
  const parks = new Set(['2,3', '4,1']); // the one next to the ego's start, plus one more
  const blocks = [];
  for (let a = 0; a < n; a++) {
    for (let b = 0; b < n; b++) {
      const inner = a >= 1 && a <= n - 2 && b >= 1 && b <= n - 2;
      blocks.push({ x0: edges[a], x1: edges[a + 1], y0: edges[b], y1: edges[b + 1], inner, park: parks.has(`${a},${b}`) });
    }
  }
  const pedLoops = blocks
    .filter((bl) => bl.inner)
    .map((bl) => {
      const m = ROAD_HALF + 1.3;
      const x0 = bl.x0 + m;
      const x1 = bl.x1 - m;
      const y0 = bl.y0 + m;
      const y1 = bl.y1 - m;
      const loop = withLengths({ pts: [{ x: x0, y: y0 }, { x: x1, y: y0 }, { x: x1, y: y1 }, { x: x0, y: y1 }, { x: x0, y: y0 }] });
      // Block corner (the junction centre) next to each loop corner, for the crosswalk mirroring.
      loop.junctions = [[bl.x0, bl.y0], [bl.x1, bl.y0], [bl.x1, bl.y1], [bl.x0, bl.y1]];
      return loop;
    });

  // The zebra at each end of each road (drawn in city3d/city-map-3d.ts): as a polygon, for the models.
  const crosswalks = [];
  for (const [a, b] of roads) {
    for (const [p, q] of [[a, b], [b, a]]) {
      const len = Math.hypot(q.x - p.x, q.y - p.y);
      const ux = (q.x - p.x) / len;
      const uy = (q.y - p.y) / len;
      const near = ROAD_HALF + 0.5;
      const far = JUNCTION_HALF - 0.7;
      const w = LANE_W;
      crosswalks.push(
        [[near, -w], [far, -w], [far, w], [near, w]].map(([along, side]) => [p.x + ux * along - uy * side, p.y + uy * along + ux * side]),
      );
    }
  }

  return { inters, interMap, roads, lanes, blocks, pedLoops, crosswalks, extended };
}

/** Protected phase per approach: green -> yellow -> all-red, cycling through the approaches. */
export function lightState(city, approachKey, t) {
  const sep = approachKey.lastIndexOf(':');
  const it = city.interMap.get(approachKey.slice(0, sep));
  const travel = approachKey.slice(sep + 1);
  if (it.main) return it.main.includes(travel) ? 'free' : 'stop';
  if (it.stop) return 'stop';
  const T = city.extended ? LIGHT_LONG : LIGHT;
  const slot = T.green + T.yellow + T.allRed;
  const period = it.approaches.length * slot;
  const local = (((t + it.offset) % period) + period) % period;
  const idx = Math.floor(local / slot);
  if (it.approaches[idx] !== travel) return 'red';
  const w = local - idx * slot;
  if (w < T.green) return 'green';
  if (w < T.green + T.yellow) return 'yellow';
  return 'red';
}

/** Intelligent Driver Model acceleration. gap = bumper-to-bumper distance to the leader. */
export function idmAccel(v, v0, gap, vLead) {
  const free = 1 - Math.pow(v / Math.max(v0, 0.5), 4);
  let acc = IDM.a * free;
  if (Number.isFinite(gap)) {
    const sStar = IDM.s0 + Math.max(0, v * IDM.T + (v * (v - vLead)) / (2 * Math.sqrt(IDM.a * IDM.b)));
    acc -= IDM.a * Math.pow(sStar / Math.max(gap, 0.05), 2);
  }
  return Math.max(-9, Math.min(IDM.a, acc));
}

/**
 * A* over the lane graph. Nodes are lanes; g = driven distance to the END of the lane.
 * Heuristic = straight-line distance from the lane end to the goal (admissible).
 * Returns { lanes: [...lane ids after the current one, ending with toLane], length, expanded }.
 */
export function aStarRoute(city, fromLane, fromS, toLane, toS) {
  const L = city.lanes;
  if (fromLane === toLane && toS >= fromS - 0.01) return { lanes: [], length: toS - fromS, expanded: [fromLane] };
  const goal = pointAt(L[toLane], toS);
  const h = (id) => {
    const p = L[id].pts[L[id].pts.length - 1];
    return Math.hypot(p.x - goal.x, p.y - goal.y);
  };
  const start = L[fromLane].length - fromS;
  const open = [{ id: fromLane, g: start, f: start + h(fromLane) }];
  const best = new Map([[fromLane, start]]);
  const came = new Map();
  const closed = new Set();
  const expanded = [];
  let found = null;
  while (open.length) {
    let bi = 0;
    for (let i = 1; i < open.length; i++) if (open[i].f < open[bi].f) bi = i;
    const cur = open.splice(bi, 1)[0];
    if (cur.id === 'GOAL') {
      found = cur;
      break;
    }
    if (closed.has(cur.id)) continue;
    closed.add(cur.id);
    expanded.push(cur.id);
    for (const nx of L[cur.id].next) {
      if (nx === toLane) {
        const total = cur.g + toS;
        open.push({ id: 'GOAL', g: total, f: total, parent: cur.id });
      }
      const g = cur.g + L[nx].length;
      if (g < (best.get(nx) ?? Infinity)) {
        best.set(nx, g);
        came.set(nx, cur.id);
        open.push({ id: nx, g, f: g + h(nx) });
      }
    }
  }
  if (!found) return null;
  const lanes = [toLane];
  let k = found.parent;
  while (k !== fromLane) {
    lanes.unshift(k);
    k = came.get(k);
  }
  return { lanes, length: found.g, expanded };
}

/** Snap a point to the nearest road lane (connectors excluded). */
export function snapToRoad(city, x, y, maxDist = 14) {
  let best = null;
  for (const lane of city.lanes) {
    if (lane.kind !== 'road') continue;
    for (let i = 1; i < lane.pts.length; i++) {
      const a = lane.pts[i - 1];
      const b = lane.pts[i];
      const abx = b.x - a.x;
      const aby = b.y - a.y;
      const len2 = abx * abx + aby * aby;
      const t = Math.max(0, Math.min(1, ((x - a.x) * abx + (y - a.y) * aby) / len2));
      const px = a.x + abx * t;
      const py = a.y + aby * t;
      const d = Math.hypot(x - px, y - py);
      if (!best || d < best.dist) best = { lane: lane.id, s: lane.cum[i - 1] + t * Math.sqrt(len2), dist: d };
    }
  }
  if (!best || best.dist > maxDist) return null;
  const lane = city.lanes[best.lane];
  best.s = Math.min(Math.max(best.s, 3), lane.length - 3);
  return { ...best, ...pointAt(lane, best.s) };
}

export class World {
  constructor({ seed = 11, agents = 18, extended = false, guards = true } = {}) {
    this.extended = extended;
    /** The ego's safety guards (stop-line braking, pedestrian guard). Off: measure the planner alone. */
    this.guards = guards;
    /** How often and for how long each guard overrode what the planner asked for. */
    this.guardStats = { stopLine: 0, stopLineS: 0, pedestrian: 0, pedestrianS: 0 };
    this.guardActive = { stopLine: false, pedestrian: false };
    this.crossProb = extended ? 0.95 : 0.6;
    this.city = buildCity({ extended });
    this.eventRand = mulberry32(seed + 104729);
    this.nextEvent = 12;
    this.events = [];
    this.rand = mulberry32(seed);
    this.t = 0;
    this.vehicles = [];
    this.peds = [];
    this.pedRand = mulberry32(seed + 7919);
    /** pedestrian id -> { uses, target: [x, y] } from the pedestrian model (set by the autopilot). */
    this.pedIntent = new Map();
    this.status = 'cruise'; // cruise | preview | driving | arrived | noroute
    this.dest = null;
    this.route = null;
    this.arrivedAt = 0;
    this.stats = { redLightViolations: 0, egoRedLightViolations: 0, stopSignRuns: 0, egoStopSignRuns: 0, events: 0 };
    /** (V) => acceleration (m/s2) of the ego, or null for the IDM. */
    this.egoControl = null;

    const roadLanes = this.city.lanes.filter((l) => l.kind === 'road');
    const egoLane = roadLanes.find((l) => l.from === '-1,0' && l.to === '0,0');
    this.ego = this.#add({ isEgo: true, lane: egoLane.id, s: 18, length: 5.1, width: 2.0, v: 0 });

    let tries = 0;
    while (this.vehicles.length < agents + 1 && tries++ < 2000) {
      const lane = roadLanes[Math.floor(this.rand() * roadLanes.length)];
      const s = 6 + this.rand() * (lane.length - 12);
      if (this.vehicles.some((v) => v.lane === lane.id && Math.abs(v.s - s) < 16)) continue;
      this.rand(); // formerly a random length; still drawn so each seed spawns the same traffic
      this.#add({ lane: lane.id, s, length: NPC_LENGTH, width: NPC_WIDTH, v: 3 + this.rand() * 6, color: Math.floor(this.rand() * 7) });
    }

    this.city.pedLoops.forEach((loop, i) => {
      for (let k = 0; k < 2; k++) {
        this.peds.push({ id: i * 2 + k, loop: i, u: this.rand() * loop.length, speed: 1.1 + this.rand() * 0.5, dir: k === 0 ? 1 : -1, v: 0, cross: null, x: 0, y: 0, heading: 0 });
      }
    });
    if (extended) this.#spawnExtended(roadLanes);
    this.#updatePeds(0);
  }

  /** More pedestrians (some jaywalk), cyclists, and vehicles that are parked in the lane and pull out later. */
  #spawnExtended(roadLanes) {
    const loops = this.city.pedLoops;
    let id = loops.length * 2;
    loops.forEach((loop, i) => {
      this.peds.push({ id: id++, loop: i, u: this.pedRand() * loop.length, speed: 1.0 + this.pedRand() * 0.6, dir: this.pedRand() < 0.5 ? 1 : -1, v: 0, cross: null, x: 0, y: 0, heading: 0 });
    });
    for (const p of this.peds) {
      p.jay = this.pedRand() < 0.3;
      p.speed = 1.25 + this.pedRand() * 0.15; // everyone walks at a similar pace
    }
    const free = (lane, s, gap) => !this.vehicles.some((v) => v.lane === lane.id && Math.abs(v.s - s) < gap);
    let placed = 0;
    for (let tries = 0; placed < 6 && tries < 800; tries++) {
      const lane = roadLanes[Math.floor(this.eventRand() * roadLanes.length)];
      const s = 12 + this.eventRand() * (lane.length - 24);
      if (!free(lane, s, 18)) continue;
      this.#add({ lane: lane.id, s, length: 1.8, width: 0.6, v: 3 + this.eventRand() * 1.5, kind: 'cyclist', vmax: 4 + this.eventRand() * 1.8 });
      placed++;
    }
    placed = 0;
    for (let tries = 0; placed < 4 && tries < 500; tries++) {
      const lane = roadLanes[Math.floor(this.eventRand() * roadLanes.length)];
      const s = 15 + this.eventRand() * (lane.length - 30);
      if (!free(lane, s, 25)) continue;
      this.#add({ lane: lane.id, s, length: NPC_LENGTH, width: NPC_WIDTH, v: 0, color: Math.floor(this.eventRand() * 7), parked: true, leaveAt: 10 + this.eventRand() * 30 });
      placed++;
    }
  }

  /** Random events that make the ego's life harder: a leader that brakes hard, or one that stops in the lane. */
  #runEvents() {
    if (!this.extended || this.t < this.nextEvent) return;
    this.nextEvent = this.t + 10 + this.eventRand() * 15;
    const ego = this.ego;
    if (ego.v < 3) return; // events surprise a moving ego, not one already waiting in a queue
    const L = this.city.lanes;
    const ahead = [];
    for (const seg of this.#pathAhead(ego, 70)) {
      for (const W of this.vehicles) {
        if (W === ego || W.halt || W.parked || W.v < 3 || W.lane !== seg.lane) continue;
        const d = seg.start + W.s;
        if (d > 12 && d < 60 && L[W.lane].kind === 'road') ahead.push(W);
      }
    }
    if (!ahead.length) return;
    const target = ahead[Math.floor(this.eventRand() * ahead.length)];
    const hard = this.eventRand() < 0.6;
    target.halt = hard ? { kind: 'brake', until: this.t + 2.2 } : { kind: 'park', until: this.t + 8 + this.eventRand() * 10 };
    this.stats.events++;
    this.events.push({ t: this.t, id: target.id, kind: target.halt.kind });
  }

  #add(o) {
    const v = { id: this.vehicles.length, isEgo: false, queue: [], acc: 0, color: 0, ...o };
    Object.assign(v, pointAt(this.city.lanes[v.lane], v.s));
    this.vehicles.push(v);
    return v;
  }

  #ensureQueue(V) {
    const L = this.city.lanes;
    while (V.queue.length < 4) {
      const last = V.queue.length ? V.queue[V.queue.length - 1] : V.lane;
      const nx = L[last].next;
      if (!nx.length) break;
      V.queue.push(nx[Math.floor(this.rand() * nx.length)]);
    }
  }

  #pathAhead(V, maxDist) {
    const L = this.city.lanes;
    const out = [{ lane: V.lane, start: -V.s }];
    let acc = L[V.lane].length - V.s;
    for (const id of V.queue) {
      if (acc > maxDist) break;
      out.push({ lane: id, start: acc });
      acc += L[id].length;
    }
    return out;
  }

  /** Without a destination the ego cruises like any other vehicle, so it never blocks a lane. */
  egoCruising() {
    return this.status === 'cruise' || this.status === 'preview' || this.status === 'noroute';
  }

  /** Desired speed of V (m/s): its lane's limit, lower ahead of tighter connectors (as in #accel). */
  desiredSpeed(V) {
    const L = this.city.lanes;
    const path = this.#pathAhead(V, 110);
    let v0 = L[V.lane].speedLimit;
    for (let k = 1; k < path.length; k++) {
      const seg = path[k];
      const dist = Math.max(0, seg.start - V.length / 2);
      v0 = Math.min(v0, Math.sqrt(L[seg.lane].speedLimit ** 2 + 2 * 1.8 * dist));
    }
    return v0;
  }

  /**
   * Where V must stop, as #accel decides it: the first stop line ahead with a red light, a yellow
   * it can still stop for, or a full exit lane; and, for the ego, its destination.
   * Returns { dist, reason }: dist along V's path from V's centre to the line (or to the
   * destination), or null when nothing asks it to stop.
   */
  stopLineAhead(V) {
    const L = this.city.lanes;
    const path = this.#pathAhead(V, 110);
    let best = null;
    for (let k = 0; k < path.length; k++) {
      const seg = path[k];
      const lane = L[seg.lane];
      if (lane.kind !== 'road') continue;
      const distToLine = seg.start + lane.length - V.length / 2 - 0.5;
      if (distToLine < -1) continue;
      const st = lightState(this.city, lane.approachKey, this.t);
      let reason = st === 'red' ? 'red' : st === 'yellow' && (V.v * V.v) / (2 * 3.0) <= distToLine ? 'yellow' : null;
      const exit = path[k + 2];
      if (!reason && exit && distToLine > 0.5) {
        const room = V.length + IDM.s0 + 1;
        if (this.vehicles.some((W) => W !== V && W.lane === exit.lane && W.s - W.length / 2 < room)) reason = 'box';
      }
      if (reason) best = { dist: seg.start + lane.length, reason };
      break;
    }
    if (V.isEgo && this.dest) {
      const d = this.distToDest(V);
      if (d !== null && (!best || d < best.dist)) best = { dist: d, reason: 'destination' };
    }
    return best;
  }

  /**
   * Where the autopilot must stop, as a distance from V's centre along its path, or null.
   * Unlike the IDM (which treats a line as passed once its front is 0.5 m over it, and never stops
   * there), a line counts until V's centre has crossed it, because a red light is counted as run
   * when the centre crosses. Red: stop if V can still stop before the line, or (front already over
   * it) before its centre crosses; otherwise go on. Yellow: stop if it can stop before the line.
   * A full exit lane and the destination also ask to stop. Returns { dist, reason }: dist from V's
   * centre to the line (or to where V's front must be for its centre to stop on the destination).
   */
  egoStopTarget(V, { lights = true } = {}) {
    const L = this.city.lanes;
    const path = this.#pathAhead(V, 110);
    const brake = (V.v * V.v) / (2 * 3.0);
    const front = V.length / 2;
    let best = null;
    for (let k = 0; k < path.length; k++) {
      const seg = path[k];
      const lane = L[seg.lane];
      if (lane.kind !== 'road') continue;
      const toLine = seg.start + lane.length; // from V's centre
      if (toLine <= 0) continue; // the centre has crossed it
      const frontToLine = toLine - front;
      const st = lights ? lightState(this.city, lane.approachKey, this.t) : null;
      let reason = null;
      if (st === 'red') reason = brake <= (frontToLine >= 0 ? frontToLine + 1.0 : toLine - 0.5) ? 'red' : null;
      else if (st === 'yellow') reason = brake <= frontToLine ? 'yellow' : null;
      const exit = path[k + 2];
      if (!reason && exit && frontToLine > 0.5) {
        const room = V.length + IDM.s0 + 1;
        if (this.vehicles.some((W) => W !== V && W.lane === exit.lane && W.s - W.length / 2 < room)) reason = 'box';
      }
      if (reason) best = { dist: toLine, reason };
      break;
    }
    if (V.isEgo && this.dest) {
      const d = this.distToDest(V);
      if (d !== null && (!best || d + front < best.dist)) best = { dist: d + front, reason: 'destination' };
    }
    return best;
  }

  /**
   * Physical last line of defence for the ego: whatever the planner asks for, it neither accelerates
   * towards nor drives into a person standing in the strip it is about to sweep, along its planned path
   * (so also round a turn). The pedestrian model can miss someone (e.g. a person who stopped for the
   * car and now stands in front of it); the pedestrians, for their part, wait or walk round a car
   * that has stopped (see #updatePeds).
   */
  #pedGuard(V, a) {
    const front = V.length / 2;
    const reach = front + (V.v * V.v) / (2 * 4) + 1.8;
    const halfWidth = V.width / 2 + 0.6;
    let gapMin = Infinity;
    for (const p of this.peds) {
      if (Math.hypot(p.x - V.x, p.y - V.y) > reach + halfWidth) continue;
      for (let off = front - 0.5; off <= reach; off += 0.25) {
        const q = this.pathPoint(V, off);
        if (Math.hypot(p.x - q.x, p.y - q.y) > halfWidth) continue;
        // The first path point within reach of the person lies before them by up to halfWidth:
        // measure to the closest one instead.
        let best = off;
        let bestD = Math.hypot(p.x - q.x, p.y - q.y);
        for (let o = off + 0.25; o <= off + 2 * halfWidth; o += 0.25) {
          const r = this.pathPoint(V, o);
          const d = Math.hypot(p.x - r.x, p.y - r.y);
          if (d < bestD) { best = o; bestD = d; }
        }
        gapMin = Math.min(gapMin, Math.max(best - front - 0.3, 0));
        break;
      }
    }
    if (gapMin === Infinity || gapMin > (V.v * V.v) / (2 * 4) + 1.5) return this.#countGuard('pedestrian', a, a);
    if (V.v <= 0.05) return this.#countGuard('pedestrian', a, Math.min(a, 0));
    const brake = (V.v * V.v) / (2 * Math.max(gapMin - 0.5, 0.05));
    return this.#countGuard('pedestrian', a, Math.min(a, -Math.min(9, brake)));
  }

  /** Records that a guard lowered the planner's acceleration (one count per episode, plus its time). */
  #countGuard(name, asked, given) {
    const overriding = asked - given > 0.1;
    if (overriding) {
      if (!this.guardActive[name]) this.guardStats[name]++;
      this.guardStats[`${name}S`] += this.stepDt;
    }
    this.guardActive[name] = overriding;
    return given;
  }

  #accel(V) {
    const L = this.city.lanes;
    if (V.isEgo && this.status === 'arrived') return V.v > 0 ? -Math.min(4, 1 + V.v) : 0;
    if (V.isEgo && this.egoControl) {
      const a = this.egoControl(V);
      if (a !== null && a !== undefined) return this.guards ? this.#pedGuard(V, a) : a;
    }

    if (V.halt) {
      if (this.t >= V.halt.until) V.halt = null;
      else return V.v > 0 ? (V.halt.kind === 'brake' ? -5.5 : -3.5) : 0;
    }
    if (V.parked) {
      if (this.t >= V.leaveAt) V.parked = false;
      else return V.v > 0 ? -9 : 0;
    }

    const path = this.#pathAhead(V, 110);

    // Desired speed, slowing down ahead of tighter connectors (curve look-ahead).
    let v0 = V.vmax ? Math.min(V.vmax, L[V.lane].speedLimit) : L[V.lane].speedLimit;
    for (let k = 1; k < path.length; k++) {
      const seg = path[k];
      const dist = Math.max(0, seg.start - V.length / 2);
      v0 = Math.min(v0, Math.sqrt(L[seg.lane].speedLimit ** 2 + 2 * 1.8 * dist));
    }

    // Leader on the planned path. Connectors that leave the same incoming lane overlap for their
    // first metres, so a vehicle on a sibling connector also counts as a leader there.
    let gap = Infinity;
    let vLead = 0;
    for (const W of this.vehicles) {
      if (W === V) continue;
      for (const seg of path) {
        const lane = L[seg.lane];
        let match = W.lane === seg.lane;
        if (!match && lane.kind === 'connector' && W.s < 10) {
          const wl = L[W.lane];
          match = wl.kind === 'connector' && wl.prev[0] === lane.prev[0];
        }
        if (!match) continue;
        const d = seg.start + W.s;
        if (d > 0) {
          const g = d - (V.length + W.length) / 2;
          if (g < gap) {
            gap = g;
            vLead = W.v;
          }
        }
        break;
      }
    }

    // A car that stands (or crawls) on the path inside a junction, e.g. one that stopped for a pedestrian: seen as a leader.
    if (this.extended) {
      for (const W of this.vehicles) {
        if (W === V || W.v > 2 || Math.hypot(W.x - V.x, W.y - V.y) > 30 || L[W.lane].kind !== 'connector' || W.lane === V.lane) continue;
        for (let off = 1; off <= 25; off += 1) {
          const q = this.pathPoint(V, off);
          const dx = q.x - W.x, dy = q.y - W.y;
          const along = dx * Math.cos(W.heading) + dy * Math.sin(W.heading);
          const across = -dx * Math.sin(W.heading) + dy * Math.cos(W.heading);
          const margin = V.width / 2 + 0.3;
          if (Math.abs(along) <= W.length / 2 + margin && Math.abs(across) <= W.width / 2 + margin) {
            const g = off - V.length / 2 - W.length / 4;
            if (g < gap) {
              gap = Math.max(g, 0.05);
              vLead = W.v;
            }
            break;
          }
        }
      }
    }

    // Pedestrians: only what the pedestrian model predicts (intent, aimed at the crosswalk point it
    // will enter) makes a vehicle stop; the world does not look at who crosses. A pedestrian in the path acts as a stopped leader.
    for (const p of this.peds) {
      const intent = this.pedIntent.get(p.id);
      const points = [];
      if (intent?.uses) points.push([p.x, p.y], intent.target);
      if (!points.length || Math.hypot(p.x - V.x, p.y - V.y) > 60) continue;
      let hit = null;
      for (let off = 1; off <= 40 && hit === null; off += 1) {
        const q = this.pathPoint(V, off);
        if (points.some(([x, y]) => Math.hypot(q.x - x, q.y - y) <= 2.8)) hit = off;
      }
      if (hit === null) continue;
      const g = hit - V.length / 2 - 1.5;
      if (g < gap) {
        gap = Math.max(g, 0.05);
        vLead = 0;
      }
    }

    // First stop line ahead: a red light (or a yellow we can still stop for) acts as a stopped
    // leader, and so does a full exit lane ("don't block the box").
    for (let k = 0; k < path.length; k++) {
      const seg = path[k];
      const lane = L[seg.lane];
      if (lane.kind !== 'road') continue;
      const distToLine = seg.start + lane.length - V.length / 2 - 0.5;
      if (distToLine < -1) continue;
      const st = lightState(this.city, lane.approachKey, this.t);
      let mustStop = st === 'red' || (st === 'yellow' && (V.v * V.v) / (2 * 3.0) <= distToLine) || (st === 'stop' && V.stopDone !== lane.id);
      const exit = path[k + 2];
      if (!mustStop && exit && distToLine > 0.5) {
        const room = V.length + IDM.s0 + 1;
        mustStop = this.vehicles.some((W) => W !== V && W.lane === exit.lane && W.s - W.length / 2 < room);
      }
      if (!mustStop) break;
      if (distToLine < gap) {
        gap = Math.max(distToLine, 0.05);
        vLead = 0;
      }
      break;
    }

    // Ego destination: a virtual stopped leader placed so that the ego stops on the target.
    if (V.isEgo && this.dest) {
      const d = this.distToDest(V);
      if (d !== null) {
        const g = d + IDM.s0;
        if (g < gap) {
          gap = g;
          vLead = 0;
        }
      }
    }
    return idmAccel(V.v, v0, gap, vLead);
  }

  /** True when no moving vehicle is about to reach the crosswalk point (x, y). */
  #crossingClear(x, y, near = 12, perSecond = 2) {
    return !this.vehicles.some((V) => V.v > 0.5 && Math.hypot(V.x - x, V.y - y) < near + V.v * perSecond);
  }

  /**
   * The zebra a corner crossing uses: the road arm it crosses, whether it has a pedestrian light
   * (half of them; stop-sign junctions never do) and the approach key of the lane that comes into the junction.
   */
  #crosswalkOf(c, jx, jy, x1, y1) {
    const it = this.city.inters.find((q) => Math.abs(q.x - jx) < 0.01 && Math.abs(q.y - jy) < 0.01);
    if (!it) return { mode: 'zebra', key: null };
    const alongX = Math.abs(x1 - c.x) < 0.01; // walking in y => crossing the arm that runs along x
    const side = Math.sign(alongX ? c.x - jx : c.y - jy);
    const nx = alongX ? jx + side * SPACING : jx;
    const ny = alongX ? jy : jy + side * SPACING;
    const lane = this.city.lanes.find((l) => l.kind === 'road' && l.to === it.id && Math.abs(this.city.interMap.get(l.from).x - nx) < 0.01 && Math.abs(this.city.interMap.get(l.from).y - ny) < 0.01);
    const signal = this.extended && !it.stop && !it.main && lane && (it.i * 5 + it.j * 3 + (alongX ? 2 : 0) + (side > 0 ? 1 : 0)) % 2 === 0;
    return { mode: signal ? 'signal' : 'zebra', key: lane ? lane.approachKey : null };
  }

  /** Seconds the light of an approach stays red from now (0 when it is not red). */
  #redLeft(key) {
    if (lightState(this.city, key, this.t) !== 'red') return 0;
    let d = 0;
    while (d < 60 && lightState(this.city, key, this.t + d) === 'red') d += 0.5;
    return d;
  }

  /** May this waiting pedestrian step onto the road? Pedestrian light red for cars, or a gap at an unsignalised zebra. */
  #mayCross(w) {
    const mx = (w.x0 + w.x1) / 2;
    const my = (w.y0 + w.y1) / 2;
    if (w.jay) return this.#crossingClear(mx, my, 14, 2.2);
    if (w.mode === 'signal') {
      if (w.bold) return this.#crossingClear(mx, my, 14, 2.2);
      return this.#redLeft(w.key) >= w.len / w.speed + 2 && this.#crossingClear(mx, my, 6, 1);
    }
    return w.bold ? this.#crossingClear(mx, my, 9, 1) : this.#crossingClear(mx, my, 14, 2.2);
  }

  /** Loop corner (index, loop) of another block whose position is (x, y), or null. */
  #cornerAt(x, y) {
    const loops = this.city.pedLoops;
    for (let l = 0; l < loops.length; l++) {
      for (let k = 0; k < 4; k++) {
        const q = loops[l].pts[k];
        if (Math.abs(q.x - x) < 0.01 && Math.abs(q.y - y) < 0.01) return { l, k };
      }
    }
    return null;
  }

  /** Mid-block crossing: straight across the road to the facing kerb of the next block, away from the zebras. */
  #jaywalk(p, loop) {
    let k = 0;
    while (k < 3 && p.u >= loop.cum[k + 1]) k++;
    const along = p.u - loop.cum[k];
    const edge = loop.cum[k + 1] - loop.cum[k];
    if (along < 12 || edge - along < 12) return null;
    const [jx, jy] = loop.junctions[k];
    const tx = k === 1 || k === 3 ? 2 * jx - p.x : p.x;
    const ty = k === 0 || k === 2 ? 2 * jy - p.y : p.y;
    const loops = this.city.pedLoops;
    for (let l = 0; l < loops.length; l++) {
      const o = loops[l];
      for (let e = 0; e < 4; e++) {
        const a = o.pts[e];
        const b = o.pts[e + 1];
        const len = Math.hypot(b.x - a.x, b.y - a.y);
        const u = ((tx - a.x) * (b.x - a.x) + (ty - a.y) * (b.y - a.y)) / len;
        if (u < 0 || u > len || Math.hypot(a.x + ((b.x - a.x) * u) / len - tx, a.y + ((b.y - a.y) * u) / len - ty) > 0.05) continue;
        return {
          x0: p.x, y0: p.y, x1: tx, y1: ty, len: Math.hypot(tx - p.x, ty - p.y), l, k: e,
          u1: o.cum[e] + u, dir: this.pedRand() < 0.5 ? 1 : -1, left: this.pedRand() * 2, jay: true,
        };
      }
    }
    return null;
  }

  /** Walk the loop; at a corner, sometimes wait for a gap and cross the zebra to the next block. */
  #updatePeds(dt) {
    for (const p of this.peds) {
      if (p.cross) {
        const c = p.cross;
        const blockedBy = (x, y, margin = 0.6) => this.vehicles.find((V) => {
          const dx = x - V.x, dy = y - V.y;
          const along = dx * Math.cos(V.heading) + dy * Math.sin(V.heading);
          const across = -dx * Math.sin(V.heading) + dy * Math.cos(V.heading);
          return Math.abs(along) < V.length / 2 + margin && Math.abs(across) < V.width / 2 + margin;
        });
        if (c.detour?.length) {
          const target = c.detour[0];
          const distance = Math.hypot(target.x - p.x, target.y - p.y);
          const step = Math.min(c.speed * dt, distance);
          const nx = p.x + (target.x - p.x) * step / Math.max(distance, 1e-9);
          const ny = p.y + (target.y - p.y) * step / Math.max(distance, 1e-9);
          if (blockedBy(nx, ny, 0.45)) {
            // The car moved after the detour was planned (a turning car sweeps a different strip): plan it again, wider.
            p.v = 0;
            c.detourBlocked = (c.detourBlocked ?? 0) + dt;
            if (c.detourBlocked > 1.5 && (c.replans ?? 0) < MAX_REPLANS) {
              c.detour = null;
              c.detourBlocked = 0;
              c.replans = (c.replans ?? 0) + 1;
            }
            continue;
          }
          c.detourBlocked = 0;
          p.heading = Math.atan2(target.y - p.y, target.x - p.x);
          p.x = nx;
          p.y = ny;
          p.v = c.speed;
          if (distance <= step + 1e-9) c.detour.shift();
          if (!c.detour.length) {
            c.done = c.resumeAt;
            p.heading = Math.atan2(c.y1 - c.y0, c.x1 - c.x0);
          }
          continue;
        }
        if (this.extended && dt > 0) {
          // A person does not walk into the side of a car that is right there.
          const f1 = Math.min(1, (c.done + c.speed * 0.8) / c.len);
          const nx = c.x0 + (c.x1 - c.x0) * f1;
          const ny = c.y0 + (c.y1 - c.y0) * f1;
          const obstacle = blockedBy(nx, ny);
          if (obstacle) {
            // A stationary vehicle can occupy the crossing indefinitely. Walk around its
            // nearest end, checking each actual step, then rejoin the original crossing.
            if (obstacle.v <= 0.3) {
              const ux = (c.x1 - c.x0) / c.len, uy = (c.y1 - c.y0) / c.len;
              const vx = -uy, vy = ux;
              const dx = obstacle.x - c.x0, dy = obstacle.y - c.y0;
              const radius = (x, y) => Math.abs(x * Math.cos(obstacle.heading) + y * Math.sin(obstacle.heading)) * obstacle.length / 2
                + Math.abs(-x * Math.sin(obstacle.heading) + y * Math.cos(obstacle.heading)) * obstacle.width / 2 + 0.8 + Math.min(2.4, 0.6 * (c.replans ?? 0));
              const lateral = dx * vx + dy * vy;
              const resume = Math.min(c.len - 0.01, Math.max(c.done, dx * ux + dy * uy + radius(ux, uy)));
              const at = (s, off) => ({ x: c.x0 + ux * s + vx * off, y: c.y0 + uy * s + vy * off });
              const path = (side) => {
                const off = lateral + side * radius(vx, vy);
                return [at(c.done, off), at(resume, off), at(resume, 0)];
              };
              // Shorter side first; the other one if a car stands on it.
              const clear = (points) => [{ x: p.x, y: p.y }, ...points].every((from, i, all) => {
                const to = all[i + 1];
                if (!to) return true;
                for (let f = 0; f <= 1; f += 0.1) if (blockedBy(from.x + (to.x - from.x) * f, from.y + (to.y - from.y) * f, 0.45)) return false;
                return true;
              });
              const near = lateral > 0 ? -1 : 1;
              c.detour = [path(near), path(-near)].find(clear) ?? path(near);
              c.resumeAt = resume;
            }
            p.v = 0;
            continue;
          }
        }
        const step = Math.min(c.speed * dt, c.len - c.done);
        c.done += step;
        const f = c.done / c.len;
        p.x = c.x0 + (c.x1 - c.x0) * f;
        p.y = c.y0 + (c.y1 - c.y0) * f;
        p.v = c.speed;
        if (c.done >= c.len - 1e-9) {
          const loop = this.city.pedLoops[c.l];
          p.loop = c.l;
          p.dir = c.dir;
          p.u = c.u1 ?? (((loop.cum[c.k] + c.dir * 0.5) % loop.length) + loop.length) % loop.length;
          p.cross = null;
          p.wait = null;
        }
        continue;
      }
      if (p.wait) {
        p.wait.left = (p.wait.left ?? this.pedRand() * 6) - dt;
        if (!this.extended ? p.wait.left <= 0 : p.wait.left <= 0 && this.#mayCross({ ...p.wait, speed: p.speed })) {
          p.cross = { ...p.wait, done: 0, speed: p.speed };
          p.heading = Math.atan2(p.wait.y1 - p.wait.y0, p.wait.x1 - p.wait.x0);
        }
        p.v = 0;
        continue;
      }
      const loop = this.city.pedLoops[p.loop];
      if (this.extended && p.jay && dt > 0 && this.pedRand() < 0.05 * dt) {
        const w = this.#jaywalk(p, loop);
        if (w) {
          p.wait = w;
          p.v = 0;
          continue;
        }
      }
      const prev = p.u;
      p.u = (((p.u + p.dir * p.speed * dt) % loop.length) + loop.length) % loop.length;
      p.v = p.speed;
      const q = pointAt(loop, p.u);
      p.x = q.x;
      p.y = q.y;
      p.heading = p.dir > 0 ? q.heading : q.heading + Math.PI;
      if (dt <= 0) continue;
      const wrap = (d) => ((((d + loop.length / 2) % loop.length) + loop.length) % loop.length) - loop.length / 2;
      for (let k = 0; k < 4; k++) {
        const a = wrap(prev - loop.cum[k]);
        const b = wrap(p.u - loop.cum[k]);
        if (a * b > 0 || Math.abs(a - b) > loop.length / 4) continue;
        const c = loop.pts[k];
        const [jx, jy] = loop.junctions[k];
        const options = [];
        for (const [tx, ty] of [[c.x, 2 * jy - c.y], [2 * jx - c.x, c.y]]) {
          const t = this.#cornerAt(tx, ty);
          if (t) options.push({ ...t, tx, ty });
        }
        if (!options.length || this.pedRand() > this.crossProb) break;
        const o = options[Math.floor(this.pedRand() * options.length)];
        const zebra = this.extended ? this.#crosswalkOf(c, jx, jy, o.tx, o.ty) : { mode: 'zebra', key: null };
        p.wait = { ...zebra, bold: this.pedRand() < 0.25, x0: c.x, y0: c.y, x1: o.tx, y1: o.ty, len: Math.hypot(o.tx - c.x, o.ty - c.y), l: o.l, k: o.k, dir: this.pedRand() < 0.5 ? 1 : -1, left: this.extended ? this.pedRand() * 2 : undefined };
        p.x = c.x;
        p.y = c.y;
        p.v = 0;
        break;
      }
    }
  }

  step(dt) {
    this.stepDt = dt;
    this.t += dt;
    const L = this.city.lanes;
    for (const V of this.vehicles) if (!V.isEgo || this.egoCruising()) this.#ensureQueue(V);
    for (const V of this.vehicles) V.acc = this.#accel(V);
    if (this.guards) this.#brakeForEgoStop(dt);
    for (const V of this.vehicles) {
      V.v = Math.max(0, V.v + V.acc * dt);
      V.s += V.v * dt;
      while (V.s > L[V.lane].length) {
        const lane = L[V.lane];
        if (!V.queue.length) {
          V.s = lane.length;
          V.v = 0;
          break;
        }
        if (lane.kind === 'road' && lightState(this.city, lane.approachKey, this.t) === 'red') {
          this.stats.redLightViolations++;
          if (V.isEgo) this.stats.egoRedLightViolations++;
        }
        if (lane.kind === 'road' && V.stopDone !== V.lane && lightState(this.city, lane.approachKey, this.t) === 'stop') {
          this.stats.stopSignRuns++;
          if (V.isEgo) this.stats.egoStopSignRuns++;
        }
        V.dwell = 0;
        V.stopDone = undefined;
        V.yellowStop = undefined;
        V.yellowPlan = undefined;
        V.s -= lane.length;
        V.lane = V.queue.shift();
      }
      Object.assign(V, pointAt(L[V.lane], V.s));
      this.#stopSign(V, dt);
    }
    this.#runEvents();
    this.#updatePeds(dt);

    // While previewing, the ego keeps cruising: re-plan whenever it enters a new lane.
    if (this.status === 'preview' && this.route && this.route.fromLane !== this.ego.lane) this.#replan();

    if (this.status === 'driving') {
      const d = this.distToDest();
      if (d !== null && d < 1.0 && this.ego.v < 0.3) {
        this.status = 'arrived';
        this.route = null;
        this.ego.queue = [];
        this.arrivedAt = this.t;
      }
    }
    if (this.status === 'arrived' && this.t - this.arrivedAt > 6) {
      this.status = 'cruise';
      this.dest = null;
    }
  }

  /** Bound plan tracking at stop lines, including a feasible stop on yellow. */
  #brakeForEgoStop(dt) {
    const V = this.ego;
    const lane = this.city.lanes[V.lane];
    if (lane.kind !== 'road') return;
    const state = lightState(this.city, lane.approachKey, this.t);
    const room = Math.max(0, lane.length - V.s - V.length / 2 - 0.5);
    if (lane.length - V.s - V.length / 2 < 0) return;
    // A yellow the ego could stop for stays a stop until the line: as the room shrinks the test
    // would otherwise flip to "run it" at the last moment, and the light turns red with the bumper
    // too close to stop.
    const yellowStop = state === 'yellow' && (V.yellowStop === lane.id || V.v * V.v / (2 * 2.5) <= room);
    if (yellowStop) V.yellowStop = lane.id;
    else if (state !== 'red') V.yellowStop = undefined;
    const mustStop = (state === 'stop' && V.stopDone !== lane.id) || state === 'red' || yellowStop;
    if (!mustStop) {
      this.guardActive.stopLine = false;
      return;
    }
    // Position tracking and the plan's jerk filter can delay braking. Leave a margin by starting at
    // 2.5 m/s², then bound the next integration step as the bumper approaches the clearance.
    const speed = Math.min(Math.sqrt(2 * 2.5 * room), room / dt);
    const suggestedSpeed = V.v + V.acc * dt;
    const bounded = suggestedSpeed > speed ? Math.min(V.acc, Math.max(-6, (speed - V.v) / dt)) : V.acc;
    V.acc = this.#countGuard('stopLine', V.acc, bounded);
  }

  /**
   * Stop sign: stop at the line, wait STOP_SECONDS, and go when nobody is in the junction and nobody has
   * waited longer. A release can be revoked, but the full stop already made still counts.
   */
  #stopSign(V, dt) {
    const lane = this.city.lanes[V.lane];
    if (lane.kind !== 'road' || lightState(this.city, lane.approachKey, this.t) !== 'stop') return;
    const toLine = lane.length - V.s - V.length / 2;
    const released = V.stopDone === V.lane;
    // Once braking would carry the bumper beyond the clearance, finish the entry.
    // Revoking permission later strands traffic just beyond the STOP line.
    if (released && toLine <= 0.5 + V.v * V.v / (2 * 3)) return;
    if (!released) {
      const served = (V.dwell ?? 0) >= STOP_SECONDS;
      // A release revoked as the car was setting off can leave its bumper just over the line. Its stop
      // is served, so it may still be released while its centre is short of the line.
      const past = served ? -V.length / 2 : 0;
      if (toLine < past || toLine > STOP_WINDOW || (!served && V.v > STOP_SPEED)) {
        V.dwell = 0;
        return;
      }
      V.dwell = (V.dwell ?? 0) + dt;
      if (V.dwell < STOP_SECONDS) return;
    }
    const inter = lane.approachKey.slice(0, lane.approachKey.lastIndexOf(':'));
    const L = this.city.lanes;
    const busy = this.vehicles.some((W) => {
      if (W === V) return false;
      const approach = L[W.lane];
      // Only the head of a queue may go. The car behind, cleared first, once held the one in front
      // for good: each waited for the other.
      if (W.lane === V.lane) return W.s > V.s;
      if (approach.kind === 'connector') return approach.inter === inter;
      if (!approach.approachKey.startsWith(`${inter}:`)) return false;
      if (!released && W.dwell > STOP_SECONDS && (W.dwell > V.dwell || (W.dwell === V.dwell && W.id < V.id))) return true;
      // Another STOP car already cleared to go (still rolling up to the line): two cars released
      // together onto crossing paths meet in the middle of the junction and block each other for good.
      if (!released && W.stopDone === W.lane && lightState(this.city, approach.approachKey, this.t) === 'stop') return true;
      // On a side street, allow time to clear the junction before priority traffic arrives.
      if (lightState(this.city, approach.approachKey, this.t) !== 'free' || W.v <= 0.3) return false;
      const frontToLine = approach.length - W.s - W.length / 2;
      return frontToLine <= 8 + W.v * 3;
    });
    // Permission to go can become stale while a plan waits or another car enters.
    // Recheck until the bumper commits instead of keeping a permanent release.
    if (busy && released) V.stopDone = undefined;
    else if (!busy) V.stopDone = V.lane;
  }

  #replan() {
    const res = aStarRoute(this.city, this.ego.lane, this.ego.s, this.dest.lane, this.dest.s);
    if (res) res.fromLane = this.ego.lane;
    this.route = res;
    return res;
  }

  /** Point on V's planned path at a signed distance `offset` (m) from its current position. */
  pathPoint(V, offset) {
    const L = this.city.lanes;
    let lane = L[V.lane];
    let s = V.s + offset;
    if (s < 0) {
      const p = pointAt(lane, 0);
      return { x: p.x + Math.cos(p.heading) * s, y: p.y + Math.sin(p.heading) * s };
    }
    let k = 0;
    while (s > lane.length) {
      if (k >= V.queue.length) {
        const p = pointAt(lane, lane.length);
        const extra = s - lane.length;
        return { x: p.x + Math.cos(p.heading) * extra, y: p.y + Math.sin(p.heading) * extra };
      }
      s -= lane.length;
      lane = L[V.queue[k++]];
    }
    return pointAt(lane, s);
  }

  /**
   * Signed curvature (1/m, positive = turning left) of the planned path around the front axle,
   * from three points d metres apart (Menger curvature). Continuous along the path, so the
   * steering angle derived from it does not depend on the frame rate.
   */
  curvature(V, ahead = 1.5, d = 2.5) {
    const a = this.pathPoint(V, ahead - d);
    const b = this.pathPoint(V, ahead);
    const c = this.pathPoint(V, ahead + d);
    const abx = b.x - a.x;
    const aby = b.y - a.y;
    const bcx = c.x - b.x;
    const bcy = c.y - b.y;
    const den = Math.hypot(abx, aby) * Math.hypot(bcx, bcy) * Math.hypot(c.x - a.x, c.y - a.y);
    return den > 1e-9 ? (2 * (abx * bcy - aby * bcx)) / den : 0;
  }

  /** Signed distance along the ego's planned path to the destination (null if not on the path). */
  distToDest(V = this.ego) {
    if (!this.dest) return null;
    if (V.lane === this.dest.lane && this.dest.s >= V.s - 1.5) return this.dest.s - V.s;
    const L = this.city.lanes;
    let acc = L[V.lane].length - V.s;
    for (const id of V.queue) {
      if (id === this.dest.lane) return acc + this.dest.s;
      acc += L[id].length;
    }
    return null;
  }

  setDestination(x, y) {
    const snap = snapToRoad(this.city, x, y);
    if (!snap) return { ok: false, reason: 'offroad' };
    this.dest = snap;
    const res = this.#replan();
    if (!res) {
      this.status = 'noroute';
      return { ok: false, reason: 'noroute' };
    }
    if (this.status === 'driving') this.ego.queue = [...res.lanes];
    else this.status = 'preview';
    return { ok: true, length: res.length, expanded: res.expanded.length };
  }

  go() {
    if (this.status !== 'preview' || !this.dest) return false;
    const res = this.#replan();
    if (!res) {
      this.status = 'noroute';
      return false;
    }
    this.ego.queue = [...res.lanes];
    this.status = 'driving';
    return true;
  }

  cancel() {
    this.status = 'cruise';
    this.route = null;
    this.dest = null;
    this.ego.queue = [];
  }

  /** Remaining route as sampled points, from the ego to the destination. */
  routePoints(step = 2) {
    if (!this.dest || !this.route) return [];
    const L = this.city.lanes;
    const seq = [this.ego.lane, ...(this.status === 'driving' ? this.ego.queue : this.route.lanes)];
    const pts = [];
    seq.forEach((id, k) => {
      const lane = L[id];
      const s0 = k === 0 ? this.ego.s : 0;
      const s1 = k === seq.length - 1 ? this.dest.s : lane.length;
      for (let s = s0; s < s1; s += step) pts.push(pointAt(lane, s));
      if (s1 > s0) pts.push(pointAt(lane, s1));
    });
    return pts;
  }
}
