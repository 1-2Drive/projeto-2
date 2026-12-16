/**
 * Ambient traffic of the 3D trip: a car-following model per lane (IDM, the Intelligent Driver Model) with
 * simple, safe lane changes (MOBIL-lite). Pure logic, no three.js: positions are metres along the street
 * path and time is trip time (the replay's seconds), so the scene can run it at any replay speed.
 *
 * Same-direction lanes take the speed the real sensor measures on the road segment as their desired
 * speed, and the spacing the measured flow gives (density = flow / speed, per lane), so a jam shows up as a
 * dense, crawling queue and free flow as sparse, fast traffic. Cars join at the real on-ramps and leave at the
 * off-ramps at the rate the flow difference between the sensors says.
 */

export interface Lane {
  /** Metres right of the path (for drawing only). */
  off: number;
  /** +1: drives towards increasing distance along the path (the ego's direction), -1: oncoming. */
  dir: 1 | -1;
}

export interface TrafficCar {
  id: number;
  /** Distance along the path of the car's centre (m). */
  s: number;
  /** Speed (m per trip second), >= 0. */
  v: number;
  acc: number;
  lane: number;
  /** Lane it is leaving while `change` < 1. */
  from: number;
  /** Lane-change progress, 0..1 (1 = settled in `lane`). */
  change: number;
  len: number;
  /** 0 car, 1 SUV/pickup, 2 truck. */
  kind: number;
  /** Paint index and the driver's desired-speed factor. */
  color: number;
  vf: number;
  hazard: boolean;
  /** Trip time until the next lane-change decision. */
  think: number;
  /** Joining from a ramp: progress 0..1 (1 = in its lane) and the side (+1 right) it comes from. */
  merge: number;
  /** Leaving by an off-ramp: progress 0..1 (0 = not leaving); it is removed at 1. */
  leave: number;
  rampSide: number;
}

/** A ramp along the path: where (m), whether cars join or leave there, on which side (+1 right), and how many (veh per trip second). */
export interface RampFlow {
  s: number;
  kind: 'on' | 'off';
  side: 1 | -1;
  rate: number;
}

/** Sideways distance (m) a car covers between the ramp and its lane, and how long joining / leaving takes (trip s). */
export const RAMP_SHIFT_M = 4.5;
export const MERGE_TIME = 4;
const LEAVE_TIME = 3;
/** Same-direction cars this far before an on-ramp move away from its lane when they can (m). */
const MERGE_COURTESY_M = 250;
const MERGE_COURTESY = 0.5;

export interface IdmParams {
  /** Comfortable acceleration and deceleration (m/s²). */
  a: number;
  b: number;
  /** Time headway (s), jam gap (m), acceleration exponent. */
  T: number;
  s0: number;
  delta: number;
}

export const IDM: IdmParams = { a: 1.5, b: 2.5, T: 1.3, s0: 2.2, delta: 4 };

/** Lane change duration (trip seconds), politeness, incentive threshold and the deceleration a lane change may impose. */
export const LC_TIME = 3.5;
const POLITENESS = 0.3;
const LC_THRESHOLD = 0.35;
const KEEP_RIGHT = 0.15;
const B_SAFE = 3.5;
const MIN_BUMPER = 1.2;

export interface Ego {
  s: number;
  v: number;
  lane: number;
  /** Lane the ego is leaving while `change` < 1 (it occupies both until then). */
  from?: number;
  change?: number;
  len: number;
  /** Speed the cars just ahead of the ego keep at least (the road's measured pace); its own speed otherwise. */
  pace?: number;
  /** Lane the ego signals it wants to move to: the car behind it there lets it in (opens a gap). */
  signal?: number | null;
  /** The ego is behind the replay: even slow cars ahead of it keep the measured pace, so it can make the gap up. */
  catchUp?: boolean;
}

export interface TrafficEnv {
  ego: Ego | null;
  /** Part of the path where traffic lives (m along it); cars are spawned and removed at its ends. */
  lo: number;
  hi: number;
  /** Desired speed (m per trip second) of a lane at a distance along the path. */
  desired: (s: number, dir: 1 | -1) => number;
  /** Stretches (m along the path) where same-direction drivers put their hazard lights on. */
  hazards: [number, number][];
  /** Mean front-to-front spacing (m) of same-direction cars in a lane at `s`, from the measured flow; null: unknown. */
  headway?: (s: number) => number | null;
  ramps?: RampFlow[];
}

/** IDM acceleration of a car at speed `v` wanting `v0`, `gap` metres (bumper to bumper) behind a leader closing at `dv` (v - v_leader). */
export function idmAccel(v: number, v0: number, gap: number, dv: number, p: IdmParams = IDM): number {
  const free = 1 - Math.pow(v / Math.max(v0, 0.1), p.delta);
  if (!Number.isFinite(gap)) return p.a * free;
  const sStar = p.s0 + Math.max(0, v * p.T + (v * dv) / (2 * Math.sqrt(p.a * p.b)));
  const g = Math.max(gap, 0.05);
  return p.a * (free - (sStar / g) ** 2);
}

/** Bumper-to-bumper spacing of a queue in equilibrium at speed `v`, stretched by `k` (>= 1, sparser traffic). */
export function equilibriumSpacing(v: number, len: number, k: number, p: IdmParams = IDM): number {
  return len + p.s0 + v * p.T * k;
}

interface Slot {
  car: TrafficCar | null; // null: the ego
  p: number; // position in the lane's own driving direction (s * dir)
  v: number;
  len: number;
}

/** Seeded pseudo-random numbers (mulberry32). */
/** Lanes the ego occupies (two while it changes lanes). */
/** Share of cars driving well under the flow (they do not make way: the ego has to overtake them). */
const SLOW_SHARE = 0.1;
/** Trucks and slow drivers keep their own pace whatever the ego does. */
export const slowDriver = (c: TrafficCar): boolean => c.kind === 2 || c.vf < 0.95;

export function egoLanes(ego: Ego): number[] {
  return ego.from !== undefined && ego.from !== ego.lane && (ego.change ?? 1) < 1 ? [ego.lane, ego.from] : [ego.lane];
}

export function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class TrafficSim {
  readonly cars: TrafficCar[] = [];
  private nextId = 1;
  private readonly rand: () => number;

  constructor(
    readonly lanes: Lane[],
    readonly max: number,
    seed = 7,
    /** Share of trucks (kind 2) in same-direction lanes. */
    readonly trucks = 0.07,
  ) {
    this.rand = seeded(seed);
  }

  reset(): void {
    this.cars.length = 0;
  }

  /** Removes the same-direction cars overlapping the ego's lanes around it (after the ego jumps to a new place). */
  clearAround(ego: Ego): void {
    const lanes = egoLanes(ego);
    const dir = this.lanes[ego.lane].dir;
    const keep = this.cars.filter((c) => {
      if (this.lanes[c.lane].dir !== dir || !(lanes.includes(c.lane) || (c.change < 1 && lanes.includes(c.from)))) return true;
      return Math.abs(c.s - ego.s) > (c.len + ego.len) / 2 + IDM.s0 + ego.v * IDM.T;
    });
    this.cars.splice(0, this.cars.length, ...keep);
  }

  /** Nearest cars ahead of and behind `s` in a lane (a car changing lanes counts in both), for the ego's lane changes. */
  neighbours(lane: number, s: number): { lead: TrafficCar | null; follow: TrafficCar | null } {
    const dir = this.lanes[lane].dir;
    let lead: TrafficCar | null = null;
    let follow: TrafficCar | null = null;
    for (const c of this.cars) {
      if (c.leave > 0.4 || (c.lane !== lane && !(c.change < 1 && c.from === lane))) continue;
      const d = (c.s - s) * dir;
      if (d >= 0 && (!lead || (lead.s - s) * dir > d)) lead = c;
      if (d < 0 && (!follow || (follow.s - s) * dir < d)) follow = c;
    }
    return { lead, follow };
  }

  /** One step of `dt` trip seconds. */
  step(dt: number, env: TrafficEnv): void {
    if (dt > 0) {
      const slots = this.slots(env.ego);
      for (const c of this.cars) c.acc = this.accel(c, slots, env);
      for (const c of this.cars) {
        c.v = Math.max(c.v + c.acc * dt, 0);
        c.s += this.lanes[c.lane].dir * c.v * dt;
        if (c.change < 1) c.change = Math.min(c.change + dt / LC_TIME, 1);
        if (c.merge < 1) c.merge = Math.min(c.merge + dt / MERGE_TIME, 1);
        if (c.leave > 0) c.leave = Math.min(c.leave + dt / LEAVE_TIME, 1);
        c.think -= dt;
      }
      this.separate(env.ego);
      this.laneChanges(env);
      this.ramps(dt, env);
      for (const c of this.cars) c.hazard = this.lanes[c.lane].dir === 1 && env.hazards.some(([a, b]) => c.s >= a && c.s <= b);
    }
    this.cars.splice(0, this.cars.length, ...this.cars.filter((c) => c.leave < 1 && c.s >= env.lo - 30 && c.s <= env.hi + 30));
    this.spawn(env);
  }

  /** Cars of each lane by position in its driving direction; a car changing lanes is in both. */
  private slots(ego: Ego | null): Slot[][] {
    const out: Slot[][] = this.lanes.map(() => []);
    for (const c of this.cars) {
      if (c.leave > 0.4) continue; // already on the off-ramp
      const add = (l: number) => out[l].push({ car: c, p: c.s * this.lanes[l].dir, v: c.v, len: c.len });
      add(c.lane);
      if (c.change < 1 && c.from !== c.lane) add(c.from);
    }
    if (ego) {
      const lanes = egoLanes(ego);
      if (ego.signal !== undefined && ego.signal !== null && !lanes.includes(ego.signal)) lanes.push(ego.signal);
      for (const l of lanes) out[l].push({ car: null, p: ego.s * this.lanes[l].dir, v: ego.v, len: ego.len });
    }
    for (const l of out) l.sort((a, b) => a.p - b.p);
    return out;
  }

  private desiredOf(c: TrafficCar, env: TrafficEnv): number {
    const dir = this.lanes[c.lane].dir;
    let v0 = env.desired(c.s, dir) * c.vf;
    // A car just ahead of the ego in its lane keeps pace with it instead of being driven through.
    const ego = env.ego;
    if (ego && (ego.catchUp || !slowDriver(c)) && egoLanes(ego).some((l) => c.lane === l || c.from === l) && dir === this.lanes[ego.lane].dir) {
      const gap = (c.s - ego.s) * dir - (c.len + ego.len) / 2;
      if (gap > -1 && gap < (ego.catchUp ? 150 : 60)) v0 = Math.max(v0, (ego.pace ?? ego.v) * 1.08 + 0.5);
    }
    return v0;
  }

  private leaderGap(c: TrafficCar, lane: Slot[], dir: number): { gap: number; dv: number } {
    const p = c.s * dir;
    let best: Slot | null = null;
    for (const s of lane) {
      if (s.car === c) continue;
      if (s.p > p || (s.p === p && s.car && s.car.id > c.id)) {
        best = s;
        break;
      }
    }
    if (!best) return { gap: Infinity, dv: 0 };
    return { gap: best.p - p - (best.len + c.len) / 2, dv: c.v - best.v };
  }

  private accel(c: TrafficCar, slots: Slot[][], env: TrafficEnv): number {
    const dir = this.lanes[c.lane].dir;
    const v0 = this.desiredOf(c, env);
    const own = this.leaderGap(c, slots[c.lane], dir);
    let a = idmAccel(c.v, v0, own.gap, own.dv);
    if (c.change < 1 && c.from !== c.lane) {
      const old = this.leaderGap(c, slots[c.from], dir);
      a = Math.min(a, idmAccel(c.v, v0, old.gap, old.dv));
    }
    return Math.max(a, -9);
  }

  /**
   * Hard guarantee that nobody overlaps: cars ahead of the ego in its lane are pushed clear of it, then every
   * car is kept at least a bumper gap behind its leader (a few passes, as lane changers sit in two lanes).
   */
  private separate(ego: Ego | null): void {
    for (let pass = 0; pass < 3; pass++) {
      let moved = false;
      const slots = this.slots(ego);
      slots.forEach((lane, li) => {
        const dir = this.lanes[li].dir;
        const ei = lane.findIndex((s) => s.car === null);
        if (ei >= 0) {
          for (let i = ei + 1; i < lane.length; i++) {
            const prev = lane[i - 1];
            const cur = lane[i];
            const min = prev.p + (prev.len + cur.len) / 2 + MIN_BUMPER;
            if (cur.p < min && cur.car) {
              cur.p = min;
              cur.car.s = min * dir;
              cur.car.v = Math.max(cur.car.v, prev.v);
              moved = true;
            }
          }
        }
        for (let i = lane.length - 2; i >= 0; i--) {
          const lead = lane[i + 1];
          const cur = lane[i];
          if (!cur.car || (ei >= 0 && i > ei)) continue;
          const max = lead.p - (lead.len + cur.len) / 2 - MIN_BUMPER;
          if (cur.p > max) {
            cur.p = max;
            cur.car.s = max * dir;
            cur.car.v = Math.min(cur.car.v, lead.v);
            moved = true;
          }
        }
      });
      if (!moved) return;
    }
  }

  /** MOBIL-lite: change to a neighbouring same-direction lane when it is safe and clearly better (with a slight keep-right bias). */
  private laneChanges(env: TrafficEnv): void {
    let slots: Slot[][] | null = null;
    for (const c of this.cars) {
      // Trucks and slow drivers stay in the right lane, so the other lanes keep the measured pace.
      if (c.change < 1 || c.think > 0 || slowDriver(c)) continue;
      c.think = 1 + this.rand() * 1.5;
      const dir = this.lanes[c.lane].dir;
      slots ??= this.slots(env.ego);
      const v0 = this.desiredOf(c, env);
      const here = this.leaderGap(c, slots[c.lane], dir);
      const aHere = idmAccel(c.v, v0, here.gap, here.dv);
      // A car the ego is closing in on, in the ego's lane, moves over to let it through (as on a real freeway).
      const ego = env.ego;
      const egoGap = ego && egoLanes(ego).includes(c.lane) ? (c.s - ego.s) * dir - (c.len + ego.len) / 2 : Infinity;
      const yieldEgo = ego !== null && (ego.catchUp || !slowDriver(c)) && egoGap > 0 && egoGap < 8 + ego.v * IDM.T * 1.5 && ego.v > c.v * 0.9;
      if (yieldEgo) c.think = 0.4;
      // Just before an on-ramp, cars in the lane it joins move over to let the joining traffic in.
      const merging = dir === 1 && c.merge >= 1 && (env.ramps ?? []).some((r) => r.kind === 'on' && r.s - c.s > 0 && r.s - c.s < MERGE_COURTESY_M && c.lane === this.edgeLane(r.side));
      let best = -1;
      let bestGain = LC_THRESHOLD;
      for (const side of [-1, 1]) {
        const target = c.lane + side;
        if (target < 0 || target >= this.lanes.length || this.lanes[target].dir !== dir) continue;
        const lane = slots[target];
        const p = c.s * dir;
        let lead: Slot | null = null;
        let follow: Slot | null = null;
        for (const s of lane) {
          if (s.p >= p) {
            lead = s;
            break;
          }
          follow = s;
        }
        const gapAhead = lead ? lead.p - p - (lead.len + c.len) / 2 : Infinity;
        const gapBehind = follow ? p - follow.p - (follow.len + c.len) / 2 : Infinity;
        if (gapAhead < IDM.s0 + 1 || gapBehind < IDM.s0 + 1) continue;
        // Never cut in front of the ego.
        if (follow && follow.car === null && gapBehind < IDM.s0 + follow.v * IDM.T) continue;
        const aNew = idmAccel(c.v, v0, gapAhead, lead ? c.v - lead.v : 0);
        let followerLoss = 0;
        if (follow) {
          const fv0 = follow.car ? this.desiredOf(follow.car, env) : follow.v;
          const after = idmAccel(follow.v, fv0, gapBehind, follow.v - c.v);
          if (after < -B_SAFE) continue;
          const before = idmAccel(follow.v, fv0, lead ? lead.p - follow.p - (lead.len + follow.len) / 2 : Infinity, lead ? follow.v - lead.v : 0);
          followerLoss = before - after;
        }
        // The right-hand lanes are the higher `off` ones in the ego's direction.
        const toRight = this.lanes[target].off * dir > this.lanes[c.lane].off * dir;
        const gain = aNew - aHere - POLITENESS * followerLoss + (toRight ? KEEP_RIGHT : -KEEP_RIGHT) + (yieldEgo ? 1 : 0) + (merging ? MERGE_COURTESY : 0);
        if (gain > bestGain) {
          bestGain = gain;
          best = target;
        }
      }
      if (best >= 0) {
        c.from = c.lane;
        c.lane = best;
        c.change = 0;
        slots = null;
      }
    }
  }

  /** Keeps every lane filled to its equilibrium density between `lo` and `hi`, adding cars at both ends. */
  private spawn(env: TrafficEnv): void {
    if (env.hi - env.lo < 10) return;
    const slots = this.slots(null);
    const ego = env.ego;
    slots.forEach((lane, li) => {
      const dir = this.lanes[li].dir;
      const cars = lane.map((s) => s.car!).sort((a, b) => a.s - b.s);
      const clearOfEgo = (s: number, len: number) => {
        if (!ego || !egoLanes(ego).includes(li)) return true;
        const margin = (len + ego.len) / 2 + IDM.s0 + ego.v * IDM.T;
        return Math.abs(s - ego.s) > margin;
      };
      let guard = 0;
      // Upwards from the car furthest along the path (or from `lo` in an empty lane).
      let top = cars.length ? cars[cars.length - 1] : null;
      let at = top ? top.s : env.lo - 1;
      let lastV = top ? top.v : env.desired(env.lo, dir);
      let lastLen = top ? top.len : 4.5;
      while (this.cars.length < this.max && guard++ < 400) {
        const car = this.make(li, 0, 0);
        const v = Math.min(env.desired(at, dir) * car.vf, dir === 1 ? Infinity : lastV + 3);
        const gap = this.spacing(v, car.len, lastLen, dir === 1 ? env.headway?.(at) : null);
        const s = top || cars.length ? at + gap : at + gap * this.rand();
        if (s > env.hi) break;
        at = s;
        lastLen = car.len;
        lastV = v;
        top = car;
        if (!clearOfEgo(s, car.len)) continue;
        car.s = s;
        car.v = v;
        this.cars.push(car);
      }
      // Downwards from the car nearest the start of the window.
      const bottom = cars.length ? cars[0] : null;
      if (!bottom) return;
      at = bottom.s;
      lastV = bottom.v;
      lastLen = bottom.len;
      guard = 0;
      while (this.cars.length < this.max && guard++ < 400) {
        const car = this.make(li, 0, 0);
        const v = dir === 1 ? Math.min(env.desired(at, dir) * car.vf, lastV + 3) : env.desired(at, dir) * car.vf;
        const gap = this.spacing(v, car.len, lastLen, dir === 1 ? env.headway?.(at) : null);
        const s = at - gap;
        if (s < env.lo) break;
        at = s;
        lastLen = car.len;
        lastV = v;
        if (!clearOfEgo(s, car.len)) continue;
        car.s = s;
        car.v = v;
        this.cars.push(car);
      }
    });
  }

  /**
   * Front-to-front distance to the next car spawned: the measured flow's mean spacing (randomised ±40 %) when
   * known, never closer than a queue at that speed; otherwise a stretch of the equilibrium spacing.
   */
  private spacing(v: number, len: number, lastLen: number, headway: number | null | undefined): number {
    const tight = equilibriumSpacing(v, 0, 1, IDM) + (len + lastLen) / 2;
    if (headway && Number.isFinite(headway)) return Math.max(headway * (0.6 + this.rand() * 0.8), tight);
    return equilibriumSpacing(v, 0, this.sparsity(v), IDM) + (len + lastLen) / 2;
  }

  /** Same-direction lane on one side of the carriageway (+1 the rightmost). */
  edgeLane(side: number): number {
    let best = -1;
    this.lanes.forEach((l, i) => {
      if (l.dir === 1 && (best < 0 || (l.off - this.lanes[best].off) * side > 0)) best = i;
    });
    return best;
  }

  private rampDue = new Map<number, number>();

  /** Cars join at on-ramps (when their lane has room) and leave at off-ramps, at the measured rates. */
  private ramps(dt: number, env: TrafficEnv): void {
    const ego = env.ego;
    for (const r of env.ramps ?? []) {
      if (r.s < env.lo || r.s > env.hi) continue;
      const lane = this.edgeLane(r.side);
      if (lane < 0) continue;
      if (r.kind === 'off') {
        // Cars of that lane passing the ramp leave with the share its rate is of the lane's flow.
        for (const c of this.cars) {
          if (c.lane !== lane || c.change < 1 || c.merge < 1 || c.leave > 0) continue;
          if (c.s >= r.s && c.s - c.v * dt < r.s && this.rand() < Math.min(r.rate * this.headwayAt(env, r.s, c.v), 0.6)) {
            c.leave = 1e-3;
            c.rampSide = r.side;
          }
        }
        continue;
      }
      const due = Math.min((this.rampDue.get(r.s) ?? this.rand()) + r.rate * dt, 2);
      this.rampDue.set(r.s, due);
      if (due < 1 || this.cars.length >= this.max) continue;
      // Joins where the ramp meets the lane, just past the nose, when the gap there takes it.
      const s = r.s + 20;
      const v = env.desired(s, 1) * 0.75;
      const car = this.make(lane, s, v);
      if (car.kind === 2) car.kind = 1;
      const near = this.neighbours(lane, s);
      const room = (o: { s: number; v: number; len: number } | null, ahead: boolean) =>
        !o || (ahead ? o.s - s : s - o.s) - (o.len + car.len) / 2 > IDM.s0 + (ahead ? 0 : o.v * IDM.T * 0.6);
      const egoRoom = !ego || !egoLanes(ego).includes(lane) || Math.abs(s - ego.s) > (car.len + ego.len) / 2 + IDM.s0 + ego.v * IDM.T * 0.8;
      if (!room(near.lead, true) || !room(near.follow, false) || !egoRoom) continue;
      if (near.lead) car.v = Math.min(car.v, near.lead.v + 1);
      car.merge = 0;
      car.rampSide = r.side;
      this.cars.push(car);
      this.rampDue.set(r.s, due - 1);
    }
  }

  /** Spacing (m) of the lane's flow at `s` divided by speed: the lane's flow is v / headway (veh per trip s). */
  private headwayAt(env: TrafficEnv, s: number, v: number): number {
    const h = env.headway?.(s);
    return h && v > 0.5 ? h / v : 2;
  }

  /** Headway stretch: queues are tight, free-flowing traffic leaves longer and more varied gaps. */
  private sparsity(v: number): number {
    const fast = Math.min(Math.max((v - 8) / 20, 0), 1);
    return 1 + this.rand() * 0.5 + fast * (0.6 + this.rand() * 1.8);
  }

  private make(lane: number, s: number, v: number): TrafficCar {
    const r = this.rand();
    const { dir, off } = this.lanes[lane];
    const rightmost = !this.lanes.some((l) => l.dir === dir && l.off * dir > off * dir);
    const kind = rightmost && r < this.trucks * 2 ? 2 : r < 0.35 ? 1 : 0;
    const len = kind === 2 ? 14 : kind === 1 ? 4.9 + this.rand() * 0.7 : 4.2 + this.rand() * 0.6;
    return {
      id: this.nextId++,
      s,
      v,
      acc: 0,
      lane,
      from: lane,
      change: 1,
      len,
      kind,
      color: Math.floor(this.rand() * 1000),
      // Spread around the measured speed; the slow few keep to the right lane, as on a real freeway.
      vf: kind === 2 ? 0.9 : rightmost && this.rand() < SLOW_SHARE * 2 ? 0.86 + this.rand() * 0.04 : 1.02 + this.rand() * 0.14,
      hazard: false,
      think: this.rand() * 2,
      merge: 1,
      leave: 0,
      rampSide: 1,
    };
  }
}
