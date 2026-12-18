// Autopilot of the closed-loop sandbox.
//
// Records the last second of every road user at 10 Hz, builds the observation for the decision
// server (scripts/serve_sandbox.py), and drives the ego with the speed profile of the A* plan it
// answers with. The ego keeps following the lanes of its route; only its acceleration changes.
// Without a recent plan (server down or slow) the ego falls back to the demo's IDM.
//
// Plain JavaScript so that the Node closed-loop check (web/scripts/sandbox-loop.mjs) and the
// Angular app use the same code.

import { SIGNAL_STATE, citySignalLanes } from './city-map.js';
import { lightState } from './sim.js';

export const STEP = 0.1; // 10 Hz, as the Waymo data
export const HISTORY = 11; // 1 s of history + the present
export const PED_ID_OFFSET = 10000; // pedestrians get ids after the vehicles
export const OBSERVATION_RADIUS = 60; // m around the ego
export const PATH_LENGTH = 60; // m of route sent as the A* reference path
/**
 * Traffic signals sent with the observation: those within this distance of the ego. The server
 * predicts vehicles up to 50 m from the ego, and each one looks for a signal up to 80 m ahead.
 */
export const SIGNAL_RADIUS = 140;
/** Steps of the plan's horizon (3 s at 10 Hz): each signal says whether it is red at each of them. */
export const HORIZON_STEPS = 30;
/**
 * Room left between the ego's front and a stop line: the planner (src/sandbox/live_decision.py)
 * stops the front bumper at the line it is given, so the line is sent this much earlier.
 */
export const STOP_CLEARANCE = 0.5;
const YELLOW_DECEL = 2.5; // m/s², as the sandbox's own guard
/** The planner's hardest braking (m/s2): -min(PlannerConfig.accelerations). */
export const MAX_DECEL = 4.0;
/**
 * Speed taken off the plan's target for each metre the ego is ahead of where the plan expected it
 * (1/s). A plan is made for the ego's position when it was asked for; while the answer was on its
 * way the ego kept moving, and following only the plan's speeds it would stop that much further on
 * (past a red light). Behind the plan nothing is added: it never speeds up to catch up.
 */
export const POSITION_GAIN = 1.0;

/** Separating-axis test between two oriented boxes (no margin). */
export function boxesOverlap(a, b) {
  const axes = [a.heading, a.heading + Math.PI / 2, b.heading, b.heading + Math.PI / 2].map((h) => [Math.cos(h), Math.sin(h)]);
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const radius = (box, ux, uy) => {
    const c = Math.cos(box.heading);
    const s = Math.sin(box.heading);
    return (box.length / 2) * Math.abs(c * ux + s * uy) + (box.width / 2) * Math.abs(-s * ux + c * uy);
  };
  for (const [ux, uy] of axes) {
    if (Math.abs(dx * ux + dy * uy) > radius(a, ux, uy) + radius(b, ux, uy)) return false;
  }
  return true;
}

/** Linear interpolation in an array at a fractional index (clamped). */
function sampleAt(values, k) {
  if (!values.length) return 0;
  const kk = Math.min(values.length - 1, Math.max(0, k));
  const i = Math.floor(kk);
  const f = kk - i;
  return i + 1 < values.length ? values[i] + (values[i + 1] - values[i]) * f : values[i];
}

const STANDSTILL = 0.15; // m/s
/** A plan that never goes faster than this is not going anywhere: the ego holds (the STOP rule's standstill). */
const CRAWL = 0.3; // m/s
/** Largest change of the commanded acceleration (m/s3): smooth, not jerky, driving. */
export const MAX_JERK = Number(globalThis.process?.env?.MAX_JERK ?? 2.5); // m/s3 while accelerating or easing the brake
export const MAX_JERK_BRAKE = Number(globalThis.process?.env?.MAX_JERK_BRAKE ?? 6); // m/s3 while braking harder
const EMERGENCY_DECEL = -4.5;
const HARD_BRAKE = 3; // m/s^2: a harder brake than this is an event (as hard_brake in the offline benchmark)

export class Autopilot {
  /**
   * @param world a World of sim.js
   * @param options.decide async (observation) => decision (the server's answer)
   * @param options.replanEvery seconds of simulated time between decisions
   * @param options.source 'ml', 'cv' or 'none': which prediction the planner uses
   * @param options.staleAfter seconds after which a plan is no longer followed
   */
  constructor(world, { decide, pedestrians = null, replanEvery = 0.5, source = 'ml', staleAfter = 1.5 } = {}) {
    this.world = world;
    this.decide = decide;
    /** Optional (obs) => { id: { p_cross, uses_crosswalk, target } }: the pedestrian model, for the traffic's yielding. */
    this.pedestrians = pedestrians;
    this.replanEvery = replanEvery;
    this.source = source;
    this.staleAfter = staleAfter;
    this.history = new Map(); // id -> last HISTORY entries [x, y, vx, vy, heading] (or null)
    this.clock = 0;
    /** Distance driven by the ego (m), to know where it is along a plan. */
    this.odometer = 0;
    this.lastRequest = -Infinity;
    this.inFlight = false;
    this.cmdAcc = null;
    this.dt = 1 / 60;
    /** The plan being followed: { t0, v: speeds and s: positions at 10 Hz, odo0: odometer at t0, decision }. */
    this.plan = null;
    /** The observation the last decision was made from. */
    this.lastObservation = null;
    /** Round trip of the last decision (ms, wall clock): the request, the server's queue and work. */
    this.lastDecideMs = null;
    /** Called after each 10 Hz snapshot (the app records the live scenario there). */
    this.onRecord = null;
    this.overlapping = new Set();
    this.pedOverlap = new Set();
    this.stats = {
      pedContacts: 0,
      contactLog: [],
      hardBrakes: 0,
      maxDecel: 0,
      jerkSq: 0,
      jerkN: 0,
      prevAcc: null,
      braking: false,
      decisions: 0,
      failures: 0,
      fallbackTime: 0,
      collisions: 0,
      minGap: Infinity,
      distance: 0,
      time: 0,
      mlAgents: 0,
      decideMs: 0,
      featuresMs: 0,
      predictMs: 0,
      planMs: 0,
      pointMs: 0,
      coneMs: 0,
    };
    /** The stop line of every signal-controlled lane: its end, and the lane's direction there. */
    this.signals = citySignalLanes(world.city).map((lane) => {
      const a = lane.pts[lane.pts.length - 2];
      const b = lane.pts[lane.pts.length - 1];
      return { x: b.x, y: b.y, heading: Math.atan2(b.y - a.y, b.x - a.x), approachKey: lane.approachKey, laneId: lane.id };
    });
    world.egoControl = (V) => this.control(V);
    this.record();
  }

  /** To call after every world.step(dt). */
  tick(dt) {
    this.dt = dt;
    this.stats.time += dt;
    this.stats.distance += this.world.ego.v * dt;
    this.odometer += this.world.ego.v * dt;
    const acc = this.world.ego.acc ?? 0;
    this.stats.maxDecel = Math.max(this.stats.maxDecel, -acc);
    if (acc < -HARD_BRAKE && !this.stats.braking) this.stats.hardBrakes++;
    this.stats.braking = acc < -HARD_BRAKE;
    if (this.stats.prevAcc !== null) {
      const jerk = (acc - this.stats.prevAcc) / dt;
      this.stats.jerkSq += jerk * jerk;
      this.stats.jerkN++;
    }
    this.stats.prevAcc = acc;
    if (!this.following()) this.stats.fallbackTime += dt;
    this.clock += dt;
    while (this.clock >= STEP - 1e-9) {
      this.clock -= STEP;
      this.record();
    }
  }

  /** Whether the ego is following a recent plan (and not the IDM). */
  following() {
    return this.plan !== null && this.world.t - this.plan.t0 <= this.staleAfter;
  }

  needsDecision() {
    return !this.inFlight && this.world.t - this.lastRequest >= this.replanEvery - 1e-9;
  }

  /** Asks the server for a decision and starts following it. Resolves when it has arrived. */
  async replan() {
    if (this.inFlight) return;
    this.inFlight = true;
    const t0 = this.world.t;
    const odo0 = this.odometer;
    this.lastRequest = t0;
    const started = typeof performance !== 'undefined' ? performance.now() : Date.now();
    try {
      const obs = this.observation();
      const [decision] = await Promise.all([this.decide(obs), this.updatePedestrianIntent()]);
      this.lastObservation = obs;
      this.plan = { t0, v: decision.plan.map((p) => p.v), s: decision.plan.map((p) => p.s), odo0, decision };
      this.stats.decisions++;
      this.stats.mlAgents += decision.ml_agents ?? 0;
      this.stats.featuresMs += decision.timing_ms?.features ?? 0;
      this.stats.predictMs += decision.timing_ms?.predict ?? 0;
      this.stats.planMs += decision.timing_ms?.plan ?? 0;
      this.stats.pointMs += decision.timing_ms?.point_models ?? 0;
      this.stats.coneMs += decision.timing_ms?.uncertainty_cone ?? 0;
      this.lastDecideMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - started;
      this.stats.decideMs += this.lastDecideMs;
    } catch (err) {
      this.stats.failures++;
      this.lastError = err;
    } finally {
      this.inFlight = false;
    }
  }

  /**
   * Acceleration of the ego: track the plan's speed 0.1 s ahead, less POSITION_GAIN per metre the
   * ego is ahead of the plan's position then; null (IDM) without a plan.
   */
  control(V) {
    if (!this.following()) {
      this.cmdAcc = null;
      return null;
    }
    const k = (this.world.t - this.plan.t0) / STEP;
    let target = sampleAt(this.plan.v, k + 1);
    // Planned crawl speeds are noise of the planner's grid: hold still instead of creeping over a line.
    // A crawl the plan keeps over its whole horizon (e.g. a constant 0.27 m/s) crept into a stopped cyclist.
    if (target < STANDSTILL || (target <= CRAWL && Math.max(...this.plan.v) <= CRAWL)) target = 0;
    if (this.plan.s) {
      const ahead = this.odometer - this.plan.odo0 - sampleAt(this.plan.s, k + 1);
      if (ahead > 0) target = Math.max(0, target - POSITION_GAIN * ahead);
    }
    const wanted = Math.max(-6, Math.min(3, (target - V.v) / STEP));
    // The plan is replaced every 0.5 s and its speeds carry the planner's grid noise: filter the
    // command with a jerk limit, starting from the acceleration the ego actually had.
    const from = this.cmdAcc ?? V.acc ?? 0;
    // Gentle when the plan asks to speed up or to ease off; braking onset is faster, and an
    // emergency (wanted below EMERGENCY_DECEL) is never filtered.
    const rate = wanted < EMERGENCY_DECEL ? Infinity : wanted < from ? MAX_JERK_BRAKE : MAX_JERK;
    const step = rate * this.dt;
    this.cmdAcc = Math.max(from - step, Math.min(from + step, wanted));
    return this.cmdAcc;
  }

  /** One 10 Hz snapshot of everyone, and the collision bookkeeping. */
  record() {
    const w = this.world;
    const seen = new Set();
    const push = (id, entry) => {
      let h = this.history.get(id);
      if (!h) this.history.set(id, (h = Array(HISTORY).fill(null)));
      h.push(entry);
      if (h.length > HISTORY) h.shift();
      seen.add(id);
    };
    for (const V of w.vehicles) push(V.id, [V.x, V.y, V.v * Math.cos(V.heading), V.v * Math.sin(V.heading), V.heading]);
    for (const p of w.peds) {
      push(PED_ID_OFFSET + p.id, [p.x, p.y, p.v * Math.cos(p.heading), p.v * Math.sin(p.heading), p.heading]);
    }
    for (const [id, h] of this.history) {
      if (!seen.has(id)) {
        h.push(null);
        if (h.length > HISTORY) h.shift();
      }
    }

    // Collisions of the ego with other vehicles (counted once per contact) and the closest gap.
    const ego = w.ego;
    for (const V of w.vehicles) {
      if (V === ego) continue;
      const d = Math.hypot(V.x - ego.x, V.y - ego.y);
      this.stats.minGap = Math.min(this.stats.minGap, d);
      if (d > 8) {
        this.overlapping.delete(V.id);
        continue;
      }
      const hit = boxesOverlap(ego, V);
      if (hit && !this.overlapping.has(V.id)) {
        this.stats.collisions++;
        this.stats.contactLog.push({ t: +w.t.toFixed(1), kind: V.kind ?? 'vehicle', id: V.id, egoV: +ego.v.toFixed(1), otherV: +V.v.toFixed(1), egoLane: ego.lane, lane: V.lane, egoS: +ego.s.toFixed(1), s: +V.s.toFixed(1), egoAcc: +ego.acc.toFixed(1), halt: !!V.halt, parked: !!V.parked, kindLane: w.city.lanes[V.lane].kind });
      }
      if (hit) this.overlapping.add(V.id);
      else this.overlapping.delete(V.id);
    }
    for (const p of w.peds) {
      if (Math.hypot(p.x - ego.x, p.y - ego.y) > 6) continue;
      const hit = boxesOverlap(ego, { x: p.x, y: p.y, heading: p.heading, length: 0.6, width: 0.6 });
      if (hit && !this.pedOverlap.has(p.id)) {
        this.stats.pedContacts++;
        this.stats.contactLog.push({ t: +w.t.toFixed(1), kind: 'ped', id: p.id, egoV: +ego.v.toFixed(1), crossing: !!p.cross, mode: p.cross?.mode ?? null, jay: !!p.cross?.jay, bold: !!p.cross?.bold, light: p.cross?.key ? lightState(w.city, p.cross.key, w.t) : null, ml: w.pedIntent.get(p.id)?.uses ?? null });
      }
      if (hit) this.pedOverlap.add(p.id);
      else this.pedOverlap.delete(p.id);
    }
    if (this.onRecord) this.onRecord();
  }

  /** Asks the pedestrian model about every pedestrian; the traffic yields to those about to cross. */
  async updatePedestrianIntent() {
    if (!this.pedestrians) return;
    const w = this.world;
    try {
      const answer = await this.pedestrians(this.pedestrianObservation());
      w.pedIntent = new Map(Object.entries(answer).map(([id, a]) => [Number(id) - PED_ID_OFFSET, { uses: a.uses_crosswalk, target: a.target }]));
    } catch {
      w.pedIntent = new Map();
    }
  }

  /** Every pedestrian with its history, the crosswalks and the lane centre lines (see src/sandbox/pedestrians.py). */
  pedestrianObservation() {
    const w = this.world;
    const ego = w.ego;
    const agents = [];
    for (const p of w.peds) {
      const h = this.history.get(PED_ID_OFFSET + p.id);
      if (h) agents.push({ id: PED_ID_OFFSET + p.id, type: 'PEDESTRIAN', length: 0.6, width: 0.6, history: h.slice() });
    }
    return { ego: { history: this.history.get(ego.id).slice() }, agents, ...this.mapObservation(Infinity) };
  }

  /** Crosswalk polygons and lane centre lines within `radius` of the ego. */
  mapObservation(radius) {
    const ego = this.world.ego;
    const near = (pts) => pts.some(([x, y]) => Math.hypot(x - ego.x, y - ego.y) <= radius);
    return {
      crosswalks: this.world.city.crosswalks.filter(near),
      lanes: this.world.city.lanes.filter((l) => l.kind === 'road').map((l) => l.pts.map((q) => [q.x, q.y])).filter(near),
    };
  }

  /** The observation for the server (see src/sandbox/live_decision.py). */
  observation() {
    const w = this.world;
    const ego = w.ego;
    const agents = [];
    const vehicleById = new Map(w.vehicles.map((V) => [V.id, V]));
    for (const [id, h] of this.history) {
      if (id === ego.id) continue;
      const cur = h[h.length - 1];
      if (!cur || Math.hypot(cur[0] - ego.x, cur[1] - ego.y) > OBSERVATION_RADIUS) continue;
      const V = vehicleById.get(id);
      agents.push(
        V
          ? { id, type: V.kind === 'cyclist' ? 'CYCLIST' : 'VEHICLE', length: V.length, width: V.width, history: h.slice() }
          : { id, type: 'PEDESTRIAN', length: 0.6, width: 0.6, history: h.slice() },
      );
    }
    const path = [];
    for (let s = 0; s <= PATH_LENGTH; s += 1) {
      const p = w.pathPoint(ego, s);
      path.push([p.x, p.y]);
    }
    // Where the ego's front must stop for a blocked exit or the destination, along the path from its
    // centre (see sim.js egoStopTarget). Traffic lights are not here: the planner gets them as stop
    // lines that hold while they are red (`signals`, must_stop), and chooses itself whether to stop
    // or go through on yellow. STOP_CLEARANCE before the line. When the ego can no longer stop there, the nearest point it can
    // still stop at, braking as hard as the planner does (no plan would be feasible otherwise); for a
    // stopped ego that is where its front is, so it stays put. No extra room is added there: a line
    // placed ahead of a stopped ego made it creep after the line, decision after decision, over it.
    const stop = w.egoStopTarget(ego, { lights: false });
    const reachable = ego.length / 2 + (ego.v * ego.v) / (2 * MAX_DECEL) + 0.01;
    const stopS = stop ? Math.max(stop.dist - STOP_CLEARANCE, reachable) : null;
    return {
      ego: { length: ego.length, width: ego.width, history: this.history.get(ego.id).slice() },
      agents,
      path,
      max_speed: w.desiredSpeed(ego),
      stop_s: stopS,
      stop_reason: stop ? stop.reason : null,
      source: this.source,
      ...this.mapObservation(OBSERVATION_RADIUS + 10),
      // The traffic lights around (Waymo names), for the traffic-signal features of the other
      // vehicles, and whether each is red at every step of the plan's horizon (the light's known
      // timing, as a light that broadcasts it), for the planner's stop lines.
      signals: this.signals
        .filter((s) => Math.hypot(s.x - ego.x, s.y - ego.y) <= SIGNAL_RADIUS)
        .map((s) => ({
          x: s.x,
          y: s.y,
          heading: s.heading,
          // A stop sign is a steady stop line until the ego has stopped there and waited its turn.
          stop_sign: lightState(w.city, s.approachKey, w.t) === 'stop',
          state: lightState(w.city, s.approachKey, w.t) === 'stop' ? 'STOP' : SIGNAL_STATE[lightState(w.city, s.approachKey, w.t)],
          must_stop:
            lightState(w.city, s.approachKey, w.t) === 'stop'
              ? Array(HORIZON_STEPS + 1).fill(ego.stopDone !== s.laneId)
              : this.#stopsForYellow(ego, s)
              ? Array(HORIZON_STEPS + 1).fill(true)
              : Array.from({ length: HORIZON_STEPS + 1 }, (_, k) => lightState(w.city, s.approachKey, w.t + k * STEP) === 'red'),
        })),
    };
  }

  /**
   * A yellow the ego can still stop for comfortably is a stop line from now on. Left to choose, the
   * planner set off on a yellow from a crawl and gave up half way, too late to stop before the line.
   * Latched: as the room shrinks the answer must not flip back to "go". The latch is kept on the ego
   * so that the world drops it when the ego leaves the lane.
   */
  #stopsForYellow(ego, signal) {
    if (signal.laneId !== ego.lane) return false;
    const state = lightState(this.world.city, signal.approachKey, this.world.t);
    if (state !== 'yellow') {
      if (state !== 'red') ego.yellowPlan = undefined;
      return false;
    }
    const room = (signal.x - ego.x) * Math.cos(signal.heading) + (signal.y - ego.y) * Math.sin(signal.heading) - ego.length / 2 - STOP_CLEARANCE;
    if ((ego.v * ego.v) / (2 * YELLOW_DECEL) <= room) ego.yellowPlan = signal.laneId;
    return ego.yellowPlan === signal.laneId;
  }

  /** Summary of the run so far. */
  summary() {
    const s = this.stats;
    return {
      simulatedSeconds: +s.time.toFixed(1),
      distanceM: +s.distance.toFixed(0),
      meanSpeedKmh: +((s.distance / Math.max(s.time, 1e-9)) * 3.6).toFixed(1),
      decisions: s.decisions,
      failures: s.failures,
      fallbackShare: +(s.fallbackTime / Math.max(s.time, 1e-9)).toFixed(3),
      collisions: s.collisions,
      pedContacts: s.pedContacts,
      contactLog: s.contactLog,
      hardBrakes: s.hardBrakes,
      maxDecelMs2: +s.maxDecel.toFixed(2),
      rmsJerk: +Math.sqrt(s.jerkSq / Math.max(s.jerkN, 1)).toFixed(2),
      egoRedLightViolations: this.world.stats.egoRedLightViolations,
      egoStopSignRuns: this.world.stats.egoStopSignRuns,
      events: this.world.stats.events,
      minGapM: Number.isFinite(s.minGap) ? +s.minGap.toFixed(2) : null,
      meanMlAgents: s.decisions ? +(s.mlAgents / s.decisions).toFixed(1) : 0,
      meanDecisionMs: s.decisions ? Math.round(s.decideMs / s.decisions) : 0,
      meanFeaturesMs: s.decisions ? +(s.featuresMs / s.decisions).toFixed(2) : 0,
      meanPredictMs: s.decisions ? +(s.predictMs / s.decisions).toFixed(2) : 0,
      meanPointModelsMs: s.decisions ? +(s.pointMs / s.decisions).toFixed(2) : 0,
      meanConeMs: s.decisions ? +(s.coneMs / s.decisions).toFixed(2) : 0,
      meanPlanMs: s.decisions ? +(s.planMs / s.decisions).toFixed(2) : 0,
    };
  }
}
