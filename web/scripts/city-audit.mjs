import { boxesOverlap } from '../src/app/sandbox/autopilot.js';
import { lightState, STOP_SECONDS, STOP_SPEED, STOP_WINDOW } from '../src/app/sandbox/sim.js';

const round = (x) => +x.toFixed(3);
/** The ego is blocked if it gets no further than BLOCKED_M for longer than this, red lights aside. */
const BLOCKED_SECONDS = 90;
const BLOCKED_M = 2;

/** 'stop', 'uncontrolled' or 'traffic_light': what controls a lane does not change with time. */
const controlType = (city, key) => {
  const state = lightState(city, key, 0);
  return state === 'stop' ? 'stop' : state === 'free' ? 'uncontrolled' : 'traffic_light';
};

export class CityAudit {
  instances = [];
  active = null;
  contacts = [];
  overlapping = new Set();
  blockedS = 0;
  maxBlockedS = 0;
  anchor = null;

  constructor(world) {
    this.world = world;
  }

  sample(dt) {
    const { city, ego, t, vehicles, peds } = this.world;
    const lane = city.lanes[ego.lane];
    const remaining = lane.length - ego.s - ego.length / 2;

    // Time without progress: any cause (queue, deadlock, STOP never released) except a red or yellow light.
    const light = lane.kind === 'road' ? lightState(city, lane.approachKey, t) : null;
    if (!this.anchor || Math.hypot(ego.x - this.anchor.x, ego.y - this.anchor.y) > BLOCKED_M || this.world.status === 'arrived') {
      this.anchor = { x: ego.x, y: ego.y };
      this.blockedS = 0;
    } else if (light !== 'red' && light !== 'yellow') {
      this.blockedS += dt;
      this.maxBlockedS = Math.max(this.maxBlockedS, this.blockedS);
    }

    const contactStart = this.contacts.length;
    const overlapping = new Set();
    const check = (other, kind) => {
      if (Math.abs(other.x - ego.x) > 8 || Math.abs(other.y - ego.y) > 8 || !boxesOverlap(ego, other)) return;
      const key = `${kind}:${other.id}`;
      overlapping.add(key);
      if (!this.overlapping.has(key)) this.contacts.push({ t: round(t), kind, id: other.id, egoLane: ego.lane });
    };
    for (const other of vehicles) if (other !== ego) check(other, other.kind ?? 'vehicle');
    for (const ped of peds) check({ ...ped, length: 0.6, width: 0.6 }, 'pedestrian');
    this.overlapping = overlapping;

    if (this.active && lane.id !== this.active.approach.id && lane.kind !== 'connector') this.finish(true);
    if (!this.active && lane.kind === 'road' && remaining <= 25 && ego.queue.length) {
      this.active = { approach: lane, turn: city.lanes[ego.queue[0]].turn, start: t, dwell: 0,
        maxDwell: 0, stoppedS: 0, contactStart, entry: null };
    }
    const a = this.active;
    if (a && ego.v <= STOP_SPEED) a.stoppedS += dt;
    if (!a || a.entry) return;
    if (lane.id === a.approach.id && remaining >= 0) {
      a.dwell = remaining <= STOP_WINDOW && ego.v <= STOP_SPEED ? a.dwell + dt : 0;
      a.maxDwell = Math.max(a.maxDwell, a.dwell);
    } else {
      a.entry = { t: round(t), signal: lightState(city, a.approach.approachKey, t), speedMs: round(ego.v) };
    }
  }

  finish(completed) {
    const a = this.active;
    const controlledBy = controlType(this.world.city, a.approach.approachKey);
    const redLight = a.entry?.signal === 'red';
    const missedStop = controlledBy === 'stop' && !!a.entry && a.maxDwell + 1e-8 < STOP_SECONDS;
    const contacts = this.contacts.length - a.contactStart;
    this.instances.push({
      id: this.instances.length + 1, maneuver: a.turn, controlledBy, approach: a.approach.approachKey,
      startSimS: round(a.start), durationSimS: round(this.world.t - a.start), entry: a.entry,
      continuousStopS: round(a.maxDwell), stoppedS: round(a.stoppedS), contacts, redLight, missedStop, completed,
      score: contacts || redLight || missedStop ? 0 : completed ? 100 : null,
    });
    this.active = null;
  }

  results() {
    if (this.active) this.finish(false);
    const redLights = this.instances.filter((a) => a.redLight).length;
    const missedStops = this.instances.filter((a) => a.missedStop).length;
    const { egoRedLightViolations, egoStopSignRuns } = this.world.stats;
    const blocked = this.maxBlockedS > BLOCKED_SECONDS;
    const passed = !(this.contacts.length || redLights || missedStops || egoRedLightViolations || egoStopSignRuns || blocked);
    const guards = this.world.guardStats;
    const interventions = guards.stopLine + guards.pedestrian;
    return {
      safety: { contactsAt60Hz: this.contacts.length, redLightsAtBumper: redLights, missedStops,
        maxBlockedS: round(this.maxBlockedS), blocked, passed,
        // With guards on, a clean run can owe it to them: unassisted says the planner needed none.
        guardsEnabled: this.world.guards,
        guardInterventions: { stopLine: guards.stopLine, stopLineS: round(guards.stopLineS),
          pedestrian: guards.pedestrian, pedestrianS: round(guards.pedestrianS) },
        unassisted: passed && interventions === 0 },
      contactsAt60Hz: this.contacts,
      instances: this.instances,
    };
  }
}
