import assert from 'node:assert/strict';
import test from 'node:test';
import { CityAudit } from './city-audit.mjs';
import { lightState, pointAt, World } from '../src/app/sandbox/sim.js';
import { boxesOverlap } from '../src/app/sandbox/autopilot.js';

test('red and feasible yellow stop the bumper despite an accelerating plan', () => {
  for (const signal of ['red', 'yellow']) {
    const world = new World({ agents: 0, extended: true });
    let lane;
    for (let t = 0; t < 120 && !lane; t++) {
      lane = world.city.lanes.find((l) => l.kind === 'road' && lightState(world.city, l.approachKey, t) === signal);
      if (lane) world.t = t;
    }
    assert.ok(lane);
    const ego = world.ego;
    Object.assign(ego, { lane: lane.id, s: lane.length - ego.length / 2 - 6, v: 4, queue: [lane.next[0]] });
    Object.assign(ego, pointAt(lane, ego.s));
    world.vehicles = [ego];
    world.peds = [];
    world.egoControl = () => 1.5;
    const audit = new CityAudit(world);
    for (let i = 0; i < 180; i++) {
      world.step(1 / 60);
      audit.sample(1 / 60);
    }
    assert.equal(audit.results().safety.redLightsAtBumper, 0);
    assert.ok(ego.s + ego.length / 2 < lane.length);
  }
});

test('pedestrians midway through zebra and jaywalk walk around a stationary car without contact', () => {
  for (const jay of [false, true]) {
    const world = new World({ agents: 0, extended: true });
    const ego = world.ego;
    world.vehicles = [ego];
    world.egoControl = () => 0;
    ego.v = 0;
    const ped = { id: 99, x: ego.x, y: ego.y - 4, heading: Math.PI / 2,
      cross: { x0: ego.x, y0: ego.y - 8, x1: ego.x, y1: ego.y + 8, done: 4, len: 16, speed: 1.5, jay, l: 0, k: 0, dir: 1 } };
    world.peds = [ped];
    for (let i = 0; i < 1200 && ped.cross; i++) {
      world.step(1 / 60);
      assert.equal(boxesOverlap(ego, { ...ped, length: 0.6, width: 0.6 }), false);
    }
    assert.equal(ped.cross, null);
    assert.ok(ped.y > ego.y + 7);
  }
});

function approachStop() {
  const world = new World({ agents: 0, extended: true });
  const lane = world.city.lanes.find((l) => l.kind === 'road' && lightState(world.city, l.approachKey, 0) === 'stop');
  const { ego } = world;
  world.vehicles = [ego];
  world.peds = [];
  Object.assign(ego, { lane: lane.id, s: lane.length - ego.length / 2 - 1, queue: [lane.next[0]], v: 0 });
  Object.assign(ego, pointAt(lane, ego.s));
  world.egoControl = () => 0;
  return { world, ego, lane };
}

test('a released STOP yields again if another vehicle enters before it commits', () => {
  const { world, ego, lane } = approachStop();
  ego.stopDone = lane.id;
  ego.dwell = 2;
  const inter = lane.approachKey.slice(0, lane.approachKey.lastIndexOf(':'));
  const connector = world.city.lanes.find((l) => l.kind === 'connector' && l.inter === inter && l.prev[0] !== lane.id);
  const other = { ...ego, id: 99, isEgo: false, lane: connector.id, s: 5, v: 0, queue: [connector.next[0]] };
  Object.assign(other, pointAt(connector, other.s));
  world.vehicles.push(other);
  world.step(1 / 60);
  assert.notEqual(ego.stopDone, lane.id);
  world.vehicles = [ego];
  world.step(1 / 60);
  assert.equal(ego.stopDone, lane.id);
  // A late revocation cannot require a physically impossible stop at the line.
  ego.s = lane.length - ego.length / 2 - 0.6;
  ego.v = 2;
  world.vehicles.push(other);
  world.step(1 / 60);
  assert.equal(ego.stopDone, lane.id);
});

test('traffic yields to the full footprint of an ego stopped diagonally in a junction', () => {
  const world = new World({ seed: 2, agents: 1, extended: true });
  const { ego } = world;
  const other = world.vehicles[1];
  Object.assign(ego, { lane: 169, s: 7.97, v: 0, queue: [44] });
  Object.assign(ego, pointAt(world.city.lanes[169], ego.s));
  Object.assign(other, { lane: 172, s: 0, v: 4, queue: [44] });
  Object.assign(other, pointAt(world.city.lanes[172], other.s));
  world.vehicles = [ego, other];
  world.peds = [];
  world.egoControl = () => 0;
  for (let i = 0; i < 360; i++) {
    world.step(1 / 60);
    assert.equal(boxesOverlap(ego, other), false);
  }
  assert.ok(other.v < 0.3);
});

test('rolling between two short stops does not satisfy the STOP sign', () => {
  const { world, ego, lane } = approachStop();
  for (let i = 0; i < 72; i++) world.step(1 / 60);
  ego.v = 1;
  world.step(1 / 60);
  ego.v = 0;
  for (let i = 0; i < 72; i++) world.step(1 / 60);
  assert.notEqual(ego.stopDone, lane.id);
  for (let i = 0; i < 60; i++) world.step(1 / 60);
  assert.equal(ego.stopDone, lane.id);
});

test('the audit detects passing a STOP without waiting even if the ego has not reached the connector', () => {
  const { world, ego } = approachStop();
  const audit = new CityAudit(world);
  audit.sample(0);
  ego.v = 4;
  for (let i = 0; i < 24; i++) {
    world.step(1 / 60);
    audit.sample(1 / 60);
  }
  const report = audit.results();
  assert.equal(world.stats.egoStopSignRuns, 0);
  assert.equal(report.safety.missedStops, 1);
  assert.equal(report.instances[0].score, 0);
  assert.equal(report.safety.passed, false);
});

test('a plan that keeps accelerating cannot roll across an unreleased STOP', () => {
  const { world, ego, lane } = approachStop();
  ego.s = lane.length - ego.length / 2 - 6;
  ego.v = 4;
  world.egoControl = () => 1.5;
  for (let i = 0; i < 360 && ego.stopDone !== lane.id; i++) {
    world.step(1 / 60);
    assert.ok(ego.s + ego.length / 2 < lane.length);
  }
  assert.equal(ego.stopDone, lane.id);
  for (let i = 0; i < 180; i++) world.step(1 / 60);
  assert.notEqual(ego.lane, lane.id);
  assert.equal(world.stats.egoStopSignRuns, 0);
});

test('a STOP on a side street waits for traffic approaching on the priority road', () => {
  const world = new World({ seed: 5, agents: 1, extended: true });
  const { ego } = world;
  const priorityCar = world.vehicles[1];
  const stop = world.city.lanes.find((l) => l.approachKey === '0,1:S');
  const main = world.city.lanes.find((l) => l.approachKey === '0,1:W');
  Object.assign(ego, { lane: stop.id, s: stop.length - ego.length / 2 - 0.5, v: 0, dwell: 2, queue: [stop.next[0]] });
  Object.assign(ego, pointAt(stop, ego.s));
  Object.assign(priorityCar, { lane: main.id, s: main.length - 20, v: 8, queue: [main.next[0]] });
  Object.assign(priorityCar, pointAt(main, priorityCar.s));
  world.vehicles = [ego, priorityCar];
  world.peds = [];
  world.egoControl = () => 0;
  world.step(1 / 60);
  assert.notEqual(ego.stopDone, stop.id);
  world.vehicles = [ego];
  world.step(1 / 60);
  assert.equal(ego.stopDone, stop.id);
});

const standingPed = (id, x, y) => ({ id, x, y, heading: 0, v: 0,
  cross: { x0: x, y0: y, x1: x + 8, y1: y, done: 0, len: 8, speed: 0, jay: true, l: 0, k: 0, dir: 1 } });

test('the ego never accelerates into a pedestrian standing a metre in front of its bumper', () => {
  const world = new World({ agents: 0, extended: true });
  const ego = world.ego;
  world.vehicles = [ego];
  world.egoControl = () => 2; // a planner that missed the pedestrian
  ego.v = 0;
  const cos = Math.cos(ego.heading), sin = Math.sin(ego.heading);
  const ahead = ego.length / 2 + 0.9;
  world.peds = [standingPed(98, ego.x + cos * ahead, ego.y + sin * ahead)];
  const audit = new CityAudit(world);
  for (let i = 0; i < 240; i++) {
    world.step(1 / 60);
    audit.sample(1 / 60);
  }
  assert.equal(ego.v, 0);
  assert.equal(audit.results().safety.contactsAt60Hz, 0);
});

test('the ego brakes before a pedestrian that steps in front of it while it is rolling', () => {
  const world = new World({ agents: 0, extended: true });
  const ego = world.ego;
  world.vehicles = [ego];
  world.egoControl = () => 1;
  ego.v = 3;
  const cos = Math.cos(ego.heading), sin = Math.sin(ego.heading);
  const ahead = ego.length / 2 + 4;
  const ped = standingPed(97, ego.x + cos * ahead, ego.y + sin * ahead);
  world.peds = [ped];
  for (let i = 0; i < 300; i++) {
    world.step(1 / 60);
    const dx = ped.x - ego.x, dy = ped.y - ego.y;
    assert.ok(dx * cos + dy * sin - ego.length / 2 > 0, 'the bumper passed the pedestrian');
  }
});

test('two cars waiting at different STOP lines of one junction are not released together', () => {
  const { world, ego, lane } = approachStop();
  const inter = lane.approachKey.slice(0, lane.approachKey.lastIndexOf(':'));
  const other = world.city.lanes.find((l) => l.kind === 'road' && l.id !== lane.id
    && l.approachKey.startsWith(`${inter}:`) && lightState(world.city, l.approachKey, 0) === 'stop');
  assert.ok(other, 'the map has a junction with two STOP approaches');
  const second = { ...ego, id: 99, isEgo: false, lane: other.id, s: other.length - ego.length / 2 - 1, v: 0, queue: [other.next[0]] };
  Object.assign(second, pointAt(other, second.s));
  world.vehicles.push(second);
  ego.dwell = 2.5;
  second.dwell = 2.5;
  world.step(1 / 60);
  const released = [ego, second].filter((V) => V.stopDone === V.lane);
  assert.equal(released.length, 1);
});

test('a yellow the ego could stop for is not run when it turns red with the bumper next to the line', () => {
  for (const v of [1.5, 2, 2.5, 3, 4]) {
    for (const extra of [0.05, 0.4, 0.8, 1.2]) {
      for (const plan of [-1.4, 0.5]) {
        const world = new World({ agents: 0, extended: true });
        let lane;
        for (let t = 0; t < 120 && !lane; t += 0.05) {
          const l = world.city.lanes.find((c) => c.kind === 'road' && lightState(world.city, c.approachKey, t) === 'yellow');
          if (l) { lane = l; world.t = t; }
        }
        assert.ok(lane);
        const ego = world.ego;
        const room = v * v / (2 * 2.5) + extra; // feasible when the yellow starts
        Object.assign(ego, { lane: lane.id, s: lane.length - ego.length / 2 - 0.5 - room, v, queue: [lane.next[0]] });
        Object.assign(ego, pointAt(lane, ego.s));
        world.vehicles = [ego];
        world.peds = [];
        world.egoControl = () => plan;
        const audit = new CityAudit(world);
        for (let i = 0; i < 360; i++) {
          world.step(1 / 60);
          audit.sample(1 / 60);
        }
        const label = `v=${v} extra=${extra} plan=${plan}`;
        assert.equal(audit.results().safety.redLightsAtBumper, 0, label);
        assert.ok(ego.s + ego.length / 2 < lane.length, `${label} front over the line`);
      }
    }
  }
});

test('a pedestrian whose detour was planned round a car that then turned plans another one instead of freezing', () => {
  const world = new World({ agents: 0, extended: true });
  const ego = world.ego;
  world.vehicles = [ego];
  world.egoControl = () => 0;
  Object.assign(ego, { x: 75.42, y: -2.553, heading: 0.498, v: 0, length: 4.06, width: 1.73 });
  const ped = { id: 23, loop: 13, u: 175.2, speed: 1.4, dir: 1, v: 0, x: 77.6, y: -2.87, heading: Math.PI / 2, jay: false,
    cross: { mode: 'zebra', key: null, bold: true, x0: 75.8, y0: -5.8, x1: 75.8, y1: 5.8, len: 11.6, l: 14, k: 0, dir: -1, done: 0.7, speed: 1.4,
      detour: [{ x: 77.6, y: -0.33 }, { x: 75.8, y: -0.33 }], resumeAt: 5.47 } };
  world.peds = [ped];
  let crossed = false;
  for (let i = 0; i < 60 * 40 && !crossed; i++) {
    world.step(1 / 60);
    assert.ok(!boxesOverlap(ego, { x: ped.x, y: ped.y, heading: ped.heading, length: 0.6, width: 0.6 }), 'the pedestrian walked into the car');
    crossed = !ped.cross;
  }
  assert.ok(crossed, 'the pedestrian never finished crossing');
});
