import assert from 'node:assert/strict';
import test from 'node:test';
import { CityAudit } from './city-audit.mjs';
import { lightState, pointAt, World } from '../src/app/sandbox/sim.js';
import { Autopilot, boxesOverlap } from '../src/app/sandbox/autopilot.js';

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

test('a car that moves onto the way a pedestrian planned round it does not freeze them', () => {
  const world = new World({ agents: 0, extended: true });
  const ego = world.ego;
  world.vehicles = [ego];
  world.egoControl = () => 0;
  ego.v = 0;
  Object.assign(ego, pointAt(world.city.lanes[ego.lane], ego.s));
  // A crossing straight across the lane, through the middle of the car (world.step keeps cars on their lane).
  const along = { x: Math.cos(ego.heading), y: Math.sin(ego.heading) };
  const across = { x: -along.y, y: along.x };
  const at = (d) => ({ x: ego.x + across.x * d, y: ego.y + across.y * d });
  const start = at(-8), end = at(8);
  const ped = { id: 23, loop: 0, u: 0, speed: 1.4, dir: 1, v: 0, ...at(-4), heading: ego.heading + Math.PI / 2, jay: true,
    cross: { x0: start.x, y0: start.y, x1: end.x, y1: end.y, done: 4, len: 16, speed: 1.4, jay: true, l: 0, k: 0, dir: 1 } };
  world.peds = [ped];
  for (let i = 0; i < 600 && ped.cross && !ped.cross.detour; i++) world.step(1 / 60);
  assert.ok(ped.cross?.detour, 'a way round was planned');
  const planned = ped.cross.detour[0];
  // Same tick: the car rolls until it covers the first leg of that way.
  ego.s += (planned.x - ego.x) * along.x + (planned.y - ego.y) * along.y;
  for (let i = 0; i < 60 * 60 && ped.cross; i++) {
    world.step(1 / 60);
    assert.ok(!boxesOverlap(ego, { x: ped.x, y: ped.y, heading: ped.heading, length: 0.6, width: 0.6 }), 'walked into the car');
  }
  assert.equal(ped.cross, null, 'the pedestrian never finished crossing');
});

test('a released STOP that is revoked does not owe a second two-second stop', () => {
  const { world, ego, lane } = approachStop();
  ego.stopDone = lane.id;
  ego.dwell = 2;
  ego.s = lane.length - ego.length / 2 - 5;
  ego.v = 2;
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
});

test('standing without progress is reported as blocked, waiting at a red light is not', () => {
  for (const [signal, blocked] of [['stop', true], ['red', false]]) {
    const world = new World({ agents: 0, extended: true });
    const lane = world.city.lanes.find((l) => l.kind === 'road' && lightState(world.city, l.approachKey, 0) === signal);
    const { ego } = world;
    Object.assign(ego, { lane: lane.id, s: lane.length - ego.length / 2 - 3, v: 0, queue: [lane.next[0]] });
    Object.assign(ego, pointAt(lane, ego.s));
    const audit = new CityAudit(world);
    // The light is not advanced: only the audit's clock runs, so a red stays red.
    for (let i = 0; i < 100; i++) audit.sample(1);
    const { safety } = audit.results();
    assert.equal(safety.blocked, blocked, signal);
    assert.equal(safety.passed, !blocked, signal);
  }
});

test('guard interventions are counted, and can be switched off to judge the planner alone', () => {
  for (const guards of [true, false]) {
    const world = new World({ agents: 0, extended: true, guards });
    let lane;
    for (let t = 0; t < 120 && !lane; t++) {
      lane = world.city.lanes.find((l) => l.kind === 'road' && lightState(world.city, l.approachKey, t) === 'red');
      if (lane) world.t = t;
    }
    const { ego } = world;
    world.vehicles = [ego];
    world.peds = [];
    Object.assign(ego, { lane: lane.id, s: lane.length - ego.length / 2 - 6, v: 4, queue: [lane.next[0]] });
    Object.assign(ego, pointAt(lane, ego.s));
    world.egoControl = () => 1.5;
    const audit = new CityAudit(world);
    for (let i = 0; i < 180; i++) {
      world.step(1 / 60);
      audit.sample(1 / 60);
    }
    const { safety } = audit.results();
    assert.equal(safety.redLightsAtBumper, guards ? 0 : 1);
    assert.equal(safety.guardInterventions.stopLine > 0, guards);
    assert.equal(safety.unassisted, false);
  }
});

test('the pedestrian guard follows the planned path round a turn', () => {
  const world = new World({ agents: 0, extended: true });
  const connector = world.city.lanes.find((l) => l.kind === 'connector' && l.turn === 'right');
  const { ego } = world;
  world.vehicles = [ego];
  Object.assign(ego, { lane: connector.id, s: 0.5, v: 5, queue: [connector.next[0]], length: 4 });
  Object.assign(ego, pointAt(connector, ego.s));
  world.egoControl = () => 2;
  const onPath = world.pathPoint(ego, 6.3);
  const lateral = -(onPath.x - ego.x) * Math.sin(ego.heading) + (onPath.y - ego.y) * Math.cos(ego.heading);
  assert.ok(Math.abs(lateral) > ego.width / 2 + 0.6, 'the turn leaves the straight strip');
  world.peds = [standingPed(96, onPath.x, onPath.y)];
  world.step(1 / 60);
  assert.ok(ego.v < 5, `did not brake for the person round the turn: ${ego.v}`);
});

test('a plan that only crawls holds the ego still, a plan that is setting off does not', () => {
  for (const [speeds, moves] of [[Array(31).fill(0.266), false], [Array.from({ length: 31 }, (_, k) => 0.1 + 0.1 * k), true]]) {
    const world = new World({ agents: 0, extended: true });
    const pilot = new Autopilot(world, { decide: async () => null });
    pilot.plan = { t0: world.t, v: speeds, s: null };
    pilot.dt = 1 / 60;
    world.ego.v = 0;
    world.ego.acc = 0;
    assert.equal(pilot.control(world.ego) > 0, moves, `${speeds[0]}`);
  }
});

test('a priority car further up than its approach lane is always outside the STOP rule window', () => {
  // #stopSign only looks at priority traffic already on the approach lane, within 8 m + 3 s of travel.
  // That is enough while every such lane is longer than the window: if the map changes, look upstream.
  const world = new World({ agents: 32, extended: true });
  const junction = (lane) => lane.approachKey.slice(0, lane.approachKey.lastIndexOf(':'));
  const roads = world.city.lanes.filter((l) => l.kind === 'road');
  const stops = new Set(roads.filter((l) => lightState(world.city, l.approachKey, 0) === 'stop').map(junction));
  const priority = roads.filter((l) => stops.has(junction(l)) && lightState(world.city, l.approachKey, 0) === 'free');
  assert.ok(priority.length);
  const longest = Math.max(...world.vehicles.map((V) => V.length));
  for (const lane of priority) assert.ok(lane.length - longest / 2 > 8 + 3 * lane.speedLimit, `lane ${lane.id}`);
});

test('a served STOP just past the line is released, one never served is not', () => {
  for (const [dwell, released] of [[2, true], [0, false]]) {
    const { world, ego, lane } = approachStop();
    ego.dwell = dwell;
    ego.s = lane.length - ego.length / 2 + 1; // the bumper 1 m over the line, the centre short of it
    ego.v = 0;
    Object.assign(ego, pointAt(lane, ego.s));
    world.step(1 / 60);
    assert.equal(ego.stopDone === lane.id, released, `dwell ${dwell}`);
  }
});

test('the planner is told to stop for a yellow it can stop for, not for one it is on top of', () => {
  for (const [frontToLine, v, stops] of [[10, 0.8, true], [2, 7, false]]) {
    const world = new World({ agents: 0, extended: true });
    const pilot = new Autopilot(world, { decide: async () => null });
    const signal = pilot.signals.find((s) => lightState(world.city, s.approachKey, 0) !== 'stop' && lightState(world.city, s.approachKey, 0) !== 'free');
    const lane = world.city.lanes[signal.laneId];
    while (lightState(world.city, lane.approachKey, world.t) !== 'yellow') world.t += 0.1;
    const { ego } = world;
    Object.assign(ego, { lane: lane.id, s: lane.length - ego.length / 2 - frontToLine, v, queue: [lane.next[0]] });
    Object.assign(ego, pointAt(lane, ego.s));
    pilot.record();
    const sent = pilot.observation().signals.find((s) => s.x === signal.x && s.y === signal.y);
    assert.equal(sent.must_stop[0], stops, `${frontToLine} m at ${v} m/s`);
  }
});

test('at a STOP only the head of a queue is released, even if the car behind was cleared first', () => {
  const { world, ego, lane } = approachStop();
  const head = lane.length - ego.length / 2 - 1;
  const behind = { ...ego, id: 99, isEgo: false, s: head - ego.length - 0.5, v: 0, dwell: 2, stopDone: lane.id, queue: [...ego.queue] };
  Object.assign(ego, { s: head, v: 0, dwell: 2, stopDone: undefined });
  for (const V of [ego, behind]) Object.assign(V, pointAt(lane, V.s));
  world.vehicles.push(behind);
  world.step(1 / 60);
  assert.equal(ego.stopDone, lane.id);
  assert.notEqual(behind.stopDone, lane.id);
});

test('a yellow stop remembered on a lane is forgotten once the ego leaves it', () => {
  const world = new World({ agents: 0, extended: true });
  const pilot = new Autopilot(world, { decide: async () => null });
  const signal = pilot.signals.find((s) => lightState(world.city, s.approachKey, 0) !== 'stop' && lightState(world.city, s.approachKey, 0) !== 'free');
  const lane = world.city.lanes[signal.laneId];
  while (lightState(world.city, lane.approachKey, world.t) !== 'yellow') world.t += 0.1;
  const { ego } = world;
  world.vehicles = [ego];
  world.peds = [];
  const place = (frontToLine, v) => {
    Object.assign(ego, { lane: lane.id, s: lane.length - ego.length / 2 - frontToLine, v, queue: [lane.next[0]] });
    Object.assign(ego, pointAt(lane, ego.s));
    pilot.record();
  };
  const told = () => pilot.observation().signals.find((s) => s.x === signal.x && s.y === signal.y).must_stop[0];

  // Both memories are set while there is room to stop.
  place(10, 0.8);
  assert.equal(told(), true);
  world.egoControl = () => 0;
  world.step(1 / 60);
  assert.equal(ego.yellowStop, lane.id);

  // The ego drives off the lane while still remembering it.
  Object.assign(ego, { s: lane.length - 0.01, v: 7 });
  world.egoControl = () => 0;
  world.guards = false;
  world.step(1 / 60);
  assert.notEqual(ego.lane, lane.id);
  assert.equal(ego.yellowStop, undefined);

  // Back on the same lane, on top of the line at speed: too late to stop.
  while (lightState(world.city, lane.approachKey, world.t) !== 'yellow') world.t += 0.1;
  place(2, 7);
  assert.equal(told(), false);
});
