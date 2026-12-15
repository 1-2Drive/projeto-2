import assert from 'node:assert/strict';
import test from 'node:test';
import { CityAudit } from './city-audit.mjs';
import { lightState, pointAt, World } from '../src/app/sandbox/sim.js';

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
