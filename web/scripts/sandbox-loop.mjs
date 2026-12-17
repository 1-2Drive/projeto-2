// Closed-loop check of the sandbox without the UI.
// Runs the synthetic city of sim.js with the ego driven by the decision server, waiting for every
// decision (so the run is reproducible), and reports how it drove.
//
// Usage (from web/, with scripts/serve_sandbox.py running):
//   npm run sandbox-loop                       # 300 s simulated, ML predictions
//   node --no-warnings scripts/sandbox-loop.mjs --seconds 120 --source cv
//   node --no-warnings scripts/sandbox-loop.mjs --no-guards   # planner alone, without the ego's safety guards
//   node --no-warnings scripts/sandbox-loop.mjs --idm   # the demo's IDM alone, for reference

import { Autopilot } from '../src/app/sandbox/autopilot.js';
import { lightState, pointAt, World } from '../src/app/sandbox/sim.js';
import { appendFileSync, writeFileSync } from 'node:fs';
import { CityAudit } from './city-audit.mjs';

const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]?.startsWith('--') || all[i + 1] === undefined ? true : all[i + 1]] : null)).filter(Boolean),
);
const SECONDS = Number(args.seconds ?? 300);
const SOURCE = args.source ?? 'ml';
const URL = args.url ?? 'http://127.0.0.1:8770/decide';
const SEED = Number(args.seed ?? 11);
const DT = 1 / 60; // the prototype integrates at 60 Hz

const decide = async (obs) => {
  const res = await fetch(URL, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(obs) });
  if (!res.ok) throw new Error(`server answered ${res.status}: ${await res.text()}`);
  return res.json();
};

const world = new World({ seed: SEED, agents: 32, extended: !args.base, guards: !args['no-guards'] });
if (args.case) {
  const cases = { 'stop-left': ['stop', 'left'], 'red-right': ['red', 'right'] };
  if (!Object.hasOwn(cases, args.case)) throw new Error('Expected --case stop-left or red-right');
  const [signal, turn] = cases[args.case];
  const lane = world.city.lanes.find((candidate) =>
    candidate.kind === 'road' && lightState(world.city, candidate.approachKey, 0) === signal
    && candidate.next.some((id) => world.city.lanes[id].turn === turn));
  if (!lane) throw new Error(`The map does not contain ${args.case}`);
  const connector = lane.next.find((id) => world.city.lanes[id].turn === turn);
  const { ego } = world;
  Object.assign(ego, { lane: lane.id, s: lane.length - 14, v: 5, queue: [connector] });
  Object.assign(ego, pointAt(lane, ego.s));
  world.vehicles = [ego];
  world.peds = [];
}
const pedestrians = async (obs) => {
  const res = await fetch(URL.replace('/decide', '/pedestrians'), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(obs) });
  if (!res.ok) throw new Error(`pedestrians ${res.status}`);
  return res.json();
};
const pilot = new Autopilot(world, { decide, pedestrians, source: SOURCE });
if (args.idm) world.egoControl = null; // reference run: the demo's IDM drives the ego
if (!Number.isFinite(SECONDS) || SECONDS <= 0 || !Number.isInteger(SEED)) {
  throw new Error('Expected positive --seconds and an integer --seed');
}
const audit = new CityAudit(world);

if (!args.trace && (args['trace-from'] || args['trace-to'] || args['trace-vehicles'])) throw new Error('--trace-from, --trace-to and --trace-vehicles need --trace <file>');
const traceRange = args.trace ? [Number(args['trace-from'] ?? 0), Number(args['trace-to'] ?? SECONDS)] : null;
const stopReasons = {};
const started = Date.now();
let nextReport = 30;
let contactsReported = 0;
for (let i = 0; i < Math.round(SECONDS / DT); i++) {
  if (!args.idm && pilot.needsDecision()) {
    const reason = world.stopLineAhead(world.ego)?.reason ?? 'none';
    stopReasons[reason] = (stopReasons[reason] ?? 0) + 1;
    await pilot.replan();
    if (args.strict && pilot.lastError) throw new Error('City decision failed; refusing a fallback validation', { cause: pilot.lastError });
  }
  world.step(DT);
  pilot.tick(DT);
  if (traceRange && world.t >= traceRange[0] && world.t <= traceRange[1] && i % 15 === 0) {
    const e = world.ego;
    const near = world.peds.map((p) => ({ id: p.id, x: +p.x.toFixed(2), y: +p.y.toFixed(2), v: +(p.v ?? 0).toFixed(2), mode: p.mode, crossing: p.crossing, state: p.state, d: Math.hypot(p.x - e.x, p.y - e.y) }))
      .sort((a, b) => a.d - b.d).slice(0, 3).map((p) => ({ ...p, d: +p.d.toFixed(2) }));
    const watch = String(args['trace-vehicles'] ?? '').split(',').filter(Boolean).map(Number)
      .map((id) => world.vehicles.find((V) => V.id === id)).filter(Boolean)
      .map((V) => ({ id: V.id, x: +V.x.toFixed(2), y: +V.y.toFixed(2), v: +V.v.toFixed(2), lane: V.lane, s: +V.s.toFixed(2), acc: +V.acc?.toFixed(2) }));
    appendFileSync(args.trace, JSON.stringify({ t: +world.t.toFixed(2), ego: { x: +e.x.toFixed(2), y: +e.y.toFixed(2), v: +e.v.toFixed(2), lane: e.lane, s: +e.s?.toFixed(2), yaw: +(e.yaw ?? e.heading ?? 0).toFixed(2), stopDone: e.stopDone ?? null, dwell: +(e.dwell ?? 0).toFixed(2) }, stop: world.stopLineAhead(e) ?? null, near, watch, dec: pilot.plan?.decision }) + '\n');
  }
  audit.sample(DT);
  while (contactsReported < audit.contacts.length) {
    console.log('contact:', JSON.stringify(audit.contacts[contactsReported++]));
  }
  if (world.t >= nextReport) {
    nextReport += 30;
    const s = pilot.summary();
    console.log(`t=${world.t.toFixed(0)} s  ${s.distanceM} m  ${s.meanSpeedKmh} km/h  collisions ${s.collisions}  ego red ${s.egoRedLightViolations}  min gap ${s.minGapM} m  fallback ${(s.fallbackShare * 100).toFixed(1)}%`);
    if (args.snapshot) writeFileSync(args.snapshot, JSON.stringify({ t: world.t, ego: world.ego,
      vehicles: world.vehicles, peds: world.peds, decision: pilot.plan?.decision }, null, 2) + '\n');
  }
}
const summary = { mode: args.idm ? 'idm' : SOURCE, seed: SEED, ...pilot.summary(), stopReasonsAtDecisions: stopReasons, realSeconds: (Date.now() - started) / 1000 };
const report = { ...summary, scenario: args.case ?? 'city', ...audit.results() };
if (args.output) writeFileSync(args.output, JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify({ ...summary, ...report.safety, instances: report.instances.length }, null, 2));
if (pilot.lastError) console.log('last error:', String(pilot.lastError));
const coverage = args.case ? report.instances[0]?.score === 100 : report.instances.some((a) => a.score === 100);
if (args.strict && (summary.failures || (!args.idm && !summary.decisions) || !report.safety.passed || !coverage)) process.exitCode = 1;
