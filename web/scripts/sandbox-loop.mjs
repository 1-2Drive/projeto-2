// Closed-loop check of the sandbox without the UI.
// Runs the synthetic city of sim.js with the ego driven by the decision server, waiting for every
// decision (so the run is reproducible), and reports how it drove.
//
// Usage (from web/, with scripts/serve_sandbox.py running):
//   npm run sandbox-loop                       # 300 s simulated, ML predictions
//   node --no-warnings scripts/sandbox-loop.mjs --seconds 120 --source cv
//   node --no-warnings scripts/sandbox-loop.mjs --idm   # the demo's IDM alone, for reference

import { Autopilot } from '../src/app/sandbox/autopilot.js';
import { World } from '../src/app/sandbox/sim.js';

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

const world = new World({ seed: SEED, agents: 32, extended: !args.base });
const pedestrians = async (obs) => {
  const res = await fetch(URL.replace('/decide', '/pedestrians'), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(obs) });
  if (!res.ok) throw new Error(`pedestrians ${res.status}`);
  return res.json();
};
const pilot = new Autopilot(world, { decide, pedestrians, source: SOURCE });
if (args.idm) world.egoControl = null; // reference run: the demo's IDM drives the ego

const stopReasons = {};
const started = Date.now();
let nextReport = 30;
for (let i = 0; i < Math.round(SECONDS / DT); i++) {
  if (!args.idm && pilot.needsDecision()) {
    const reason = world.stopLineAhead(world.ego)?.reason ?? 'none';
    stopReasons[reason] = (stopReasons[reason] ?? 0) + 1;
    await pilot.replan();
  }
  world.step(DT);
  pilot.tick(DT);
  if (world.t >= nextReport) {
    nextReport += 30;
    const s = pilot.summary();
    console.log(`t=${world.t.toFixed(0)} s  ${s.distanceM} m  ${s.meanSpeedKmh} km/h  collisions ${s.collisions}  ego red ${s.egoRedLightViolations}  min gap ${s.minGapM} m  fallback ${(s.fallbackShare * 100).toFixed(1)}%`);
  }
}
const summary = { mode: args.idm ? 'idm' : SOURCE, seed: SEED, ...pilot.summary(), stopReasonsAtDecisions: stopReasons, realSeconds: Math.round((Date.now() - started) / 1000) };
console.log(JSON.stringify(summary, null, 2));
if (pilot.lastError) console.log('last error:', String(pilot.lastError));
