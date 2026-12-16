import { idmAccel, Lane, TrafficEnv, TrafficSim } from './scene-traffic';

const LANES: Lane[] = [
  { off: 5.4, dir: 1 },
  { off: 1.8, dir: 1 },
  { off: -1.8, dir: 1 },
  { off: -13, dir: -1 },
  { off: -16.6, dir: -1 },
];

function env(desired: number, ego: TrafficEnv['ego'], lo = 0, hi = 800): TrafficEnv {
  return { ego, lo, hi, desired: () => desired, hazards: [] };
}

function assertNoOverlap(sim: TrafficSim, ego: TrafficEnv['ego']): void {
  sim.lanes.forEach((_, li) => {
    const occ = sim.cars
      .filter((c) => c.lane === li || (c.change < 1 && c.from === li))
      .map((c) => ({ s: c.s, len: c.len }));
    if (ego && ego.lane === li) occ.push({ s: ego.s, len: ego.len });
    occ.sort((a, b) => a.s - b.s);
    for (let i = 1; i < occ.length; i++) {
      expect(occ[i].s - occ[i - 1].s).toBeGreaterThanOrEqual((occ[i].len + occ[i - 1].len) / 2 - 1e-6);
    }
  });
}

describe('idmAccel', () => {
  it('brakes when closing in on a slower leader and accelerates on a free road', () => {
    expect(idmAccel(25, 30, Infinity, 0)).toBeGreaterThan(0);
    expect(idmAccel(25, 30, 15, 20)).toBeLessThan(-2);
  });
});

describe('TrafficSim', () => {
  it('never lets cars overlap each other or the ego, in free flow and in a jam', () => {
    for (const v of [30, 2]) {
      const sim = new TrafficSim(LANES, 400, 3);
      const ego = { s: 300, v, lane: 1, len: 5.1 };
      for (let i = 0; i < 600; i++) {
        ego.s += ego.v * 0.1;
        sim.step(0.1, env(v, ego, ego.s - 100, ego.s + 500));
        assertNoOverlap(sim, ego);
      }
      expect(sim.cars.length).toBeGreaterThan(20);
    }
  });

  it('makes a follower slow down behind a slow leader', () => {
    const sim = new TrafficSim([{ off: 0, dir: 1 }], 2, 1);
    const e = env(30, null, 0, 10_000);
    sim.step(0, e);
    sim.cars.length = 0;
    sim.cars.push(
      { id: 1, s: 100, v: 28, acc: 0, lane: 0, from: 0, change: 1, len: 4.5, kind: 0, color: 0, vf: 1, hazard: false, think: 99, merge: 1, leave: 0, rampSide: 1 },
      { id: 2, s: 180, v: 3, acc: 0, lane: 0, from: 0, change: 1, len: 4.5, kind: 0, color: 0, vf: 0.1, hazard: false, think: 99, merge: 1, leave: 0, rampSide: 1 },
    );
    const follower = sim.cars[0];
    for (let i = 0; i < 300; i++) sim.step(0.1, e);
    // The sim is full (max 2) so nothing spawns; the leader crawls at ~3 m/s and the follower must match it.
    expect(follower.v).toBeLessThan(5);
    expect(sim.cars[1].s - follower.s).toBeGreaterThan(4.5);
  });

  it('packs a jam much denser than free-flowing traffic', () => {
    const count = (v: number) => {
      const sim = new TrafficSim([{ off: 0, dir: 1 }], 400, 5);
      sim.step(0.1, env(v, null, 0, 600));
      return sim.cars.length;
    };
    expect(count(2)).toBeGreaterThan(count(30) * 2);
  });

  it('spaces cars by the measured headway: heavier flow packs more cars', () => {
    const count = (headway: number) => {
      const sim = new TrafficSim([{ off: 0, dir: 1 }], 400, 5);
      sim.step(0.1, { ...env(30, null, 0, 2000), headway: () => headway });
      return sim.cars.length;
    };
    expect(count(60)).toBeGreaterThan(count(300) * 2.5);
  });

  it('adds cars at an on-ramp and lets cars of the edge lane leave at an off-ramp', () => {
    const sim = new TrafficSim(LANES, 400, 3);
    const e: TrafficEnv = { ...env(28, null, 0, 3000), headway: () => 120, ramps: [{ s: 1000, kind: 'on', side: 1, rate: 0.5 }] };
    sim.step(0.1, e);
    sim.cars.length = 0;
    let joined = 0;
    for (let i = 0; i < 300; i++) {
      sim.step(0.1, e);
      for (const c of sim.cars.filter((c) => c.merge < 1)) {
        expect(c.lane).toBe(sim.edgeLane(1));
        expect(c.s).toBeGreaterThan(1000);
        joined++;
      }
    }
    expect(joined).toBeGreaterThan(0);

    const off = new TrafficSim(LANES, 400, 3);
    const eo: TrafficEnv = { ...env(28, null, 0, 3000), headway: () => 60, ramps: [{ s: 1500, kind: 'off', side: 1, rate: 1 }] };
    off.step(0.1, eo);
    let left = 0;
    const seen = new Set<number>();
    for (let i = 0; i < 400; i++) {
      off.step(0.1, eo);
      for (const c of off.cars) if (c.leave > 0 && !seen.has(c.id)) {
        seen.add(c.id);
        expect(c.lane).toBe(off.edgeLane(1));
        left++;
      }
    }
    expect(left).toBeGreaterThan(0);
  });
});
