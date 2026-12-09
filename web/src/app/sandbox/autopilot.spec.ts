import { Autopilot, Decision, HISTORY, HORIZON_STEPS, MAX_DECEL, OBSERVATION_RADIUS, STOP_CLEARANCE, boxesOverlap } from './autopilot';
import { World } from './sim';

const box = (x: number, y: number, heading = 0, length = 4.5, width = 1.9) => ({ x, y, heading, length, width });

function fakeDecision(v: number[]): Decision {
  return {
    plan: v.map((vk, k) => ({ k, s: 0, v: vk, a: 0, x: 0, y: 0 })),
    predictions: {},
    uncertainty: {},
    min_distance: null,
    clearance_violation: false,
    stop_s: null,
    stop_reason: null,
    ml_agents: 2,
    expansions: 100,
    timing_ms: { features: 1, predict: 1, plan: 1 },
  };
}

describe('boxesOverlap', () => {
  it('detects end-to-end and side-by-side overlap, and the next lane as clear', () => {
    expect(boxesOverlap(box(0, 0), box(4.4, 0))).toBe(true);
    expect(boxesOverlap(box(0, 0), box(4.6, 0))).toBe(false);
    expect(boxesOverlap(box(0, 0), box(0, 3.6))).toBe(false); // next lane
    expect(boxesOverlap(box(0, 0), box(0, 1.8))).toBe(true);
    expect(boxesOverlap(box(0, 0), box(3.1, 0, Math.PI / 2))).toBe(true); // across, touching the front
  });
});

describe('Autopilot', () => {
  it('slows below the plan when the ego is ahead of where the plan expected it, and never speeds up to catch up', () => {
    const world = new World({ seed: 11, agents: 32 });
    const pilot = new Autopilot(world, { decide: async () => fakeDecision([0]) });
    // A plan at a steady 5 m/s from where the ego was when it asked (odometer 0).
    const v = Array.from({ length: 31 }, () => 5);
    const s = v.map((_, k) => 0.5 * k);
    pilot.plan = { t0: world.t, v, s, odo0: 0, decision: fakeDecision(v) };
    const ego = { ...world.ego, v: 5 };
    pilot.odometer = 0.5; // on the plan (0.1 s later it expects 0.5 m)
    expect(pilot.control(ego)).toBeCloseTo(0);
    pilot.odometer = 0.8; // 0.3 m ahead: target 5 - 0.3 = 4.7 m/s
    expect(pilot.control(ego)).toBeCloseTo((4.7 - 5) / 0.1);
    pilot.odometer = 5; // far ahead: the hardest braking
    expect(pilot.control(ego)).toBe(-6);
    pilot.odometer = 0; // behind: the plan's speed, no more
    expect(pilot.control(ego)).toBeCloseTo(0);
  });

  it('records the last second of everyone at 10 Hz', () => {
    const world = new World({ seed: 11, agents: 32 });
    const pilot = new Autopilot(world, { decide: async () => fakeDecision([0]) });
    const ego = pilot.history.get(world.ego.id)!;
    expect(ego).toHaveLength(HISTORY);
    expect(ego.slice(0, -1).every((e) => e === null)).toBe(true); // just started: no past yet
    for (let i = 0; i < 60; i++) {
      world.step(1 / 60);
      pilot.tick(1 / 60);
    }
    expect(pilot.history.get(world.ego.id)!.every((e) => e !== null)).toBe(true);
    expect(pilot.history.size).toBe(world.vehicles.length + world.peds.length);
  });

  it('builds the observation the server expects', () => {
    const world = new World({ seed: 11, agents: 32 });
    const pilot = new Autopilot(world, { source: 'cv' });
    const obs = pilot.observation();
    expect(obs.ego.history).toHaveLength(HISTORY);
    expect(obs.path).toHaveLength(61);
    expect(obs.path[0]).toEqual([world.ego.x, world.ego.y]);
    expect(obs.source).toBe('cv');
    for (const a of obs.agents) {
      const cur = a.history[HISTORY - 1]!;
      expect(Math.hypot(cur[0] - world.ego.x, cur[1] - world.ego.y)).toBeLessThanOrEqual(OBSERVATION_RADIUS);
      expect(a.id).not.toBe(world.ego.id);
    }
    expect(obs.agents.some((a) => a.type === 'PEDESTRIAN')).toBe(true);
    // every light: red at each step of the plan's horizon, starting with its present state
    expect(obs.signals.length).toBeGreaterThan(0);
    for (const s of obs.signals) {
      expect(s.must_stop).toHaveLength(HORIZON_STEPS + 1);
      expect(s.must_stop[0]).toBe(s.state === 'STOP');
    }
    expect(obs.signals.some((s) => s.must_stop.some((red) => red !== s.must_stop[0]))).toBe(true); // some change within 3 s
    if (obs.stop_s !== null) {
      // STOP_CLEARANCE before the line, but never closer than the ego can still stop
      const stop = world.egoStopTarget(world.ego, { lights: false })!;
      const reachable = world.ego.length / 2 + world.ego.v ** 2 / (2 * MAX_DECEL);
      expect(obs.stop_s).toBeCloseTo(Math.max(stop.dist - STOP_CLEARANCE, reachable + 0.01), 6);
    }
  });

  it('follows the speed of a recent plan and falls back to the IDM without one', async () => {
    const world = new World({ seed: 11, agents: 32 });
    const pilot = new Autopilot(world, { decide: async () => fakeDecision(Array.from({ length: 31 }, (_, k) => 0.15 * k)) });
    expect(pilot.control(world.ego)).toBeNull(); // no plan yet
    await pilot.replan();
    expect(pilot.lastObservation).not.toBeNull();
    expect(pilot.control(world.ego)).toBeCloseTo(1.5); // 0 -> 0.15 m/s in 0.1 s
    world.t += 2; // older than staleAfter (1.5 s)
    expect(pilot.control(world.ego)).toBeNull();
    expect(pilot.summary().decisions).toBe(1);
  });

  it('counts a failed decision and keeps driving on the IDM', async () => {
    const world = new World({ seed: 11, agents: 32 });
    const pilot = new Autopilot(world, { decide: async () => Promise.reject(new Error('offline')) });
    await pilot.replan();
    expect(pilot.summary().failures).toBe(1);
    expect(pilot.control(world.ego)).toBeNull();
    expect(pilot.inFlight).toBe(false);
  });

  it('counts a collision once per contact', () => {
    const world = new World({ seed: 11, agents: 32 });
    const pilot = new Autopilot(world, {});
    const other = world.vehicles.find((V) => !V.isEgo)!;
    Object.assign(other, { x: world.ego.x + 2, y: world.ego.y, heading: world.ego.heading });
    pilot.record();
    pilot.record();
    expect(pilot.summary().collisions).toBe(1);
    Object.assign(other, { x: world.ego.x + 30 });
    pilot.record();
    Object.assign(other, { x: world.ego.x + 2 });
    pilot.record();
    expect(pilot.summary().collisions).toBe(2);
  });
});

describe('pedestrian crossings', () => {
  it('pedestrians cross the zebras and no vehicle drives through them', () => {
    const world = new World({ seed: 3, agents: 32 });
    let crossings = 0;
    let wasCrossing = new Set<number>();
    let closest = Infinity;
    for (let i = 0; i < 4000; i++) {
      world.step(0.1);
      const now = new Set<number>();
      for (const p of world.peds) {
        if (!p.cross) continue;
        now.add(p.id);
        if (!wasCrossing.has(p.id)) crossings++;
        for (const v of world.vehicles) if (v.v > 0.3) closest = Math.min(closest, Math.hypot(v.x - p.x, v.y - p.y));
      }
      wasCrossing = now;
    }
    expect(crossings).toBeGreaterThan(20);
    expect(closest).toBeGreaterThan(1.8);
  });
});
