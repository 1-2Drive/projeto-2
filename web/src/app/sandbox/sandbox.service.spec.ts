import { TestBed } from '@angular/core/testing';

import { FeedbackService } from '../services/feedback.service';
import { PlaybackService } from '../services/playback.service';
import { ScenarioDataService } from '../services/scenario-data.service';
import { ViewStateService } from '../services/view-state.service';
import { Decision } from './autopilot';
import { KEEP_STEPS, SANDBOX_ID, SandboxService } from './sandbox.service';

const decision: Decision = {
  plan: Array.from({ length: 31 }, (_, k) => ({ k, s: k, v: 10, a: k === 1 ? -3 : 0, x: k, y: 0 })),
  predictions: {
    '5': { source: 'ml', points: Array.from({ length: 31 }, (_, k) => [20 + k, 0] as [number, number]) },
    '10003': { source: 'cv', points: Array.from({ length: 31 }, () => [5, 6] as [number, number]) },
  },
  uncertainty: { '5': { heading: 0, '1s': { fwd: [8, 12], lat: [-0.3, 0.3] }, '3s': { fwd: [25, 35], lat: [-1, 1] } } },
  min_distance: 4.2,
  clearance_violation: false,
  stop_s: null,
  stop_reason: null,
  ml_agents: 1,
  expansions: 900,
  timing_ms: { features: 1, predict: 20, plan: 150 },
};

function serve(online: boolean) {
  return vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
    if (!online) throw new TypeError('connection refused');
    const url = String(input);
    if (url.endsWith('/health')) return new Response('{"ok": true}', { status: 200 });
    if (url.endsWith('/decide')) return new Response(JSON.stringify(decision), { status: 200 });
    return new Response('', { status: 404 });
  });
}

describe('SandboxService', () => {
  afterEach(() => {
    TestBed.inject(SandboxService).stop();
    vi.restoreAllMocks();
  });

  it('shows the run of the city as a scenario that grows in place', () => {
    serve(true);
    const sandbox = TestBed.inject(SandboxService);
    const data = TestBed.inject(ScenarioDataService);
    sandbox.start();
    const scenario = data.scenario()!;
    expect(scenario.id).toBe(SANDBOX_ID);
    expect(scenario.numSteps).toBe(1); // the first state of everyone is recorded before showing it
    expect(scenario.tracks).toHaveLength(91); // extended city: vehicles (ego included), cyclists, parked cars and pedestrians
    expect(scenario.sdc.states[0]?.z).toBeCloseTo(0.8); // Waymo convention: centre of the box
    expect(scenario.city.lanes.length).toBeGreaterThan(0);
    expect(scenario.lights[0].length).toBe(64);
    expect(TestBed.inject(PlaybackService).playing()).toBe(true);
  });

  it('turns each decision into a live planning scene', async () => {
    serve(true);
    const sandbox = TestBed.inject(SandboxService);
    const data = TestBed.inject(ScenarioDataService);
    sandbox.start();
    const pilot = (sandbox as unknown as { pilot: { replan(): Promise<void>; world: { t: number } } }).pilot;
    await pilot.replan();
    (sandbox as unknown as { onDecision(t0: number): void }).onDecision(pilot.world.t);
    const scene = data.scenario()!.scenes[0];
    expect([...scene.plans.keys()]).toEqual(['ml']);
    expect(scene.predictions.get(5)!.has('ml')).toBe(true);
    expect(scene.predictions.get(10003)!.has('cv')).toBe(true); // shown with the source it really had
    expect(scene.uncertainty.get(5)!.byHorizon.get(3)).toEqual({ fwd: [25, 35], lat: [-1, 1] });
    expect(scene.summary.get('ml')!.emergency_brakes).toBe(1);
    expect(sandbox.decision()).toMatchObject({ source: 'ml', mlAgents: 1, obstacles: 2, decisionMs: 171 });
    expect(sandbox.decision()!.roundTripMs).toBeGreaterThanOrEqual(0);
    expect(scene.egoHeading).toBeCloseTo(data.scenario()!.sdc.states[0]!.heading);
  });

  it('keeps only the latest steps of a long run', () => {
    serve(false);
    const sandbox = TestBed.inject(SandboxService);
    const data = TestBed.inject(ScenarioDataService);
    sandbox.start();
    const record = (sandbox as unknown as { recordStep(): void }).recordStep.bind(sandbox);
    for (let i = 0; i < 2000; i++) record();
    const scenario = data.scenario()!;
    expect(scenario.numSteps).toBe(2001);
    const kept = (arr: unknown[]) => arr.filter((x) => x !== undefined).length;
    expect(kept(scenario.sdc.states)).toBeLessThanOrEqual(KEEP_STEPS + 100);
    expect(kept(scenario.lights)).toBeLessThanOrEqual(KEEP_STEPS + 100);
    expect(scenario.sdc.states[2000]).toBeDefined(); // the latest steps, at the same indices
    expect(scenario.lights[2000]).toHaveLength(64);
    expect(scenario.sdc.firstStep).toBeGreaterThan(2000 - KEEP_STEPS - 100);
  });

  it('does not ask for decisions while offline, only /health every few seconds', async () => {
    const fetch = serve(false);
    const sandbox = TestBed.inject(SandboxService);
    sandbox.start();
    await sandbox.checkServer();
    fetch.mockClear();
    const decide = (sandbox as unknown as { decide(obs: unknown): Promise<unknown> }).decide.bind(sandbox);
    for (let i = 0; i < 5; i++) await expect(decide({})).rejects.toThrow();
    expect(fetch).not.toHaveBeenCalled();
  });

  it('says so when the decision server is offline', async () => {
    serve(false);
    const sandbox = TestBed.inject(SandboxService);
    sandbox.start();
    await sandbox.checkServer();
    expect(sandbox.server()).toBe('offline');
    expect(TestBed.inject(FeedbackService).toastText()).toContain('serve_sandbox.py');
  });

  it('holds simulated time at 1× for a late decision, then carries on without it', async () => {
    let now = 1000;
    let frame: FrameRequestCallback = () => {};
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    vi.spyOn(globalThis, 'requestAnimationFrame').mockImplementation((callback) => {
      frame = callback;
      return 1;
    });
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) =>
      String(input).endsWith('/health') ? new Response('{"ok": true}', { status: 200 }) : new Promise<Response>(() => {}),
    );
    const sandbox = TestBed.inject(SandboxService);
    const playback = TestBed.inject(PlaybackService);
    sandbox.start();
    await sandbox.checkServer();
    const run = (ms: number) => {
      for (let t = 0; t < ms; t += 100) {
        now += 100;
        frame(now);
      }
      return playback.duration();
    };

    const held = run(500);
    expect(sandbox.waitingForDecision()).toBe(true);
    expect(run(1000)).toBe(held); // still holding: the simulation does not advance
    expect(run(3000)).toBeGreaterThan(held); // gave up waiting after 2 s
    expect(sandbox.waitingForDecision()).toBe(false);
  });

  it('always plans with the ML predictions, and stops cleanly', () => {
    serve(true);
    const sandbox = TestBed.inject(SandboxService);
    sandbox.start();
    expect((sandbox as unknown as { pilot: { source: string } }).pilot.source).toBe('ml');
    sandbox.stop();
    expect(sandbox.active()).toBe(false);
    expect(TestBed.inject(PlaybackService).playing()).toBe(false);
  });
});
