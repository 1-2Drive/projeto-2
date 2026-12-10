import { DestroyRef, Injectable, inject, signal } from '@angular/core';

import {
  ObstacleUncertainty,
  PlanSummaryRow,
  PlanningScene,
  Point2,
  PredictionSource,
  Scenario,
  Track,
  TrackState,
  TrafficLight,
} from '../models/scenario.model';
import { PlanModeId } from '../models/view.model';
import { FeedbackService } from '../services/feedback.service';
import { PlaybackService } from '../services/playback.service';
import { ScenarioDataService } from '../services/scenario-data.service';
import { Autopilot, AutopilotSummary, Decision, Observation, PED_ID_OFFSET } from './autopilot';
import { SIGNAL_STATE, citySignalLanes } from './city-map';
import { SimLane, World, lightState } from './sim';

/** The decision server (scripts/serve_sandbox.py); ?server= overrides it. */
export const DEFAULT_SERVER = 'http://127.0.0.1:8770';
export const SANDBOX_ID = 'live-sandbox';
const SIM_DT = 1 / 60; // the prototype integrates at 60 Hz
const KEEP_SCENES = 40;
/**
 * Recorded steps kept in memory: the charts' 60 s window plus a margin for the scenes kept and the
 * interpolation. Older steps are dropped every TRIM_EVERY steps, so a long run does not grow.
 */
export const KEEP_STEPS = 700;
const TRIM_EVERY = 100;
/** While the server is offline, /health is tried at most this often (ms) instead of every decision. */
const RETRY_MS = 3000;
/** A decision that takes longer is given up (ms), so a hung server cannot stall the run. */
const DECIDE_TIMEOUT_MS = 10000;
const PEDESTRIAN_Z = 0.15 + 0.89; // on the sidewalk, Waymo z = centre of the box
const VEHICLE_HEIGHT = 1.6;

export type ServerState = 'unknown' | 'online' | 'offline';

/** What the planning panel shows about the decision being followed. */
export interface LiveDecisionInfo {
  t: number;
  source: 'ml' | 'cv';
  stopReason: string | null;
  mlAgents: number;
  obstacles: number;
  minDistance: number | null;
  clearanceViolation: boolean;
  /** Work of the server (features, prediction and plan). */
  decisionMs: number;
  /** Round trip seen by the browser: the request, the server's queue and its work. */
  roundTripMs: number | null;
}

export function serverUrl(): string {
  const fromUrl = typeof location === 'undefined' ? null : new URLSearchParams(location.search).get('server');
  return fromUrl || DEFAULT_SERVER;
}

/**
 * Live sandbox: the synthetic city of the prototype runs in the browser
 * and the ego drives itself with the decisions of the Python server (the benchmark's ML model and
 * A* planner). The run is recorded at 10 Hz as a Scenario that grows in place, which the layers
 * (map, agents, plan, predictions, cone) and the charts draw.
 */
@Injectable({ providedIn: 'root' })
export class SandboxService {
  private readonly data = inject(ScenarioDataService);
  private readonly playback = inject(PlaybackService);
  private readonly feedback = inject(FeedbackService);

  readonly active = signal(false);
  readonly server = signal<ServerState>('unknown');
  readonly summary = signal<AutopilotSummary | null>(null);
  readonly decision = signal<LiveDecisionInfo | null>(null);
  /** True while the ego follows a recent plan; false while the demo's IDM drives it. */
  readonly following = signal(false);
  /** Age of the latest plan in simulated seconds, or null before the first one. */
  readonly planAge = signal<number | null>(null);
  /**
   * Simulated seconds per real second over the last half second: below the chosen speed when the
   * simulation waits for the server (faster than real time) or the frames are slow.
   */
  readonly simRate = signal<number | null>(null);

  /** The ego's errand: where it is going (the trip's position mapped into the city) and how far is left (m). */
  readonly nav = signal<{ status: string; distM: number | null } | null>(null);

  private world: World | null = null;
  private pilot: Autopilot | null = null;
  private scenario: Scenario | null = null;
  private tracks = new Map<number, Track>();
  private signalLanes: SimLane[] = [];
  private rafId = 0;
  private last = 0;
  private acc = 0;
  private summaryClock = 0;
  /** Oldest step still kept in memory. */
  private keptFrom = 0;
  /** Simulated and real time since the last summary, for simRate. */
  private rateSim = 0;
  private rateReal = 0;
  private nextRetry = 0;
  readonly url = serverUrl();

  constructor() {
    inject(DestroyRef).onDestroy(() => this.stop());
  }

  /** Starts a new run of the city (seed 11, as the prototype) and shows it. */
  start(seed = 11): void {
    this.stop();
    const world = new World({ seed, agents: 32, extended: true });
    this.world = world;
    this.signalLanes = citySignalLanes(world.city);
    const pilot = new Autopilot(world, {
      decide: (obs) => this.decide(obs),
      pedestrians: (obs) => this.pedestrians(obs),
      source: 'ml',
    });
    this.pilot = pilot;
    this.keptFrom = 0;
    this.acc = 0;
    this.scenario = this.emptyScenario(world);
    this.recordStep(); // the first state of every track, before the views see the scenario
    pilot.onRecord = () => this.recordStep();

    this.active.set(true);
    this.data.show(this.scenario);
    this.playback.duration.set(0);
    this.playback.time.set(0);
    this.playback.play();
    this.checkServer();

    this.last = performance.now();
    this.rafId = requestAnimationFrame(this.frame);
  }

  /** Extent of the city's roads (m), for mapping the trip's coordinates into it. */
  cityBounds(): { minX: number; maxX: number; minY: number; maxY: number } | null {
    const inters = this.world?.city.inters;
    if (!inters?.length) return null;
    const xs = inters.map((i) => i.x);
    const ys = inters.map((i) => i.y);
    return { minX: Math.min(...xs), maxX: Math.max(...xs), minY: Math.min(...ys), maxY: Math.max(...ys) };
  }

  /** Sends the ego to the road point nearest to (x, y); the A* route over the lanes and the ML+A* speed plan do the rest. */
  navigateTo(x: number, y: number): boolean {
    const world = this.world;
    if (!world) return false;
    const res = world.setDestination(x, y);
    if (res.ok && world.status === 'preview') world.go();
    return res.ok;
  }

  cancelNavigation(): void {
    this.world?.cancel();
    this.nav.set(null);
  }

  stop(): void {
    cancelAnimationFrame(this.rafId);
    this.rafId = 0;
    if (this.world) this.world.egoControl = null;
    this.world = null;
    this.pilot = null;
    this.scenario = null;
    this.tracks.clear();
    if (this.active()) {
      this.active.set(false);
      this.playback.pause();
    }
    this.decision.set(null);
    this.nav.set(null);
    this.summary.set(null);
    this.planAge.set(null);
    this.simRate.set(null);
    this.following.set(false);
    this.data.planFollowed.set(false);
  }

  async checkServer(): Promise<void> {
    const ok = await this.ping();
    this.server.set(ok ? 'online' : 'offline');
    if (!ok) {
      this.nextRetry = performance.now() + RETRY_MS;
      this.feedback.toast('Server offline · the ego drives with the IDM · run python scripts/serve_sandbox.py', 9000);
    }
  }

  private async ping(): Promise<boolean> {
    try {
      const res = await fetch(`${this.url}/health`, { signal: AbortSignal.timeout(RETRY_MS) });
      return res.ok;
    } catch {
      return false;
    }
  }

  private async decide(obs: Observation): Promise<Decision> {
    // Offline: no request per decision (each failed one is an error in the console); /health is
    // tried every few seconds instead, and the decisions resume when it answers.
    if (this.server() === 'offline') {
      const now = performance.now();
      if (now < this.nextRetry) throw new Error('decision server offline');
      this.nextRetry = now + RETRY_MS;
      if (!(await this.ping())) throw new Error('decision server offline');
      this.server.set('online');
      this.feedback.toast('Decision server back online · the ego follows the A* plan', 4000);
    }
    try {
      const res = await fetch(`${this.url}/decide`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(obs),
        signal: AbortSignal.timeout(DECIDE_TIMEOUT_MS),
      });
      if (!res.ok) throw new Error(`server answered ${res.status}`);
      const decision = (await res.json()) as Decision;
      if (this.server() !== 'online') this.server.set('online');
      return decision;
    } catch (err) {
      // From 'unknown' (the first /health has not answered) checkServer gives the message.
      if (this.server() === 'online') this.feedback.toast('Lost the decision server · the ego drives with the IDM', 6000);
      this.server.set('offline');
      this.nextRetry = performance.now() + RETRY_MS;
      throw err;
    }
  }

  /** The pedestrian model's answer for every pedestrian (the traffic yields to those about to cross). */
  private async pedestrians(obs: object): Promise<Record<string, { uses_crosswalk: boolean; target: [number, number] }>> {
    if (this.server() !== 'online') throw new Error('decision server offline');
    const res = await fetch(`${this.url}/pedestrians`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(obs),
      signal: AbortSignal.timeout(DECIDE_TIMEOUT_MS),
    });
    if (!res.ok) throw new Error(`server answered ${res.status}`);
    return res.json();
  }

  private readonly frame = () => {
    const world = this.world;
    const pilot = this.pilot;
    if (!world || !pilot) return;
    const now = performance.now();
    const dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    // Faster than real time, the simulation waits for each decision (as web/scripts/sandbox-loop.mjs
    // does): otherwise the server's latency, times the speed, would make every plan stale on arrival.
    const lockstep = this.playback.speed() > 1;
    const simBefore = world.t;
    if (this.playback.playing() && !(lockstep && pilot.inFlight)) {
      this.acc += dt * this.playback.speed();
      let n = 0;
      while (this.acc >= SIM_DT && n++ < 30) {
        world.step(SIM_DT);
        pilot.tick(SIM_DT);
        this.acc -= SIM_DT;
        if (pilot.needsDecision()) {
          const t0 = world.t;
          pilot.replan().then(() => this.onDecision(t0));
          if (lockstep && pilot.inFlight) {
            this.acc = 0;
            break;
          }
        }
      }
    } else {
      this.acc = 0;
    }
    if (this.playback.playing()) {
      this.rateSim += world.t - simBefore;
      this.rateReal += dt;
    }
    // Shown one step behind the latest record, so the agents can be interpolated between records.
    const latest = this.scenario ? this.scenario.numSteps - 1 : 0;
    this.playback.duration.set(Math.max(0, latest));
    this.playback.time.set(Math.max(0, Math.min(latest, world.t * 10 - 1)));
    const following = pilot.following();
    this.following.set(following);
    this.data.planFollowed.set(following);
    this.summaryClock += dt;
    if (this.summaryClock > 0.5) {
      this.summaryClock = 0;
      this.summary.set(pilot.summary());
      this.nav.set(world.dest ? { status: world.status, distM: world.distToDest() } : null);
      this.planAge.set(pilot.plan ? Math.max(0, world.t - pilot.plan.t0) : null);
      this.simRate.set(this.rateReal > 0 ? this.rateSim / this.rateReal : null);
      this.rateSim = 0;
      this.rateReal = 0;
    }
    this.rafId = requestAnimationFrame(this.frame);
  };

  private emptyScenario(world: World): Scenario {
    this.tracks.clear();
    const track = (id: number, type: Track['type'], isSdc: boolean): Track => {
      const t: Track = { id, type, isSdc, states: [], firstStep: 0, lastStep: -1 };
      this.tracks.set(id, t);
      return t;
    };
    const tracks = [
      ...world.vehicles.map((V) => track(V.id, V.kind === 'cyclist' ? 'CYCLIST' : 'VEHICLE', V.isEgo)),
      ...world.peds.map((p) => track(PED_ID_OFFSET + p.id, 'PEDESTRIAN', false)),
    ];
    return {
      id: SANDBOX_ID,
      numSteps: 0,
      tracks,
      sdc: tracks.find((t) => t.isSdc)!,
      lights: [],
      scenes: [],
      city: world.city,
    };
  }

  /** One 10 Hz snapshot of every road user and every traffic light. */
  private recordStep(): void {
    const world = this.world;
    const scenario = this.scenario;
    if (!world || !scenario) return;
    const step = scenario.numSteps;
    const put = (id: number, state: TrackState) => {
      const track = this.tracks.get(id);
      if (!track) return;
      track.states[step] = state;
      track.lastStep = step;
    };
    for (const V of world.vehicles) {
      put(V.id, { x: V.x, y: V.y, z: VEHICLE_HEIGHT / 2, heading: V.heading, length: V.length, width: V.width, height: VEHICLE_HEIGHT });
    }
    for (const p of world.peds) {
      put(PED_ID_OFFSET + p.id, { x: p.x, y: p.y, z: PEDESTRIAN_Z, heading: p.heading, length: 0.5, width: 0.5, height: 1.78 });
    }
    const lights: TrafficLight[] = this.signalLanes.map((lane) => {
      const end = lane.pts[lane.pts.length - 1];
      return { laneId: lane.id, state: SIGNAL_STATE[lightState(world.city, lane.approachKey!, world.t)], x: end.x, y: end.y, z: 0 };
    });
    scenario.lights[step] = lights;
    scenario.numSteps = step + 1;
    if (step - this.keptFrom >= KEEP_STEPS + TRIM_EVERY) this.trim(step + 1 - KEEP_STEPS);
    // Every step, so that the charts end at the current time (their cursor would run past the end).
    this.data.bumpRevision();
  }

  /** Drops the recorded steps before `from` (they are no longer drawn nor charted). */
  private trim(from: number): void {
    const scenario = this.scenario!;
    // A new sparse array with only the kept steps, at the same indices: the readers are unchanged.
    const keep = <T>(arr: (T | undefined)[]): (T | undefined)[] => {
      const out: (T | undefined)[] = [];
      for (let i = from; i < arr.length; i++) if (arr[i] !== undefined) out[i] = arr[i];
      return out;
    };
    for (const track of this.tracks.values()) {
      track.states = keep(track.states);
      track.firstStep = Math.max(track.firstStep, from);
    }
    scenario.lights = keep(scenario.lights) as TrafficLight[][];
    this.keptFrom = from;
  }

  /** The decision just received, as a planning scene the layers can draw. */
  private onDecision(t0: number): void {
    const pilot = this.pilot;
    const scenario = this.scenario;
    if (!pilot || !scenario || !pilot.plan || pilot.plan.t0 !== t0 || !pilot.lastObservation) return;
    const decision = pilot.plan.decision;
    const obs = pilot.lastObservation;
    const mode: PlanModeId = obs.source === 'cv' ? 'cv' : 'ml';

    const predictions = new Map<number, Map<PredictionSource, Point2[]>>();
    for (const [id, p] of Object.entries(decision.predictions)) {
      predictions.set(Number(id), new Map([[p.source === 'none' ? 'cv' : p.source, p.points.map(([x, y]) => ({ x, y }))]]));
    }
    const uncertainty = new Map<number, ObstacleUncertainty>();
    for (const [id, u] of Object.entries(decision.uncertainty)) {
      uncertainty.set(Number(id), { heading: u.heading, byHorizon: new Map([[1, u['1s']], [3, u['3s']]]) });
    }
    const plan = decision.plan.map((p) => ({ k: p.k, s: p.s, d: 0, v: p.v, a: p.a, x: p.x, y: p.y }));
    const egoNow = [...obs.ego.history].reverse().find((h) => h !== null);
    const summary: PlanSummaryRow = {
      scene_step: t0 * 10,
      mode,
      obb_collision: 0,
      clearance_violation: decision.clearance_violation ? 1 : 0,
      initial_overlap: 0,
      min_distance: decision.min_distance ?? NaN,
      emergency_brakes: plan.filter((p) => p.a <= -3).length,
      avg_speed: plan.length ? plan.reduce((s, p) => s + p.v, 0) / plan.length : 0,
      max_lateral: 0,
    };
    const scene: PlanningScene = {
      step: t0 * 10,
      egoHeading: egoNow?.[4],
      egoPath: obs.path.map(([x, y]) => ({ x, y })),
      predictions,
      uncertainty,
      plans: new Map([[mode, plan]]),
      summary: new Map([[mode, summary]]),
    };
    scenario.scenes.push(scene);
    if (scenario.scenes.length > KEEP_SCENES) scenario.scenes.splice(0, scenario.scenes.length - KEEP_SCENES);
    const t = decision.timing_ms;
    this.decision.set({
      t: t0,
      source: obs.source === 'none' ? 'cv' : obs.source,
      stopReason: decision.stop_reason,
      mlAgents: decision.ml_agents,
      obstacles: Object.keys(decision.predictions).length,
      minDistance: decision.min_distance,
      clearanceViolation: decision.clearance_violation,
      decisionMs: Math.round(t.features + t.predict + t.plan),
      roundTripMs: pilot.lastDecideMs === null ? null : Math.round(pilot.lastDecideMs),
    });
  }
}
