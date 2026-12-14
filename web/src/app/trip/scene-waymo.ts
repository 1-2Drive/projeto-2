/**
 * The ego of the 3D trip is driven by the Waymo-trained decision models, the same `/decide` the City mode uses:
 * every few hundred ms the scene sends the last 1.1 s (11 samples at 10 Hz) of the ego and of the cars around it,
 * the ego's lane ahead and the speed it should hold, and gets back the closed-loop speed plan (3 s at 10 Hz) made
 * over the HistGB trajectory predictions of those cars. The ego follows that plan's speed.
 *
 * The speed to hold is the speed the real sensor measures on the road (the trip's progress comes from the real
 * replay), plus a small correction that keeps the ego's position close to the replay's: the models decide how
 * the ego keeps its distance and brakes behind the traffic, the data decides how fast the road flows.
 *
 * Pure logic, no three.js: positions are in the scene's ground plane as Waymo map coordinates (x east, y = -z).
 */

export const HISTORY = 11;
export const SAMPLE_S = 0.1;
/** Cars within this distance (m along the street) of the ego are sent to the models. */
export const AGENT_RANGE_M = 90;
/** Metres of the replay's lead the speed to hold makes up per second. */
const SYNC_GAIN = 0.25;

export type Pose = [x: number, y: number, vx: number, vy: number, heading: number];

export interface DecisionPlanPoint {
  k: number;
  s: number;
  v: number;
  a: number;
  x?: number;
  y?: number;
}

export interface Decision {
  plan: DecisionPlanPoint[];
  /** Trajectory the models predicted for each car sent (3 s at 10 Hz, map x/y), by agent id. */
  predictions?: Record<string, { source: string; points: [number, number][] }>;
  stop_reason: string | null;
  min_distance: number | null;
  ml_agents: number;
  feasible: boolean;
  /** Plans along the `alt_paths` sent (the lanes beside the ego), with the same predictions. */
  alternatives?: { feasible: boolean; mean_v: number; min_distance: number | null }[];
  timing_ms: Record<string, number>;
}

export interface WaymoStatus {
  /** Speed the plan asks for now (km/h) and the speed the measured traffic flows at (km/h). */
  planKmh: number;
  roadKmh: number;
  /** Cars around whose trajectory the ML model predicted. */
  mlAgents: number;
  /** Speed of the ego car on screen (km/h). */
  egoKmh: number;
  /** Bumper-to-bumper gap to the car ahead in the ego's lane (m), null when the lane is clear. */
  gapM: number | null;
  braking: boolean;
  ms: number;
  /** Lane of the ego counted from the left (1 = fast lane) and how many lanes its side has. */
  lane: number;
  lanes: number;
  /** Last lane change the models chose, with its reason (null before the first). */
  laneChange: { dir: 'left' | 'right'; why: string } | null;
  /**
   * Measured traffic where the ego is: flow (veh/h, all real lanes, PeMS), those lanes, the density it gives
   * per lane (cars/km) and the cars/km per lane drawn around the ego, and the next real ramp.
   */
  traffic?: { vph: number; lanes: number; perKm: number; shown: number; ramp: string | null } | null;
}

/** 10 Hz histories of the ego and of every car seen, oldest first. */
export class Histories {
  readonly ego: Pose[] = [];
  private readonly cars = new Map<number, (Pose | null)[]>();

  push(ego: Pose, cars: Map<number, Pose>): void {
    this.ego.push(ego);
    if (this.ego.length > HISTORY) this.ego.shift();
    for (const [id, h] of this.cars) {
      h.push(cars.get(id) ?? null);
      if (h.length > HISTORY) h.shift();
      if (h.every((p) => p === null)) this.cars.delete(id);
    }
    for (const [id, p] of cars) {
      if (!this.cars.has(id)) this.cars.set(id, [p]);
    }
  }

  ready(): boolean {
    return this.ego.length === HISTORY;
  }

  /** Cars seen now, each with its last 11 samples (null before it was seen). */
  agents(): { id: number; history: (Pose | null)[] }[] {
    const out: { id: number; history: (Pose | null)[] }[] = [];
    for (const [id, h] of this.cars) {
      if (h[h.length - 1] === null) continue;
      out.push({ id, history: [...Array(HISTORY - h.length).fill(null), ...h] });
    }
    return out;
  }

  clear(): void {
    this.ego.length = 0;
    this.cars.clear();
  }
}

/** Speed to hold: the measured road speed, plus what makes up the gap to the replay's position. */
export function speedToHold(roadV: number, freeV: number, replayS: number, egoS: number): number {
  const v = roadV + SYNC_GAIN * (replayS - egoS);
  return Math.min(Math.max(v, 0.5), Math.max(freeV, roadV) * 1.15 + 2);
}

/** Speed of a plan made `ageS` seconds ago, interpolated between its 10 Hz points (its last speed past the end). */
export function planSpeed(plan: DecisionPlanPoint[], ageS: number): number | null {
  if (!plan.length) return null;
  const f = Math.max(ageS, 0) / SAMPLE_S;
  const i = Math.floor(f);
  if (i >= plan.length - 1) return plan[plan.length - 1].v;
  return plan[i].v + (plan[i + 1].v - plan[i].v) * (f - i);
}

export interface Observation {
  ego: { length: number; width: number; history: Pose[] };
  agents: { id: number; type: 'VEHICLE'; length: number; width: number; history: (Pose | null)[] }[];
  path: [number, number][];
  max_speed: number;
  stop_s: null;
  source: 'ml';
  /** Other paths to plan along with the same predictions (the lanes beside the ego). */
  alt_paths?: [number, number][][];
}

export function observation(
  h: Histories,
  size: Map<number, { len: number; width: number }>,
  ego: { len: number; width: number },
  path: [number, number][],
  maxSpeed: number,
): Observation {
  return {
    ego: { length: ego.len, width: ego.width, history: [...h.ego] },
    agents: h.agents().map((a) => ({
      id: a.id,
      type: 'VEHICLE',
      length: size.get(a.id)?.len ?? 4.6,
      width: size.get(a.id)?.width ?? 1.9,
      history: a.history,
    })),
    path,
    max_speed: maxSpeed,
    stop_s: null,
    source: 'ml',
  };
}
