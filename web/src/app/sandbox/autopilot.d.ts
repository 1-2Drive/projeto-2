// Types of autopilot.js (closed-loop driving with the decision server).

import { World } from './sim';

export const STEP: number;
export const HISTORY: number;
export const PED_ID_OFFSET: number;
export const OBSERVATION_RADIUS: number;
export const PATH_LENGTH: number;
export const STOP_CLEARANCE: number;
export const MAX_DECEL: number;
export const SIGNAL_RADIUS: number;
export const POSITION_GAIN: number;
export const HORIZON_STEPS: number;

/** One history entry: [x, y, vx, vy, heading], or null when not observed. */
export type HistoryEntry = [number, number, number, number, number] | null;

export interface Observation {
  ego: { length: number; width: number; history: HistoryEntry[] };
  agents: { id: number; type: 'VEHICLE' | 'PEDESTRIAN' | 'CYCLIST'; length: number; width: number; history: HistoryEntry[] }[];
  path: [number, number][];
  max_speed: number;
  stop_s: number | null;
  stop_reason: string | null;
  source: 'ml' | 'cv' | 'none';
  /** Traffic lights within SIGNAL_RADIUS of the ego: stop point, lane direction, state, and red at each of the HORIZON_STEPS + 1 steps. */
  signals: { x: number; y: number; heading: number; state: 'STOP' | 'CAUTION' | 'GO'; must_stop: boolean[] }[];
}

export interface DecisionPlanPoint {
  k: number;
  s: number;
  v: number;
  a: number;
  x: number;
  y: number;
}

export interface Decision {
  plan: DecisionPlanPoint[];
  predictions: Record<string, { source: 'ml' | 'cv' | 'none'; points: [number, number][] }>;
  uncertainty: Record<string, { heading: number; '1s': { fwd: [number, number]; lat: [number, number] }; '3s': { fwd: [number, number]; lat: [number, number] } }>;
  min_distance: number | null;
  clearance_violation: boolean;
  /** The binding stop of the plan: station of the front's line from the ego's centre, and why. */
  stop_s: number | null;
  stop_reason: 'red' | 'box' | 'destination' | null;
  ml_agents: number;
  expansions: number;
  timing_ms: { features: number; predict: number; plan: number };
}

export interface AutopilotSummary {
  simulatedSeconds: number;
  distanceM: number;
  meanSpeedKmh: number;
  decisions: number;
  failures: number;
  fallbackShare: number;
  collisions: number;
  pedContacts: number;
  hardBrakes: number;
  maxDecelMs2: number;
  rmsJerk: number;
  egoRedLightViolations: number;
  egoStopSignRuns: number;
  minGapM: number | null;
  meanMlAgents: number;
  meanDecisionMs: number;
  meanFeaturesMs: number;
  meanPredictMs: number;
  meanPlanMs: number;
  meanPointModelsMs: number;
  meanConeMs: number;
}

export function boxesOverlap(
  a: { x: number; y: number; heading: number; length: number; width: number },
  b: { x: number; y: number; heading: number; length: number; width: number },
): boolean;

export class Autopilot {
  constructor(
    world: World,
    options?: {
      decide?: (obs: Observation) => Promise<Decision>;
      pedestrians?: ((obs: object) => Promise<Record<string, { uses_crosswalk: boolean; target: [number, number] }>>) | null; replanEvery?: number; source?: 'ml' | 'cv' | 'none'; staleAfter?: number },
  );
  world: World;
  source: 'ml' | 'cv' | 'none';
  history: Map<number, HistoryEntry[]>;
  plan: { t0: number; v: number[]; s?: number[]; odo0?: number; decision: Decision } | null;
  /** Distance driven by the ego (m). */
  odometer: number;
  dt: number;
  inFlight: boolean;
  lastError?: unknown;
  /** The observation the last decision was made from. */
  lastObservation: Observation | null;
  /** Round trip of the last decision (ms, wall clock). */
  lastDecideMs: number | null;
  stats: { decisions: number; failures: number; collisions: number; time: number; distance: number };
  /** Called after each 10 Hz snapshot (used by the app to record the live scenario). */
  onRecord: (() => void) | null;
  tick(dt: number): void;
  following(): boolean;
  needsDecision(): boolean;
  replan(): Promise<void>;
  control(V: unknown): number | null;
  record(): void;
  observation(): Observation;
  summary(): AutopilotSummary;
}
