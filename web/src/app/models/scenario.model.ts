import type { SimCity } from '../sandbox/sim';
import { PlanModeId } from './view.model';

// The run of the live sandbox, recorded at 10 Hz as a scenario that grows in place
// (sandbox/sandbox.service.ts). Positions are metres in the city's frame, Waymo axes and
// conventions: x east, y north, z up, z at the centre of each box.

export type ObjectType = 'VEHICLE' | 'PEDESTRIAN' | 'CYCLIST' | 'OTHER';
/** The prediction of an obstacle the planner used: the ML model, or constant velocity. */
export type PredictionSource = 'ml' | 'cv';

/** Evaluation of one decision (the names of the benchmark's per-scene summary). */
export interface PlanSummaryRow {
  scene_step: number;
  mode: PlanModeId;
  obb_collision: number;
  clearance_violation: number;
  initial_overlap: number;
  min_distance: number;
  emergency_brakes: number;
  avg_speed: number;
  max_lateral: number;
}

export interface Point2 {
  x: number;
  y: number;
}

export interface Point3 extends Point2 {
  z: number;
}

export interface TrackState extends Point3 {
  heading: number;
  length: number;
  width: number;
  height: number;
}

export interface Track {
  id: number;
  type: ObjectType;
  isSdc: boolean;
  /**
   * Indexed by step; undefined where the state is not valid. The live sandbox keeps only the
   * latest steps (from firstStep): the older ones are dropped, so the array is sparse.
   */
  states: (TrackState | undefined)[];
  firstStep: number;
  lastStep: number;
}

export interface TrafficLight extends Point3 {
  laneId: number;
  state: string;
}

export interface PlanPoint extends Point2 {
  k: number;
  s: number;
  d: number;
  v: number;
  a: number;
}

/** 80% interval of the ML model at one horizon, in the obstacle's frame (forward, left). */
export interface UncertaintyBounds {
  fwd: [number, number];
  lat: [number, number];
}

export interface ObstacleUncertainty {
  heading: number;
  byHorizon: Map<number, UncertaintyBounds>; // 1 and 3 s
}

/** One decision of the server: everything the planner saw and produced at `step`. */
export interface PlanningScene {
  /** Scenario time of the decision, in steps (fractional: the simulation runs at 60 Hz). */
  step: number;
  /** Heading of the ego when the decision was asked for (rad); the ghost uses it while the plan stands still. */
  egoHeading?: number;
  egoPath: Point2[];
  /** track id -> the source the planner really used for it -> 31 points (0 to 3 s). */
  predictions: Map<number, Map<PredictionSource, Point2[]>>;
  uncertainty: Map<number, ObstacleUncertainty>;
  plans: Map<PlanModeId, PlanPoint[]>;
  summary: Map<PlanModeId, PlanSummaryRow>;
}

export interface Scenario {
  id: string;
  numSteps: number;
  tracks: Track[];
  sdc: Track;
  /** Indexed by step; only the latest steps are kept, as for the tracks. */
  lights: TrafficLight[][];
  /** Sorted by step; only the latest decisions are kept. */
  scenes: PlanningScene[];
  /** The synthetic city, drawn as the prototype draws it. */
  city: SimCity;
}
