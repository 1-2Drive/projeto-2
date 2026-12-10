// Types of the parts of sim.js (the sandbox copy of the prototype's simulation) that the app uses.

export const LANE_W: number;
export const ROAD_HALF: number;
export const JUNCTION_HALF: number;
export const NPC_LENGTH: number;
export const NPC_WIDTH: number;

export function mulberry32(seed: number): () => number;

export interface SimPoint {
  x: number;
  y: number;
}

export interface SimLane {
  id: number;
  kind: 'road' | 'connector';
  pts: SimPoint[];
  length: number;
  speedLimit: number;
  approachKey?: string;
  to?: string;
  dir?: SimPoint;
  next: number[];
  prev: number[];
}

export interface SimIntersection extends SimPoint {
  id: string;
  stop?: boolean;
  main?: string | null;
}

/** A city block between roads (or out to the city edge), kerb to kerb plus half a road each side. */
export interface SimBlock {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  inner: boolean;
  park: boolean;
}

export interface SimCity {
  inters: SimIntersection[];
  roads: [SimIntersection, SimIntersection][];
  lanes: SimLane[];
  blocks: SimBlock[];
  crosswalks: [number, number][][];
  interMap: Map<string, SimIntersection>;
  extended?: boolean;
}

export interface SimVehicle {
  id: number;
  isEgo: boolean;
  lane: number;
  s: number;
  x: number;
  y: number;
  heading: number;
  v: number;
  acc: number;
  length: number;
  width: number;
  color: number;
  queue: number[];
  kind?: 'cyclist';
  parked?: boolean;
  stopDone?: number;
}

export interface SimPedestrian {
  id: number;
  x: number;
  y: number;
  heading: number;
  speed: number;
  /** Current speed (0 while waiting to cross). */
  v: number;
  /** True while on a crosswalk. */
  cross: object | null;
}

export interface StopTarget {
  dist: number;
  reason: 'red' | 'yellow' | 'box' | 'destination';
}

export function lightState(city: SimCity, approachKey: string, t: number): 'red' | 'yellow' | 'green' | 'stop' | 'free';

export class World {
  constructor(options?: { seed?: number; agents?: number; extended?: boolean });
  extended: boolean;
  events: { t: number; id: number; kind: string }[];
  city: SimCity;
  t: number;
  vehicles: SimVehicle[];
  peds: SimPedestrian[];
  pedIntent: Map<number, { uses: boolean; target: [number, number] }>;
  ego: SimVehicle;
  status: string;
  stats: { redLightViolations: number; egoRedLightViolations: number; stopSignRuns: number; egoStopSignRuns: number; events: number };
  egoControl: ((V: SimVehicle) => number | null) | null;
  step(dt: number): void;
  curvature(V: SimVehicle, ahead?: number, d?: number): number;
  pathPoint(V: SimVehicle, offset: number): SimPoint;
  desiredSpeed(V: SimVehicle): number;
  dest: { lane: number; s: number } | null;
  /** Aims the ego at the road point nearest to (x, y), in metres; `go()` then drives there. */
  setDestination(x: number, y: number): { ok: boolean; reason?: string; length?: number };
  go(): boolean;
  cancel(): void;
  distToDest(V?: SimVehicle): number | null;
  egoStopTarget(V: SimVehicle, options?: { lights?: boolean }): StopTarget | null;
}
