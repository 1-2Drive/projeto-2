/** Trip-planner contract of the Python backend (/route/*). Coordinates are km on a local plane (x east, y north). */

export type NodeKind = 'city' | 'junction';
export type RoadKind = 'motorway' | 'primary' | 'secondary';
export type TrafficStatus = 'free' | 'slow' | 'jam';
export type RouteLabel = 'fastest' | 'balanced' | 'relaxed';
export type IncidentKind = 'accident' | 'roadworks' | 'congestion';

export type KmPoint = [number, number];

export interface RoadNode {
  id: string;
  name: string;
  x: number;
  y: number;
  kind: NodeKind;
}

export interface RoadEdge {
  id: string;
  a: string;
  b: string;
  name: string;
  kind: RoadKind;
  length_km: number;
  speed_limit_kmh: number;
  path: KmPoint[];
}

export interface Bounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export interface RoadNetwork {
  nodes: RoadNode[];
  edges: RoadEdge[];
  coast: KmPoint[];
  bounds: Bounds;
}

export interface TripRoute {
  id: string;
  label: RouteLabel;
  nodes: string[];
  edges: string[];
  length_km: number;
  eta_min: number;
  on_time: boolean | null;
}

export interface TripPlan {
  trip_id: string;
  routes: TripRoute[];
  selected: string;
  clock: string;
  replay?: { start: string; reason: string } | null;
}

export interface CarState {
  x: number;
  y: number;
  edge: string;
  heading_deg: number;
  speed_kmh: number;
}

export interface EdgeTraffic {
  id: string;
  speed_kmh: number;
  predicted_kmh: number;
  free_kmh: number;
  status: TrafficStatus;
}

export interface Incident {
  id: string;
  edge: string;
  x: number;
  y: number;
  kind: IncidentKind;
  minutes_active: number;
}

export interface RerouteOffer {
  id: string;
  saves_min: number;
  reason: string;
  incident_edge: string | null;
  current_eta_min: number;
  new_eta_min: number;
  new_route: { id: string; nodes: string[]; edges: string[]; length_km: number; eta_min: number };
  /** Seconds left before an unanswered offer expires (the current route is kept). */
  expires_in_s: number;
}

/** One re-plan: done at every new 5-minute sample, over the fresh +15 min forecasts. */
export interface ReplanCandidate {
  edges: string[];
  eta_min: number;
  length_km: number;
  current: boolean;
}

export interface Replan {
  n: number;
  clock: string;
  decision: 'keep' | 'offer';
  why: string;
  saves_min: number;
  needed_min: number;
  candidates: ReplanCandidate[];
}

export interface TripSummary {
  minutes: number;
  planned_min: number;
  accepted: number;
  declined: number;
}

export interface TripInsight {
  edge: { name: string; observed_kmh: number; predicted_kmh: number; free_kmh: number };
  ahead: {
    slow_edges: number;
    jam_edges: number;
    edges: number;
    worst: { name: string; observed_kmh: number; free_kmh: number; in_km: number } | null;
  };
  forecast_check: { samples: number; mae_kmh: number | null; persistence_mae_kmh: number | null };
  planner: {
    nodes: number;
    edges: number;
    replans: number;
    next_replan_s: number;
    last: { clock: string; decision: 'keep' | 'offer'; why: string; saves_min: number } | null;
  };
}

export interface TripState {
  t_s: number;
  clock: string;
  arrived: boolean;
  car: CarState;
  route_id: string;
  route_edges: string[];
  /** 0..1 along the current edge (between two sensors). */
  edge_frac?: number;
  remaining_km: number;
  eta_min: number;
  edges: EdgeTraffic[];
  incidents: Incident[];
  offer: RerouteOffer | null;
  summary: TripSummary | null;
  insight?: TripInsight | null;
  replan?: Replan | null;
  replay?: { start: string; reason: string } | null;
}

export interface TrafficMetrics {
  model: string;
  dataset: string;
  samples: number;
  mae_kmh: number;
  baseline_mae_kmh: number;
  r2: number;
  improvement_pct: number;
}

/** Layer the roads are coloured by: the ML forecast (+15 min) or the sensors now. */
export type TrafficLayer = 'predicted' | 'observed';

/** Speed-to-free-flow ratios below which a road is slow / jammed (same as the backend's status). */
export const SLOW_RATIO = 0.7;
export const JAM_RATIO = 0.4;

/** The replay runs in real time: every 1 s poll advances the traffic data and the car by one second. */
export const TRIP_STEP_SECONDS = 1;

export const TRIP_POLL_MS = 1000;

export interface StreetPath {
  points: KmPoint[];
  cum_m: number[];
  length_m: number;
  streets: { from_m: number; name: string; ref: string }[];
}

export interface Building {
  height: number | null;
  ring: KmPoint[];
}

export interface SideRoad {
  kind: string;
  ring: KmPoint[];
}

export const BUILDING_CHUNK_M = 1500;
