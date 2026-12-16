/** Trip-planner contract of the Python backend (/route/*). Coordinates are km on a local plane (x east, y north). */

export type NodeKind = 'city' | 'junction';
export type RoadKind = 'motorway' | 'primary' | 'secondary';
export type TrafficStatus = 'free' | 'slow' | 'jam';
export type RouteLabel = 'fastest' | 'balanced' | 'relaxed';
/**
 * 'slowdown': a sudden speed drop measured by a sensor (METR-LA has no accident labels).
 * 'accident' / 'hazard': a real incident open right now in the CHP log (live trips only).
 */
export type IncidentKind = 'accident' | 'roadworks' | 'congestion' | 'slowdown' | 'hazard';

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
  /** False when no clean road geometry was found: the path is the straight sensor-to-sensor link. */
  matched?: boolean;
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
  /** Latitude/longitude of the km plane's origin (x = east, y = north of it). */
  origin?: { lat: number; lon: number };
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
  replay?: { start: string; reason: string; live?: boolean; model?: string } | null;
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
  /** Typical flow (veh/h, all lanes) of the link's sensors at this weekday and time (PeMS D7), and its lanes. */
  flow_vph?: number;
  lanes?: number;
  /** Flow at the link's end minus at its start: traffic joining (+) or leaving (-) by its ramps (veh/h). */
  net_vph?: number;
}

export interface Incident {
  id: string;
  edge: string;
  x: number;
  y: number;
  kind: IncidentKind;
  minutes_active: number;
  /** Speed the sensor measures now, and 15 min before (slowdowns). */
  speed_kmh?: number;
  before_kmh?: number;
  /** Live CHP incidents: the CHP type ("1183-Trfc Collision-Unkn Inj"), when it was opened and where. */
  source?: 'CHP';
  type?: string;
  time?: string;
  where?: string;
}

/** The live PeMS feed (/route/live): ready once an hour of 5-minute samples is in. */
export interface LiveStatus {
  available: boolean;
  updated?: string | null;
  samples?: number;
  sensors?: number;
  /** Sensors with a real reading in the last sample, imputed by PeMS, or on the usual speed for the time of day. */
  measured?: number;
  imputed?: number;
  fallback?: number;
  chp_incidents?: number;
  error?: string | null;
  source?: string;
  /** Forecaster of the live sensors: retrained on PeMS 2026 when available, else the METR-LA 2012 one. */
  model?: { name: string; trained_on?: string; test_period?: string; mae_kmh?: number };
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
  /** Next ~8 km of the route: harmonic-mean speed measured now and forecast by the ML for +15 min. */
  ml?: { km: number; now_kmh: number; forecast_kmh: number };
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
  replay?: { start: string; reason: string; live?: boolean; model?: string } | null;
  /** Set on a live trip (real time, today's PeMS speeds). */
  live?: LiveStatus | null;
  /** Where the traffic flow (car count) comes from. */
  flow_source?: string | null;
}

export interface TrafficMetrics {
  model: string;
  dataset: string;
  samples: number;
  mae_kmh: number;
  baseline_mae_kmh: number;
  r2: number;
  improvement_pct: number;
  /** The 2012 model scored on 2026 PeMS readings of the same sensors (+15 min), if that check was run. */
  validation_2026?: {
    period: string;
    sensors: number;
    points: number;
    mae_kmh: number;
    persistence_mae_kmh: number;
    retrained_mae_kmh: number;
    historical_mae_kmh: number;
  } | null;
}

/** Layer the roads are coloured by: the ML forecast (+15 min) or the sensors now. */
export type TrafficLayer = 'predicted' | 'observed';

/** Speed-to-free-flow ratios below which a road is slow / jammed (same as the backend's status). */
export const SLOW_RATIO = 0.7;
export const JAM_RATIO = 0.4;

/** The trip runs in real time: every 1 s poll advances the data and the car by 1 s (backend REPLAY_STEP_S). */
export const TRIP_STEP_SECONDS = 1;
/** An unanswered offer keeps the current route after this many seconds (backend OFFER_TIMEOUT_S). */
export const OFFER_TTL_S = 20;

export const TRIP_POLL_MS = 1000;

export interface StreetPath {
  points: KmPoint[];
  cum_m: number[];
  length_m: number;
  streets: { from_m: number; name: string; ref: string }[];
  /** Distance along the path (m) of each route node, non-decreasing (absent from older servers). */
  anchors_m?: number[];
}

export interface Building {
  height: number | null;
  ring: KmPoint[];
}

export interface SideRoad {
  kind: string;
  ring: KmPoint[];
}

/** A real (OSM) motorway ramp joining ('on') or leaving ('off') the route, `side` +1 on its right. */
export interface Ramp {
  s_m: number;
  kind: 'on' | 'off';
  side: 1 | -1;
}

export interface BuildingChunk {
  buildings: Building[];
  roads: SideRoad[];
  ramps?: Ramp[];
}

export const BUILDING_CHUNK_M = 1500;

/** An alternative route shown at its fork in the 3D view. */
export interface SceneAlt {
  edges: string[];
  color: string;
  title: string;
  sub: string;
}
