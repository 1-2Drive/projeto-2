import { KmPoint, RoadNetwork, TrafficStatus } from './trip.model';

/** A route drawn over the roads. */
export interface RouteOverlay {
  id: string;
  edges: string[];
  color: string;
  width: number;
  glow?: boolean;
  opacity?: number;
}

/** Viewport: centre and visible radius in km. */
export interface MapFocus {
  x: number;
  y: number;
  radiusKm: number;
}

export const TRAFFIC_COLORS: Record<TrafficStatus, string> = { free: '#19e6c1', slow: '#ffb020', jam: '#ff3b4e' };

/** Origin used when the backend sends none (mean of the METR-LA sensors). */
const FALLBACK_ORIGIN = { lat: 34.1, lon: -118.33 };
const KM_PER_DEG_LAT = 110.57;
const KM_PER_DEG_LON_EQ = 111.32;

/** Same local plane as the backend (src/routing/network.py to_km): km east/north of the network origin. */
export function toLngLat(network: RoadNetwork, [x, y]: KmPoint): [number, number] {
  const o = network.origin ?? FALLBACK_ORIGIN;
  return [o.lon + x / (KM_PER_DEG_LON_EQ * Math.cos((o.lat * Math.PI) / 180)), o.lat + y / KM_PER_DEG_LAT];
}

export function toKm(network: RoadNetwork, lng: number, lat: number): KmPoint {
  const o = network.origin ?? FALLBACK_ORIGIN;
  return [(lng - o.lon) * KM_PER_DEG_LON_EQ * Math.cos((o.lat * Math.PI) / 180), (lat - o.lat) * KM_PER_DEG_LAT];
}

export interface RoutePoint {
  x: number;
  y: number;
  /** Maths angle (0 = east, counter-clockwise), like CarState.heading_deg. */
  heading_deg: number;
}

function along(path: KmPoint[], f: number): RoutePoint {
  const seg = path.slice(1).map((p, i) => Math.hypot(p[0] - path[i][0], p[1] - path[i][1]));
  const total = seg.reduce((a, b) => a + b, 0);
  let d = Math.min(Math.max(f, 0), 1) * total;
  for (let i = 0; i < seg.length; i++) {
    if (d <= seg[i] || i === seg.length - 1) {
      const t = seg[i] > 0 ? Math.min(d / seg[i], 1) : 0;
      const [a, b] = [path[i], path[i + 1]];
      return { x: a[0] + (b[0] - a[0]) * t, y: a[1] + (b[1] - a[1]) * t, heading_deg: (Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI };
    }
    d -= seg[i];
  }
  const p = path[path.length - 1];
  return { x: p[0], y: p[1], heading_deg: 0 };
}

/**
 * Point at `fraction` (0..1) of a route, on the real road geometry of its edges. The fraction is spent over the
 * edges in proportion to their network lengths (as the backend moves the car), then along each edge's road path.
 */
export function routePoint(network: RoadNetwork, edgeIds: string[], fraction: number): RoutePoint | null {
  const byId = new Map(network.edges.map((e) => [e.id, e]));
  const edges = edgeIds.map((id) => byId.get(id)).filter((e) => !!e && e.path.length >= 2);
  if (!edges.length) return null;
  const total = edges.reduce((a, e) => a + e!.length_km, 0);
  let d = Math.min(Math.max(fraction, 0), 1) * total;
  for (const e of edges) {
    if (d <= e!.length_km || e === edges[edges.length - 1]) return along(e!.path, e!.length_km > 0 ? d / e!.length_km : 0);
    d -= e!.length_km;
  }
  return null;
}
