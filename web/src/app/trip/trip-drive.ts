import { Bounds, KmPoint, RoadNetwork } from './trip.model';

export interface CityExtent {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

/** The route as one polyline (km): the edges in order, each oriented to continue from the previous one. */
export function routePolyline(network: RoadNetwork, edgeIds: string[]): KmPoint[] {
  const byId = new Map(network.edges.map((e) => [e.id, e]));
  const out: KmPoint[] = [];
  for (const id of edgeIds) {
    const path = byId.get(id)?.path;
    if (!path?.length) continue;
    const last = out.at(-1);
    const flip = last !== undefined && Math.hypot(path[0][0] - last[0], path[0][1] - last[1]) > Math.hypot(path.at(-1)![0] - last[0], path.at(-1)![1] - last[1]);
    out.push(...(flip ? [...path].reverse() : path));
  }
  return out;
}

/** The point at `fraction` (0..1) of the polyline's length. */
export function pointAtFraction(line: KmPoint[], fraction: number): KmPoint | null {
  if (!line.length) return null;
  const f = Math.min(Math.max(fraction, 0), 1);
  const lengths = line.slice(1).map((p, i) => Math.hypot(p[0] - line[i][0], p[1] - line[i][1]));
  let left = f * lengths.reduce((a, b) => a + b, 0);
  for (let i = 0; i < lengths.length; i++) {
    if (left <= lengths[i] || i === lengths.length - 1) {
      const k = lengths[i] > 0 ? Math.min(left / lengths[i], 1) : 0;
      return [line[i][0] + (line[i + 1][0] - line[i][0]) * k, line[i][1] + (line[i + 1][1] - line[i][1]) * k];
    }
    left -= lengths[i];
  }
  return line[0];
}

/** Maps a point of the trip's plane (km) into the city (m) with one uniform scale, centred, so the route keeps its shape. */
export function mapToCity(p: KmPoint, from: Bounds, to: CityExtent): KmPoint {
  const fw = Math.max(from.maxX - from.minX, 1e-6);
  const fh = Math.max(from.maxY - from.minY, 1e-6);
  const k = Math.min((to.maxX - to.minX) / fw, (to.maxY - to.minY) / fh);
  const cx = (to.minX + to.maxX) / 2 + (p[0] - (from.minX + from.maxX) / 2) * k;
  const cy = (to.minY + to.maxY) / 2 + (p[1] - (from.minY + from.maxY) / 2) * k;
  return [cx, cy];
}
