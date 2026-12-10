import { CarState, RoadNetwork } from './trip.model';
import { MapFocus } from './trip-map';

/** Exponential approach rate of the camera (1/s). */
const CAMERA_RATE = 5;

/** Viewport that frames the given edges (or the whole network without any): the visible radius fits the larger half-extent. */
export function overviewFocus(network: RoadNetwork, edgeIds: string[] = [], view?: { w: number; h: number; shift: number }): MapFocus {
  const wanted = new Set(edgeIds);
  const pts = wanted.size ? network.edges.filter((e) => wanted.has(e.id)).flatMap((e) => e.path) : [];
  const [x0, y0, x1, y1] = pts.length
    ? [Math.min(...pts.map((p) => p[0])), Math.min(...pts.map((p) => p[1])), Math.max(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[1]))]
    : [network.bounds.minX, network.bounds.minY, network.bounds.maxX, network.bounds.maxY];
  const halfW = (x1 - x0) / 2;
  const halfH = (y1 - y0) / 2;
  if (!view) return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, radiusKm: Math.max(halfW, halfH, 0.5) * 1.2 };
  // The circular viewport shows `min(w,h)/2` px per radius; fit the extents into the part not covered by the side panel.
  const m = Math.min(view.w, view.h);
  const usableW = Math.max(view.w - 2 * view.shift - 300, 200);
  const usableH = Math.max(view.h - 300, 200);
  return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, radiusKm: Math.max(halfW * (m / usableW), halfH * (m / usableH), 0.5) };
}

/** One frame of the camera towards its target: the centre moves linearly in the exponential, the zoom in log space. */
export function easeFocus(current: MapFocus, target: MapFocus, dtS: number): MapFocus {
  const k = 1 - Math.exp(-CAMERA_RATE * dtS);
  return {
    x: current.x + (target.x - current.x) * k,
    y: current.y + (target.y - current.y) * k,
    radiusKm: Math.exp(Math.log(current.radiusKm) + (Math.log(target.radiusKm) - Math.log(current.radiusKm)) * k),
  };
}

/** Car between two polls; `f` is 0..1. */
export function lerpCar(from: CarState, to: CarState, f: number): CarState {
  const t = Math.min(Math.max(f, 0), 1);
  const turn = ((((to.heading_deg - from.heading_deg) % 360) + 540) % 360) - 180;
  return {
    ...to,
    x: from.x + (to.x - from.x) * t,
    y: from.y + (to.y - from.y) * t,
    heading_deg: from.heading_deg + turn * t,
    speed_kmh: from.speed_kmh + (to.speed_kmh - from.speed_kmh) * t,
  };
}
