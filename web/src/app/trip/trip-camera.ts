import { CarState } from './trip.model';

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
