import { Track, TrackState } from '../models/scenario.model';
import { lerpAngle } from './coords';

/** Interpolated state of a track at a fractional step. */
export interface Pose extends TrackState {
  /** Speed in m/s, from the positions around t (10 Hz). */
  speed: number;
}

export const STEP_SECONDS = 0.1; // the sandbox records the run at 10 Hz, as Waymo scenarios

/**
 * State of `track` at time t (in steps, fractional): positions are interpolated linearly and the
 * heading along the shorter way round. Returns null where the track is not valid on both sides of
 * t, so agents disappear while they are not observed.
 */
export function poseAt(track: Track, t: number): Pose | null {
  if (!(t >= track.firstStep && t <= track.lastStep)) return null;
  const i0 = Math.floor(t);
  const i1 = Math.min(i0 + 1, track.lastStep);
  const a = track.states[i0];
  const b = track.states[i1];
  if (!a || !b) return null;
  const f = i1 === i0 ? 0 : t - i0;
  return {
    x: a.x + (b.x - a.x) * f,
    y: a.y + (b.y - a.y) * f,
    z: a.z + (b.z - a.z) * f,
    heading: lerpAngle(a.heading, b.heading, f),
    length: a.length,
    width: a.width,
    height: a.height,
    speed: speedAt(track, t),
  };
}

/**
 * Path curvature (1/m) around t: heading change over the distance driven between t - 0.5 s and
 * t + 0.5 s (the valid states nearest those), positive to the left. 0 when the track barely moves,
 * so parked cars do not turn their wheels with heading noise.
 */
export function curvatureAt(track: Track, t: number, halfWindow = 5): number {
  const c = Math.round(t);
  let i0 = Math.max(track.firstStep, c - halfWindow);
  let i1 = Math.min(track.lastStep, c + halfWindow);
  while (i0 < i1 && !track.states[i0]) i0++;
  while (i1 > i0 && !track.states[i1]) i1--;
  if (i1 <= i0) return 0;
  let dist = 0;
  let prev = track.states[i0]!;
  for (let i = i0 + 1; i <= i1; i++) {
    const s = track.states[i];
    if (!s) continue;
    dist += Math.hypot(s.x - prev.x, s.y - prev.y);
    prev = s;
  }
  if (dist < 0.5) return 0;
  const a = track.states[i0]!.heading;
  const b = track.states[i1]!.heading;
  return Math.atan2(Math.sin(b - a), Math.cos(b - a)) / dist;
}

/** Speed (m/s) from the two valid states around t; 0 when there are none. */
export function speedAt(track: Track, t: number): number {
  let i0 = Math.floor(t);
  let i1 = i0 + 1;
  if (i1 > track.lastStep) {
    i1 = track.lastStep;
    i0 = i1 - 1;
  }
  const a = track.states[i0];
  const b = track.states[i1];
  if (!a || !b) return 0;
  return Math.hypot(b.x - a.x, b.y - a.y) / STEP_SECONDS;
}
