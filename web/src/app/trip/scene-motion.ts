import { TRIP_POLL_MS, TRIP_STEP_SECONDS } from './trip.model';

/** Render clock lag behind the newest server sample, in server steps (so we interpolate between known samples). */
const LAG_STEPS = 1.4;
/** A jump larger than this (m) is a new route or a seek: the car is placed there at once. */
const JUMP_M = 300;
/** Natural frequency (1/s) of the critically damped follower that smooths the car's position. */
const OMEGA = 2.6;
const KEEP = 8;

interface Sample {
  t: number;
  at: number;
}

/**
 * Turns the server's sparse progress reports (trip time `t_s` and distance along the street, one per poll)
 * into smooth motion. The replay speed is measured, not assumed: trip seconds per wall second is an average of
 * what the server actually advances between polls, starting from TRIP_STEP_SECONDS per TRIP_POLL_MS.
 * The car is drawn slightly in the past so its position is interpolated between two known samples, then
 * passed through a critically damped follower (fed forward with the interpolated speed), so speed changes
 * at each sample are eased instead of kinked. It never moves backwards.
 */
export class TripClock {
  /** Trip seconds per wall second. */
  rate: number;
  /** Distance along the street (m) and its speed (m per wall second). */
  s = 0;
  v = 0;
  private samples: Sample[] = [];
  private clock = 0;
  private lastWall = NaN;
  private vff = 0;
  private readonly nominal: number;

  constructor(
    private readonly step = TRIP_STEP_SECONDS,
    pollMs = TRIP_POLL_MS,
  ) {
    this.rate = step / (pollMs / 1000);
    this.nominal = this.rate;
  }

  get ready(): boolean {
    return this.samples.length > 0;
  }

  /** Speed in street metres per trip second (what the replayed car really drives at). */
  get tripSpeed(): number {
    return this.v / Math.max(this.rate, 1e-6);
  }

  /** Forgets the history and places the car at `at` (a new street path). */
  reset(t: number, at: number): void {
    this.samples = [{ t, at }];
    this.clock = t;
    this.s = at;
    this.v = this.vff = 0;
    this.lastWall = NaN;
  }

  /** A server report: trip time `t` (s), distance `at` (m) along the street, at wall time `wall` (s). */
  push(t: number, at: number, wall: number): void {
    const last = this.samples[this.samples.length - 1];
    if (!last || t < last.t - 1e-6 || Math.abs(at - last.at) > JUMP_M) {
      this.reset(t, at);
      this.lastWall = wall;
      return;
    }
    const a = Math.max(at, last.at);
    if (t - last.t < 1e-6) {
      last.at = a;
      return;
    }
    const dWall = wall - this.lastWall;
    if (dWall > 0.2 && dWall < 4 * (this.step / this.nominal)) {
      const inst = (t - last.t) / dWall;
      this.rate = Math.min(Math.max(this.rate * 0.75 + inst * 0.25, this.nominal * 0.2), this.nominal * 4);
    }
    this.lastWall = wall;
    this.samples.push({ t, at: a });
    if (this.samples.length > KEEP) this.samples.shift();
  }

  /** Advances by `dt` wall seconds; returns the trip seconds that passed on the render clock. */
  update(dt: number): number {
    const n = this.samples.length;
    if (!n || dt <= 0) return 0;
    const newest = this.samples[n - 1].t;
    const span = this.step;
    const target = newest - LAG_STEPS * span;
    const err = target - this.clock;
    let tripDt: number;
    if (Math.abs(err) > 4 * span) {
      tripDt = Math.max(err, 0);
      this.clock = Math.max(target, this.clock);
    } else {
      // Run at the measured rate, nudged so the lag stays near LAG_STEPS (no step at a late or early poll).
      const k = Math.min(Math.max(1 + (0.5 * err) / span, 0.5), 1.6);
      tripDt = dt * this.rate * k;
      this.clock += tripDt;
    }
    const { at, slope } = this.at(this.clock);
    if (at - this.s > JUMP_M) {
      this.s = at;
      this.v = this.vff = slope * this.rate;
      return tripDt;
    }
    // The interpolated speed steps at every sample; ease it so the car never lurches.
    this.vff += (slope * this.rate - this.vff) * Math.min(dt * 2.5, 1);
    const vWant = this.vff;
    const acc = OMEGA * OMEGA * (at - this.s) + 2 * OMEGA * (vWant - this.v);
    this.v = Math.max(this.v + acc * dt, 0);
    this.s += this.v * dt;
    return tripDt;
  }

  private at(t: number): { at: number; slope: number } {
    const S = this.samples;
    if (S.length === 1 || t <= S[0].t) return { at: S[0].at, slope: 0 };
    for (let i = 1; i < S.length; i++) {
      if (t <= S[i].t) {
        const a = S[i - 1];
        const b = S[i];
        const slope = (b.at - a.at) / (b.t - a.t);
        return { at: a.at + slope * (t - a.t), slope };
      }
    }
    // Past the newest sample (a late poll): keep going at the last speed for a little while.
    const a = S[S.length - 2];
    const b = S[S.length - 1];
    const slope = (b.at - a.at) / (b.t - a.t);
    const over = Math.min(t - b.t, this.step);
    return { at: b.at + slope * over, slope: t - b.t < this.step ? slope : 0 };
  }
}
