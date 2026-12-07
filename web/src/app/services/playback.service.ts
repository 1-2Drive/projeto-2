import { Injectable, computed, signal } from '@angular/core';

/** Simulation speeds of the speed button, as in the prototype. */
export const SPEEDS = [0.25, 0.5, 1, 2, 4] as const;
const STEPS_PER_SECOND = 10; // the sandbox records the run at 10 Hz

/**
 * Clock of the view. The live sandbox drives it: it runs the simulation while `playing`, at
 * `speed`, and sets `time` and `duration` every frame.
 */
@Injectable({ providedIn: 'root' })
export class PlaybackService {
  /** Current time, in steps (fractional). */
  readonly time = signal(0);
  readonly playing = signal(false);
  readonly speed = signal<number>(1);
  /** Last recorded step. */
  readonly duration = signal(0);
  readonly seconds = computed(() => this.time() / STEPS_PER_SECOND);

  play(): void {
    this.playing.set(true);
  }

  pause(): void {
    this.playing.set(false);
  }

  toggle(): void {
    this.playing.update((p) => !p);
  }

  cycleSpeed(): void {
    const i = SPEEDS.indexOf(this.speed() as (typeof SPEEDS)[number]);
    this.speed.set(SPEEDS[(i + 1) % SPEEDS.length]);
  }
}
