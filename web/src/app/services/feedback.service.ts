import { Injectable, computed, signal } from '@angular/core';

export interface LoadingState {
  label: string;
  /** 0..1, or null when the total is unknown. */
  progress: number | null;
}

/** One thing being loaded; the loading screen shows the oldest one still running. */
export interface LoadingTask {
  progress(fraction: number | null): void;
  done(): void;
}

/** Loading screen and toast messages, as in the prototype. */
@Injectable({ providedIn: 'root' })
export class FeedbackService {
  readonly toastText = signal<string | null>(null);
  private readonly tasks = signal<ReadonlyMap<number, LoadingState>>(new Map());
  readonly loading = computed<LoadingState | null>(() => this.tasks().values().next().value ?? null);

  private toastTimer: ReturnType<typeof setTimeout> | undefined;
  private nextTask = 0;

  /** Shows a short message at the top of the screen (2.6 s by default, as in the prototype). */
  toast(text: string, ms = 2600): void {
    this.toastText.set(text);
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => this.toastText.set(null), ms);
  }

  startLoading(label: string): LoadingTask {
    const id = this.nextTask++;
    this.update((m) => m.set(id, { label, progress: 0 }));
    return {
      progress: (fraction) => this.update((m) => m.has(id) && m.set(id, { label, progress: fraction })),
      done: () => this.update((m) => m.delete(id)),
    };
  }

  private update(fn: (m: Map<number, LoadingState>) => unknown): void {
    const next = new Map(this.tasks());
    fn(next);
    this.tasks.set(next);
  }
}
