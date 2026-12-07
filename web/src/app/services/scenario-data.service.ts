import { Injectable, computed, inject, signal } from '@angular/core';

import { PlanningScene, Scenario } from '../models/scenario.model';
import { PlaybackService } from './playback.service';

/** The planning scene active at time t: the latest one with step <= t, or null before the first. */
export function activeScene(scenes: PlanningScene[], t: number): PlanningScene | null {
  let found: PlanningScene | null = null;
  for (const s of scenes) {
    if (s.step <= t) found = s;
    else break;
  }
  return found;
}

/** The scenario on screen: the run of the live sandbox, which grows in place. */
@Injectable({ providedIn: 'root' })
export class ScenarioDataService {
  private readonly playback = inject(PlaybackService);

  readonly scenario = signal<Scenario | null>(null);
  /** Bumped when the scenario grows (it is changed in place), for the views that summarise it. */
  readonly revision = signal(0);

  /**
   * Whether the ego follows the latest decision; false while the IDM drives it (set by the sandbox).
   * The layers then draw that decision faded, rather than hiding it: with a slow server the ego
   * switches often, and hiding made the plan and the predictions blink.
   */
  readonly planFollowed = signal(false);

  /** Planning scene active at the current time (the latest with step <= t), followed or not. */
  readonly activeScene = computed(() => {
    const s = this.scenario();
    return s ? activeScene(s.scenes, this.playback.time()) : null;
  });

  show(scenario: Scenario | null): void {
    this.scenario.set(scenario);
  }

  bumpRevision(): void {
    this.revision.update((r) => r + 1);
  }
}
