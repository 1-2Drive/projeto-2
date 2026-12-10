import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, effect, inject } from '@angular/core';

import { Credits } from './components/credits/credits';
import { Hud } from './components/hud/hud';
import { PlanningPanel } from './components/planning-panel/planning-panel';
import { ModeSwitch } from './components/mode-switch/mode-switch';
import { Toolbar } from './components/toolbar/toolbar';
import { Viewer } from './components/viewer/viewer';
import { SandboxService } from './sandbox/sandbox.service';
import { FeedbackService } from './services/feedback.service';
import { PlaybackService } from './services/playback.service';
import { ViewStateService } from './services/view-state.service';
import { Trip } from './trip/trip';
import { TripService } from './trip/trip.service';

/** Full-screen city sandbox (3D) with a minimal HUD, or the trip planner on top of it. The sandbox starts at once. */
@Component({
  selector: 'app-root',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [DecimalPipe, Viewer, Credits, ModeSwitch, Hud, PlanningPanel, Toolbar, Trip],
  templateUrl: './app.html',
  styleUrl: './app.scss',
  host: { '(window:keydown)': 'onKey($event)' },
})
export class App {
  protected readonly feedback = inject(FeedbackService);
  protected readonly view = inject(ViewStateService);
  private readonly playback = inject(PlaybackService);
  private readonly tripService = inject(TripService);

  constructor() {
    inject(SandboxService).start();
    // The sandbox waits behind the trip planner (and a reroute offer) and resumes where it was; while a trip
    // is being driven it runs, because its ego is the one driving the route.
    let pausedByTrip = false;
    effect(() => {
      const status = this.tripService.status();
      const trip = (this.view.screen() === 'trip' && status !== 'driving') || status === 'offer';
      if (trip && this.playback.playing()) {
        this.playback.pause();
        pausedByTrip = true;
      } else if (!trip && pausedByTrip) {
        this.playback.play();
        pausedByTrip = false;
      }
    });
  }

  /** Keyboard shortcuts of the city screen. Ignored while typing in a form field. */
  protected onKey(event: KeyboardEvent): void {
    const target = event.target;
    const typing = target instanceof Element && target.closest('input, select, textarea') !== null;
    if (event.ctrlKey || event.metaKey || event.altKey || typing || this.view.screen() !== 'city') return;
    const key = event.key;
    if (key.toLowerCase() === 'c') {
      this.view.cycleCamera();
    } else if (key === ' ') {
      this.playback.toggle();
    } else {
      return;
    }
    event.preventDefault();
  }
}
