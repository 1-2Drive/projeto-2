import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, inject } from '@angular/core';

import { CockpitPanel } from './components/cockpit-panel/cockpit-panel';
import { Help } from './components/help/help';
import { Hud } from './components/hud/hud';
import { PlanningPanel } from './components/planning-panel/planning-panel';
import { SyncCharts } from './components/sync-charts/sync-charts';
import { TitlePanel } from './components/title-panel/title-panel';
import { Toolbar } from './components/toolbar/toolbar';
import { Viewer } from './components/viewer/viewer';
import { PLAN_MODES } from './models/view.model';
import { SandboxService } from './sandbox/sandbox.service';
import { FeedbackService } from './services/feedback.service';
import { PlaybackService } from './services/playback.service';
import { ViewStateService } from './services/view-state.service';

/** Full-screen canvas with the floating panels of the prototype on top; the live sandbox starts at once. */
@Component({
  selector: 'app-root',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [DecimalPipe, Viewer, TitlePanel, Hud, PlanningPanel, SyncCharts, CockpitPanel, Help, Toolbar],
  templateUrl: './app.html',
  styleUrl: './app.scss',
  host: { '(window:keydown)': 'onKey($event)' },
})
export class App {
  protected readonly feedback = inject(FeedbackService);
  protected readonly view = inject(ViewStateService);
  private readonly playback = inject(PlaybackService);

  constructor() {
    inject(SandboxService).start();
  }

  /** Keyboard shortcuts (the help panel lists them). Ignored while typing in a form field. */
  protected onKey(event: KeyboardEvent): void {
    const target = event.target;
    const typing = target instanceof Element && target.closest('input, select, textarea') !== null;
    if (event.ctrlKey || event.metaKey || event.altKey || typing) return;
    const key = event.key;
    if (key.toLowerCase() === 'c') {
      this.view.cycleCamera();
    } else if (key.toLowerCase() === 'e') {
      this.view.toggleCockpit();
    } else if (key === ' ') {
      this.playback.toggle();
    } else if (key >= '1' && key <= String(PLAN_MODES.length)) {
      this.view.setMode(PLAN_MODES[Number(key) - 1]);
    } else {
      return;
    }
    event.preventDefault();
  }
}
