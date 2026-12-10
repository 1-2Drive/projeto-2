import { ChangeDetectionStrategy, Component, inject } from '@angular/core';

import { SCREENS, SCREEN_LABELS } from '../../models/view.model';
import { ViewStateService } from '../../services/view-state.service';

/** Segmented control that switches between the city sandbox and the trip planner. */
@Component({
  selector: 'app-mode-switch',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <div role="group" aria-label="Mode">
      @for (screen of screens; track screen) {
        <button type="button" [attr.aria-pressed]="view.screen() === screen" (click)="view.setScreen(screen)">
          {{ labels[screen] }}
        </button>
      }
    </div>
  `,
  styles: `
    :host {
      position: fixed;
      top: 12px;
      left: 50%;
      transform: translateX(-50%);
      z-index: 30;
    }
    div {
      display: flex;
      gap: 2px;
      padding: 3px;
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 999px;
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
    }
    button {
      padding: 4px 18px;
      font-weight: 600;
    }
  `,
})
export class ModeSwitch {
  protected readonly view = inject(ViewStateService);
  protected readonly screens = SCREENS;
  protected readonly labels = SCREEN_LABELS;
}
