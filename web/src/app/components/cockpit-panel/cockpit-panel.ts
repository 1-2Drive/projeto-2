import { ChangeDetectionStrategy, Component, inject } from '@angular/core';

import { CALIBRATION_SPEC, CockpitCalibration } from '../../scene/cockpit';
import { ViewStateService } from '../../services/view-state.service';

/**
 * Where the driver's eye sits in the Urus (the #calib panel of the demo, eye only): sliders saved in
 * this browser, and a reset. Shown while the camera is in the driver seat.
 */
@Component({
  selector: 'app-cockpit-panel',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <details class="card fold">
      <summary>Driver seat calibration</summary>
      <div class="fold-body">
        @for (row of spec; track row[0]) {
          <label class="row">
            <span>{{ row[1] }}</span>
            <input
              type="range"
              [min]="row[2]"
              [max]="row[3]"
              [step]="row[4]"
              [value]="view.calibration()[row[0]]"
              (input)="set(row[0], $event)"
            />
            <output>{{ view.calibration()[row[0]].toFixed(3) }}</output>
          </label>
        }
        <button type="button" (click)="view.resetCalibration()">Reset to defaults</button>
      </div>
    </details>
  `,
  styles: `
    .row {
      display: grid;
      grid-template-columns: 1fr 110px 44px;
      align-items: center;
      gap: 8px;
      font-size: 12px;
    }
    input[type='range'] {
      width: 100%;
      accent-color: var(--accent);
    }
    output {
      text-align: right;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }
  `,
})
export class CockpitPanel {
  protected readonly view = inject(ViewStateService);
  protected readonly spec = CALIBRATION_SPEC;

  protected set(key: keyof CockpitCalibration, event: Event): void {
    this.view.setCalibration(key, Number((event.target as HTMLInputElement).value));
  }
}
