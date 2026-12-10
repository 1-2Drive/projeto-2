import { ChangeDetectionStrategy, Component, inject } from '@angular/core';

import { CAMERAS, CAMERA_LABELS } from '../../models/view.model';
import { PlaybackService } from '../../services/playback.service';
import { ViewStateService } from '../../services/view-state.service';

/** Slim pill toolbar of the city screen: cameras, play / pause and speed. */
@Component({
  selector: 'app-toolbar',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <nav aria-label="View controls">
      @for (cam of cameras; track cam) {
        <button type="button" [attr.aria-pressed]="view.camera() === cam" (click)="view.setCamera(cam)">
          {{ cameraLabels[cam] }}
        </button>
      }
      <span class="sep" aria-hidden="true"></span>
      <!-- The label says what the button does; no aria-pressed, or it would read "Pause, pressed". -->
      <button type="button" [class.on]="playback.playing()" (click)="playback.toggle()">
        {{ playback.playing() ? 'Pause' : 'Play' }}
      </button>
      <button type="button" title="Simulation speed" (click)="playback.cycleSpeed()">{{ playback.speed() }}×</button>
    </nav>
  `,
  styles: `
    nav {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 6px;
      padding: 6px;
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 999px;
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      max-width: calc(100vw - 32px);
    }
    button {
      padding: 5px 12px;
    }
    button.on {
      background: var(--accent);
      color: var(--accent-ink);
      font-weight: 600;
    }
    .sep {
      width: 1px;
      background: var(--panel-border);
      margin: 4px 2px;
    }
  `,
})
export class Toolbar {
  protected readonly view = inject(ViewStateService);
  protected readonly playback = inject(PlaybackService);
  protected readonly cameras = CAMERAS;
  protected readonly cameraLabels = CAMERA_LABELS;
}
