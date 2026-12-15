import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';

import { SandboxService } from '../../sandbox/sandbox.service';
import { poseAt } from '../../scene/track-pose';
import { PlaybackService } from '../../services/playback.service';
import { ScenarioDataService } from '../../services/scenario-data.service';

/** Minimal live figures of the run: speed, who is driving, collisions and red lights. */
@Component({
  selector: 'app-hud',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [DecimalPipe],
  host: { class: 'card' },
  template: `
    <dl>
      <dt>Speed</dt>
      <dd>{{ egoSpeedKmh() === null ? '–' : (egoSpeedKmh() | number: '1.0-0') + ' km/h' }}</dd>
      <dt>State</dt>
      <dd>{{ sandbox.following() ? 'A* plan' : sandbox.waitingForDecision() ? 'Waiting for plan' : 'IDM' }}</dd>
      <dt>Collisions · red lights</dt>
      <dd>{{ sandbox.summary() ? sandbox.summary()!.collisions + ' · ' + sandbox.summary()!.egoRedLightViolations : '–' }}</dd>
    </dl>
  `,
  styles: `
    dl {
      margin: 0;
      display: grid;
      grid-template-columns: auto auto;
      gap: 4px 14px;
      min-width: 230px;
    }
    dt {
      color: var(--muted);
    }
    dd {
      margin: 0;
      font-weight: 600;
      text-align: right;
      font-variant-numeric: tabular-nums;
    }
  `,
})
export class Hud {
  protected readonly sandbox = inject(SandboxService);
  private readonly playback = inject(PlaybackService);
  private readonly data = inject(ScenarioDataService);

  protected readonly egoSpeedKmh = computed(() => {
    const s = this.data.scenario();
    const pose = s ? poseAt(s.sdc, this.playback.time()) : null;
    return pose ? pose.speed * 3.6 : null;
  });
}
