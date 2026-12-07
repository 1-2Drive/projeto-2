import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';

import { CAMERA_LABELS, MODE_LABELS } from '../../models/view.model';
import { SandboxService } from '../../sandbox/sandbox.service';
import { poseAt } from '../../scene/track-pose';
import { PlaybackService } from '../../services/playback.service';
import { ScenarioDataService } from '../../services/scenario-data.service';
import { ViewStateService } from '../../services/view-state.service';

/** Radius for the "agents nearby" count (m). */
const NEARBY = 50;

/** Live figures of the run (the #stats panel of the prototype). */
@Component({
  selector: 'app-hud',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [DecimalPipe],
  host: { class: 'card' },
  template: `
    <dl>
      <dt>Camera</dt>
      <dd>{{ cameraLabels[view.camera()] }}</dd>
      <dt>Time</dt>
      <dd>{{ playback.seconds() | number: '1.1-1' }} s <span class="live">LIVE</span></dd>
      <dt>Simulation speed</dt>
      <dd [title]="slowed() ? 'Faster than real time, the simulation waits for each decision of the server' : ''">
        {{ sandbox.simRate() === null ? '–' : (sandbox.simRate()! | number: '1.1-1') + '×' }}
        @if (slowed()) {
          <span class="stale">of {{ playback.speed() }}×</span>
        }
      </dd>
      <dt>Ego speed</dt>
      <dd>{{ egoSpeedKmh() === null ? '–' : (egoSpeedKmh() | number: '1.0-0') + ' km/h' }}</dd>
      <dt>Prediction</dt>
      <dd>{{ modeLabels[view.mode()] }}</dd>
      <dt>Last decision</dt>
      <dd>
        {{ sceneStep() === null ? '–' : 't = ' + (sceneStep()! / 10 | number: '1.1-1') + ' s' }}
        @if (sceneStep() !== null && !data.planFollowed()) {
          <span class="stale">not followed</span>
        }
      </dd>
      <dt>Agents within 50 m</dt>
      <dd>{{ nearby() ?? '–' }}</dd>
    </dl>
  `,
  styles: `
    dl {
      margin: 0;
      display: grid;
      grid-template-columns: auto auto;
      gap: 4px 14px;
      min-width: 250px;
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
    .stale {
      color: var(--muted);
      font-size: 11px;
      font-weight: 400;
      margin-left: 2px;
    }
    .live {
      color: var(--accent);
      font-size: 11px;
      font-weight: 650;
      margin-left: 2px;
    }
  `,
})
export class Hud {
  protected readonly view = inject(ViewStateService);
  protected readonly playback = inject(PlaybackService);
  protected readonly data = inject(ScenarioDataService);
  protected readonly sandbox = inject(SandboxService);

  /** The simulation runs clearly slower than the chosen speed (it waits for the server). */
  protected readonly slowed = computed(() => {
    const rate = this.sandbox.simRate();
    return rate !== null && this.playback.playing() && rate < this.playback.speed() * 0.9;
  });
  protected readonly cameraLabels = CAMERA_LABELS;
  protected readonly modeLabels = MODE_LABELS;

  private readonly egoPose = computed(() => {
    const s = this.data.scenario();
    return s ? poseAt(s.sdc, this.playback.time()) : null;
  });

  protected readonly egoSpeedKmh = computed(() => {
    const pose = this.egoPose();
    return pose ? pose.speed * 3.6 : null;
  });

  protected readonly sceneStep = computed(() => this.data.activeScene()?.step ?? null);

  /** Other agents (vehicles, pedestrians, cyclists) visible within 50 m of the ego. */
  protected readonly nearby = computed(() => {
    const s = this.data.scenario();
    const ego = this.egoPose();
    if (!s || !ego) return null;
    const t = this.playback.time();
    let n = 0;
    for (const track of s.tracks) {
      if (track.isSdc) continue;
      const p = poseAt(track, t);
      if (p && Math.hypot(p.x - ego.x, p.y - ego.y) <= NEARBY) n++;
    }
    return n;
  });
}
