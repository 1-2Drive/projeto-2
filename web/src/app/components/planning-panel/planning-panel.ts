import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, inject } from '@angular/core';

import { LAYERS, Layer, MODE_LABELS } from '../../models/view.model';
import { SandboxService, ServerState } from '../../sandbox/sandbox.service';
import { ViewStateService } from '../../services/view-state.service';

/** The decision the ego follows and the run so far (a <details> panel, as #calib in the prototype). */
@Component({
  selector: 'app-planning-panel',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [DecimalPipe],
  template: `
    <details class="card fold" [open]="!smallScreen">
      <summary>
        Planning <span class="state">· server <b [class]="sandbox.server()">{{ serverLabels[sandbox.server()] }}</b></span>
      </summary>
      <div class="fold-body">
        <p class="caption">The ego drives itself with the A* plan of the server, or the IDM without a recent one.</p>
        <dl>
          <dt>Driving with</dt>
          <dd>
            @if (sandbox.following() && sandbox.decision(); as d) {
              A* plan, {{ modeLabels[d.source] }} predictions
            } @else {
              IDM (no recent plan)
            }
          </dd>
          @if (sandbox.planAge() !== null) {
            <dt>Plan age</dt>
            <dd>{{ sandbox.planAge() | number: '1.1-1' }} s</dd>
          }
          @if (sandbox.decision(); as d) {
            <dt>Must stop for</dt>
            <dd>{{ d.stopReason ?? 'nothing' }}</dd>
            <dt>Obstacles (by ML)</dt>
            <dd>{{ d.obstacles }} ({{ d.mlAgents }})</dd>
            <dt>Closest predicted</dt>
            <dd>{{ d.minDistance === null ? '–' : (d.minDistance | number: '1.1-1') + ' m' }}</dd>
            <dt>Decision time</dt>
            <dd title="Round trip seen by the browser (the server's own work)">
              {{ d.roundTripMs === null ? '–' : d.roundTripMs + ' ms' }} ({{ d.decisionMs }} ms)
            </dd>
          }
          @if (sandbox.summary(); as s) {
            <dt>Driven</dt>
            <dd>{{ s.distanceM }} m · {{ s.meanSpeedKmh }} km/h</dd>
            <dt>Collisions · red lights run</dt>
            <dd>{{ s.collisions }} · {{ s.egoRedLightViolations }}</dd>
            <dt>Decisions (failed)</dt>
            <dd>{{ s.decisions }} ({{ s.failures }})</dd>
          }
        </dl>
        <button type="button" class="restart" (click)="sandbox.start()">Restart the city</button>
        <div class="layers" role="group" aria-label="Layers">
          @for (layer of layers; track layer) {
            <button type="button" [attr.aria-pressed]="view.layers().has(layer)" (click)="view.toggleLayer(layer)">
              {{ layerLabels[layer] }}
            </button>
          }
        </div>
      </div>
    </details>
  `,
  styles: `
    .state {
      font-weight: 400;
      font-size: 12px;
      color: var(--muted);
    }
    .caption {
      margin: 0 0 2px;
      font-size: 12px;
      color: var(--muted);
    }
    dl {
      margin: 0;
      display: grid;
      grid-template-columns: auto auto;
      gap: 3px 10px;
      font-size: 12px;
    }
    dl dt {
      color: var(--muted);
    }
    dl dd {
      margin: 0;
      text-align: right;
      font-variant-numeric: tabular-nums;
    }
    .online {
      color: #34d399;
    }
    .offline {
      color: #f87171;
    }
    .restart {
      font-size: 11px;
      padding: 3px 9px;
      justify-self: start;
    }
    .layers {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      margin-top: 4px;
    }
    .layers button {
      font-size: 11px;
      padding: 3px 9px;
    }
  `,
})
export class PlanningPanel {
  protected readonly view = inject(ViewStateService);
  protected readonly sandbox = inject(SandboxService);
  protected readonly modeLabels = MODE_LABELS;
  protected readonly serverLabels: Record<ServerState, string> = { unknown: 'checking…', online: 'online', offline: 'offline' };
  /** On small screens the panel starts folded (the server state stays in its title). */
  protected readonly smallScreen = typeof matchMedia !== 'undefined' && matchMedia('(max-width: 860px)').matches;
  protected readonly layers = LAYERS;
  protected readonly layerLabels: Record<Layer, string> = {
    plans: 'Plans',
    predictions: 'Predictions',
    uncertainty: 'ML cone',
    footprint: 'Footprint',
  };
}
