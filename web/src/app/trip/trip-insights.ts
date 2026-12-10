import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, input, signal } from '@angular/core';

import { TripInsight } from './trip.model';

const STORAGE_KEY = 'trip.insights.open';

function readOpen(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEY) !== '0';
  } catch {
    return true;
  }
}

/** Collapsible "Model & planner" card: what the ML forecaster and the A* planner currently see. */
@Component({
  selector: 'app-trip-insights',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [DecimalPipe],
  templateUrl: './trip-insights.html',
  styleUrl: './trip-insights.scss',
})
export class TripInsights {
  readonly insight = input.required<TripInsight>();
  readonly etaMin = input<number | null>(null);
  readonly plannedMin = input<number | null>(null);

  protected readonly open = signal(readOpen());

  protected readonly bars = computed(() => {
    const { edge } = this.insight();
    const free = edge.free_kmh || 1;
    const pct = (v: number) => Math.max(2, Math.min(100, (v / free) * 100));
    return [
      { label: 'Observed', value: edge.observed_kmh, pct: pct(edge.observed_kmh), tone: 'obs' },
      { label: 'Predicted +15', value: edge.predicted_kmh, pct: pct(edge.predicted_kmh), tone: 'pred' },
      { label: 'Free flow', value: edge.free_kmh, pct: 100, tone: 'free' },
    ];
  });

  /** Green when the model beats the "nothing changes" baseline on the live check. */
  protected readonly checkTone = computed(() => {
    const { mae_kmh, persistence_mae_kmh } = this.insight().forecast_check;
    if (mae_kmh === null || persistence_mae_kmh === null) return '';
    return mae_kmh <= persistence_mae_kmh ? 'good' : 'bad';
  });

  protected toggle(): void {
    const next = !this.open();
    this.open.set(next);
    try {
      localStorage.setItem(STORAGE_KEY, next ? '1' : '0');
    } catch {
      // storage unavailable: the state just isn't remembered
    }
  }
}
