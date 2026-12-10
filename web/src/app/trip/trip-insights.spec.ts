import { TestBed } from '@angular/core/testing';

import { TripInsights } from './trip-insights';
import { TripInsight } from './trip.model';

const insight = (mae: number | null, persistence: number | null): TripInsight => ({
  edge: { name: 'I-405', observed_kmh: 40, predicted_kmh: 30, free_kmh: 100 },
  ahead: { slow_edges: 2, jam_edges: 1, edges: 12, worst: { name: 'US-101', observed_kmh: 18, free_kmh: 90, in_km: 6.4 } },
  forecast_check: { samples: 25, mae_kmh: mae, persistence_mae_kmh: persistence },
  planner: { nodes: 193, edges: 849, replans: 2, next_replan_s: 120, last: { clock: 'Tue 18:25', decision: 'keep', why: 'Your route is still the fastest.', saves_min: 0 } },
});

function render(i: TripInsight): HTMLElement {
  localStorage.clear();
  localStorage.setItem('trip.insights.open', '1');
  const fixture = TestBed.createComponent(TripInsights);
  fixture.componentRef.setInput('insight', i);
  fixture.componentRef.setInput('etaMin', 44);
  fixture.componentRef.setInput('plannedMin', 40);
  fixture.detectChanges();
  return fixture.nativeElement;
}

describe('TripInsights', () => {
  it('shows the road, the worst stretch ahead and the planner line', () => {
    const text = render(insight(3.1, 4.2)).textContent ?? '';
    expect(text).toContain('I-405');
    expect(text).toContain('US-101');
    expect(text).toContain('in 6 km');
    expect(text).toContain('next in 120 s');
    expect(text).toContain('still the fastest');
    expect(text).toContain('planned 40 min');
  });

  it('hints green when the model beats persistence and red when it does not', () => {
    expect(render(insight(3.1, 4.2)).querySelector('p.good')).not.toBeNull();
    expect(render(insight(5, 4.2)).querySelector('p.bad')).not.toBeNull();
    expect(render(insight(null, null)).textContent).toContain('collecting samples');
  });

  it('remembers the collapsed state', () => {
    const el = render(insight(3, 4));
    el.querySelector<HTMLButtonElement>('.head')!.click();
    expect(localStorage.getItem('trip.insights.open')).toBe('0');
  });
});
