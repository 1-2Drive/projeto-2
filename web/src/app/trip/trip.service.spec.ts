import { TestBed } from '@angular/core/testing';

import { TripService } from './trip.service';
import { TRIP_STEP_SECONDS, TripState } from './trip.model';

function state(over: Partial<TripState> = {}): TripState {
  return {
    t_s: 30,
    clock: 'Tue 18:25',
    arrived: false,
    car: { x: 1, y: 2, edge: 'e1', heading_deg: 90, speed_kmh: 80 },
    route_id: 'r1',
    route_edges: ['e1'],
    remaining_km: 40,
    eta_min: 30,
    edges: [],
    incidents: [],
    offer: null,
    summary: null,
    ...over,
  };
}

const OFFER = {
  id: 'o1',
  saves_min: 7,
  reason: 'accident',
  incident_edge: 'e1',
  current_eta_min: 30,
  new_eta_min: 23,
  expires_in_s: 20,
  new_route: { id: 'r2', nodes: [], edges: ['e2'], length_km: 50, eta_min: 23 },
};

describe('TripService', () => {
  let calls: { path: string; body: unknown }[];
  let stepReplies: TripState[];

  beforeEach(() => {
    vi.useFakeTimers();
    calls = [];
    stepReplies = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (url, init) => {
      const path = String(url).replace(/^https?:\/\/[^/]+/, '');
      const body = init?.body ? JSON.parse(String(init.body)) : undefined;
      calls.push({ path, body });
      let json: unknown = {};
      if (path === '/route/trip' && body?.live) {
        json = { trip_id: 't1', clock: 'Fri 08:20', selected: 'r1', replay: { start: 'Fri 08:20', reason: 'live', live: true }, routes: [] };
      } else if (path === '/route/trip') {
        json = { trip_id: 't1', clock: 'Tue 18:00', selected: 'r1', routes: [{ id: 'r1', label: 'fastest', nodes: [], edges: ['e1'], length_km: 40, eta_min: 30, on_time: null }] };
      } else if (path === '/route/t1/step') {
        json = stepReplies.shift() ?? state();
      } else if (path === '/route/t1/offer') {
        json = state({ route_id: 'r2' });
      }
      return new Response(JSON.stringify(json));
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  const steps = () => calls.filter((c) => c.path === '/route/t1/step');

  it('polls /step every second, advancing the trip in real time', async () => {
    const trip = TestBed.inject(TripService);
    await trip.plan('a', 'b', null);
    expect(trip.status()).toBe('planned');
    expect(trip.selectedId()).toBe('r1');
    expect(trip.clock()).toBe('Tue 18:00');
    trip.start();
    await vi.advanceTimersByTimeAsync(2000);
    expect(trip.clock()).toBe('Tue 18:25');
    expect(steps().map((c) => c.body)).toEqual([{ seconds: TRIP_STEP_SECONDS }, { seconds: TRIP_STEP_SECONDS }]);
  });

  it('asks for a live trip only when requested and remembers which kind was planned', async () => {
    const trip = TestBed.inject(TripService);
    await trip.plan('a', 'b', null);
    expect(calls.at(-1)!.body).toEqual({ origin: 'a', destination: 'b', arrive_by_min: null });
    expect(trip.isLive()).toBe(false);
    await trip.plan('a', 'b', null, true);
    expect(calls.at(-1)!.body).toMatchObject({ live: true });
    expect(trip.isLive()).toBe(true);
    trip.newTrip();
    expect(trip.isLive()).toBe(false);
  });

  it('keeps driving while an offer is shown and sends the answer', async () => {
    const trip = TestBed.inject(TripService);
    await trip.plan('a', 'b', 40);
    expect(calls[0].body).toEqual({ origin: 'a', destination: 'b', arrive_by_min: 40 });
    trip.start();
    stepReplies.push(state({ offer: OFFER }), state({ offer: OFFER }));
    await vi.advanceTimersByTimeAsync(1000);
    expect(trip.status()).toBe('offer');
    expect(trip.offer()?.id).toBe('o1');

    await vi.advanceTimersByTimeAsync(1000);
    expect(steps()).toHaveLength(2);
    expect(steps()[1].body).toEqual({ seconds: TRIP_STEP_SECONDS });
    expect(trip.status()).toBe('offer');

    await trip.answerOffer(true);
    expect(calls.at(-1)).toEqual({ path: '/route/t1/offer', body: { offer_id: 'o1', accept: true } });
    expect(trip.status()).toBe('driving');
    expect(trip.offer()).toBeNull();
    await vi.advanceTimersByTimeAsync(1000);
    expect(steps()).toHaveLength(3);
  });

  it('drops an offer the server let expire', async () => {
    const trip = TestBed.inject(TripService);
    await trip.plan('a', 'b', null);
    trip.start();
    stepReplies.push(state({ offer: OFFER }), state());
    await vi.advanceTimersByTimeAsync(1000);
    expect(trip.status()).toBe('offer');
    await vi.advanceTimersByTimeAsync(1000);
    expect(trip.status()).toBe('driving');
    expect(trip.offer()).toBeNull();
  });

  it('stops at the arrival with the summary', async () => {
    const trip = TestBed.inject(TripService);
    await trip.plan('a', 'b', null);
    trip.start();
    stepReplies.push(state({ arrived: true, summary: { minutes: 61, planned_min: 55, accepted: 1, declined: 0 } }));
    await vi.advanceTimersByTimeAsync(1000);
    expect(trip.status()).toBe('arrived');
    await vi.advanceTimersByTimeAsync(3000);
    expect(steps()).toHaveLength(1);
    trip.newTrip();
    expect(trip.status()).toBe('idle');
  });

  it('reports an offline backend and retries', async () => {
    const trip = TestBed.inject(TripService);
    vi.mocked(fetch).mockRejectedValueOnce(new TypeError('Failed to fetch'));
    await trip.plan('a', 'b', null);
    expect(trip.error()).toContain('Cannot reach');
    expect(trip.status()).toBe('idle');
    trip.retry();
    await vi.advanceTimersByTimeAsync(0);
    expect(trip.status()).toBe('planned');
    expect(trip.error()).toBeNull();
  });
});
