import type { Decision, Observation } from './scene-waymo';
import { DestroyRef, Injectable, computed, inject, signal } from '@angular/core';

import { serverUrl } from '../sandbox/sandbox.service';
import {
  BuildingChunk,
  StreetPath,
  RoadNetwork,
  RerouteOffer,
  TRIP_POLL_MS,
  TRIP_STEP_SECONDS,
  LiveStatus,
  TrafficMetrics,
  TripPlan,
  TripRoute,
  TripState,
} from './trip.model';

export type TripStatus = 'idle' | 'planning' | 'planned' | 'driving' | 'offer' | 'arrived';

/**
 * State machine of a trip: plan (alternatives) → pick one → drive (poll /step every second) →
 * a reroute offer is shown while the car keeps driving (it expires on the server, like Waze) →
 * arrival. Every number comes from the backend.
 */
@Injectable({ providedIn: 'root' })
export class TripService {
  readonly network = signal<RoadNetwork | null>(null);
  readonly metrics = signal<TrafficMetrics | null>(null);
  readonly status = signal<TripStatus>('idle');
  readonly routes = signal<TripRoute[]>([]);
  readonly selectedId = signal<string | null>(null);
  readonly state = signal<TripState | null>(null);
  readonly offer = signal<RerouteOffer | null>(null);
  /** Message of the last failed request (backend offline, ...); `retry()` repeats it. */
  readonly error = signal<string | null>(null);
  /** Wall clock of the replayed data ("Tue 18:25"). */
  readonly clock = signal<string | null>(null);
  /** The live PeMS feed: a trip can start now on today's speeds once it is available. */
  readonly live = signal<LiveStatus | null>(null);
  /** Whether the planned trip runs live (real time) or replays a moment of 2012. */
  readonly isLive = signal(false);

  readonly selectedRoute = computed(() => this.routes().find((r) => r.id === this.selectedId()) ?? null);

  private readonly base = serverUrl();
  private tripId: string | null = null;
  private timer: ReturnType<typeof setInterval> | null = null;
  private inFlight = false;
  private retryAction: (() => void) | null = null;

  constructor() {
    inject(DestroyRef).onDestroy(() => this.stopPolling());
  }

  /** Loads the road network and the forecaster metrics (both are cheap and independent). */
  async load(): Promise<void> {
    this.error.set(null);
    const [network, metrics] = await Promise.allSettled([
      this.request<RoadNetwork>('GET', '/route/network'),
      this.request<TrafficMetrics>('GET', '/route/metrics'),
    ]);
    if (network.status === 'fulfilled') this.network.set(network.value);
    else this.fail(network.reason, () => void this.load());
    if (metrics.status === 'fulfilled') this.metrics.set(metrics.value);
    void this.loadLive();
  }

  /** State of the live feed; failures just leave live mode unavailable. */
  async loadLive(): Promise<void> {
    try {
      this.live.set(await this.request<LiveStatus>('GET', '/route/live'));
    } catch {
      this.live.set(null);
    }
  }

  async plan(origin: string, destination: string, arriveByMin: number | null, live = false): Promise<void> {
    this.stopPolling();
    this.error.set(null);
    this.status.set('planning');
    try {
      const plan = await this.request<TripPlan>('POST', '/route/trip', {
        origin,
        destination,
        arrive_by_min: arriveByMin,
        ...(live ? { live: true } : {}),
      });
      this.isLive.set(!!plan.replay?.live);
      this.tripId = plan.trip_id;
      this.routes.set(plan.routes);
      this.selectedId.set(plan.selected);
      this.clock.set(plan.clock);
      this.state.set(null);
      this.offer.set(null);
      this.status.set('planned');
    } catch (err) {
      this.status.set('idle');
      this.fail(err, () => void this.plan(origin, destination, arriveByMin, live));
    }
  }

  async select(routeId: string): Promise<void> {
    if (this.status() !== 'planned' || !this.tripId) return;
    try {
      const res = await this.request<{ selected: string }>('POST', `/route/${this.tripId}/select`, { route_id: routeId });
      this.selectedId.set(res.selected);
    } catch (err) {
      this.fail(err, () => void this.select(routeId));
    }
  }

  start(): void {
    if (this.status() !== 'planned') return;
    this.error.set(null);
    this.status.set('driving');
    this.startPolling();
  }

  async answerOffer(accept: boolean): Promise<void> {
    const offer = this.offer();
    if (!offer || !this.tripId) return;
    try {
      const state = await this.request<TripState>('POST', `/route/${this.tripId}/offer`, { offer_id: offer.id, accept });
      this.offer.set(null);
      this.apply(state);
    } catch (err) {
      this.fail(err, () => void this.answerOffer(accept));
    }
  }

  /** Back to the planner. */
  newTrip(): void {
    this.stopPolling();
    this.tripId = null;
    this.routes.set([]);
    this.selectedId.set(null);
    this.state.set(null);
    this.offer.set(null);
    this.clock.set(null);
    this.isLive.set(false);
    this.error.set(null);
    this.status.set('idle');
    void this.loadLive();
  }

  retry(): void {
    const action = this.retryAction;
    this.error.set(null);
    this.retryAction = null;
    action?.();
  }

  /** One polling tick; public so the timer and the tests share it. */
  async tick(): Promise<void> {
    if ((this.status() !== 'driving' && this.status() !== 'offer') || !this.tripId || this.inFlight) return;
    this.inFlight = true;
    try {
      const state = await this.request<TripState>('POST', `/route/${this.tripId}/step`, { seconds: TRIP_STEP_SECONDS });
      if (this.status() === 'driving' || this.status() === 'offer') this.apply(state);
    } catch (err) {
      this.stopPolling();
      this.fail(err, () => this.startPolling());
    } finally {
      this.inFlight = false;
    }
  }

  private apply(state: TripState): void {
    this.state.set(state);
    this.clock.set(state.clock);
    if (state.arrived) {
      this.stopPolling();
      this.status.set('arrived');
    } else {
      this.offer.set(state.offer);
      this.status.set(state.offer ? 'offer' : 'driving');
      if (!this.timer) this.startPolling();
    }
  }

  private startPolling(): void {
    this.stopPolling();
    this.timer = setInterval(() => void this.tick(), TRIP_POLL_MS);
  }

  private stopPolling(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }

  private fail(err: unknown, retry: () => void): void {
    const detail = err instanceof Error ? err.message : String(err);
    this.error.set(`Cannot reach the trip server at ${this.base} (${detail}).`);
    this.retryAction = retry;
  }

  /** The real street path (OpenStreetMap, via the backend) of a route given by its sensor nodes. */
  streets(nodes: string[]): Promise<StreetPath> {
    return this.request<StreetPath>('POST', '/route/streets', { nodes });
  }

  /** Building footprints along one ~1.5 km stretch of that route. */
  buildings(nodes: string[], chunk: number): Promise<BuildingChunk> {
    return this.request<BuildingChunk>('POST', '/route/buildings', { nodes, chunk });
  }

  /** Decision of the Waymo-trained models (closed-loop speed plan over their trajectory predictions), as in City. */
  decide(obs: Observation): Promise<Decision> {
    return this.request<Decision>('POST', '/decide', obs);
  }

  private async request<T>(method: 'GET' | 'POST', path: string, body?: unknown): Promise<T> {
    const res = await fetch(this.base + path, {
      method,
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return (await res.json()) as T;
  }
}
