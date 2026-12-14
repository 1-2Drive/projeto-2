import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';

import { MapFocus, RouteOverlay, TripMap, focusOn } from './trip-map';
import { TRIP_SPEEDS, RouteLabel } from './trip.model';
import { TripService } from './trip.service';

const ROUTE_COLORS: Record<RouteLabel, string> = { fastest: '#ff3d81', balanced: '#ffb02e', relaxed: '#a66bff' };
const DRIVE_COLOR = '#ff5fa8';
const OFFER_CURRENT_COLOR = '#b9a1b8';
const OFFER_NEW_COLOR = '#00e5ff';
/** Visible radius of the radar minimap (km). */
const RADAR_KM = 12;

/** Trip mode: a full-screen stylised map, the planner, the drive with live traffic and the reroute offers. */
@Component({
  selector: 'app-trip',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [DecimalPipe, TripMap],
  templateUrl: './trip.html',
  styleUrl: './trip.scss',
})
export class Trip {
  protected readonly trip = inject(TripService);
  protected readonly speeds = TRIP_SPEEDS;

  private readonly originPick = signal<string | null>(null);
  private readonly destinationPick = signal<string | null>(null);
  protected readonly arriveBy = signal<number | null>(null);

  protected readonly cities = computed(() => this.trip.network()?.nodes.filter((n) => n.kind === 'city') ?? []);
  protected readonly origin = computed(() => this.originPick() ?? this.defaultPlace('braga', 0));
  protected readonly destination = computed(() => this.destinationPick() ?? this.defaultPlace('porto', 1));

  protected readonly planning = computed(() => ['idle', 'planning', 'planned'].includes(this.trip.status()));
  protected readonly driving = computed(() => ['driving', 'offer', 'arrived'].includes(this.trip.status()));

  protected readonly overlays = computed<RouteOverlay[]>(() => {
    if (this.driving()) {
      const state = this.trip.state();
      return state ? [{ id: 'drive', edges: state.route_edges, color: DRIVE_COLOR, width: 7, glow: true, opacity: 0.5 }] : [];
    }
    const selected = this.trip.selectedId();
    return this.trip
      .routes()
      .map((r) => ({
        id: r.id,
        edges: r.edges,
        color: ROUTE_COLORS[r.label] ?? DRIVE_COLOR,
        width: r.id === selected ? 7 : 3,
        glow: r.id === selected,
        opacity: r.id === selected ? 1 : 0.7,
      }))
      .sort((a, b) => Number(a.glow) - Number(b.glow));
  });

  protected readonly radar = computed<MapFocus | null>(() => {
    const car = this.trip.state()?.car;
    return car ? { x: car.x, y: car.y, radiusKm: RADAR_KM } : null;
  });

  protected readonly offerOverlays = computed<RouteOverlay[]>(() => {
    const offer = this.trip.offer();
    const state = this.trip.state();
    if (!offer || !state) return [];
    return [
      { id: 'current', edges: state.route_edges, color: OFFER_CURRENT_COLOR, width: 5, opacity: 0.8 },
      { id: 'new', edges: offer.new_route.edges, color: OFFER_NEW_COLOR, width: 6, glow: true },
    ];
  });

  protected readonly offerFocus = computed<MapFocus | null>(() => {
    const offer = this.trip.offer();
    const network = this.trip.network();
    const state = this.trip.state();
    return offer && network && state ? focusOn(network, [...state.route_edges, ...offer.new_route.edges]) : null;
  });

  protected readonly offerEdgeName = computed(() => {
    const id = this.trip.offer()?.incident_edge;
    return this.trip.network()?.edges.find((e) => e.id === id)?.name ?? null;
  });

  protected readonly offerIncident = computed(() => {
    const offer = this.trip.offer();
    return this.trip.state()?.incidents.filter((i) => i.edge === offer?.incident_edge) ?? [];
  });

  protected readonly offerIncidentLabel = computed(() => (this.offerIncident()[0]?.kind === 'roadworks' ? 'Roadworks' : 'Accident'));

  protected readonly routeColors = ROUTE_COLORS;

  protected readonly insets = computed(() => (this.driving() ? { left: 24, top: 60, right: 24, bottom: 24 } : { left: 380, top: 60, right: 24, bottom: 24 }));

  constructor() {
    if (!this.trip.network()) void this.trip.load();
  }

  protected pickOrigin(id: string): void {
    this.originPick.set(id);
  }

  protected pickDestination(id: string): void {
    this.destinationPick.set(id);
  }

  protected setArriveBy(raw: string): void {
    const value = raw.trim() === '' ? null : Number(raw);
    this.arriveBy.set(value !== null && Number.isFinite(value) && value > 0 ? value : null);
  }

  protected planTrip(): void {
    const [from, to] = [this.origin(), this.destination()];
    if (from && to) void this.trip.plan(from, to, this.arriveBy());
  }

  /** The place whose name matches the default pair (Braga → Porto), else the n-th city. */
  private defaultPlace(name: string, fallbackIndex: number): string {
    const cities = this.cities();
    return (cities.find((c) => c.name.toLowerCase().includes(name)) ?? cities[fallbackIndex])?.id ?? '';
  }
}
