import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, DestroyRef, afterNextRender, computed, effect, inject, input, signal, untracked } from '@angular/core';


import { easeFocus, lerpCar, overviewFocus } from './trip-camera';
import { MapFocus, RouteOverlay, TripMap } from './trip-map';
import { TripScene } from './trip-scene';
import { CarState, EdgeTraffic, IncidentKind, JAM_RATIO, Replan, RouteLabel, SLOW_RATIO, TRIP_POLL_MS, TrafficStatus } from './trip.model';
import { TripInsights } from './trip-insights';
import { TripService } from './trip.service';

const ROUTE_COLORS: Record<RouteLabel, string> = { fastest: '#ff3d81', balanced: '#ffb02e', relaxed: '#a66bff' };
const DRIVE_COLOR = '#ff5fa8';
const OFFER_CURRENT_COLOR = '#b9a1b8';
const OFFER_NEW_COLOR = '#00e5ff';
/** Visible radius of the radar minimap and of the follow camera (km). */
const RADAR_KM = 3;
const FOLLOW_KM = 4;
const INCIDENT_LABELS: Record<IncidentKind, string> = { accident: 'Accident', roadworks: 'Roadworks', congestion: 'Congestion' };
/** The camera is settled when it is this close to its target (km, and zoom ratio). */
const SETTLED_KM = 1e-3;
const SETTLED_RATIO = 1e-3;
const INTRO_MS = 4000;
/** How long the "Recalculating routes" card stays after a re-plan that keeps the route (ms). */
const REPLAN_CARD_MS = 7000;
/** Colours of the re-plan candidates: the current route, then the alternatives. */
const CANDIDATE_COLORS = { current: '#ff5fa8', others: ['#00e5ff', '#a66bff'] };

function layerStatus(kmh: number, free: number): TrafficStatus {
  const ratio = free > 0 ? kmh / free : 1;
  return ratio < JAM_RATIO ? 'jam' : ratio < SLOW_RATIO ? 'slow' : 'free';
}

/** Trip mode: a full-screen stylised map, the planner, the drive with live traffic and the reroute offers. */
@Component({
  selector: 'app-trip',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [DecimalPipe, TripMap, TripScene, TripInsights],
  templateUrl: './trip.html',
  styleUrl: './trip.scss',
  host: { '[class.see-through]': 'seeThrough()' },
})
export class Trip {
  protected readonly trip = inject(TripService);
  /** False on the City screen, where only the minimap of a trip in progress stays. */
  readonly active = input(true);

  private readonly originPick = signal<string | null>(null);
  private readonly destinationPick = signal<string | null>(null);
  protected readonly arriveBy = signal<number | null>(null);

  protected readonly cities = computed(() => this.trip.network()?.nodes.filter((n) => n.kind === 'city') ?? []);
  protected readonly origin = computed(() => this.originPick() ?? this.defaultPlace('braga', 0));
  protected readonly destination = computed(() => this.destinationPick() ?? this.defaultPlace('porto', 1));

  protected readonly planning = computed(() => ['idle', 'planning', 'planned'].includes(this.trip.status()));
  protected readonly driving = computed(() => ['driving', 'offer', 'arrived'].includes(this.trip.status()));

  /** While driving: the 3D scene (the ego decided by the ML + A*) or the full 2D map. A reroute offer always uses the map. */
  protected readonly driveView = signal<'3d' | 'map'>('3d');
  /**
   * The route the 3D street is built for: sensor nodes and its length when the drive (or a reroute) began.
   * The backend's route_edges only hold what is still ahead, so the base is kept until the route changes.
   */
  private readonly base = signal<{ id: string; edges: Set<string>; nodes: string[]; km: number } | null>(null);
  protected readonly routeNodes = computed(() => this.base()?.nodes ?? []);
  protected readonly fraction = computed(() => {
    const state = this.trip.state();
    const base = this.base();
    return state && base && base.km > 0 ? Math.min(Math.max(1 - state.remaining_km / base.km, 0), 1) : 0;
  });
  protected readonly show3d = computed(() => this.active() && ['driving', 'offer'].includes(this.trip.status()) && this.driveView() === '3d');
  protected readonly seeThrough = computed(() => !this.active() || this.show3d());

  /** Incidents on the rest of the route, nearest first, with the distance to them (km). */
  protected readonly ahead = computed(() => {
    const state = this.trip.state();
    const edges = this.trip.network()?.edges;
    if (!state || !edges) return [];
    const length = new Map(edges.map((e) => [e.id, e.length_km]));
    const name = new Map(edges.map((e) => [e.id, e.name]));
    const from = Math.max(state.route_edges.indexOf(state.car.edge), 0);
    const out: { id: string; kind: IncidentKind; name: string; km: number }[] = [];
    let km = 0;
    for (const id of state.route_edges.slice(from)) {
      for (const i of state.incidents.filter((x) => x.edge === id)) out.push({ id: i.id, kind: i.kind, name: name.get(id) ?? id, km });
      km += length.get(id) ?? 0;
    }
    return out.slice(0, 3);
  });

  protected readonly plannedMin = computed(() => this.trip.selectedRoute()?.eta_min ?? null);

  /** Edges coloured by the speed the sensors measure now. */
  protected readonly traffic = computed<EdgeTraffic[] | null>(() => {
    const edges = this.trip.state()?.edges;
    if (!edges) return null;
    return edges.map((e) => ({ ...e, status: layerStatus(e.speed_kmh, e.free_kmh) }));
  });

  protected readonly overlays = computed<RouteOverlay[]>(() => {
    if (this.trip.status() === 'offer') return this.offerOverlays();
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
    const car = this.car();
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
    return offer && network && state ? overviewFocus(network, [...state.route_edges, ...offer.new_route.edges], this.viewport()) : null;
  });

  /** The last re-plan, shown on the card for a few seconds (or as long as its reroute offer is open). */
  private readonly replanShown = signal<Replan | null>(null);
  private replanUntil = 0;
  private lastReplanN = 0;
  protected readonly replanCard = computed(() => (this.active() && this.trip.status() !== 'arrived' ? this.replanShown() : null));
  /** Name of the real street under the car, from the 3D scene. */
  protected readonly streetName = signal<string | null>(null);

  protected readonly replanColors = computed(() => {
    let alt = 0;
    return (this.replanCard()?.candidates ?? []).map((c) => (c.current ? CANDIDATE_COLORS.current : CANDIDATE_COLORS.others[alt++ % 2]));
  });

  protected readonly replanOverlays = computed<RouteOverlay[]>(() => {
    const rp = this.replanCard();
    const colors = this.replanColors();
    if (!rp) return [];
    return rp.candidates
      .map((c, i) => ({ id: `c${i}`, edges: c.edges, color: colors[i], width: c.current ? 5 : 6, glow: !c.current && i === 0, opacity: 0.95 }))
      .sort((a, b) => Number(a.glow) - Number(b.glow));
  });

  protected readonly replanFocus = computed<MapFocus | null>(() => {
    const rp = this.replanCard();
    const network = this.trip.network();
    return rp && network ? overviewFocus(network, rp.candidates.flatMap((c) => c.edges)) : null;
  });

  protected readonly routeColors = ROUTE_COLORS;
  protected readonly incidentLabels = INCIDENT_LABELS;

  /** Camera (eased every frame) and car (interpolated between the 1 s polls). */
  protected readonly camera = signal<MapFocus | null>(null);
  protected readonly car = signal<CarState | null>(null);
  /** Keeps the overview clear of the planner panel. */
  protected readonly shift = computed(() => (this.planning() && this.viewWidth() > 700 ? 170 : 0));
  private readonly viewHeight = signal(typeof innerHeight === 'undefined' ? 800 : innerHeight);
  private viewport() {
    return { w: this.viewWidth(), h: this.viewHeight(), shift: this.shift() };
  }
  private readonly viewWidth = signal(typeof innerWidth === 'undefined' ? 1200 : innerWidth);

  private introUntil = 0;
  private segment: { from: CarState; to: CarState; t0: number } | null = null;
  private raf = 0;
  private last = 0;

  constructor() {
    if (!this.trip.network()) void this.trip.load();

    effect(() => {
      const state = this.trip.state();
      untracked(() => {
        if (!state) {
          this.segment = null;
          this.car.set(null);
          return;
        }
        this.segment = { from: this.car() ?? state.car, to: state.car, t0: performance.now() };
      });
    });

    // Once the driver answers (or the offer expires) the card has done its job.
    let hadOffer = false;
    effect(() => {
      const open = !!this.trip.offer();
      if (hadOffer && !open) untracked(() => this.replanShown.set(null));
      hadOffer = open;
    });

    effect(() => {
      const rp = this.trip.state()?.replan ?? null;
      untracked(() => {
        if (!rp) {
          this.lastReplanN = 0;
          return this.replanShown.set(null);
        }
        if (rp.n !== this.lastReplanN) {
          this.lastReplanN = rp.n;
          this.replanShown.set(rp);
          this.replanUntil = performance.now() + REPLAN_CARD_MS;
        }
      });
    });

    // The first seconds of a trip show the whole route with the car on it, then the camera closes in.
    effect(() => {
      if (this.trip.status() === 'driving') untracked(() => (this.introUntil ||= performance.now() + INTRO_MS));
      else untracked(() => (this.introUntil = 0));
    });

    effect(() => {
      const state = this.trip.state();
      const status = this.trip.status();
      untracked(() => {
        if (!state || !['driving', 'offer'].includes(status)) {
          if (status === 'idle' || status === 'planned') this.base.set(null);
          return;
        }
        const base = this.base();
        const edges = state.route_edges;
        if (!edges.length || (base && base.id === state.route_id && edges.every((id) => base.edges.has(id)))) return;
        this.base.set({ id: state.route_id, edges: new Set(edges), nodes: [edges[0].split('>')[0], ...edges.map((id) => id.split('>')[1])], km: state.remaining_km });
      });
    });

    if (typeof requestAnimationFrame === 'undefined') return;
    afterNextRender(() => {
      this.last = performance.now();
      this.raf = requestAnimationFrame(this.frame);
    });
    inject(DestroyRef).onDestroy(() => cancelAnimationFrame(this.raf));
  }

  private readonly frame = (now: number): void => {
    const dt = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;
    this.viewWidth.set(innerWidth);
    this.viewHeight.set(innerHeight);
    if (this.replanShown() && now > this.replanUntil && !this.trip.offer()) this.replanShown.set(null);
    const seg = this.segment;
    if (seg) this.car.set(lerpCar(seg.from, seg.to, (now - seg.t0) / TRIP_POLL_MS));
    const target = this.cameraTarget();
    if (target) {
      const cur = this.camera();
      const next = cur ? easeFocus(cur, target, dt) : target;
      const settled =
        cur !== null &&
        Math.hypot(next.x - target.x, next.y - target.y) < SETTLED_KM &&
        Math.abs(next.radiusKm / target.radiusKm - 1) < SETTLED_RATIO;
      // Follow mode moves with the car every frame; a settled overview does not need more renders.
      if (!(settled && this.trip.status() !== 'driving')) this.camera.set(settled ? target : next);
    }
    this.raf = requestAnimationFrame(this.frame);
  };

  /** Planning: overview of the routes; driving: follow the car; offer: zoom out to current + alternative. */
  private cameraTarget(): MapFocus | null {
    const network = this.trip.network();
    if (!network) return null;
    switch (this.trip.status()) {
      case 'driving': {
        const car = this.car();
        if (performance.now() < this.introUntil) return overviewFocus(network, this.trip.state()?.route_edges, this.viewport());
        return car ? { x: car.x, y: car.y, radiusKm: FOLLOW_KM } : null;
      }
      case 'offer':
        return this.offerFocus();
      case 'arrived':
        return overviewFocus(network, this.trip.state()?.route_edges, this.viewport());
      default:
        return overviewFocus(network, this.trip.routes().flatMap((r) => r.edges), this.viewport());
    }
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
