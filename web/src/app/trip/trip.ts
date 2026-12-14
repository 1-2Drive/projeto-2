import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, DestroyRef, afterNextRender, computed, effect, inject, input, signal, untracked } from '@angular/core';

import { lerpCar } from './trip-camera';
import { MapFocus, RouteOverlay, routePoint } from './trip-geo';
import { TripGeoMap } from './trip-geo-map';
import { TripScene } from './trip-scene';
import { CarState, EdgeTraffic, IncidentKind, JAM_RATIO, OFFER_TTL_S, Replan, RouteLabel, SLOW_RATIO, SceneAlt, TRIP_POLL_MS, TrafficStatus } from './trip.model';
import { TripInsights } from './trip-insights';
import { TripService } from './trip.service';
import type { WaymoStatus } from './scene-waymo';

const ROUTE_COLORS: Record<RouteLabel, string> = { fastest: '#ff3d81', balanced: '#ffb02e', relaxed: '#a66bff' };
const DRIVE_COLOR = '#ff3d81';
const ALT_COLORS = ['#00e5ff', '#a66bff'];
/** Visible radius of the minimap and of the 2D follow view (km). */
const MINI_KM = 2.5;
const FOLLOW_KM = 4;
const INCIDENT_LABELS: Record<IncidentKind, string> = { accident: 'Accident', roadworks: 'Roadworks', congestion: 'Congestion', slowdown: 'Sudden slowdown', hazard: 'Hazard' };
/** How long the minimap stays expanded after a re-plan that keeps the route (ms). */
const REPLAN_SHOW_MS = 6000;
/** Default trip: the city pair whose alternative routes differ the most in the METR-LA data (largest real savings). */
const DEFAULT_PAIR = ['Downtown LA', 'Van Nuys'];

function layerStatus(kmh: number, free: number): TrafficStatus {
  const ratio = free > 0 ? kmh / free : 1;
  return ratio < JAM_RATIO ? 'jam' : ratio < SLOW_RATIO ? 'slow' : 'free';
}

/** Trip mode: real map planner, then a 3D drive with a minimap of every candidate route and Waze-like reroute offers. */
@Component({
  selector: 'app-trip',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [DecimalPipe, TripGeoMap, TripScene, TripInsights],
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
  /** Which end the next click on the map sets. */
  protected readonly pickNext = signal<'from' | 'to'>('from');
  protected readonly arriveBy = signal<number | null>(null);
  /** 'now': drive today's roads (live PeMS speeds, CHP incidents, real time); 'replay': a real moment of 2012. */
  protected readonly when = signal<'replay' | 'now'>('replay');
  protected readonly liveReady = computed(() => !!this.trip.live()?.available);

  protected readonly cities = computed(() => this.trip.network()?.nodes.filter((n) => n.kind === 'city') ?? []);
  protected readonly origin = computed(() => this.originPick() ?? this.defaultPlace(DEFAULT_PAIR[0], 0));
  protected readonly destination = computed(() => this.destinationPick() ?? this.defaultPlace(DEFAULT_PAIR[1], 1));
  /** Cities, plus any sensor picked on the map. */
  protected readonly places = computed(() => {
    const nodes = this.trip.network()?.nodes ?? [];
    const extra = nodes.filter((n) => n.kind !== 'city' && (n.id === this.origin() || n.id === this.destination()));
    return [...this.cities(), ...extra];
  });
  protected readonly endpoints = computed(() => ({ from: this.origin() || null, to: this.destination() || null }));

  protected readonly planning = computed(() => ['idle', 'planning', 'planned'].includes(this.trip.status()));
  protected readonly driving = computed(() => ['driving', 'offer', 'arrived'].includes(this.trip.status()));

  protected readonly driveView = signal<'3d' | 'map'>('3d');
  /**
   * The route the drive (or the last reroute) began with: its edges, sensor nodes and length.
   * The backend's route_edges only hold what is still ahead, so the base is kept until the route changes.
   */
  private readonly base = signal<{ id: string; edges: string[]; nodes: string[]; km: number } | null>(null);
  protected readonly routeNodes = computed(() => this.base()?.nodes ?? []);
  protected readonly fraction = computed(() => {
    const state = this.trip.state();
    const base = this.base();
    return state && base && base.km > 0 ? Math.min(Math.max(1 - state.remaining_km / base.km, 0), 1) : 0;
  });
  /** `fraction` eased between the 1 s polls, and the car on the real road geometry at that point. */
  private readonly smoothFraction = signal(0);
  protected readonly geoCar = computed(() => {
    const network = this.trip.network();
    const base = this.base();
    return network && base ? routePoint(network, base.edges, this.smoothFraction()) : null;
  });
  protected readonly show3d = computed(() => this.active() && ['driving', 'offer'].includes(this.trip.status()) && this.driveView() === '3d');
  protected readonly seeThrough = computed(() => !this.active() || this.show3d());

  /** Incidents on the rest of the route, nearest first, with the distance to them (km). */
  protected readonly ahead = computed(() => {
    const state = this.trip.state();
    const edges = this.trip.network()?.edges;
    if (!state || !edges) return [];
    const byId = new Map(edges.map((e) => [e.id, e]));
    const from = Math.max(state.route_edges.indexOf(state.car.edge), 0);
    const out: { id: string; kind: IncidentKind; km: number; speed?: number; before?: number; type?: string; where?: string; minutes: number }[] = [];
    let km = 0;
    // An incident is measured at a sensor (its edge's start node): it is ahead if the route
    // still goes through that sensor, whichever of the sensor's links the route uses.
    state.route_edges.slice(from).forEach((id, n) => {
      const sensor = n > 0 ? byId.get(id)?.a : undefined;
      for (const i of state.incidents.filter((x) => x.edge === id || x.edge.split('>')[0] === sensor)) {
        out.push({ id: i.id, kind: i.kind, km, speed: i.speed_kmh, before: i.before_kmh, type: i.type, where: i.where, minutes: i.minutes_active });
      }
      km += byId.get(id)?.length_km ?? 0;
    });
    return out;
  });

  protected readonly plannedMin = computed(() => this.trip.selectedRoute()?.eta_min ?? null);

  /** Edges coloured by the speed the sensors measure now. */
  protected readonly traffic = computed<EdgeTraffic[] | null>(() => {
    const edges = this.trip.state()?.edges;
    if (!edges) return null;
    return edges.map((e) => ({ ...e, status: layerStatus(e.speed_kmh, e.free_kmh) }));
  });

  protected readonly planOverlays = computed<RouteOverlay[]>(() => {
    const selected = this.trip.selectedId();
    return this.trip
      .routes()
      .map((r) => ({ id: r.id, edges: r.edges, color: ROUTE_COLORS[r.label] ?? DRIVE_COLOR, width: r.id === selected ? 8 : 4, glow: r.id === selected, opacity: r.id === selected ? 1 : 0.75 }))
      .sort((a, b) => Number(a.glow) - Number(b.glow));
  });
  protected readonly planFit = computed(() => this.trip.routes().flatMap((r) => r.edges));

  /** The last re-plan: expands the minimap for a few seconds (or as long as its offer is open). */
  private readonly replanShown = signal<Replan | null>(null);
  private replanUntil = 0;
  private lastReplanN = 0;
  protected readonly replanNow = computed(() => (this.active() && this.trip.status() !== 'arrived' ? this.replanShown() : null));
  protected readonly miniBig = computed(() => !!this.replanNow() || !!this.trip.offer());

  /** While driving: your route, plus the alternatives the planner compared at its last re-plan (all the way). */
  protected readonly driveOverlays = computed<RouteOverlay[]>(() => {
    const state = this.trip.state();
    if (!state) return [];
    const offer = this.trip.offer();
    const alts = (state.replan?.candidates ?? []).filter((c) => !c.current).map((c) => c.edges);
    const out: RouteOverlay[] = alts.map((edges, i) => ({ id: `alt${i}`, edges, color: ALT_COLORS[i % 2], width: 4, opacity: 0.85 }));
    if (offer) out.push({ id: 'offer', edges: offer.new_route.edges, color: ALT_COLORS[0], width: 7, glow: true });
    out.push({ id: 'drive', edges: state.route_edges, color: DRIVE_COLOR, width: 6, glow: !offer, opacity: offer ? 0.6 : 1 });
    return out;
  });
  protected readonly driveFit = computed(() => this.driveOverlays().flatMap((o) => o.edges));
  /** Small minimap: heading-up around the car; expanded: every candidate route. */
  protected readonly miniFocus = computed<MapFocus | null>(() => {
    const car = this.geoCar();
    return car && !this.miniBig() ? { x: car.x, y: car.y, radiusKm: MINI_KM } : null;
  });
  protected readonly followFocus = computed<MapFocus | null>(() => {
    const car = this.geoCar();
    return car && this.trip.status() !== 'arrived' ? { x: car.x, y: car.y, radiusKm: FOLLOW_KM } : null;
  });
  /** The alternatives of the last re-plan (and an open offer), drawn as branch roads at their forks in 3D. */
  protected readonly sceneAlts = computed<SceneAlt[]>(
    () => {
      const state = this.trip.state();
      if (!state) return [];
      const cands = state.replan?.candidates ?? [];
      const cur = cands.find((c) => c.current);
      const offer = this.trip.offer();
      const sub = (eta: number) => {
        if (!cur) return `${eta.toFixed(0)} min`;
        const d = eta - cur.eta_min;
        return Math.abs(d) < 0.05 ? 'same time' : d < 0 ? `saves ${(-d).toFixed(1)} min` : `+${d.toFixed(1)} min`;
      };
      let i = 0;
      const out: SceneAlt[] = cands.filter((c) => !c.current).map((c) => ({ edges: c.edges, color: ALT_COLORS[i++ % 2], title: 'Alternative', sub: sub(c.eta_min) }));
      if (offer) {
        const same = out.find((a) => a.edges.join() === offer.new_route.edges.join());
        const alt = { edges: offer.new_route.edges, color: ALT_COLORS[0], title: 'Suggested reroute', sub: `saves ${offer.saves_min.toFixed(1)} min` };
        if (same) Object.assign(same, alt);
        else out.unshift(alt);
      }
      return out;
    },
    { equal: (a, b) => JSON.stringify(a) === JSON.stringify(b) },
  );
  protected readonly candidateList = computed(() => {
    const rp = this.replanNow();
    let alt = 0;
    return (rp?.candidates ?? []).map((c) => ({ ...c, color: c.current ? DRIVE_COLOR : ALT_COLORS[alt++ % 2] }));
  });

  protected readonly offerTtl = OFFER_TTL_S;
  protected readonly routeColors = ROUTE_COLORS;
  protected readonly incidentLabels = INCIDENT_LABELS;
  /** Name of the real street under the car, from the 3D scene. */
  protected readonly streetName = signal<string | null>(null);
  /** What the Waymo decision models do with the ego in the 3D view. */
  protected readonly waymo = signal<WaymoStatus | null>(null);
  /** Car eased between the 1 s polls (for the 3D scene). */
  protected readonly car = signal<CarState | null>(null);

  private segment: { from: CarState; to: CarState; t0: number } | null = null;
  private fracSegment = { from: 0, to: 0, t0: 0 };
  private raf = 0;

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

    effect(() => {
      const f = this.fraction();
      untracked(() => {
        const cur = this.smoothFraction();
        // A new route restarts at 0; otherwise ease from where the car is drawn now.
        this.fracSegment = { from: f < cur ? f : cur, to: f, t0: performance.now() };
      });
    });

    // Once the driver answers (or the offer expires) the expanded minimap has done its job.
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
          this.replanUntil = performance.now() + REPLAN_SHOW_MS;
        }
      });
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
        if (!edges.length || (base && base.id === state.route_id && edges.every((id) => base.edges.includes(id)))) return;
        // A reroute keeps the stretch already driven, so the street in 3D goes on without a jump.
        const k = base ? base.edges.indexOf(edges[0]) : -1;
        const prefix = base && k > 0 ? base.edges.slice(0, k) : [];
        const driven = new Set(prefix.map((id) => id.split('>')[0]));
        const all = edges.some((id) => driven.has(id.split('>')[1])) ? edges : [...prefix, ...edges];
        const lens = new Map((this.trip.network()?.edges ?? []).map((e) => [e.id, e.length_km]));
        const before = all.slice(0, all.length - edges.length).reduce((a, id) => a + (lens.get(id) ?? 0), 0);
        const done = (lens.get(edges[0]) ?? 0) * (state.edge_frac ?? 0);
        this.base.set({ id: state.route_id, edges: all, nodes: [all[0].split('>')[0], ...all.map((id) => id.split('>')[1])], km: before + done + state.remaining_km });
      });
    });

    if (typeof requestAnimationFrame === 'undefined') return;
    afterNextRender(() => (this.raf = requestAnimationFrame(this.frame)));
    inject(DestroyRef).onDestroy(() => cancelAnimationFrame(this.raf));
  }

  private readonly frame = (now: number): void => {
    if (this.replanShown() && now > this.replanUntil && !this.trip.offer()) this.replanShown.set(null);
    const seg = this.segment;
    if (seg) this.car.set(lerpCar(seg.from, seg.to, (now - seg.t0) / TRIP_POLL_MS));
    const fs = this.fracSegment;
    const t = Math.min(Math.max((now - fs.t0) / TRIP_POLL_MS, 0), 1);
    const f = fs.from + (fs.to - fs.from) * t;
    if (f !== this.smoothFraction()) this.smoothFraction.set(f);
    this.raf = requestAnimationFrame(this.frame);
  };

  protected pickOrigin(id: string): void {
    this.originPick.set(id);
  }

  protected pickDestination(id: string): void {
    this.destinationPick.set(id);
  }

  /** A click on the map sets the origin, then the destination, then the origin again… */
  protected pickOnMap(id: string): void {
    if (this.pickNext() === 'from') this.originPick.set(id);
    else this.destinationPick.set(id);
    this.pickNext.update((p) => (p === 'from' ? 'to' : 'from'));
  }

  protected setWhen(when: 'replay' | 'now'): void {
    this.when.set(when);
    if (when === 'now') void this.trip.loadLive();
  }

  protected setArriveBy(raw: string): void {
    const value = raw.trim() === '' ? null : Number(raw);
    this.arriveBy.set(value !== null && Number.isFinite(value) && value > 0 ? value : null);
  }

  protected async planTrip(): Promise<void> {
    const [from, to] = [this.origin(), this.destination()];
    if (!from || !to) return;
    if (this.when() === 'now' && !this.liveReady()) await this.trip.loadLive();
    await this.trip.plan(from, to, this.arriveBy(), this.when() === 'now' && this.liveReady());
  }

  private defaultPlace(name: string, fallbackIndex: number): string {
    const cities = this.cities();
    return (cities.find((c) => c.name === name) ?? cities[fallbackIndex])?.id ?? '';
  }
}
