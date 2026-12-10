import { ChangeDetectionStrategy, Component, ElementRef, afterNextRender, computed, inject, input, signal } from '@angular/core';

import { CarState, EdgeTraffic, Incident, KmPoint, RoadKind, RoadNetwork, TrafficStatus } from './trip.model';

/** A route drawn over the roads. */
export interface RouteOverlay {
  id: string;
  edges: string[];
  color: string;
  width: number;
  glow?: boolean;
  opacity?: number;
}

/** Circular viewport: centre and visible radius in km. Without it the map fits the whole network. */
export interface MapFocus {
  x: number;
  y: number;
  radiusKm: number;
}

export interface MapInsets {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export const TRAFFIC_COLORS: Record<TrafficStatus, string> = { free: '#19e6c1', slow: '#ffb020', jam: '#ff3b4e' };
const ROAD_COLORS: Record<RoadKind, string> = { motorway: '#ff6fae', primary: '#ffb066', secondary: '#f6e3cf' };
const ROAD_WIDTHS: Record<RoadKind, number> = { motorway: 4, primary: 3, secondary: 2 };
const FAR = 100000;
/** heading_deg is the maths angle (0 = east, counter-clockwise), like x east / y north. */
const HEADING_OFFSET_DEG = 0;

/** Circular viewport that frames the given edges (for the minimap of a reroute offer). */
export function focusOn(network: RoadNetwork, edgeIds: string[]): MapFocus {
  const wanted = new Set(edgeIds);
  const pts = network.edges.filter((e) => wanted.has(e.id)).flatMap((e) => e.path);
  if (!pts.length) return { x: 0, y: 0, radiusKm: 10 };
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, radiusKm: Math.hypot(x1 - x0, y1 - y0) / 2 * 1.15 + 2 };
}

function pathData(points: KmPoint[]): string {
  return points.map(([x, y], i) => `${i ? 'L' : 'M'}${x} ${-y}`).join('');
}

/** Stylised SVG map (warm sunset palette, ocean to the west, neon roads); reused for the main map and the minimaps. */
@Component({
  selector: 'app-trip-map',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <svg [attr.width]="width()" [attr.height]="height()" role="img" aria-label="Road map">
      <g class="world" [class.smooth]="smooth()" [style.transform]="worldTransform()">
        <polygon class="ocean" [attr.points]="oceanPoints()" />
        <path class="shore" [attr.d]="coastPath()" />
        @for (e of edges(); track e.id) {
          <path class="casing" [attr.d]="e.d" [attr.stroke-width]="e.width + 3" />
        }
        @for (e of edges(); track e.id) {
          <path class="road" [attr.d]="e.d" [attr.stroke-width]="e.width" [attr.stroke]="e.color" [class.live]="e.live" />
        }
        @for (o of overlayPaths(); track o.id) {
          @if (o.glow) {
            <path class="route glow" [attr.d]="o.d" [attr.stroke]="o.color" [attr.stroke-width]="o.width * 2.6" />
          }
          <path class="route" [class.lit]="o.glow" [attr.d]="o.d" [attr.stroke]="o.color" [attr.stroke-width]="o.width" [attr.opacity]="o.opacity" />
        }
      </g>

      @if (!compact()) {
        @for (n of places(); track n.id) {
          <g class="pin" [class.smooth]="smooth()" [style.transform]="n.transform">
            <circle r="5" class="city-dot" />
            <text y="-11" class="city-label">{{ n.name }}</text>
          </g>
        }
      }

      @for (i of incidentPins(); track i.id) {
        <g class="pin" [class.smooth]="smooth()" [style.transform]="i.transform">
          <circle class="pulse" [class.works]="i.kind === 'roadworks'" r="13" />
          @if (i.kind === 'accident') {
            <circle r="9" class="incident accident" />
            <text class="glyph" y="4">!</text>
          } @else {
            <path d="M0 -10 L10 8 L-10 8 Z" class="incident works" />
            <rect x="-5" y="2" width="10" height="2.5" rx="1" class="bar" />
          }
        </g>
      }

      @if (carPin(); as car) {
        <g class="pin car" [class.smooth]="smooth()" [style.transform]="car.transform">
          <circle r="16" class="car-halo" />
          <g [style.transform]="car.rotation">
            <path d="M11 0 L-7 -7 L-3 0 L-7 7 Z" class="car-arrow" />
          </g>
        </g>
      }
    </svg>
  `,
  styles: `
    :host {
      display: block;
      position: relative;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background:
        radial-gradient(120% 90% at 70% 10%, #ffd7a8 0%, rgba(255, 190, 160, 0) 60%),
        linear-gradient(160deg, #f6d7a9 0%, #f2b392 45%, #d79bc2 100%);
    }
    svg {
      display: block;
    }
    .world,
    .pin {
      transform-origin: 0 0;
    }
    .smooth {
      transition: transform 1s linear;
    }
    .ocean {
      fill: #0c5f73;
      opacity: 0.96;
    }
    .shore {
      fill: none;
      stroke: #7ff0e0;
      stroke-width: 3;
      opacity: 0.55;
      vector-effect: non-scaling-stroke;
      stroke-linejoin: round;
    }
    .casing {
      fill: none;
      stroke: #4a1d52;
      opacity: 0.55;
      stroke-linecap: round;
      stroke-linejoin: round;
      vector-effect: non-scaling-stroke;
    }
    .road {
      fill: none;
      stroke-linecap: round;
      stroke-linejoin: round;
      vector-effect: non-scaling-stroke;
      transition: stroke 0.6s;
    }
    .route {
      fill: none;
      stroke-linecap: round;
      stroke-linejoin: round;
      vector-effect: non-scaling-stroke;
    }
    .route.glow {
      opacity: 0.28;
    }
    .route.lit {
      filter: drop-shadow(0 0 6px rgba(255, 255, 255, 0.55));
    }
    .city-dot {
      fill: #fff;
      stroke: #4a1d52;
      stroke-width: 3;
    }
    .city-label {
      text-anchor: middle;
      font: 800 13px / 1 'Nunito', 'SF Pro Rounded', ui-rounded, system-ui, sans-serif;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      fill: #fff;
      stroke: #4a1d52;
      stroke-width: 4px;
      paint-order: stroke;
      stroke-linejoin: round;
    }
    .incident.accident {
      fill: #ff2e4d;
      stroke: #fff;
      stroke-width: 2;
    }
    .incident.works {
      fill: #ffb020;
      stroke: #fff;
      stroke-width: 2;
      stroke-linejoin: round;
    }
    .bar {
      fill: #3a1a00;
    }
    .glyph {
      text-anchor: middle;
      font: 900 13px system-ui, sans-serif;
      fill: #fff;
    }
    .pulse {
      fill: rgba(255, 46, 77, 0.35);
      transform-box: fill-box;
      transform-origin: center;
      animation: pulse 1.4s ease-out infinite;
    }
    .pulse.works {
      fill: rgba(255, 176, 32, 0.4);
    }
    @keyframes pulse {
      from {
        transform: scale(0.6);
        opacity: 1;
      }
      to {
        transform: scale(2.4);
        opacity: 0;
      }
    }
    .car-halo {
      fill: rgba(34, 211, 238, 0.25);
      stroke: rgba(34, 211, 238, 0.7);
      stroke-width: 1.5;
    }
    .car-arrow {
      fill: #fff;
      stroke: #0c5f73;
      stroke-width: 2;
      stroke-linejoin: round;
    }
  `,
})
export class TripMap {
  readonly network = input.required<RoadNetwork>();
  readonly overlays = input<RouteOverlay[]>([]);
  readonly traffic = input<EdgeTraffic[] | null>(null);
  readonly incidents = input<Incident[]>([]);
  readonly car = input<CarState | null>(null);
  readonly focus = input<MapFocus | null>(null);
  readonly insets = input<MapInsets>({ left: 24, top: 24, right: 24, bottom: 24 });
  /** Minimap style: no city labels. */
  readonly compact = input(false);
  /** Animate the pans and the car between the 1 s updates. */
  readonly smooth = input(false);

  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly size = signal({ w: 800, h: 600 });
  protected readonly width = computed(() => this.size().w);
  protected readonly height = computed(() => this.size().h);

  constructor() {
    afterNextRender(() => {
      const el = this.host.nativeElement;
      const update = () => this.size.set({ w: el.clientWidth || 800, h: el.clientHeight || 600 });
      update();
      if (typeof ResizeObserver !== 'undefined') new ResizeObserver(update).observe(el);
    });
  }

  private readonly edgeById = computed(() => new Map(this.network().edges.map((e) => [e.id, e])));

  /** Scale (px per km), screen centre and world centre of the current view. */
  private readonly view = computed(() => {
    const { w, h } = this.size();
    const focus = this.focus();
    if (focus) return { s: Math.min(w, h) / 2 / focus.radiusKm, ox: w / 2, oy: h / 2, cx: focus.x, cy: focus.y };
    const { minX, minY, maxX, maxY } = this.network().bounds;
    const { left, top, right, bottom } = this.insets();
    const aw = Math.max(w - left - right, 50);
    const ah = Math.max(h - top - bottom, 50);
    const s = Math.min(aw / (maxX - minX || 1), ah / (maxY - minY || 1));
    return { s, ox: left + aw / 2, oy: top + ah / 2, cx: (minX + maxX) / 2, cy: (minY + maxY) / 2 };
  });

  protected readonly worldTransform = computed(() => {
    const { s, ox, oy, cx, cy } = this.view();
    return `translate(${ox}px, ${oy}px) scale(${s}) translate(${-cx}px, ${cy}px)`;
  });

  private project(x: number, y: number): string {
    const { s, ox, oy, cx, cy } = this.view();
    return `translate(${ox + s * (x - cx)}px, ${oy - s * (y - cy)}px)`;
  }

  protected readonly edges = computed(() => {
    const status = new Map((this.traffic() ?? []).map((t) => [t.id, t.status]));
    return this.network().edges.map((e) => {
      const live = status.get(e.id);
      return {
        id: e.id,
        d: pathData(e.path),
        width: ROAD_WIDTHS[e.kind],
        color: live ? TRAFFIC_COLORS[live] : ROAD_COLORS[e.kind],
        live: live !== undefined,
      };
    });
  });

  protected readonly overlayPaths = computed(() => {
    const byId = this.edgeById();
    return this.overlays().map((o) => ({
      ...o,
      d: o.edges
        .map((id) => byId.get(id))
        .filter((e) => e !== undefined)
        .map((e) => pathData(e.path))
        .join(''),
    }));
  });

  protected readonly coastPath = computed(() => pathData(this.network().coast));

  /** Ocean: everything west of the shore, closed far outside the view. */
  protected readonly oceanPoints = computed(() => {
    const coast = [...this.network().coast].sort((a, b) => a[1] - b[1]);
    if (!coast.length) return '';
    const first = coast[0];
    const last = coast[coast.length - 1];
    const ring: KmPoint[] = [[first[0], -FAR], ...coast, [last[0], FAR], [-FAR, FAR], [-FAR, -FAR]];
    return ring.map(([x, y]) => `${x},${-y}`).join(' ');
  });

  protected readonly places = computed(() =>
    this.network()
      .nodes.filter((n) => n.kind === 'city')
      .map((n) => ({ id: n.id, name: n.name, transform: this.project(n.x, n.y) })),
  );

  protected readonly incidentPins = computed(() =>
    this.incidents().map((i) => ({ id: i.id, kind: i.kind, transform: this.project(i.x, i.y) })),
  );

  protected readonly carPin = computed(() => {
    const car = this.car();
    return car ? { transform: this.project(car.x, car.y), rotation: `rotate(${-(car.heading_deg + HEADING_OFFSET_DEG)}deg)` } : null;
  });
}
