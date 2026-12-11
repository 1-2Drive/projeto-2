import {
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  ElementRef,
  ViewEncapsulation,
  afterNextRender,
  effect,
  inject,
  input,
  output,
  signal,
  untracked,
} from '@angular/core';
import type { GeoJSONSource, LngLatBoundsLike, Map as MapLibre, Marker } from 'maplibre-gl';

import { MapFocus, RouteOverlay, RoutePoint, TRAFFIC_COLORS, toKm, toLngLat } from './trip-geo';
import { EdgeTraffic, Incident, IncidentKind, KmPoint, RoadNetwork } from './trip.model';

/** OpenFreeMap vector tiles of OpenStreetMap (no key); 'dark' is the closest to a game minimap. */
const STYLE = 'https://tiles.openfreemap.org/styles/dark';
const FONT = ['Noto Sans Bold'];
const INCIDENT_COLORS: Record<IncidentKind, string> = { accident: '#ff3b4e', roadworks: '#ffb020', congestion: '#ffd23f', slowdown: '#ff7a1a', hazard: '#ffb020' };
type Geometry =
  | { type: 'Point'; coordinates: [number, number] }
  | { type: 'LineString'; coordinates: [number, number][] }
  | { type: 'MultiLineString'; coordinates: [number, number][][] };
interface Feature {
  type: 'Feature';
  geometry: Geometry;
  properties: Record<string, unknown>;
}
interface Collection {
  type: 'FeatureCollection';
  features: Feature[];
}
const EMPTY: Collection = { type: 'FeatureCollection', features: [] };

/** Zoom at which `radiusKm` fills half of the smaller side of the map (Web Mercator, 512 px tiles). */
function zoomFor(radiusKm: number, minSidePx: number, lat: number): number {
  const metresPerPx = (radiusKm * 1000) / (minSidePx / 2);
  return Math.log2((40075016.686 * Math.cos((lat * Math.PI) / 180)) / 512 / metresPerPx);
}

/**
 * Real map of Los Angeles (OpenStreetMap via MapLibre) with the METR-LA sensor network on top: roads coloured by
 * the speed the sensors measure, routes, incidents detected in the data, the car and the trip's end points.
 */
@Component({
  selector: 'app-trip-geo-map',
  changeDetection: ChangeDetectionStrategy.OnPush,
  encapsulation: ViewEncapsulation.None,
  template: `<div class="geo-map-canvas"></div>`,
  styleUrls: ['../../../node_modules/maplibre-gl/dist/maplibre-gl.css', './trip-geo-map.scss'],
  host: { class: 'geo-map', '[class.compact]': 'compact()' },
})
export class TripGeoMap {
  readonly network = input.required<RoadNetwork>();
  readonly overlays = input<RouteOverlay[]>([]);
  readonly traffic = input<EdgeTraffic[] | null>(null);
  readonly incidents = input<Incident[]>([]);
  /** The car, on the real road geometry. */
  readonly car = input<RoutePoint | null>(null);
  /** Follow this point at this radius; without it the map fits `fitEdges` (or the whole network). */
  readonly focus = input<MapFocus | null>(null);
  readonly fitEdges = input<string[]>([]);
  /** Rotate the map so the car always points up (game minimap). */
  readonly headingUp = input(false);
  readonly padding = input({ top: 40, bottom: 40, left: 40, right: 40 });
  readonly compact = input(false);
  /** Place names and clicks to pick the trip's end points. */
  readonly interactive = input(false);
  readonly endpoints = input<{ from: string | null; to: string | null }>({ from: null, to: null });
  /** Id of the network node nearest to a click. */
  readonly picked = output<string>();

  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private map: MapLibre | null = null;
  private carMarker: Marker | null = null;
  private readonly ready = signal(false);
  private fitKey = '';

  constructor() {
    afterNextRender(() => void this.init());
    inject(DestroyRef).onDestroy(() => this.map?.remove());

    effect(() => this.setData('net', this.netData()));
    effect(() => this.setData('routes', this.routeData()));
    effect(() => this.setData('incidents', this.incidentData()));
    effect(() => this.setData('ends', this.endData()));
    effect(() => this.moveCar(this.car()));
    effect(() => {
      const [focus, car, ready] = [this.focus(), this.car(), this.ready()];
      if (!ready || !this.map) return;
      untracked(() => (focus ? this.follow(focus, car) : this.fit()));
    });
    effect(() => {
      // Fit again when the routes to show change (not on every traffic update).
      const [ready, focus] = [this.ready(), this.focus()];
      this.fitEdges();
      this.padding();
      if (ready && !focus) untracked(() => this.fit());
    });
  }

  private async init(): Promise<void> {
    const lib = await import('maplibre-gl');
    // The dev server pre-bundles maplibre, which breaks its import.meta.url worker lookup;
    // angular.json copies the worker to /maplibre/ instead.
    lib.setWorkerUrl(new URL('maplibre/maplibre-gl-worker.mjs', document.baseURI).href);
    const el = this.host.nativeElement.querySelector('.geo-map-canvas') as HTMLElement;
    const net = this.network();
    const map = new lib.Map({
      container: el,
      style: STYLE,
      center: toLngLat(net, [(net.bounds.minX + net.bounds.maxX) / 2, (net.bounds.minY + net.bounds.maxY) / 2]),
      zoom: 10,
      attributionControl: { compact: true },
      interactive: this.interactive(),
      fadeDuration: 0,
    });
    this.map = map;
    const arrow = document.createElement('div');
    arrow.className = 'geo-car';
    this.carMarker = new lib.Marker({ element: arrow, rotationAlignment: 'map', pitchAlignment: 'map' });
    map.on('load', () => {
      this.addLayers(map);
      this.ready.set(true);
    });
    map.on('click', (ev) => {
      if (!this.interactive()) return;
      const [x, y] = toKm(this.network(), ev.lngLat.lng, ev.lngLat.lat);
      let best: { id: string; d: number } | null = null;
      for (const n of this.network().nodes) {
        const d = Math.hypot(n.x - x, n.y - y);
        if (!best || d < best.d) best = { id: n.id, d };
      }
      if (best) this.picked.emit(best.id);
    });
    // The minimap grows with a CSS transition: re-fit once it has settled, or the routes are cut.
    let refit: ReturnType<typeof setTimeout> | undefined;
    new ResizeObserver(() => {
      map.resize();
      clearTimeout(refit);
      refit = setTimeout(() => {
        if (!this.ready() || this.focus()) return;
        this.fitKey = '';
        this.fit();
      }, 150);
    }).observe(el);
  }

  private addLayers(map: MapLibre): void {
    for (const id of ['net', 'routes', 'incidents', 'ends']) map.addSource(id, { type: 'geojson', data: EMPTY });
    map.addLayer({
      id: 'net-casing',
      type: 'line',
      source: 'net',
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: { 'line-color': '#05070d', 'line-width': ['interpolate', ['linear'], ['zoom'], 9, 3, 15, 10], 'line-opacity': 0.7 },
    });
    map.addLayer({
      id: 'net',
      type: 'line',
      source: 'net',
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: { 'line-color': ['get', 'color'], 'line-width': ['interpolate', ['linear'], ['zoom'], 9, 1.5, 15, 6], 'line-opacity': 0.9 },
    });
    map.addLayer({
      id: 'routes-glow',
      type: 'line',
      source: 'routes',
      filter: ['all', ['==', ['get', 'glow'], true], ['!', ['get', 'dashed']]],
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: { 'line-color': ['get', 'color'], 'line-width': ['*', ['get', 'width'], 3], 'line-blur': 6, 'line-opacity': 0.55 },
    });
    map.addLayer({
      id: 'routes',
      type: 'line',
      source: 'routes',
      filter: ['!', ['get', 'dashed']],
      layout: { 'line-cap': 'round', 'line-join': 'round', 'line-sort-key': ['get', 'order'] },
      paint: { 'line-color': ['get', 'color'], 'line-width': ['get', 'width'], 'line-opacity': ['get', 'opacity'] },
    });
    // Sensor links without a clean road geometry: honest straight dashes instead of a made-up street path.
    map.addLayer({
      id: 'routes-dashed',
      type: 'line',
      source: 'routes',
      filter: ['get', 'dashed'],
      layout: { 'line-join': 'round', 'line-sort-key': ['get', 'order'] },
      paint: { 'line-color': ['get', 'color'], 'line-width': ['*', ['get', 'width'], 0.6], 'line-opacity': ['get', 'opacity'], 'line-dasharray': [1.5, 1.5] },
    });
    map.addLayer({
      id: 'incidents-halo',
      type: 'circle',
      source: 'incidents',
      paint: { 'circle-radius': 14, 'circle-color': ['get', 'color'], 'circle-opacity': 0.25, 'circle-blur': 0.4 },
    });
    map.addLayer({
      id: 'incidents',
      type: 'circle',
      source: 'incidents',
      paint: { 'circle-radius': 6, 'circle-color': ['get', 'color'], 'circle-stroke-color': '#fff', 'circle-stroke-width': 2 },
    });
    map.addLayer({
      id: 'ends',
      type: 'circle',
      source: 'ends',
      paint: { 'circle-radius': 8, 'circle-color': ['get', 'color'], 'circle-stroke-color': '#fff', 'circle-stroke-width': 3 },
    });
    map.addLayer({
      id: 'ends-label',
      type: 'symbol',
      source: 'ends',
      layout: { 'text-field': ['get', 'label'], 'text-font': FONT, 'text-size': 13, 'text-offset': [0, 1.4], 'text-anchor': 'top' },
      paint: { 'text-color': '#fff', 'text-halo-color': '#000', 'text-halo-width': 1.5 },
    });
  }

  private setData(id: string, data: Collection): void {
    if (!this.ready()) return;
    (this.map?.getSource(id) as GeoJSONSource | undefined)?.setData(data as Parameters<GeoJSONSource['setData']>[0]);
  }

  private line(path: KmPoint[]): { type: 'LineString'; coordinates: [number, number][] } {
    const net = this.network();
    return { type: 'LineString', coordinates: path.map((p) => toLngLat(net, p)) };
  }

  private netData(): Collection {
    const traffic = new Map((this.traffic() ?? []).map((t) => [t.id, t.status]));
    return {
      type: 'FeatureCollection',
      features: this.network().edges.filter((e) => e.matched !== false).map((e) => {
        const status = traffic.get(e.id);
        return { type: 'Feature', geometry: this.line(e.path), properties: { color: status ? TRAFFIC_COLORS[status] : '#6b7a99' } };
      }),
    };
  }

  /** Each overlay as one line along the real road geometry of its edges. */
  private routeData(): Collection {
    const byId = new Map(this.network().edges.map((e) => [e.id, e]));
    return {
      type: 'FeatureCollection',
      features: this.overlays().flatMap((o, order) =>
        [false, true].map((dashed) => ({
          type: 'Feature',
          geometry: {
            type: 'MultiLineString',
            coordinates: o.edges
              .map((id) => byId.get(id))
              .filter((e) => !!e && (e.matched === false) === dashed)
              .map((e) => this.line(e!.path).coordinates),
          },
          properties: { color: o.color, width: o.width, opacity: o.opacity ?? 1, glow: !!o.glow, order, dashed },
        })),
      ),
    };
  }

  private incidentData(): Collection {
    const net = this.network();
    return {
      type: 'FeatureCollection',
      features: this.incidents().map((i) => ({
        type: 'Feature',
        geometry: { type: 'Point', coordinates: toLngLat(net, [i.x, i.y]) },
        properties: { color: INCIDENT_COLORS[i.kind] ?? '#ffb020' },
      })),
    };
  }

  private endData(): Collection {
    const nodes = new Map(this.network().nodes.map((n) => [n.id, n]));
    const { from, to } = this.endpoints();
    const out: Feature[] = [];
    for (const [id, color, label] of [
      [from, '#19e6c1', 'A'],
      [to, '#ff3d81', 'B'],
    ] as const) {
      const n = id ? nodes.get(id) : undefined;
      if (n) out.push({ type: 'Feature', geometry: { type: 'Point', coordinates: toLngLat(this.network(), [n.x, n.y]) }, properties: { color, label: `${label} · ${n.name}` } });
    }
    return { type: 'FeatureCollection', features: out };
  }

  private moveCar(car: RoutePoint | null): void {
    const [map, marker] = [this.map, this.carMarker];
    if (!map || !marker || !this.ready()) return;
    if (!car) {
      marker.remove();
      return;
    }
    marker.setLngLat(toLngLat(this.network(), [car.x, car.y])).setRotation(90 - car.heading_deg);
    if (!marker.getElement().isConnected) marker.addTo(map);
  }

  private follow(focus: MapFocus, car: RoutePoint | null): void {
    const map = this.map!;
    this.fitKey = '';
    const el = map.getContainer();
    const center = toLngLat(this.network(), [focus.x, focus.y]);
    map.jumpTo({
      center,
      zoom: zoomFor(focus.radiusKm, Math.min(el.clientWidth, el.clientHeight) || 300, center[1]),
      bearing: this.headingUp() && car ? 90 - car.heading_deg : 0,
    });
  }

  private fit(): void {
    const map = this.map!;
    const net = this.network();
    const wanted = new Set(this.fitEdges());
    const pts = wanted.size ? net.edges.filter((e) => wanted.has(e.id)).flatMap((e) => e.path) : net.edges.flatMap((e) => e.path);
    if (!pts.length) return;
    const key = `${[...wanted].join()}|${JSON.stringify(this.padding())}`;
    if (key === this.fitKey) return;
    this.fitKey = key;
    const ll = pts.map((p) => toLngLat(net, p));
    const bounds: LngLatBoundsLike = [
      [Math.min(...ll.map((p) => p[0])), Math.min(...ll.map((p) => p[1]))],
      [Math.max(...ll.map((p) => p[0])), Math.max(...ll.map((p) => p[1]))],
    ];
    map.fitBounds(bounds, { padding: this.padding(), duration: 900, bearing: 0, maxZoom: 15 });
  }
}
