import { lerpCar } from './trip-camera';
import { routePoint, toKm, toLngLat } from './trip-geo';
import { CarState, RoadNetwork } from './trip.model';

const network: RoadNetwork = {
  nodes: [],
  coast: [],
  bounds: { minX: 0, minY: 0, maxX: 40, maxY: 20 },
  origin: { lat: 34, lon: -118 },
  edges: [
    // e1 follows a bent road (two 3 km legs) although the network counts it as 5 km; e2 is straight.
    { id: 'e1', a: 'a', b: 'b', name: 'E1', kind: 'primary', length_km: 5, speed_limit_kmh: 90, path: [[0, 0], [3, 0], [3, 3]] },
    { id: 'e2', a: 'b', b: 'c', name: 'E2', kind: 'primary', length_km: 5, speed_limit_kmh: 90, path: [[3, 3], [3, 8]] },
  ],
};

const car = (x: number, heading: number): CarState => ({ x, y: 0, edge: 'e1', heading_deg: heading, speed_kmh: 50 });

describe('trip geometry', () => {
  it('interpolates the car between polls, turning the short way', () => {
    const mid = lerpCar(car(0, 350), car(10, 10), 0.5);
    expect(mid.x).toBe(5);
    expect(((mid.heading_deg % 360) + 360) % 360).toBeCloseTo(0);
  });

  it('places the car on the real road geometry, edge by edge', () => {
    // A quarter of the route is half of e1, i.e. the bend of its road.
    expect(routePoint(network, ['e1', 'e2'], 0.25)).toMatchObject({ x: 3, y: 0 });
    const p = routePoint(network, ['e1', 'e2'], 0.75)!;
    expect([p.x, p.y]).toEqual([3, 5.5]);
    expect(p.heading_deg).toBeCloseTo(90);
    expect(routePoint(network, ['nope'], 0.5)).toBeNull();
  });

  it('converts between the km plane and longitude/latitude both ways', () => {
    const [lng, lat] = toLngLat(network, [10, -5]);
    expect(lat).toBeLessThan(34);
    expect(lng).toBeGreaterThan(-118);
    const [x, y] = toKm(network, lng, lat);
    expect(x).toBeCloseTo(10);
    expect(y).toBeCloseTo(-5);
  });
});
