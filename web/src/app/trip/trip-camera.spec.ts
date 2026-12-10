import { easeFocus, lerpCar, overviewFocus } from './trip-camera';
import { CarState, RoadNetwork } from './trip.model';

const network: RoadNetwork = {
  nodes: [],
  coast: [],
  bounds: { minX: 0, minY: 0, maxX: 40, maxY: 20 },
  edges: [{ id: 'e1', a: 'a', b: 'b', name: 'E1', kind: 'primary', length_km: 5, speed_limit_kmh: 90, path: [[10, 10], [14, 12]] }],
};

const car = (x: number, heading: number): CarState => ({ x, y: 0, edge: 'e1', heading_deg: heading, speed_kmh: 50 });

describe('trip camera', () => {
  it('frames the given edges, or the whole network, from the bounds', () => {
    expect(overviewFocus(network, ['e1'])).toMatchObject({ x: 12, y: 11 });
    const all = overviewFocus(network);
    expect([all.x, all.y]).toEqual([20, 10]);
    expect(all.radiusKm).toBeGreaterThan(20);
  });

  it('eases towards the target and zooms in log space', () => {
    const next = easeFocus({ x: 0, y: 0, radiusKm: 20 }, { x: 10, y: 0, radiusKm: 5 }, 0.2);
    expect(next.x).toBeGreaterThan(0);
    expect(next.x).toBeLessThan(10);
    expect(next.radiusKm).toBeLessThan(20);
    expect(next.radiusKm).toBeGreaterThan(5);
  });

  it('interpolates the car between polls, turning the short way', () => {
    const mid = lerpCar(car(0, 350), car(10, 10), 0.5);
    expect(mid.x).toBe(5);
    expect(((mid.heading_deg % 360) + 360) % 360).toBeCloseTo(0);
  });
});
