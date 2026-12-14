import { mapToCity, pointAtFraction, routePolyline } from './trip-drive';
import { RoadNetwork } from './trip.model';

const edge = (id: string, path: [number, number][]) => ({ id, a: '', b: '', name: id, kind: 'primary' as const, length_km: 1, speed_limit_kmh: 90, path });
const network: RoadNetwork = {
  nodes: [],
  coast: [],
  bounds: { minX: 0, minY: 0, maxX: 10, maxY: 10 },
  edges: [edge('e1', [[0, 0], [4, 0]]), edge('e2', [[8, 0], [4, 0]])],
};

describe('trip drive', () => {
  it('joins the edges end to start, flipping those stored backwards', () => {
    expect(routePolyline(network, ['e1', 'e2'])).toEqual([[0, 0], [4, 0], [4, 0], [8, 0]]);
  });

  it('finds the point at a fraction of the route length', () => {
    expect(pointAtFraction([[0, 0], [4, 0], [4, 4]], 0.5)).toEqual([4, 0]);
    expect(pointAtFraction([[0, 0], [4, 0], [4, 4]], 1)).toEqual([4, 4]);
  });

  it('maps the plane into the city with one scale', () => {
    const to = { minX: 0, maxX: 200, minY: 0, maxY: 100 };
    expect(mapToCity([5, 5], network.bounds, to)).toEqual([100, 50]);
    expect(mapToCity([10, 5], network.bounds, to)[0]).toBeCloseTo(150);
  });
});
