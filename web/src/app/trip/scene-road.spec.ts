import { STEP_M, curvatureAt, fromRaw, samplePath, toRaw } from './scene-road';
import { StreetPath } from './trip.model';

/** A straight freeway turning 100° at a single vertex, as where the server stitches two freeways together. */
function cornerPath(): StreetPath {
  const pts: [number, number][] = [];
  for (let i = 0; i <= 100; i++) pts.push([i * 0.01, 0]);
  const t = (100 * Math.PI) / 180;
  for (let i = 1; i <= 100; i++) pts.push([1 + i * 0.01 * Math.cos(t), i * 0.01 * Math.sin(t)]);
  const cum = pts.map((_, i) => i * 10);
  return { points: pts, cum_m: cum, length_m: cum[cum.length - 1], streets: [{ from_m: 0, name: 'Ventura Freeway', ref: 'US 101' }] } as StreetPath;
}

describe('samplePath', () => {
  it('rounds a sharp interchange corner into a drivable curve', () => {
    const P = samplePath(cornerPath());
    let minR = Infinity;
    for (let s = 20; s < P.length - 20; s += STEP_M) minR = Math.min(minR, 1 / Math.max(Math.abs(curvatureAt(P, s)), 1e-9));
    expect(minR).toBeGreaterThan(90);
  });

  it('maps server distances to the shorter rounded path and back, monotonically', () => {
    const P = samplePath(cornerPath());
    expect(P.length).toBeLessThan(2000);
    let prev = -1;
    for (let raw = 0; raw <= 2000; raw += 25) {
      const s = fromRaw(P, raw);
      expect(s).toBeGreaterThanOrEqual(prev);
      expect(Math.abs(toRaw(P, s) - raw)).toBeLessThan(1);
      prev = s;
    }
    expect(fromRaw(P, 2000)).toBeCloseTo(P.length, 0);
  });
});
