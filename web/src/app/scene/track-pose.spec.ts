import { Track, TrackState } from '../models/scenario.model';
import { curvatureAt, poseAt, speedAt } from './track-pose';

const state = (x: number, y: number, heading = 0): TrackState => ({ x, y, z: 0, heading, length: 4.5, width: 1.9, height: 1.6 });

function track(states: (TrackState | undefined)[]): Track {
  const valid = states.map((s, i) => (s ? i : -1)).filter((i) => i >= 0);
  return { id: 1, type: 'VEHICLE', isSdc: false, states, firstStep: valid[0], lastStep: valid[valid.length - 1] };
}

describe('poseAt', () => {
  const t = track([state(0, 0, 0), state(1, 0, 0.2), state(3, 0, 0.4)]);

  it('returns the recorded state at a whole step', () => {
    expect(poseAt(t, 1)).toMatchObject({ x: 1, y: 0, heading: 0.2 });
  });

  it('interpolates position and heading between steps', () => {
    const p = poseAt(t, 1.5)!;
    expect(p.x).toBeCloseTo(2);
    expect(p.heading).toBeCloseTo(0.3);
  });

  it('turns the heading the short way round', () => {
    const wrap = track([state(0, 0, Math.PI - 0.1), state(1, 0, -Math.PI + 0.1)]);
    expect(Math.abs(poseAt(wrap, 0.5)!.heading)).toBeCloseTo(Math.PI);
  });

  it('is null outside the observed steps and across a gap', () => {
    expect(poseAt(t, -0.5)).toBeNull();
    expect(poseAt(t, 2.5)).toBeNull();
    const gap = track([state(0, 0), undefined, state(2, 0)]);
    expect(poseAt(gap, 0.5)).toBeNull();
    expect(poseAt(gap, 2)).toMatchObject({ x: 2 });
  });

  it('gives the speed in m/s from the 10 Hz positions', () => {
    expect(speedAt(t, 0.5)).toBeCloseTo(10); // 1 m in 0.1 s
    expect(speedAt(t, 1.2)).toBeCloseTo(20);
    expect(speedAt(t, 2)).toBeCloseTo(20); // last step: uses the previous interval
    expect(poseAt(t, 0.5)!.speed).toBeCloseTo(10);
  });
});

describe('curvatureAt', () => {
  const arc = (radius: number, n = 21) =>
    track(Array.from({ length: n }, (_, i) => {
      const a = i * 0.05; // 0.05 rad per step, counter-clockwise
      return state(radius * Math.sin(a), radius * (1 - Math.cos(a)), a);
    }));

  it('is 1 / radius on a left-hand arc, and negative turning right', () => {
    expect(curvatureAt(arc(20), 10)).toBeCloseTo(1 / 20, 3);
    const right = arc(20);
    right.states = right.states.map((s) => s && { ...s, y: -s.y, heading: -s.heading });
    expect(curvatureAt(right, 10)).toBeCloseTo(-1 / 20, 3);
  });

  it('is 0 on a straight line and for a parked car with a noisy heading', () => {
    expect(curvatureAt(track([0, 1, 2, 3, 4].map((x) => state(x, 0, 0))), 2)).toBe(0);
    const parked = track([0.1, -0.2, 0.3, -0.1].map((h) => state(0, 0, h)));
    expect(curvatureAt(parked, 1)).toBe(0);
  });
});
