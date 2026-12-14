import { HISTORY, Histories, Pose, planSpeed, speedToHold } from './scene-waymo';

const at = (x: number): Pose => [x, 0, 10, 0, 0];

describe('scene-waymo', () => {
  it('pads a newly seen car with nulls and drops cars no longer seen', () => {
    const h = new Histories();
    for (let i = 0; i < HISTORY; i++) h.push(at(i), new Map(i >= 8 ? [[7, at(i + 20)]] : []));
    expect(h.ready()).toBe(true);
    const [car] = h.agents();
    expect(car.history.length).toBe(HISTORY);
    expect(car.history.filter((p) => p !== null).length).toBe(3);
    h.push(at(11), new Map());
    expect(h.agents()).toEqual([]);
  });

  it('holds the measured speed and makes up the gap to the replay', () => {
    expect(speedToHold(20, 28, 100, 100)).toBe(20);
    expect(speedToHold(20, 28, 140, 100)).toBeGreaterThan(20);
    expect(speedToHold(20, 28, 60, 100)).toBeLessThan(20);
    expect(speedToHold(2, 28, 0, 100)).toBe(0.5);
  });

  it('interpolates the plan at 10 Hz and keeps its last speed past the end', () => {
    const plan = [0, 1, 2].map((k) => ({ k, s: 0, v: 10 - k, a: -10 }));
    expect(planSpeed(plan, 0.05)).toBeCloseTo(9.5);
    expect(planSpeed(plan, 5)).toBe(8);
    expect(planSpeed([], 0)).toBeNull();
  });
});
