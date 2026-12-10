import { TripClock } from './scene-motion';

describe('TripClock', () => {
  it('moves forward smoothly at a 5x replay, at the speed the server reports', () => {
    const clock = new TripClock(5, 1000);
    const dt = 1 / 60;
    let wall = 0;
    let t = 0;
    let at = 1000;
    let nextPoll = 0;
    let prevS = -Infinity;
    let prevV = 0;
    let maxJerk = 0;
    const speeds: number[] = [];
    for (let f = 0; f < 60 * 40; f++) {
      wall += dt;
      if (wall >= nextPoll) {
        // Speed alternates between 20 and 25 m/s of trip time; polls arrive with some jitter.
        at += 5 * (Math.floor(t / 20) % 2 ? 25 : 20);
        t += 5;
        clock.push(t, at, wall);
        nextPoll = wall + 1 + ((f * 7919) % 13) / 100 - 0.06;
      }
      clock.update(dt);
      expect(clock.s).toBeGreaterThanOrEqual(prevS);
      if (f > 60 * 5) {
        maxJerk = Math.max(maxJerk, Math.abs(clock.v - prevV));
        speeds.push(clock.v);
      }
      prevS = clock.s;
      prevV = clock.v;
    }
    const mean = speeds.reduce((a, b) => a + b, 0) / speeds.length;
    expect(mean).toBeGreaterThan(100);
    expect(mean).toBeLessThan(125);
    // No sudden speed steps between frames (m/s per frame at 60 fps).
    expect(maxJerk).toBeLessThan(1.5);
    expect(clock.rate).toBeGreaterThan(4.5);
    expect(clock.rate).toBeLessThan(5.5);
  });

  it('jumps to a far-away position (a new route) instead of driving there', () => {
    const clock = new TripClock(5, 1000);
    clock.push(0, 0, 0);
    clock.update(0.1);
    clock.push(5, 5000, 1);
    clock.update(0.1);
    expect(clock.s).toBe(5000);
  });
});
