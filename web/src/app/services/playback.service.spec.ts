import { TestBed } from '@angular/core/testing';

import { PlaybackService } from './playback.service';

describe('PlaybackService', () => {
  it('plays, pauses and gives the time in seconds (10 Hz)', () => {
    const playback = TestBed.inject(PlaybackService);
    expect(playback.playing()).toBe(false);
    playback.toggle();
    expect(playback.playing()).toBe(true);
    playback.pause();
    expect(playback.playing()).toBe(false);
    playback.time.set(25);
    expect(playback.seconds()).toBeCloseTo(2.5);
  });

  it('cycles the speeds 0.25x .. 4x', () => {
    const playback = TestBed.inject(PlaybackService);
    const seen = [];
    for (let i = 0; i < 5; i++) {
      playback.cycleSpeed();
      seen.push(playback.speed());
    }
    expect(seen).toEqual([2, 4, 0.25, 0.5, 1]);
  });
});
