import { signal } from '@angular/core';
import { TestBed } from '@angular/core/testing';

import { PlanningScene, Scenario, Track, TrackState } from '../../models/scenario.model';
import { PlaybackService } from '../../services/playback.service';
import { ScenarioDataService } from '../../services/scenario-data.service';
import { egoSpeedSeries, linePath, linearScale, nearestDistanceSeries, niceMax, planSpeedSeries } from './chart-data';
import { SyncCharts } from './sync-charts';

const st = (x: number, y = 0): TrackState => ({ x, y, z: 0, heading: 0, length: 4.5, width: 1.9, height: 1.6 });
const track = (id: number, isSdc: boolean, states: (TrackState | undefined)[]): Track => {
  const valid = states.map((s, i) => (s ? i : -1)).filter((i) => i >= 0);
  return { id, type: 'VEHICLE', isSdc, states, firstStep: valid[0], lastStep: valid[valid.length - 1] };
};
const scene: PlanningScene = {
  step: 10,
  egoPath: [],
  predictions: new Map(),
  uncertainty: new Map(),
  plans: new Map([['ml', [0, 1, 2].map((k) => ({ k, s: k, d: 0, v: 8 + k, a: 0, x: k, y: 0 }))]]),
  summary: new Map(),
};
// Ego at 10 m/s along x; another car parked at x = 30, seen only for the first 3 steps.
const scenario = {
  id: 's',
  numSteps: 41,
  tracks: [
    track(1, true, Array.from({ length: 41 }, (_, i) => st(i))),
    track(2, false, Array.from({ length: 41 }, (_, i) => (i < 3 ? st(30, 0) : undefined))),
  ],
  lights: [],
  scenes: [scene],
} as unknown as Scenario;
scenario.sdc = scenario.tracks[0];

describe('chart data', () => {
  it('gives the ego speed, the nearest distance and the planned speeds against scenario time', () => {
    const speed = egoSpeedSeries(scenario);
    expect(speed).toHaveLength(41);
    expect(speed[5].y).toBeCloseTo(10);
    expect(nearestDistanceSeries(scenario)).toEqual([{ x: 0, y: 30 }, { x: 1, y: 29 }, { x: 2, y: 28 }]);
    expect(planSpeedSeries(scene).get('ml')).toEqual([{ x: 10, y: 8 }, { x: 11, y: 9 }, { x: 12, y: 10 }]);
  });

  it('scales and draws', () => {
    const x = linearScale(0, 90, 30, 266);
    expect(x(45)).toBe(148);
    expect(linePath([{ x: 0, y: 0 }, { x: 90, y: 1 }], x, linearScale(0, 1, 58, 6))).toBe('M30.0,58.0L266.0,6.0');
    expect(niceMax([3.2])).toBe(5);
    expect(niceMax([12])).toBe(20);
    expect(niceMax([0.4], 5)).toBe(5);
  });
});

describe('SyncCharts', () => {
  async function setup() {
    const data = {
      scenario: signal<Scenario | null>(scenario),
      activeScene: signal<PlanningScene | null>(scene),
      planFollowed: signal(true),
      revision: signal(0),
    };
    await TestBed.configureTestingModule({
      imports: [SyncCharts],
      providers: [{ provide: ScenarioDataService, useValue: data }],
    }).compileComponents();
    const playback = TestBed.inject(PlaybackService);
    const fixture = TestBed.createComponent(SyncCharts);
    await fixture.whenStable();
    return { fixture, playback, el: fixture.nativeElement as HTMLElement };
  }

  it('draws the three charts with a cursor that follows the clock', async () => {
    const { fixture, playback, el } = await setup();
    const titles = [...el.querySelectorAll('figcaption')].map((f) => f.firstChild?.textContent?.trim()); // text before the unit
    expect(titles).toEqual(['Ego speed', 'Planned speed v(t), current plan', 'Distance to the nearest agent']);
    expect(el.querySelectorAll('svg')[2].querySelector('.ref')).toBeTruthy(); // the 3.5 m line
    playback.time.set(20);
    await fixture.whenStable();
    const cursors = el.querySelectorAll('.cursor');
    expect(cursors).toHaveLength(3); // t = 2.0 s is inside the plan chart (1.0 to 4.0 s) too
    expect(Number(cursors[0].getAttribute('x1'))).toBeCloseTo(30 + (20 / 40) * 236);
    playback.time.set(5);
    await fixture.whenStable();
    expect(el.querySelectorAll('.cursor')).toHaveLength(2); // before the scene: no cursor on the plan chart
  });
});
