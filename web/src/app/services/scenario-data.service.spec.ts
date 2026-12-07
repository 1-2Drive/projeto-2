import { TestBed } from '@angular/core/testing';

import { PlanningScene, Scenario } from '../models/scenario.model';
import { PlaybackService } from './playback.service';
import { ScenarioDataService, activeScene } from './scenario-data.service';

describe('activeScene', () => {
  const scenes = [10, 20, 30].map((step) => ({ step }) as PlanningScene);

  it('is the latest scene that has started', () => {
    expect(activeScene(scenes, 5)).toBeNull();
    expect(activeScene(scenes, 10)?.step).toBe(10);
    expect(activeScene(scenes, 29.9)?.step).toBe(20);
    expect(activeScene(scenes, 90)?.step).toBe(30);
  });
});

describe('ScenarioDataService', () => {
  it('follows the playback time to the active scene', () => {
    const data = TestBed.inject(ScenarioDataService);
    const playback = TestBed.inject(PlaybackService);
    expect(data.activeScene()).toBeNull();
    data.show({ scenes: [10, 20].map((step) => ({ step }) as PlanningScene) } as Scenario);
    playback.time.set(15);
    expect(data.activeScene()?.step).toBe(10);
    playback.time.set(25);
    expect(data.activeScene()?.step).toBe(20);
  });
});
