import { TestBed } from '@angular/core/testing';

import { CALIBRATION_DEFAULT, CALIBRATION_KEY } from '../scene/cockpit';
import { ViewStateService } from './view-state.service';

describe('ViewStateService', () => {
  afterEach(() => history.replaceState(null, '', '/'));

  it('starts with the chase camera on the city screen', () => {
    const view = TestBed.inject(ViewStateService);
    expect(view.camera()).toBe('chase');
    expect(view.screen()).toBe('city');
  });

  it('cycles the cameras in the order of the toolbar', () => {
    const view = TestBed.inject(ViewStateService);
    const seen = [view.camera()];
    for (let i = 0; i < 4; i++) {
      view.cycleCamera();
      seen.push(view.camera());
    }
    expect(seen).toEqual(['chase', 'top', 'cockpit', 'orbit', 'chase']);
  });

  it('goes in and out of the driver seat, back to the camera it came from', () => {
    const view = TestBed.inject(ViewStateService);
    view.setCamera('top');
    view.toggleCockpit();
    expect(view.camera()).toBe('cockpit');
    view.toggleCockpit();
    expect(view.camera()).toBe('top');
    view.setCamera('cockpit');
    view.setCamera('cockpit'); // staying in the seat keeps the way out
    view.toggleCockpit();
    expect(view.camera()).toBe('top');
  });

  it('saves the driver-seat calibration and resets it', () => {
    localStorage.clear();
    const view = TestBed.inject(ViewStateService);
    view.setCalibration('eyeUp', 0.7);
    expect(view.calibration().eyeUp).toBe(0.7);
    expect(JSON.parse(localStorage.getItem(CALIBRATION_KEY)!).eyeUp).toBe(0.7);
    view.resetCalibration();
    expect(view.calibration()).toEqual(CALIBRATION_DEFAULT);
    localStorage.clear();
  });

  it('reads the ?cam= and ?screen= deep links and ignores unknown values', () => {
    history.replaceState(null, '', '/?cam=top&screen=trip');
    const view = TestBed.inject(ViewStateService);
    expect(view.camera()).toBe('top');
    expect(view.screen()).toBe('trip');

    TestBed.resetTestingModule();
    history.replaceState(null, '', '/?cam=cabin&screen=oracle');
    const other = TestBed.inject(ViewStateService);
    expect(other.camera()).toBe('chase');
    expect(other.screen()).toBe('city');
  });

  it('toggles layers', () => {
    const view = TestBed.inject(ViewStateService);
    expect(view.isVisible('uncertainty')).toBe(true);
    view.toggleLayer('uncertainty');
    expect(view.isVisible('uncertainty')).toBe(false);
    view.toggleLayer('uncertainty');
    expect(view.isVisible('uncertainty')).toBe(true);
  });
});

describe('FeedbackService loading tasks', () => {
  it('shows the oldest task still running', async () => {
    const { FeedbackService } = await import('./feedback.service');
    const feedback = TestBed.inject(FeedbackService);
    const a = feedback.startLoading('models');
    const b = feedback.startLoading('city');
    expect(feedback.loading()?.label).toBe('models');
    a.progress(0.4);
    expect(feedback.loading()?.progress).toBe(0.4);
    a.done();
    expect(feedback.loading()?.label).toBe('city');
    b.done();
    b.progress(1); // after done: ignored
    expect(feedback.loading()).toBeNull();
  });
});
