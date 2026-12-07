import { TestBed } from '@angular/core/testing';

import { ViewStateService } from './view-state.service';

describe('ViewStateService', () => {
  afterEach(() => history.replaceState(null, '', '/'));

  it('starts with the chase camera and the ML mode', () => {
    const view = TestBed.inject(ViewStateService);
    expect(view.camera()).toBe('chase');
    expect(view.mode()).toBe('ml');
  });

  it('cycles the cameras in the order of the toolbar', () => {
    const view = TestBed.inject(ViewStateService);
    const seen = [view.camera()];
    for (let i = 0; i < 3; i++) {
      view.cycleCamera();
      seen.push(view.camera());
    }
    expect(seen).toEqual(['chase', 'top', 'orbit', 'chase']);
  });

  it('reads the ?cam= and ?mode= deep links and ignores unknown values', () => {
    history.replaceState(null, '', '/?cam=top&mode=cv');
    const view = TestBed.inject(ViewStateService);
    expect(view.camera()).toBe('top');
    expect(view.mode()).toBe('cv');

    TestBed.resetTestingModule();
    history.replaceState(null, '', '/?cam=cockpit&mode=oracle');
    const other = TestBed.inject(ViewStateService);
    expect(other.camera()).toBe('chase');
    expect(other.mode()).toBe('ml');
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
