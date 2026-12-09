import { TestBed } from '@angular/core/testing';

import { App } from './app';
import { SandboxService } from './sandbox/sandbox.service';
import { FeedbackService } from './services/feedback.service';
import { PlaybackService } from './services/playback.service';
import { ScenarioDataService } from './services/scenario-data.service';
import { ViewStateService } from './services/view-state.service';

describe('App', () => {
  beforeEach(async () => {
    // The decision server never answers: these tests are about the layout and the controls.
    vi.spyOn(globalThis, 'fetch').mockReturnValue(new Promise<Response>(() => undefined));
    await TestBed.configureTestingModule({ imports: [App] }).compileComponents();
  });

  afterEach(() => {
    TestBed.inject(SandboxService).stop();
    vi.restoreAllMocks();
  });

  it('starts the live sandbox', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    expect(TestBed.inject(SandboxService).active()).toBe(true);
    expect(TestBed.inject(ScenarioDataService).scenario()?.id).toBe('live-sandbox');
    expect(TestBed.inject(PlaybackService).playing()).toBe(true);
  });

  it('lays out the canvas and the panels of the prototype', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const el: HTMLElement = fixture.nativeElement;
    expect(el.querySelector('app-viewer canvas')).toBeTruthy();
    expect(el.querySelector('app-title-panel h1')?.textContent).toContain('Predict-to-Plan');
    for (const panel of ['app-hud', 'app-planning-panel', 'app-sync-charts']) {
      expect(el.querySelector(`.right-col ${panel}`)).toBeTruthy();
    }
    expect(el.querySelector('app-help')).toBeTruthy();
    expect(el.querySelector('.bottom-bar app-toolbar')).toBeTruthy();
  });

  it('has the camera and mode buttons, with the active ones pressed, and a play / pause button', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const buttons = Array.from(fixture.nativeElement.querySelectorAll('app-toolbar button')) as HTMLButtonElement[];
    const labels = buttons.map((b) => b.textContent?.trim());
    expect(labels).toEqual(['Orbit', 'Chase', 'Top', 'Driver seat', 'ML', 'CV', 'Pause', '1×']);
    const pressed = buttons.filter((b) => b.getAttribute('aria-pressed') === 'true').map((b) => b.textContent?.trim());
    expect(pressed).toEqual(['Chase', 'ML']);
    // The label says what it does; aria-pressed as well would read "Pause, pressed".
    expect(buttons[6].hasAttribute('aria-pressed')).toBe(false);
    expect(buttons[6].classList).toContain('on');

    buttons[2].click(); // Top
    buttons[5].click(); // CV
    await fixture.whenStable();
    const view = TestBed.inject(ViewStateService);
    expect(view.camera()).toBe('top');
    expect(view.mode()).toBe('cv');
    expect(buttons[2].getAttribute('aria-pressed')).toBe('true');
  });

  it('cycles the cameras with the C key, but not while typing in a field', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const view = TestBed.inject(ViewStateService);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'c' }));
    expect(view.camera()).toBe('top');
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'C' }));
    expect(view.camera()).toBe('cockpit');

    const input = document.createElement('input');
    document.body.appendChild(input);
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'c', bubbles: true }));
    expect(view.camera()).toBe('cockpit');
    input.remove();
  });

  it('goes in and out of the driver seat with the E key, with its calibration panel', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const view = TestBed.inject(ViewStateService);
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('app-cockpit-panel')).toBeNull();
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'e' }));
    expect(view.camera()).toBe('cockpit');
    await fixture.whenStable();
    expect(el.querySelectorAll('app-cockpit-panel input[type=range]')).toHaveLength(3);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'E' }));
    expect(view.camera()).toBe('chase');
  });

  it('pauses, plays and picks the prediction from the keyboard', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const playback = TestBed.inject(PlaybackService);
    const view = TestBed.inject(ViewStateService);
    const press = (key: string) => window.dispatchEvent(new KeyboardEvent('keydown', { key }));
    press(' ');
    expect(playback.playing()).toBe(false);
    press(' ');
    expect(playback.playing()).toBe(true);
    press('2');
    expect(view.mode()).toBe('cv');
    press('1');
    expect(view.mode()).toBe('ml');
    press('3'); // not a mode
    expect(view.mode()).toBe('ml');
  });

  it('keeps working without WebGL: the 3D view is off and a toast says so', async () => {
    const fixture = TestBed.createComponent(App); // jsdom has no WebGL
    await fixture.whenStable();
    expect(TestBed.inject(FeedbackService).toastText()).toContain('WebGL');
  });

  it('shows the toast and the loading screen', async () => {
    const fixture = TestBed.createComponent(App);
    const feedback = TestBed.inject(FeedbackService);
    feedback.toast('Hello');
    const models = feedback.startLoading('Loading models…');
    models.progress(0.5);
    const other = feedback.startLoading('Loading something else…');
    other.done(); // a quicker task finishing does not hide the one still running
    await fixture.whenStable();
    const el: HTMLElement = fixture.nativeElement;
    expect(el.querySelector('.toast')?.classList).toContain('show');
    expect(el.querySelector('.loading')?.textContent).toContain('50%');
  });
});
