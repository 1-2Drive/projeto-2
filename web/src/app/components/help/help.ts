import { ChangeDetectionStrategy, Component } from '@angular/core';

/** Keyboard shortcuts (bottom left, the #help panel of the prototype). */
@Component({
  selector: 'app-help',
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: { class: 'card', role: 'note', 'aria-label': 'Keyboard shortcuts' },
  template: `
    <kbd>Space</kbd> play / pause · <kbd>C</kbd> cycle cameras · <kbd>E</kbd> driver seat<br />
    <kbd>1</kbd> ML · <kbd>2</kbd> CV prediction for the planner<br />
    Orbit camera: drag to rotate, scroll to zoom<br />
    Driver seat: drag to look around
  `,
  styles: `
    :host {
      bottom: 16px;
      left: 16px;
      font-size: 12px;
      color: var(--muted);
      line-height: 1.9;
    }
  `,
})
export class Help {}
