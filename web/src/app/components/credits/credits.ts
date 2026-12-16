import { ChangeDetectionStrategy, Component, signal } from '@angular/core';

/** Tiny "Credits" link that opens a dialog with the licences of the 3D models. */
@Component({
  selector: 'app-credits',
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: { '(window:keydown.escape)': 'open.set(false)' },
  template: `
    <button type="button" class="link" (click)="open.set(true)">Credits</button>
    @if (open()) {
      <div class="backdrop" (click)="open.set(false)">
        <div class="dialog" role="dialog" aria-modal="true" aria-label="Credits" (click)="$event.stopPropagation()">
          <h2>Credits</h2>
          <p>3D models:</p>
          <ul>
            <li>
              Ego:
              <a href="https://sketchfab.com/3d-models/2019-lamborghini-urus-430b9988ecda41a2a732e0be6b2edfbe" target="_blank" rel="noopener">“2019_lamborghini_urus”</a>
              by 007, CC BY 4.0
            </li>
            <li>
              Vehicles:
              <a href="https://sketchfab.com/3d-models/renault-clio-moschino-bdf95d3a877141209bd05d5a8c490472" target="_blank" rel="noopener">“RENAULT CLIO MOSCHINO”</a>
              by farins, Sketchfab Free Standard
            </li>
            <li>
              Pedestrians:
              <a href="https://sketchfab.com/3d-models/man-in-suit-7668c90721144544b3a929edf9eeac9c" target="_blank" rel="noopener">“Man In Suit”</a>
              by jetsu, CC BY 4.0
            </li>
          </ul>
          <button type="button" (click)="open.set(false)">Close</button>
        </div>
      </div>
    }
  `,
  styles: `
    :host {
      position: fixed;
      left: 12px;
      bottom: 10px;
      z-index: 60;
    }
    .link {
      background: none;
      padding: 2px 6px;
      font-size: 11px;
      color: var(--muted);
      text-decoration: underline;
      opacity: 0.7;
    }
    .link:hover {
      background: none;
      opacity: 1;
    }
    .backdrop {
      position: fixed;
      inset: 0;
      display: grid;
      place-items: center;
      background: rgba(0, 0, 0, 0.5);
    }
    .dialog {
      max-width: min(420px, calc(100vw - 32px));
      background: #121820;
      border: 1px solid var(--panel-border);
      border-radius: var(--radius);
      padding: 16px 18px;
      font-size: 13px;
      line-height: 1.5;
    }
    h2 {
      margin: 0 0 6px;
      font-size: 16px;
    }
    p {
      margin: 0;
      color: var(--muted);
    }
    ul {
      padding-left: 18px;
      margin: 4px 0 12px;
    }
    a {
      color: var(--accent);
    }
  `,
})
export class Credits {
  protected readonly open = signal(false);
}
