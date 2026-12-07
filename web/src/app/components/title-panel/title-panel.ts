import { ChangeDetectionStrategy, Component } from '@angular/core';

/** Title, what is on screen and credits (top left, the #title panel of the prototype). */
@Component({
  selector: 'app-title-panel',
  changeDetection: ChangeDetectionStrategy.OnPush,
  host: { class: 'card' },
  template: `
    <h1>Predict-to-Plan</h1>
    <p>
      Live sandbox: the ego drives itself in a synthetic city, deciding with the trained ML model and
      the A* planner of the Python server.
    </p>

    <div class="credits">
      3D models:
      <ul>
        <li>
          Ego:
          <a href="https://sketchfab.com/3d-models/2019-lamborghini-urus-430b9988ecda41a2a732e0be6b2edfbe"
            target="_blank" rel="noopener">“2019_lamborghini_urus”</a>
          by 007, CC BY 4.0
        </li>
        <li>
          Vehicles:
          <a href="https://sketchfab.com/3d-models/renault-clio-moschino-bdf95d3a877141209bd05d5a8c490472"
            target="_blank" rel="noopener">“RENAULT CLIO MOSCHINO”</a>
          by farins, Sketchfab Free Standard
        </li>
        <li>
          Pedestrians:
          <a href="https://sketchfab.com/3d-models/man-in-suit-7668c90721144544b3a929edf9eeac9c"
            target="_blank" rel="noopener">“Man In Suit”</a>
          by jetsu, CC BY 4.0
        </li>
      </ul>
    </div>
  `,
  styles: `
    :host {
      top: 16px;
      left: 16px;
      max-width: 340px;
    }
    h1 {
      margin: 0;
      font-size: 16px;
      font-weight: 650;
      letter-spacing: 0.01em;
    }
    p {
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 12px;
    }
    .credits {
      margin-top: 8px;
      padding-top: 8px;
      border-top: 1px solid var(--panel-border);
      color: var(--muted);
      font-size: 11px;
      line-height: 1.4;
    }
    .credits ul {
      margin: 2px 0 0;
      padding-left: 14px;
    }
  `,
})
export class TitlePanel {}
