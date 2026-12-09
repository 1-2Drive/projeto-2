import {
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  ElementRef,
  afterNextRender,
  effect,
  inject,
  signal,
  viewChild,
} from '@angular/core';

import { AgentsLayer } from '../../scene/agents-layer';
import { MapLayer } from '../../scene/map-layer';
import { PlanningLayer } from '../../scene/planning-layer';
import { UncertaintyLayer } from '../../scene/uncertainty-layer';
import { SceneRenderer } from '../../scene/scene-renderer';
import { VehicleFactory } from '../../scene/vehicle-factory';
import { FeedbackService } from '../../services/feedback.service';
import { PlaybackService } from '../../services/playback.service';
import { ScenarioDataService } from '../../services/scenario-data.service';
import { ViewStateService } from '../../services/view-state.service';

/** Full-screen canvas that hosts the Three.js scene. */
@Component({
  selector: 'app-viewer',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `<canvas #canvas aria-label="3D scene"></canvas>`,
  styles: `
    :host {
      position: fixed;
      inset: 0;
    }
    canvas {
      width: 100%;
      height: 100%;
      display: block;
      touch-action: none;
    }
  `,
})
export class Viewer {
  readonly canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');

  private readonly view = inject(ViewStateService);
  private readonly feedback = inject(FeedbackService);
  private readonly data = inject(ScenarioDataService);
  private readonly playback = inject(PlaybackService);
  /** The scene, once the canvas exists and WebGL is available. */
  readonly sceneRenderer = signal<SceneRenderer | null>(null);
  private mapLayer: MapLayer | null = null;
  private agentsLayer: AgentsLayer | null = null;

  constructor() {
    const destroyRef = inject(DestroyRef);

    afterNextRender(() => {
      const canvas = this.canvas().nativeElement;
      let renderer: SceneRenderer;
      try {
        renderer = new SceneRenderer(canvas);
      } catch (err) {
        console.error(err);
        this.feedback.toast('WebGL is not available in this browser · the 3D view is off', 8000);
        return;
      }
      const resize = new ResizeObserver(() => renderer.setSize(canvas.clientWidth, canvas.clientHeight));
      resize.observe(canvas);
      renderer.setSize(canvas.clientWidth, canvas.clientHeight);

      const mapLayer = new MapLayer(renderer);
      const factory = new VehicleFactory();
      const agentsLayer = new AgentsLayer(renderer, factory);
      const planningLayer = new PlanningLayer(renderer, factory);
      planningLayer.roadHeight = (x, y) => mapLayer.heightAt(x, y);
      const uncertaintyLayer = new UncertaintyLayer(renderer);
      uncertaintyLayer.roadHeight = (x, y) => mapLayer.heightAt(x, y);
      factory.onChange = () => {
        // swap the placeholders for the models
        agentsLayer.rebuild();
        planningLayer.refreshGhost();
        if (factory.egoCabin) renderer.cabin = factory.egoCabin;
      };
      this.mapLayer = mapLayer;
      this.agentsLayer = agentsLayer;
      renderer.addFrameHook((dt) => {
        const t = this.playback.time();
        mapLayer.update(t);
        agentsLayer.update(t, dt);
        // The latest decision, faded while the IDM drives (the ego is not following it).
        const scene = this.data.activeScene();
        const faded = !this.data.planFollowed();
        planningLayer.hideGhostModel = renderer.currentCamera === 'cockpit';
        planningLayer.update(this.data.scenario(), scene, this.view.layers(), t, faded);
        uncertaintyLayer.update(scene, this.view.layers(), faded);
      });
      this.loadModels(factory);
      renderer.start();
      this.sceneRenderer.set(renderer);
      // Handle for debugging from the browser console, like window.p2pDemo in the prototype.
      (window as unknown as { p2pUi: unknown }).p2pUi = { renderer, mapLayer, agentsLayer, planningLayer, uncertaintyLayer, factory };

      destroyRef.onDestroy(() => {
        resize.disconnect();
        mapLayer.dispose();
        agentsLayer.dispose();
        planningLayer.dispose();
        uncertaintyLayer.dispose();
        renderer.dispose();
      });
    });

    // The city first: the orbit camera starts differently among buildings (the map's occluders),
    // so the camera effect must run after it (the effects run in the order they are created).
    effect(() => {
      const scenario = this.data.scenario();
      if (!this.sceneRenderer()) return;
      this.mapLayer?.setScenario(scenario);
      this.agentsLayer?.setScenario(scenario);
    });

    effect(() => {
      const camera = this.view.camera();
      this.sceneRenderer()?.setCamera(camera);
    });

    effect(() => {
      const calibration = this.view.calibration();
      const renderer = this.sceneRenderer();
      if (renderer) renderer.calibration = calibration;
    });
  }

  /** Loads the vehicle and pedestrian models, with the progress on the loading screen. */
  private loadModels(factory: VehicleFactory): void {
    const task = this.feedback.startLoading('Loading 3D models…');
    const failed: string[] = [];
    factory
      .load(
        (p) => task.progress(p),
        (what) => failed.push(what),
      )
      .then(() => {
        task.done();
        if (failed.length) this.feedback.toast(`Could not load the ${failed.join(', ')} model · using placeholders`, 6000);
      });
  }
}
