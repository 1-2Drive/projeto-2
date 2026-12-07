import { Injectable, computed, signal } from '@angular/core';

import { CAMERAS, CameraMode, LAYERS, Layer, PLAN_MODES, PlanModeId } from '../models/view.model';

/** Reads ?cam= and ?mode= deep links, as the prototype does with ?cam=. */
function fromUrl<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  const value = typeof location === 'undefined' ? null : new URLSearchParams(location.search).get(key);
  return allowed.includes(value as T) ? (value as T) : fallback;
}

/** What the user is looking at: the prediction the planner uses, the camera and the visible layers. */
@Injectable({ providedIn: 'root' })
export class ViewStateService {
  readonly mode = signal<PlanModeId>(fromUrl<PlanModeId>('mode', PLAN_MODES, 'ml'));
  readonly camera = signal<CameraMode>(fromUrl('cam', CAMERAS, 'chase'));
  readonly layers = signal<ReadonlySet<Layer>>(new Set(LAYERS));

  readonly cameraIndex = computed(() => CAMERAS.indexOf(this.camera()));

  setMode(mode: PlanModeId): void {
    this.mode.set(mode);
  }

  setCamera(camera: CameraMode): void {
    this.camera.set(camera);
  }

  /** Next camera in the order of the toolbar (C key in the prototype). */
  cycleCamera(): void {
    this.camera.set(CAMERAS[(this.cameraIndex() + 1) % CAMERAS.length]);
  }

  isVisible(layer: Layer): boolean {
    return this.layers().has(layer);
  }

  toggleLayer(layer: Layer): void {
    const next = new Set(this.layers());
    if (next.has(layer)) {
      next.delete(layer);
    } else {
      next.add(layer);
    }
    this.layers.set(next);
  }
}
