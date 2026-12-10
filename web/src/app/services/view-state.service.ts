import { Injectable, computed, signal } from '@angular/core';

import { CAMERAS, CameraMode, LAYERS, Layer, SCREENS, Screen } from '../models/view.model';

/** Reads ?cam= and ?screen= deep links, as the prototype does with ?cam=. */
function fromUrl<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  const value = typeof location === 'undefined' ? null : new URLSearchParams(location.search).get(key);
  return allowed.includes(value as T) ? (value as T) : fallback;
}

/** What the user is looking at: the screen (city sandbox or trip planner), the camera and the visible layers. */
@Injectable({ providedIn: 'root' })
export class ViewStateService {
  readonly screen = signal<Screen>(fromUrl('screen', SCREENS, 'city'));
  readonly camera = signal<CameraMode>(fromUrl('cam', CAMERAS, 'chase'));
  readonly layers = signal<ReadonlySet<Layer>>(new Set(LAYERS));

  readonly cameraIndex = computed(() => CAMERAS.indexOf(this.camera()));

  setScreen(screen: Screen): void {
    this.screen.set(screen);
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
