import * as THREE from 'three';

import { TrafficLight } from '../models/scenario.model';

// What the map layer needs from a built map: the sandbox city (sandbox/city3d/city-map-3d.ts)
// returns one, and the traffic lights are lit from the states recorded at every step.

export interface SignalHead {
  laneId: number;
  lamps: Record<'red' | 'yellow' | 'green', THREE.MeshStandardMaterial>;
}

export interface BuiltMap {
  group: THREE.Group;
  /** Lowest road height, for the ground plane. */
  minZ: number;
  heads: SignalHead[];
  /** Road height under (x, y), or null away from the roads. */
  heightAt(x: number, y: number): number | null;
  /** Boxes the orbit camera must not look through (the city's buildings). */
  occluders?: THREE.Box3[];
  /** Materials and geometries created for this map (the shared road materials are not included). */
  dispose(): void;
}

/** Signal state (Waymo names) -> lamp, and whether it flashes. */
export function lampFor(state: string): { lamp: 'red' | 'yellow' | 'green' | null; flashing: boolean } {
  const flashing = state.startsWith('FLASHING');
  if (state.endsWith('STOP')) return { lamp: 'red', flashing };
  if (state.endsWith('CAUTION')) return { lamp: 'yellow', flashing };
  if (state.endsWith('GO')) return { lamp: 'green', flashing };
  return { lamp: null, flashing: false };
}

/** Lights the lamps for the signal states of one step; FLASHING states blink at 1 Hz. */
export function updateSignals(heads: SignalHead[], states: TrafficLight[], t: number): void {
  const byLane = new Map(states.map((s) => [s.laneId, s.state]));
  const blinkOn = Math.floor(t / 5) % 2 === 0; // t in steps: 5 steps on, 5 off
  for (const head of heads) {
    const { lamp, flashing } = lampFor(byLane.get(head.laneId) ?? 'UNKNOWN');
    for (const k of ['red', 'yellow', 'green'] as const) {
      head.lamps[k].emissiveIntensity = k === lamp && (!flashing || blinkOn) ? 3 : 0.05;
    }
  }
}
