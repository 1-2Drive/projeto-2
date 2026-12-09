import * as THREE from 'three';

import { clamp } from './coords';

// Driver-seat camera (the cockpit view of the demo, web/public/demo/main.js): the eye sits in the
// Urus where the driver's head is, and dragging the mouse turns the head.

/**
 * Where the driver's eye is, as fractions of the ego model: forward of its centre (× length), above
 * the ground (× height) and towards the driver's side (× width). The Urus interior is a single
 * mesh, so the position is tunable (the calibration panel).
 */
export interface CockpitCalibration {
  eyeFwd: number;
  eyeUp: number;
  eyeSide: number;
}

/** The demo's defaults. */
export const CALIBRATION_DEFAULT: CockpitCalibration = { eyeFwd: -0.024, eyeUp: 0.785, eyeSide: 0.19 };

/** The sliders of the calibration panel: key, label, min, max, step (the demo's ranges). */
export const CALIBRATION_SPEC: readonly (readonly [keyof CockpitCalibration, string, number, number, number])[] = [
  ['eyeFwd', 'Eye forward', -0.25, 0.25, 0.005],
  ['eyeUp', 'Eye height', 0.45, 0.95, 0.005],
  ['eyeSide', 'Eye to the side', 0, 0.35, 0.005],
];

export const CALIBRATION_KEY = 'p2p-ui-cockpit-calibration-v1';

/** The calibration saved in this browser, over the defaults (unknown or broken values are ignored). */
export function loadCalibration(storage: Pick<Storage, 'getItem'> | null = globalThis.localStorage ?? null): CockpitCalibration {
  const out = { ...CALIBRATION_DEFAULT };
  try {
    const saved = JSON.parse(storage?.getItem(CALIBRATION_KEY) ?? '{}') as Record<string, unknown>;
    for (const [key, , min, max] of CALIBRATION_SPEC) {
      const v = saved[key];
      if (typeof v === 'number' && Number.isFinite(v)) out[key] = clamp(v, min, max);
    }
  } catch {
    // a broken entry: keep the defaults
  }
  return out;
}

export function saveCalibration(calib: CockpitCalibration, storage: Pick<Storage, 'setItem'> | null = globalThis.localStorage ?? null): void {
  try {
    storage?.setItem(CALIBRATION_KEY, JSON.stringify(calib));
  } catch {
    // storage full or blocked: the calibration lasts until the page is closed
  }
}

/** Size of the ego model and the side the driver sits on (-1 left, +1 right, in the vehicle frame). */
export interface Cabin {
  length: number;
  width: number;
  height: number;
  side: number;
}

/** The Urus before it loads: the demo's placeholder size, left-hand drive. */
export const CABIN_DEFAULT: Cabin = { length: 5.11, width: 2.0, height: 1.65, side: -1 };

/** Head angles: the pitch the view starts at, and how far the head turns (radians). */
export const HEAD_PITCH = -0.1;
const YAW_LIMIT = 1.75;
const PITCH_MIN = -0.6;
const PITCH_MAX = 0.45;
/** Radians per pixel of mouse drag. */
const DRAG_GAIN = 0.0035;

export interface Head {
  yaw: number;
  pitch: number;
}

/** The head after a drag of (dx, dy) pixels: dragging right looks right, dragging up looks up. */
export function turnHead(head: Head, dx: number, dy: number): Head {
  return {
    yaw: clamp(head.yaw - dx * DRAG_GAIN, -YAW_LIMIT, YAW_LIMIT),
    pitch: clamp(head.pitch - dy * DRAG_GAIN, PITCH_MIN, PITCH_MAX),
  };
}

/** The eye in the vehicle frame (x forward, y up, z right). */
export function eyeInVehicle(calib: CockpitCalibration, cabin: Cabin, out = new THREE.Vector3()): THREE.Vector3 {
  return out.set(calib.eyeFwd * cabin.length, calib.eyeUp * cabin.height, cabin.side * calib.eyeSide * cabin.width);
}

/** The head's rotation in the vehicle frame: yaw 0 looks along +x (the camera looks along its -z). */
export function headQuaternion(head: Head, out = new THREE.Quaternion()): THREE.Quaternion {
  return out.setFromEuler(new THREE.Euler(head.pitch, head.yaw - Math.PI / 2, 0, 'YXZ'));
}
