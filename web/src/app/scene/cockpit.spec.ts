import * as THREE from 'three';

import { CALIBRATION_DEFAULT, CALIBRATION_KEY, HEAD_PITCH, eyeInVehicle, headQuaternion, loadCalibration, turnHead } from './cockpit';

const storage = (value: string | null) => ({ getItem: (key: string) => (key === CALIBRATION_KEY ? value : null) });

describe('cockpit', () => {
  it('loads the saved calibration over the defaults, clamped, and ignores broken entries', () => {
    expect(loadCalibration(storage(null))).toEqual(CALIBRATION_DEFAULT);
    expect(loadCalibration(storage('{"eyeUp": 0.6, "eyeSide": 9, "eyeFwd": "x", "scrWidth": 0.3}'))).toEqual({ ...CALIBRATION_DEFAULT, eyeUp: 0.6, eyeSide: 0.35 });
    expect(loadCalibration(storage('{not json'))).toEqual(CALIBRATION_DEFAULT);
    expect(loadCalibration(null)).toEqual(CALIBRATION_DEFAULT);
  });

  it('puts the eye on the driver side, scaled to the car', () => {
    const cabin = { length: 5, width: 2, height: 1.6, side: -1 };
    const eye = eyeInVehicle({ eyeFwd: 0.1, eyeUp: 0.75, eyeSide: 0.2 }, cabin);
    expect(eye.x).toBeCloseTo(0.5);
    expect(eye.y).toBeCloseTo(1.2);
    expect(eye.z).toBeCloseTo(-0.4); // left-hand drive: -z
    expect(eyeInVehicle({ eyeFwd: 0, eyeUp: 0.75, eyeSide: 0.2 }, { ...cabin, side: 1 }).z).toBeCloseTo(0.4);
  });

  it('looks forward along the car at the start, and the drag turns the head within limits', () => {
    const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(headQuaternion({ yaw: 0, pitch: 0 }));
    expect(forward.x).toBeCloseTo(1);
    expect(forward.y).toBeCloseTo(0);
    const left = new THREE.Vector3(0, 0, -1).applyQuaternion(headQuaternion({ yaw: Math.PI / 2, pitch: 0 }));
    expect(left.z).toBeCloseTo(-1); // yaw > 0 turns towards -z (the left)
    const down = new THREE.Vector3(0, 0, -1).applyQuaternion(headQuaternion({ yaw: 0, pitch: HEAD_PITCH }));
    expect(down.y).toBeLessThan(0);

    expect(turnHead({ yaw: 0, pitch: 0 }, -100, 0).yaw).toBeCloseTo(0.35); // dragging left looks left (yaw > 0)
    expect(turnHead({ yaw: 0, pitch: 0 }, 10_000, 10_000)).toEqual({ yaw: -1.75, pitch: -0.6 });
    expect(turnHead({ yaw: 0, pitch: 0 }, -10_000, -10_000)).toEqual({ yaw: 1.75, pitch: 0.45 });
  });
});
