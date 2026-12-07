import * as THREE from 'three';

import { SignalHead, lampFor, updateSignals } from './built-map';

describe('traffic lights', () => {
  it('maps the signal states to lamps', () => {
    expect(lampFor('STOP')).toEqual({ lamp: 'red', flashing: false });
    expect(lampFor('ARROW_CAUTION')).toEqual({ lamp: 'yellow', flashing: false });
    expect(lampFor('GO')).toEqual({ lamp: 'green', flashing: false });
    expect(lampFor('FLASHING_STOP')).toEqual({ lamp: 'red', flashing: true });
    expect(lampFor('UNKNOWN')).toEqual({ lamp: null, flashing: false });
  });

  it('lights the lamp of the current state, and blinks the flashing ones', () => {
    const head = (laneId: number): SignalHead => ({
      laneId,
      lamps: { red: new THREE.MeshStandardMaterial(), yellow: new THREE.MeshStandardMaterial(), green: new THREE.MeshStandardMaterial() },
    });
    const heads = [head(1), head(2), head(3)];
    const lit = () => heads.map((h) => (['red', 'yellow', 'green'] as const).find((k) => h.lamps[k].emissiveIntensity > 1) ?? null);
    const light = (laneId: number, state: string) => ({ laneId, state, x: 0, y: 0, z: 0 });
    const states = [light(1, 'STOP'), light(2, 'GO'), light(3, 'FLASHING_CAUTION')];
    updateSignals(heads, states, 0);
    expect(lit()).toEqual(['red', 'green', 'yellow']);
    updateSignals(heads, states, 5); // the flashing one is off for 0.5 s
    expect(lit()).toEqual(['red', 'green', null]);
    updateSignals(heads, [], 0); // no state: all off
    expect(lit()).toEqual([null, null, null]);
  });
});
