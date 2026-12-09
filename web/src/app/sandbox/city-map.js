import { lightState } from './sim.js';

// Traffic signals of the synthetic city of sim.js, for the map layer (sandbox/city3d/city-map-3d.ts)
// and the recorded scenario (sandbox.service.ts).

/** Road lanes that end at a junction: one traffic signal each, at the lane's end. */
export function citySignalLanes(city) {
  return city.lanes.filter((l) => l.kind === 'road' && l.approachKey && lightState(city, l.approachKey, 0) !== 'free');
}

/** Light colour of sim.js -> signal state (Waymo names, as the lamps of built-map.ts expect). */
export const SIGNAL_STATE = { red: 'STOP', yellow: 'CAUTION', green: 'GO', stop: 'UNKNOWN', free: 'UNKNOWN' };
