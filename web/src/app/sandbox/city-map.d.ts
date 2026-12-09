import { SimCity, SimLane } from './sim';

export function citySignalLanes(city: SimCity): SimLane[];
export const SIGNAL_STATE: Record<'red' | 'yellow' | 'green' | 'stop' | 'free', string>;
