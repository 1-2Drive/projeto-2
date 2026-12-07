// Types of buildings.js (the sandbox copy of the prototype's building layout).
import { SimBlock } from '../sim';

export const SIDEWALK: number;

export interface BuildingSpec {
  kind: 'rowhouse' | 'walkup' | 'midrise' | 'tower';
  height: number;
}

export function planBuildings(blocks: SimBlock[], opts: { rand: () => number; inset: number }): BuildingSpec[];
