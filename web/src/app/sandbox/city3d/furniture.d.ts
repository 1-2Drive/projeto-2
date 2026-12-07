// Types of furniture.js (the sandbox copy of the prototype's street furniture layout).
import { SimCity } from '../sim';

/** One item: position (x east, y north), turn about the vertical, optional scale. */
export interface FurnitureItem {
  x: number;
  y: number;
  rot: number;
  scale?: number;
}

export function planStreetFurniture(
  city: SimCity,
  opts: { rand: () => number; roadHalf: number; parkPavement: number },
): { lamps: FurnitureItem[]; trees: FurnitureItem[]; benches: FurnitureItem[]; bins: FurnitureItem[]; hydrants: FurnitureItem[] };
