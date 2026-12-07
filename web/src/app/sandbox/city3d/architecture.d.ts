// Types of architecture.js (the sandbox copy of the prototype's building geometry).
import { BuildingSpec } from './buildings';

export interface GeometryBucket {
  position: number[];
  normal: number[];
  uv: number[];
  color: number[];
  index: number[];
}

export function buildArchitecture(
  specs: BuildingSpec[],
  opts: { base: number; rand: () => number; color: (hex: string) => number[] },
): { buckets: Record<string, GeometryBucket>; tops: { x: number; y: number; hx: number; hy: number; top: number }[] };
