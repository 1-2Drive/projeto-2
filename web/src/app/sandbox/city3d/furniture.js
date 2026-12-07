// SANDBOX COPY of public/demo/furniture.js (README_UI_3D.md, part D): the live sandbox draws the
// prototype's city with it. The demo keeps the original.
// Street furniture layout for the 3D demo: lamps, street trees, benches, litter bins and hydrants
// along every sidewalk that faces a road, plus benches around the parks. Pure logic (no DOM, no
// three.js) so it can be tested in Node. Sim coordinates (x east, y north, metres); `rot` is a
// counter-clockwise turn about the vertical that maps the item's local x axis onto (cos rot, sin rot).
//
// Sidewalk cross-section, measured inward from the kerb edge: furniture stays within the first
// metre, pedestrians walk at 1.3 m (0.24 m radius), buildings start at the building line.

const SLOT = 6; // m between furniture slots along a sidewalk
const CORNER_CLEAR = 6; // m kept free next to each corner (crossings, traffic-light poles)

/**
 * @param city  { blocks, roads } from buildCity()
 * @param opts  { rand, roadHalf, parkPavement: width of the paved ring around a park's lawn (m) }
 * @returns     { lamps, trees, benches, bins, hydrants }, each a list of { x, y, rot, scale? }
 */
export function planStreetFurniture(city, { rand, roadHalf, parkPavement }) {
  const out = { lamps: [], trees: [], benches: [], bins: [], hydrants: [] };
  for (const bl of city.blocks) {
    for (const side of blockSides(bl)) {
      if (!onRoad(side, city.roads)) continue;
      // Kerb line of this sidewalk and the usable stretch along it.
      const inX = -side.uy; // inward normal (towards the block)
      const inY = side.ux;
      const kx = side.x + inX * roadHalf;
      const ky = side.y + inY * roadHalf;
      const start = roadHalf + CORNER_CLEAR;
      const end = side.len - roadHalf - CORNER_CLEAR;
      const at = (along, fromKerb) => ({ x: kx + side.ux * along + inX * fromKerb, y: ky + side.uy * along + inY * fromKerb });
      const facingIn = Math.atan2(-side.uy, -side.ux); // local x against the run: local +z faces the block
      const toRoad = Math.atan2(-side.ux, side.uy); // local x pointing out over the road

      if (rand() < 0.45) out.hydrants.push({ ...at(start - 2.5, 0.4), rot: rand() * Math.PI * 2 });
      // Lamps every fourth slot, staggered between the two sides of a street; trees in the other
      // even slots; benches and bins in the odd ones.
      const phase = side.ux + side.uy > 0 ? 0 : 2;
      for (let k = 0; start + k * SLOT <= end; k++) {
        const along = start + k * SLOT;
        if ((k + phase) % 4 === 0) out.lamps.push({ ...at(along, 0.45), rot: toRoad });
        else if (k % 2 === 0) {
          if (rand() < 0.8) out.trees.push({ ...at(along, 0.75), rot: rand() * Math.PI * 2, scale: 0.8 + rand() * 0.45 });
        } else if (rand() < 0.4) {
          out.benches.push({ ...at(along, 0.65), rot: facingIn });
          if (rand() < 0.6) out.bins.push({ ...at(along + (rand() < 0.5 ? -1.5 : 1.5), 0.55), rot: 0 });
        } else if (rand() < 0.2) out.bins.push({ ...at(along, 0.55), rot: 0 });
      }
      // Parks: benches along the edge of the lawn, backs to the grass, facing the street.
      if (bl.park) {
        for (let along = start + 2; along <= end - 2; along += 8) {
          if (rand() < 0.75) out.benches.push({ ...at(along, parkPavement - 0.55), rot: Math.atan2(side.uy, side.ux) });
        }
      }
    }
  }
  return out;
}

// The four sides of a block as runs from one corner to the next, counter-clockwise, so the block
// lies on the left of each run.
function blockSides(bl) {
  const w = bl.x1 - bl.x0;
  const h = bl.y1 - bl.y0;
  return [
    { x: bl.x0, y: bl.y0, ux: 1, uy: 0, len: w },
    { x: bl.x1, y: bl.y0, ux: 0, uy: 1, len: h },
    { x: bl.x1, y: bl.y1, ux: -1, uy: 0, len: w },
    { x: bl.x0, y: bl.y1, ux: 0, uy: -1, len: h },
  ];
}

// A side faces a road when a road's centre line runs along it, past the middle of the side.
function onRoad(side, roads) {
  const mx = side.x + (side.ux * side.len) / 2;
  const my = side.y + (side.uy * side.len) / 2;
  return roads.some(([a, b]) => {
    if (side.uy === 0) return a.y === b.y && a.y === side.y && mx > Math.min(a.x, b.x) && mx < Math.max(a.x, b.x);
    return a.x === b.x && a.x === side.x && my > Math.min(a.y, b.y) && my < Math.max(a.y, b.y);
  });
}
