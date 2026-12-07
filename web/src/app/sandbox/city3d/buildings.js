// SANDBOX COPY of public/demo/buildings.js (README_UI_3D.md, part D): the live sandbox draws the
// prototype's city with it. The demo keeps the original.
// Building layout for the 3D demo: which kind of building stands on each lot, how tall, in which
// facade style, with which setbacks. Pure logic (no DOM, no three.js) so it can be tested in Node.
// Sim coordinates (x east, y north, metres); heights in metres above the sidewalk. The geometry is
// built from these specs by architecture.js.
//
// Like a real city: most blocks are perimeter blocks, with continuous rows of walk-ups and mid-rises
// along the street and a courtyard in the middle. Downtown has blocks of towers on small plazas,
// and four landmark towers, each alone on its block.

export const SIDEWALK = 3.5; // m between the kerb and the building line (pedestrians walk at 1.3 m)

// floors: storeys above the ground floor. front: frontage along the street (m).
const KINDS = {
  rowhouse: { floors: [3, 4], front: [6, 9], floorH: [3.0, 3.3], groundH: 3.4, ground: 'door', styles: { brick: 3, stone: 1 } },
  walkup: { floors: [4, 6], front: [9, 17], floorH: [3.0, 3.3], groundH: 4.4, ground: 'shop', styles: { brick: 4, stone: 2 } },
  midrise: { floors: [8, 14], front: [14, 24], floorH: [3.3, 3.6], groundH: 4.8, ground: 'shop', styles: { stone: 3, brick: 2, office: 2, deco: 2 } },
  tower: { floors: [18, 32], floorH: [3.6, 3.9], groundH: 6, ground: 'lobby', styles: { glass: 4, office: 2, deco: 2 } },
};
const MIN_FRONT = 6; // m; a shorter leftover at the end of a row goes to the last building
const SIDES = ['s', 'e', 'n', 'w'];

/**
 * @param blocks  city blocks ({ x0, x1, y0, y1, park })
 * @param opts    { rand: () => [0, 1), inset: distance from the block edge to the building line (m) }
 * @returns       building specs:
 *   { kind, rect: { x0, y0, x1, y1 }, groundH, floorH, ground: 'shop' | 'lobby' | 'door',
 *     street: { s, e, n, w }, party: { s, e, n, w }, tiers: [{ rect, floors, style }],
 *     crown: { type: 'roofscape' | 'penthouse' | 'antenna' | 'spire' | 'pyramid', h }, height }
 *   street: the side faces a street (shopfronts); party: a blank wall against the next building.
 *   Tier k sits on tier k - 1; `height` is the top of the last tier.
 */
export function planBuildings(blocks, { rand, inset }) {
  const out = [];
  const R = (a, b) => a + rand() * (b - a);
  const I = (a, b) => Math.floor(R(a, b + 1));
  const built = blocks.filter((b) => !b.park);
  const dist = (b) => Math.hypot((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2);
  const radius = Math.max(...built.map(dist));

  // The landmarks go on four of the most central blocks; the other central blocks hold towers.
  const central = [...built].sort((a, b) => dist(a) - dist(b)).slice(0, 7);
  shuffle(central, rand);
  const landmarkAt = new Map(LANDMARKS.map((make, i) => [central[i], make]));

  for (const bl of built) {
    const box = { x0: bl.x0 + inset, y0: bl.y0 + inset, x1: bl.x1 - inset, y1: bl.y1 - inset };
    const r = dist(bl) / radius;
    const lm = landmarkAt.get(bl);
    if (lm) out.push(lm(box, rand));
    else if (r < 0.5 && rand() < 0.75) towerBlock(box, rand, R, I, out);
    else perimeterBlock(box, r, rand, R, I, out);
  }
  for (const b of out) b.height = b.groundH + b.tiers.reduce((s, t) => s + t.floors, 0) * b.floorH;
  return out;
}

function pickKey(weights, rand) {
  const entries = Object.entries(weights);
  let t = rand() * entries.reduce((s, [, w]) => s + w, 0);
  for (const [k, w] of entries) {
    t -= w;
    if (t < 0) return k;
  }
  return entries[entries.length - 1][0];
}

const sides = (on) => Object.fromEntries(SIDES.map((s) => [s, on.includes(s)]));

// Rows of buildings along the four sides of the block ("pinwheel": each row runs from one corner to
// just short of the next, counter-clockwise, so the four rows close the corners without overlap).
function perimeterBlock(box, r, rand, R, I, out) {
  const Lx = box.x1 - box.x0;
  const Ly = box.y1 - box.y0;
  const D = Math.min(R(14, 20), Math.min(Lx, Ly) / 2 - 3); // depth of the rows
  const mix = r < 0.5 ? { midrise: 5, walkup: 5 } : r < 0.75 ? { midrise: 2.5, walkup: 6, rowhouse: 1.5 } : { midrise: 0.8, walkup: 5.5, rowhouse: 3.7 };
  // Each row: origin, direction along the row, the street side, and the sides at its start / end.
  const rows = [
    { ox: box.x0, oy: box.y0, ux: 1, uy: 0, len: Lx - D, front: 's', start: 'w', end: 'e', back: 'n' },
    { ox: box.x1, oy: box.y0, ux: 0, uy: 1, len: Ly - D, front: 'e', start: 's', end: 'n', back: 'w' },
    { ox: box.x1, oy: box.y1, ux: -1, uy: 0, len: Lx - D, front: 'n', start: 'e', end: 'w', back: 's' },
    { ox: box.x0, oy: box.y1, ux: 0, uy: -1, len: Ly - D, front: 'w', start: 'n', end: 's', back: 'e' },
  ];
  for (const row of rows) {
    const inX = -row.uy; // towards the courtyard
    const inY = row.ux;
    let u = 0;
    while (row.len - u >= MIN_FRONT) {
      const first = u === 0;
      const kindKey = pickKey(mix, rand);
      const kind = KINDS[kindKey];
      let front = Math.min(R(...kind.front), row.len - u);
      if (row.len - u - front < MIN_FRONT) front = row.len - u; // absorb a sliver at the end
      const depth = first || kindKey === 'midrise' ? D : D * R(0.75, 1); // corners stay closed
      const a = { x: row.ox + row.ux * u, y: row.oy + row.uy * u };
      const b = { x: a.x + row.ux * front + inX * depth, y: a.y + row.uy * front + inY * depth };
      const rect = { x0: Math.min(a.x, b.x), y0: Math.min(a.y, b.y), x1: Math.max(a.x, b.x), y1: Math.max(a.y, b.y) };
      const style = pickKey(kind.styles, rand);
      const floors = I(...kind.floors);
      const tiers = [{ rect, floors, style }];
      // Some mid-rises step their top floors back from the street.
      if (kindKey === 'midrise' && floors >= 10 && rand() < 0.35) {
        const top = I(1, 2);
        tiers[0].floors -= top;
        const back = 2.5;
        const r2 = { ...rect };
        if (row.front === 's') r2.y0 += back;
        if (row.front === 'n') r2.y1 -= back;
        if (row.front === 'e') r2.x1 -= back;
        if (row.front === 'w') r2.x0 += back;
        tiers.push({ rect: r2, floors: top, style });
      }
      out.push({
        kind: kindKey,
        rect,
        groundH: kind.groundH,
        floorH: R(...kind.floorH),
        ground: kind.ground,
        street: sides(first ? [row.front, row.start] : [row.front]),
        party: sides(first ? [row.end] : [row.start, row.end]),
        tiers,
        crown: { type: 'roofscape' },
      });
      u += front + (rand() < 0.15 ? R(1, 2.5) : 0); // the odd alley; mostly wall-to-wall
    }
  }
}

// Downtown: the block is split into two or four lots, each a tower (podium, shaft, setback top)
// or a mid-rise, around small plazas.
function towerBlock(box, rand, R, I, out) {
  const gap = 4;
  const Lx = box.x1 - box.x0;
  const Ly = box.y1 - box.y0;
  const lots = [];
  if (rand() < 0.5) {
    const hx = (Lx - gap) / 2;
    const hy = (Ly - gap) / 2;
    const xs = [[box.x0, box.x0 + hx], [box.x1 - hx, box.x1]];
    const ys = [[box.y0, box.y0 + hy], [box.y1 - hy, box.y1]];
    for (const [x0, x1] of xs) for (const [y0, y1] of ys) lots.push({ x0, y0, x1, y1 });
  } else if (rand() < 0.5) {
    const hx = (Lx - gap) / 2;
    lots.push({ x0: box.x0, y0: box.y0, x1: box.x0 + hx, y1: box.y1 }, { x0: box.x1 - hx, y0: box.y0, x1: box.x1, y1: box.y1 });
  } else {
    const hy = (Ly - gap) / 2;
    lots.push({ x0: box.x0, y0: box.y0, x1: box.x1, y1: box.y0 + hy }, { x0: box.x0, y0: box.y1 - hy, x1: box.x1, y1: box.y1 });
  }
  for (const lot of lots) {
    // Sides on the block's building line face a street.
    const onStreet = SIDES.filter((s) => (s === 's' && lot.y0 === box.y0) || (s === 'n' && lot.y1 === box.y1) || (s === 'w' && lot.x0 === box.x0) || (s === 'e' && lot.x1 === box.x1));
    const plaza = R(1.5, 3.5);
    const rect = { ...lot };
    if (onStreet.includes('s')) rect.y0 += plaza;
    if (onStreet.includes('n')) rect.y1 -= plaza;
    if (onStreet.includes('w')) rect.x0 += plaza;
    if (onStreet.includes('e')) rect.x1 -= plaza;
    if (rand() < 0.3) {
      const k = KINDS.midrise;
      out.push({ kind: 'midrise', rect, groundH: k.groundH, floorH: R(...k.floorH), ground: 'shop', street: sides(onStreet), party: sides([]), tiers: [{ rect, floors: I(...k.floors), style: pickKey(k.styles, rand) }], crown: { type: 'roofscape' } });
      continue;
    }
    const k = KINDS.tower;
    const style = pickKey(k.styles, rand);
    const floors = I(...k.floors);
    const podium = I(3, 6);
    const shaft = inset(rect, R(1.5, 3));
    const tiers = [{ rect, floors: podium, style: rand() < 0.6 ? 'stone' : 'office' }];
    if (rand() < 0.5) {
      const upper = Math.round((floors - podium) * R(0.2, 0.35));
      tiers.push({ rect: shaft, floors: floors - podium - upper, style }, { rect: inset(shaft, R(1.5, 2.5)), floors: upper, style });
    } else tiers.push({ rect: shaft, floors: floors - podium, style });
    out.push({ kind: 'tower', rect, groundH: k.groundH, floorH: R(...k.floorH), ground: 'lobby', street: sides(SIDES), party: sides([]), tiers, crown: { type: rand() < 0.3 ? 'antenna' : 'penthouse', h: R(12, 20) } });
  }
}

const inset = (r, d) => ({ x0: r.x0 + d, y0: r.y0 + d, x1: r.x1 - d, y1: r.y1 - d });
// A w x d rectangle centred in `box`.
const centred = (box, w, d) => {
  const cx = (box.x0 + box.x1) / 2;
  const cy = (box.y0 + box.y1) / 2;
  return { x0: cx - w / 2, y0: cy - d / 2, x1: cx + w / 2, y1: cy + d / 2 };
};

// Four one-off towers, each centred on its own block with a plaza around it. Tiers: [w, d, floors, style].
const landmark = (kind, tiers, crown, floorH = 3.6) => (box, rand) => {
  const turn = rand() < 0.5; // slabs run east-west or north-south
  return {
    kind: 'landmark',
    rect: centred(box, ...(turn ? [tiers[0][1], tiers[0][0]] : [tiers[0][0], tiers[0][1]])),
    groundH: 6,
    floorH,
    ground: 'lobby',
    street: sides(SIDES),
    party: sides([]),
    tiers: tiers.map(([w, d, floors, style]) => ({ rect: centred(box, turn ? d : w, turn ? w : d), floors, style })),
    crown,
    name: kind,
  };
};
const LANDMARKS = [
  // Art deco spire: a stone podium, then ever narrower setbacks to a needle.
  landmark('spire', [[42, 42, 7, 'stone'], [32, 32, 15, 'deco'], [26, 26, 10, 'deco'], [20, 20, 6, 'deco'], [14, 14, 4, 'deco']], { type: 'spire', h: 30 }),
  // Glass tower on an office podium, with a mast.
  landmark('glass', [[40, 40, 5, 'office'], [30, 30, 36, 'glass'], [24, 24, 4, 'glass']], { type: 'antenna', h: 24 }),
  // Stepped slab, long and thin.
  landmark('slab', [[38, 19, 6, 'stone'], [34, 16, 14, 'deco'], [30, 14, 10, 'deco'], [24, 12, 6, 'deco']], { type: 'penthouse', h: 0 }),
  // Office tower under a copper pyramid.
  landmark('pyramid', [[40, 40, 6, 'stone'], [30, 30, 26, 'office']], { type: 'pyramid', h: 16 }),
];

function shuffle(a, rand) {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
