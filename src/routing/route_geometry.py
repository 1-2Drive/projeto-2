"""One continuous road path for a route, stitched from the cleaned real geometry of its sensor links.

Each link's road geometry (scripts/build_edge_paths.py) was matched on its own, so two consecutive links rarely
meet exactly: one may stop short of the next (a gap), or overshoot it so the next starts behind (the path would
turn back on itself). Stitching cuts each join at the closest pair of points of the two paths, and a final pass
removes any loop left, so the car only ever drives forward. Links without clean geometry are bridged in a straight
line between their neighbours, and the short crossovers between the two carriageways of a freeway (shorter than
HEADING_MIN_KM) are left out: their neighbours are stitched directly. Every node's distance along the path (its anchor) is returned too, so a position
"fraction f of edge k" maps exactly onto the path.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from .network import HEADING_MIN_KM, Network

Pt = Tuple[float, float]
JOIN_SEARCH_KM = 0.35  # how far back/forward from a join the two paths are compared
DENSE_KM = 0.005
LOOP_ARC_KM = 0.6  # a loop longer than this is a real route, not a matching artefact
LOOP_CLOSE_KM = 0.025
REVERSAL_COS = -0.5


def _dense(path: Sequence[Sequence[float]], step: float = DENSE_KM) -> List[Pt]:
    out: List[Pt] = [(float(path[0][0]), float(path[0][1]))]
    for a, b in zip(path, path[1:]):
        d = math.dist(a, b)
        n = max(int(d / step), 1)
        for k in range(1, n + 1):
            t = k / n
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def _arc(path: Sequence[Pt]) -> List[float]:
    cum = [0.0]
    for a, b in zip(path, path[1:]):
        cum.append(cum[-1] + math.dist(a, b))
    return cum


def _stitch(a: List[Pt], b: List[Pt]) -> Tuple[List[Pt], int]:
    """a + b joined at their closest pair of points near the join; returns the path and the index where b starts."""
    ca = _arc(a)
    i0 = next(i for i in range(len(a)) if ca[-1] - ca[i] <= JOIN_SEARCH_KM)
    cb = _arc(b)
    j1 = next((j for j in range(len(b)) if cb[j] > JOIN_SEARCH_KM), len(b) - 1)
    best, bi, bj = math.inf, len(a) - 1, 0
    for i in range(i0, len(a)):
        ax, ay = a[i]
        for j in range(0, j1 + 1):
            d = (ax - b[j][0]) ** 2 + (ay - b[j][1]) ** 2
            # prefer the latest point of a and the earliest of b among (almost) equally close pairs
            if d < best - 1e-10:
                best, bi, bj = d, i, j
    out = a[: bi + 1]
    start = len(out)
    out += b[bj:] if math.dist(a[bi], b[bj]) > 1e-6 else b[bj + 1:]
    return out, start


def _forward_entry(p: Pt, seg: List[Pt]) -> int:
    """First point of `seg` (within JOIN_SEARCH_KM) that a straight line from `p` reaches heading the way `seg` goes."""
    cum = _arc(seg)
    for j in range(len(seg) - 1):
        if cum[j] > JOIN_SEARCH_KM:
            break
        k = next((m for m in range(j + 1, len(seg)) if math.dist(seg[m], seg[j]) >= 0.02), len(seg) - 1)
        u = (seg[j][0] - p[0], seg[j][1] - p[1])
        v = (seg[k][0] - seg[j][0], seg[k][1] - seg[j][1])
        if math.hypot(*u) < 1e-6 or u[0] * v[0] + u[1] * v[1] >= 0.5 * math.hypot(*u) * math.hypot(*v):
            return j
    return 0


def _deloop(path: List[Pt], anchors: List[int]) -> Tuple[List[Pt], List[int]]:
    """Removes loops (the path coming back within a few metres of itself) and sharp reversals."""
    keep: List[int] = []
    n = len(path)
    i = 0
    cum = _arc(path)
    while i < n:
        keep.append(i)
        # the furthest later point (within a short arc) that comes back next to this one
        j_best = None
        j = i + 2
        while j < n and cum[j] - cum[i] <= LOOP_ARC_KM:
            if math.dist(path[i], path[j]) < LOOP_CLOSE_KM and cum[j] - cum[i] > 3 * LOOP_CLOSE_KM:
                j_best = j
            j += 1
        i = j_best if j_best is not None else i + 1
    # then drop points that make the path reverse (a spike out and back)
    changed = True
    while changed:
        changed = False
        out = [keep[0]]
        for k in range(1, len(keep) - 1):
            a, b, c = path[out[-1]], path[keep[k]], path[keep[k + 1]]
            u, v = (b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])
            nu, nv = math.hypot(*u), math.hypot(*v)
            if nu > 1e-9 and nv > 1e-9 and (u[0] * v[0] + u[1] * v[1]) / (nu * nv) < REVERSAL_COS:
                changed = True
                continue
            out.append(keep[k])
        out.append(keep[-1])
        keep = out
    kept = set(keep)
    new_index = {}
    for k, idx in enumerate(keep):
        new_index[idx] = k
    remap = []
    for a in anchors:  # an anchor that was cut out moves to the next kept point
        while a not in kept and a < n - 1:
            a += 1
        remap.append(new_index.get(a, len(keep) - 1))
    for k in range(1, len(remap)):
        remap[k] = max(remap[k], remap[k - 1])
    return [path[k] for k in keep], remap


def _dedupe(pts: List[Pt], anchors: List[int]) -> Tuple[List[Pt], List[int]]:
    keep, new = [], {}
    for i, q in enumerate(pts):
        if keep and math.dist(q, pts[keep[-1]]) < 1e-4:
            new[i] = len(keep) - 1
            continue
        new[i] = len(keep)
        keep.append(i)
    return [pts[i] for i in keep], [new[a] for a in anchors]


def route_path(net: Network, nodes: Sequence[str], edge_paths: Dict[str, Optional[list]]) -> dict:
    """Continuous road path (km plane) through `nodes`, with each node's distance along it (m)."""
    pts: List[Pt] = []
    anchors: List[int] = []  # index in pts of each node
    bridging = False
    for k, (u, v) in enumerate(zip(nodes, nodes[1:])):
        e = net.edge_between(u, v)
        geo = edge_paths.get(e.id)
        if e.length_km < HEADING_MIN_KM and 0 < k < len(nodes) - 2:  # a crossover between the two carriageways
            anchors.append(len(pts) - 1 if pts else 0)
            continue
        if e.length_km < HEADING_MIN_KM and k == 0:
            anchors.append(0)
            continue
        if not geo:
            if not pts:
                pts.append((net.nodes[u].x, net.nodes[u].y))
            anchors.append(len(pts) - 1)
            bridging = True
            if k == len(nodes) - 2:
                pts += _dense([pts[-1], (net.nodes[v].x, net.nodes[v].y)])[1:]
            continue
        seg = _dense(geo)
        if not pts:
            anchors.append(0)
            pts = seg
        elif bridging:  # straight across the links without geometry, joining the next road where it heads away
            j = _forward_entry(pts[-1], seg)
            pts += _dense([pts[-1], seg[j]])[1:]
            anchors.append(len(pts) - 1)
            pts += seg[j + 1:]
        else:
            pts, start = _stitch(pts, seg)
            anchors.append(max(start - 1, 0))
        bridging = False
    anchors.append(len(pts) - 1)
    pts, anchors = _dedupe(pts, anchors)
    pts, anchors = _deloop(pts, anchors)
    cum = [c * 1000 for c in _arc(pts)]
    # thin the dense points back out (every ~10 m) for the response, keeping every anchor
    must = set(anchors)
    idx = [i for i in range(len(pts)) if i % 2 == 0 or i in must or i == len(pts) - 1]
    pos = {i: k for k, i in enumerate(idx)}
    return {
        "points": [[round(pts[i][0], 5), round(pts[i][1], 5)] for i in idx],
        "cum_m": [round(cum[i], 1) for i in idx],
        "length_m": round(cum[-1], 1),
        "anchors_m": [round(cum[a], 1) for a in anchors],
        "_anchor_idx": [pos[a] for a in anchors],
    }


def reversals(points: Sequence[Sequence[float]], step_km: float = 0.02) -> int:
    """Near-reversals (> 120 degrees) of the path resampled every `step_km`."""
    pts = [points[0]]
    for q in points[1:]:
        if math.dist(q, pts[-1]) >= step_km:
            pts.append(q)
    segs = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
    return sum(1 for u, v in zip(segs, segs[1:])
               if (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v) + 1e-12) < REVERSAL_COS)
