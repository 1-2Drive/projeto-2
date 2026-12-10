"""Real road geometry of every sensor link, from OpenStreetMap via the public OSRM map-matcher.

The sensor graph only knows where the sensors are, so its edges are straight lines. Each edge (two consecutive
sensors) is map-matched to the road it lies on; the result is cached in data/processed/metr_la_edge_paths.json
(km plane, same as the network) and used by the maps.

A plain two-point match sometimes jumps to the opposite carriageway and comes back (a U-turn loop on the map) or
takes a long detour. Such paths are rejected and the edge is re-matched with points spread along the link (which
keeps the match in the link's corridor), then routed; the best path without U-turns wins. Edges with no
acceptable path keep their straight line.

Run once: PYTHONPATH=. python scripts/build_edge_paths.py            (new edges only)
          PYTHONPATH=. python scripts/build_edge_paths.py --repair   (also re-match cached bad paths)
"""

from __future__ import annotations

import json
import math
import sys
import time
import urllib.parse
from pathlib import Path
from typing import List, Optional, Sequence

from src.routing.network import Edge, Network, build_real_network
from src.routing.real_traffic import load_real_traffic
from src.routing.streets import MATCH_RADIUS_M, OSRM, _get, _lat_lon, _to_xy

OUT = Path("data/processed/metr_la_edge_paths.json")
ROUTE = OSRM.replace("/match/", "/route/")
PAUSE_S = 1.1  # the public OSRM demo server asks for at most ~1 request per second
MAX_DETOUR = 1.5  # path length / straight link length above which a path is a detour
MAX_ROUTED_DETOUR = 2.0  # a routed path may legitimately go round an interchange
SPACING_KM = 0.4  # spacing of the extra points of the corridor match
MAX_WIGGLE_DEG = 180.0  # turning that cancels out (zigzags, boxes round a block); a ramp's turn does not count

Path2D = List[List[float]]


def u_turns(path: Sequence[Sequence[float]]) -> int:
    """Number of near-reversals (> 120 degrees) between consecutive segments longer than 10 m."""
    segs = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]) if math.dist(a, b) > 0.01]
    return sum(1 for u, v in zip(segs, segs[1:]) if (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v)) < -0.5)


def wiggle(path: Sequence[Sequence[float]]) -> float:
    """Degrees of turning that cancel out: total absolute turning minus the net turn (segments longer than 15 m)."""
    pts = [path[0]]
    for q in path[1:]:
        if math.dist(q, pts[-1]) > 0.015:
            pts.append(q)
    ang = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(pts, pts[1:])]
    turns = [(b - a + math.pi) % (2 * math.pi) - math.pi for a, b in zip(ang, ang[1:])]
    return math.degrees(sum(abs(t) for t in turns) - abs(sum(turns)))


def sharp_turns(path: Sequence[Sequence[float]], deg: float = 60.0) -> int:
    """Corners sharper than `deg` once resampled every 40 m: a freeway ramp curves, a block corner does not."""
    pts = [path[0]]
    run = 0.0
    for a, b in zip(path, path[1:]):
        run += math.dist(a, b)
        if run >= 0.04:
            pts.append(b)
            run = 0.0
    if pts[-1] != path[-1]:
        pts.append(path[-1])
    ang = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(pts, pts[1:]) if math.dist(a, b) > 0.02]
    return sum(1 for a, b in zip(ang, ang[1:]) if abs((b - a + math.pi) % (2 * math.pi) - math.pi) > math.radians(deg))


def usable(path: Optional[Path2D]) -> bool:
    """Good enough to draw: no U-turns, no block corners and only mild zigzag."""
    return bool(path) and u_turns(path) == 0 and sharp_turns(path) == 0 and wiggle(path) <= 2 * MAX_WIGGLE_DEG


def detour(path: Sequence[Sequence[float]], straight_km: float) -> float:
    return sum(math.dist(a, b) for a, b in zip(path, path[1:])) / max(straight_km, 0.05)


def acceptable(path: Optional[Path2D], straight_km: float, max_detour: float) -> bool:
    return bool(path) and len(path) >= 2 and u_turns(path) == 0 and detour(path, straight_km) <= max_detour and wiggle(path) <= MAX_WIGGLE_DEG and sharp_turns(path) == 0


def _query(net: Network, base: str, pts: Sequence[Sequence[float]], extra: dict) -> Optional[Path2D]:
    coords = ";".join("{1:.6f},{0:.6f}".format(*_lat_lon(net, x, y)) for x, y in pts)
    try:
        data = _get(base + coords + "?" + urllib.parse.urlencode({"overview": "full", "geometries": "geojson", **extra}))
    except Exception:  # NoMatch / TooBig: this strategy failed, the caller tries the next one
        time.sleep(PAUSE_S)
        return None
    legs = data.get("matchings") or data.get("routes") or []
    path = [_to_xy(net, lat, lon) for m in legs[:1] for lon, lat in m["geometry"]["coordinates"]]
    time.sleep(PAUSE_S)
    return [[round(x, 4), round(y, 4)] for x, y in path] or None


def match_edge(net: Network, e: Edge) -> Optional[Path2D]:
    """The first acceptable of: plain match, corridor match, route; else the cleanest without U-turns, else None."""
    a, b = net.nodes[e.a], net.nodes[e.b]
    ends = [(a.x, a.y), (b.x, b.y)]
    straight = math.dist(*ends)
    n = max(3, math.ceil(straight / SPACING_KM) + 1)
    corridor = [(a.x + (b.x - a.x) * i / (n - 1), a.y + (b.y - a.y) * i / (n - 1)) for i in range(n)]
    tries = [
        (OSRM, ends, {"radiuses": f"{MATCH_RADIUS_M};{MATCH_RADIUS_M}"}, MAX_DETOUR),
        (OSRM, corridor, {"radiuses": ";".join(["25"] * n), "tidy": "true", "gaps": "ignore"}, MAX_DETOUR),
        (ROUTE, ends, {}, MAX_ROUTED_DETOUR),
    ]
    found = []
    for base, pts, extra, limit in tries:
        path = _query(net, base, pts, extra)
        if acceptable(path, straight, limit):
            return path
        if path and u_turns(path) == 0 and detour(path, straight) <= MAX_ROUTED_DETOUR:
            found.append(path)
    best = min(found, key=wiggle, default=None)
    return best if usable(best) else None


def main(repair: bool) -> None:
    ds = load_real_traffic().ds
    net, _ = build_real_network(ds.sensor_ids, ds.lat, ds.lon, ds.adjacency, ds.free_flow)
    done = json.loads(OUT.read_text()) if OUT.exists() else {}

    def straight(e: Edge) -> float:
        return math.dist((net.nodes[e.a].x, net.nodes[e.a].y), (net.nodes[e.b].x, net.nodes[e.b].y))

    todo = [e for e in net.edges.values() if e.id not in done]
    if repair:
        todo += [e for e in net.edges.values() if done.get(e.id) and not acceptable(done[e.id], straight(e), MAX_DETOUR)]
    print(f"{len(done)} cached, {len(todo)} to match")
    for k, e in enumerate(todo):
        try:
            done[e.id] = match_edge(net, e)
        except Exception as err:  # unmatched / rate limited: retry on the next run
            print("skip", e.id, str(err)[:80])
            time.sleep(5)
        if k % 25 == 0:
            OUT.write_text(json.dumps(done))
            print(k, "/", len(todo), flush=True)
    # A link with no clean road geometry (e.g. the sensor snaps to the other carriageway and the
    # router goes round surface streets) is stored as None: the map draws it as a dashed connector.
    done = {eid: (p if usable(p) else None) for eid, p in done.items()}
    OUT.write_text(json.dumps(done))
    bad = [eid for eid, p in done.items() if p and u_turns(p)]
    wiggly = [eid for eid, p in done.items() if p and wiggle(p) > MAX_WIGGLE_DEG]
    print("matched", sum(1 for v in done.values() if v), "of", len(done), "| with U-turns:", len(bad), "| mild zigzag:", len(wiggly))


if __name__ == "__main__":
    main("--repair" in sys.argv)
