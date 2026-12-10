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

Path2D = List[List[float]]


def u_turns(path: Sequence[Sequence[float]]) -> int:
    """Number of near-reversals (> 120 degrees) between consecutive segments longer than 10 m."""
    segs = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]) if math.dist(a, b) > 0.01]
    return sum(1 for u, v in zip(segs, segs[1:]) if (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v)) < -0.5)


def detour(path: Sequence[Sequence[float]], straight_km: float) -> float:
    return sum(math.dist(a, b) for a, b in zip(path, path[1:])) / max(straight_km, 0.05)


def acceptable(path: Optional[Path2D], straight_km: float, max_detour: float) -> bool:
    return bool(path) and len(path) >= 2 and u_turns(path) == 0 and detour(path, straight_km) <= max_detour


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
    a, b = net.nodes[e.a], net.nodes[e.b]
    ends = [(a.x, a.y), (b.x, b.y)]
    straight = math.dist(*ends)
    plain = _query(net, OSRM, ends, {"radiuses": f"{MATCH_RADIUS_M};{MATCH_RADIUS_M}"})
    if acceptable(plain, straight, MAX_DETOUR):
        return plain
    n = max(3, math.ceil(straight / SPACING_KM) + 1)
    corridor = [(a.x + (b.x - a.x) * i / (n - 1), a.y + (b.y - a.y) * i / (n - 1)) for i in range(n)]
    tight = _query(net, OSRM, corridor, {"radiuses": ";".join(["25"] * n), "tidy": "true", "gaps": "ignore"})
    if acceptable(tight, straight, MAX_DETOUR):
        return tight
    routed = _query(net, ROUTE, ends, {})
    return routed if acceptable(routed, straight, MAX_ROUTED_DETOUR) else None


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
    OUT.write_text(json.dumps(done))
    bad = [eid for eid, p in done.items() if p and u_turns(p)]
    print("matched", sum(1 for v in done.values() if v), "of", len(done), "| with U-turns:", len(bad))


if __name__ == "__main__":
    main("--repair" in sys.argv)
