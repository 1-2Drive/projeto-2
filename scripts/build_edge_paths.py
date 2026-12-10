"""Real road geometry of every METR-LA sensor link, from OpenStreetMap via the public OSRM map-matcher.

The sensor graph only knows where the sensors are, so its edges are straight lines. Each edge (two consecutive
sensors) is map-matched to the road it lies on; the result is cached in data/processed/metr_la_edge_paths.json
(km plane, same as the network) and used by the maps. Edges OSRM cannot match keep their straight line.
Run once: PYTHONPATH=. python scripts/build_edge_paths.py
"""

from __future__ import annotations

import json
import time
import urllib.parse
from pathlib import Path

from src.routing.network import build_real_network
from src.routing.real_traffic import load_real_traffic
from src.routing.streets import MATCH_RADIUS_M, OSRM, _get, _lat_lon, _to_xy

OUT = Path("data/processed/metr_la_edge_paths.json")
PAUSE_S = 1.1  # the public OSRM demo server asks for at most ~1 request per second


def main() -> None:
    ds = load_real_traffic().ds
    net, _ = build_real_network(ds.sensor_ids, ds.lat, ds.lon, ds.adjacency, ds.free_flow)
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [e for e in net.edges.values() if e.id not in done]
    print(f"{len(done)} cached, {len(todo)} to match")
    for k, e in enumerate(todo):
        coords = []
        for nid in (e.a, e.b):
            n = net.nodes[nid]
            lat, lon = _lat_lon(net, n.x, n.y)
            coords.append(f"{lon:.6f},{lat:.6f}")
        query = {"overview": "full", "geometries": "geojson", "radiuses": f"{MATCH_RADIUS_M};{MATCH_RADIUS_M}"}
        try:
            data = _get(OSRM + ";".join(coords) + "?" + urllib.parse.urlencode(query))
            ms = data.get("matchings") or []
            pts = [_to_xy(net, lat, lon) for m in ms for lon, lat in m["geometry"]["coordinates"]]
            # A match far longer than the link is a detour (e.g. the opposite carriageway): keep the straight line.
            length = sum(m["distance"] for m in ms) / 1000
            done[e.id] = [[round(x, 4), round(y, 4)] for x, y in pts] if len(pts) >= 2 and length < 2.5 * e.length_km + 0.3 else None
        except Exception as err:  # unmatched / rate limited: retry on the next run
            print("skip", e.id, str(err)[:80])
            time.sleep(5)
        if k % 25 == 0:
            OUT.write_text(json.dumps(done))
            print(k, "/", len(todo))
        time.sleep(PAUSE_S)
    OUT.write_text(json.dumps(done))
    print("matched", sum(1 for v in done.values() if v), "of", len(done))


if __name__ == "__main__":
    main()
