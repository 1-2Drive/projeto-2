"""Real street name (and route ref, e.g. "US 101") of every sensor link with clean geometry.

The 3D drive labels the road and draws freeways and ordinary streets differently. The sensor graph has no names,
so each link's cleaned road path (data/processed/metr_la_edge_paths.json) is map-matched once more with the
public OSRM server and the name driven the longest along it is kept. Cached in
data/processed/metr_la_edge_names.json; links without clean geometry get no name.

Run once: PYTHONPATH=. python scripts/build_edge_names.py
"""

from __future__ import annotations

import json
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path

from src.routing.real_traffic import load_real_traffic
from src.routing.traffic_sim import TripManager
from src.routing.streets import OSRM, _get, _lat_lon

PATHS = Path("data/processed/metr_la_edge_paths.json")
OUT = Path("data/processed/metr_la_edge_names.json")
PAUSE_S = 1.1
POINTS = 6
RADIUS_M = 15


def main() -> None:
    net = TripManager(load_real_traffic()).net
    paths = json.loads(PATHS.read_text())
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [eid for eid, p in paths.items() if p and eid not in out]
    print(f"{len(todo)} links to name")
    for k, eid in enumerate(todo):
        p = paths[eid]
        pick = [p[round(i * (len(p) - 1) / (POINTS - 1))] for i in range(POINTS)]
        coords = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in (_lat_lon(net, x, y) for x, y in pick))
        query = {"overview": "false", "steps": "true", "gaps": "ignore", "radiuses": ";".join([str(RADIUS_M)] * POINTS)}
        try:
            data = _get(OSRM + coords + "?" + urllib.parse.urlencode(query))
        except Exception as err:  # noqa: BLE001 - keep going, the next run retries
            print(eid, "failed:", err)
            time.sleep(PAUSE_S)
            continue
        driven = defaultdict(float)
        for m in data.get("matchings", []):
            for leg in m["legs"]:
                for st in leg["steps"]:
                    if st.get("name") or st.get("ref"):
                        driven[(st.get("name", ""), st.get("ref", ""))] += st["distance"]
        name, ref = max(driven, key=driven.get) if driven else ("", "")
        out[eid] = {"name": name, "ref": ref}
        if k % 25 == 0:
            OUT.write_text(json.dumps(out))
            print(k, eid, name, ref, flush=True)
        time.sleep(PAUSE_S)
    OUT.write_text(json.dumps(out, sort_keys=True))
    print("done", len(out))


if __name__ == "__main__":
    main()
