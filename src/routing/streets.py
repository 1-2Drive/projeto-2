"""Real street geometry of a trip: the road path, the buildings and the neighbouring streets, from OpenStreetMap.

The METR-LA graph only knows where the sensors are, so its edges are straight lines. For the 3D drive the route is the
real road geometry of its links (map-matched once with OSRM by scripts/build_edge_paths.py, the same geometry the
maps draw) stitched into one continuous road, and the buildings and side streets come from OpenFreeMap vector tiles (OpenStreetMap data, with
building heights). Results are cached in memory and nothing is invented: if a service is unreachable the
caller gets an error.
"""

from __future__ import annotations

import gzip
import json
import math
import urllib.error
import urllib.request
from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import mvt
from .network import Network, to_km
from .route_geometry import route_path

OSRM = "https://router.project-osrm.org/match/v1/driving/"
TILES = "https://tiles.openfreemap.org/planet"
TILE_Z = 14
MATCH_RADIUS_M = 40
CHUNK_M = 1500.0
BUILDING_RADIUS_M = 130
ROAD_CLEARANCE_M = 10.5
SIDE_ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "minor", "service"}
TIMEOUT_S = 25
USER_AGENT = "predict-to-plan-student-project/1.0"


def _get(url: str, data: bytes | None = None) -> dict:
    req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{e.code} from {url[:60]}: {e.read()[:200].decode('utf8', 'replace')}") from e


def _lat_lon(net: Network, x: float, y: float) -> Tuple[float, float]:
    lat0, lon0 = net.origin
    lat = lat0 + y / 110.57
    return lat, lon0 + x / (111.32 * math.cos(math.radians(lat0)))


def _to_xy(net: Network, lat: float, lon: float) -> Tuple[float, float]:
    x, y = to_km(lat, lon, *net.origin)
    return float(x), float(y)


def _tile_of(lat: float, lon: float) -> Tuple[int, int]:
    n = 2 ** TILE_Z
    return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def _tile_lat_lon(x: int, y: int, px: float, py: float, extent: float) -> Tuple[float, float]:
    n = 2 ** TILE_Z
    lon = (x + px / extent) / n * 360 - 180
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + py / extent) / n))))
    return lat, lon


def _signed_area(ring: list) -> float:
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1])) / 2


def _polylines(feature: dict) -> List[list]:
    """Lines of a road, or the outer rings of a building (holes have the opposite winding and are dropped)."""
    parts = feature["parts"]
    if feature["type"] == 3:
        return [p for p in parts if len(p) >= 4 and _signed_area(p[:-1]) > 0]
    return [p for p in parts if len(p) >= 2]


def _dist_to_path(pts: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Distance (m) of each of `pts` to the nearest point of the densely sampled `path` (both in metres)."""
    d = np.hypot(pts[:, None, 0] - path[None, :, 0], pts[:, None, 1] - path[None, :, 1])
    return d.min(axis=1)


RAMP_JOIN_M = 12.0  # a ramp end this close to the route joins (or leaves) it
RAMP_AWAY_M = 6.0  # ...and the rest of the ramp must lie further away
RAMP_DEDUP_M = 80.0


def _ramp(xy: np.ndarray, path: np.ndarray, path_s: np.ndarray, clipped: tuple) -> dict | None:
    """An OSM motorway link (one-way, drawn in its driving direction) that joins the route (on-ramp, its last
    point on the route) or leaves it (off-ramp, its first point), with where along the route and on which side.
    `clipped` says whether the first/last point lie on a tile edge (a cut, not a real end)."""
    d = np.hypot(xy[:, None, 0] - path[None, :, 0], xy[:, None, 1] - path[None, :, 1])
    near = d.argmin(axis=1)
    dist = d[np.arange(len(xy)), near]
    for kind, end, other in (("on", -1, 0), ("off", 0, -1)):
        if clipped[end] or dist[end] > RAMP_JOIN_M or dist[other] < dist[end] + RAMP_AWAY_M:
            continue
        k = near[end]
        a, b = path[max(k - 2, 0)], path[min(k + 2, len(path) - 1)]
        tangent = (b - a) / (np.hypot(*(b - a)) or 1.0)
        step = xy[end] - xy[end - 1] if kind == "on" else xy[1] - xy[0]
        if float(np.dot(step, tangent)) <= 0.5 * (np.hypot(*step) or 1.0):  # not driven with the route (other carriageway)
            continue
        far = xy[other] - path[k]
        side = -1 if tangent[0] * far[1] - tangent[1] * far[0] > 0 else 1  # +1: on the right of the route
        return {"s_m": round(float(path_s[k]), 1), "kind": kind, "side": side}
    return None


class Streets:
    def __init__(self, net: Network, names: Dict[str, dict] | None = None) -> None:
        self.net = net
        self.names = names or {}  # edge id -> {name, ref} (scripts/build_edge_names.py)
        self._roads: Dict[str, dict] = {}
        self._chunks: Dict[Tuple[str, int], dict] = {}
        self._tiles: Dict[Tuple[int, int], dict] = {}
        self._ver = ""

    def road(self, nodes: Sequence[str]) -> dict:
        """Street path (km plane, metres along it), each node's distance along it and the street names of the route
        through `nodes`: the cleaned real geometry of its links stitched into one road that never turns back
        (route_geometry.route_path), so the 3D drive follows exactly the roads the maps draw."""
        key = ",".join(nodes)
        if key in self._roads:
            return self._roads[key]
        out = route_path(self.net, nodes, self.net.geometry)
        out.pop("_anchor_idx")
        names: List[dict] = []
        for k, (a, b) in enumerate(zip(nodes, nodes[1:])):
            nm = self.names.get(f"{a}>{b}")
            if nm and (nm["name"] or nm["ref"]) and (not names or (names[-1]["name"], names[-1]["ref"]) != (nm["name"], nm["ref"])):
                names.append({"from_m": round(out["anchors_m"][k]), "name": nm["name"], "ref": nm["ref"]})
        if names:
            names[0]["from_m"] = 0
        out["streets"] = names
        self._roads[key] = out
        return out

    def _tile(self, x: int, y: int) -> dict:
        if (x, y) not in self._tiles:
            if not self._ver:
                self._ver = _get(TILES)["tiles"][0].split("/planet/")[1].split("/")[0]
            req = urllib.request.Request(f"{TILES}/{self._ver}/{TILE_Z}/{x}/{y}.pbf", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                raw = resp.read()
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
            self._tiles[(x, y)] = mvt.decode(raw)
        return self._tiles[(x, y)]

    def buildings(self, nodes: Sequence[str], chunk: int) -> dict:
        """Buildings (with their OSM heights) and side streets near one ~1.5 km stretch of the route."""
        key = (",".join(nodes), chunk)
        if key in self._chunks:
            return self._chunks[key]
        road = self.road(nodes)
        lo, hi = chunk * CHUNK_M, (chunk + 1) * CHUNK_M
        cum = np.asarray(road["cum_m"])
        pts = np.asarray(road["points"]) * 1000
        sel = (cum >= lo - 60) & (cum <= hi + 60)
        if sel.sum() < 2:
            return {"buildings": [], "roads": [], "ramps": []}
        seg = pts[sel]
        seg_s = cum[sel]
        steps = np.hypot(*np.diff(seg, axis=0).T)
        dense = np.concatenate([np.linspace(a, b, max(int(d // 4), 1), endpoint=False) for a, b, d in zip(seg[:-1], seg[1:], steps)] + [seg[-1:]])
        dense_s = np.concatenate([np.linspace(a, b, max(int(d // 4), 1), endpoint=False) for a, b, d in zip(seg_s[:-1], seg_s[1:], steps)] + [seg_s[-1:]])
        probe = [_lat_lon(self.net, x / 1000, y / 1000) for x, y in dense[:: max(1, len(dense) // 30)]]
        margin = BUILDING_RADIUS_M / 111000
        tiles = {_tile_of(la + dy, lo_ + dx) for la, lo_ in probe for dy in (-margin, margin) for dx in (-margin, margin)}
        buildings: List[dict] = []
        roads: List[dict] = []
        ramps: List[dict] = []
        seen = set()
        for tx, ty in tiles:
            layers = self._tile(tx, ty)
            for layer, bucket in (("building", buildings), ("transportation", roads)):
                lay = layers.get(layer)
                if not lay:
                    continue
                ext = lay["extent"]
                for f in lay["features"]:
                    props = f["properties"]
                    if layer == "transportation" and props.get("class") not in SIDE_ROADS:
                        continue
                    for ring in _polylines(f):
                        xy = np.array([_to_xy(self.net, *_tile_lat_lon(tx, ty, px, py, ext)) for px, py in ring]) * 1000
                        d = _dist_to_path(xy, dense)
                        if d.min() > BUILDING_RADIUS_M or (layer == "building" and d.min() < ROAD_CLEARANCE_M):
                            continue
                        sig = (layer, round(float(xy[0][0]), 1), round(float(xy[0][1]), 1), len(ring))
                        if sig in seen:
                            continue
                        seen.add(sig)
                        if layer == "transportation" and props.get("ramp") == 1 and props.get("oneway") == 1 and len(ring) >= 2:
                            cut = tuple(not (0 < px < ext and 0 < py < ext) for px, py in (ring[0], ring[-1]))
                            r = _ramp(xy, dense, dense_s, cut)
                            if r and lo <= r["s_m"] < hi and all(abs(r["s_m"] - o["s_m"]) > RAMP_DEDUP_M or r["kind"] != o["kind"] for o in ramps):
                                ramps.append(r)
                        entry: dict = {"ring": [[round(x / 1000, 5), round(y / 1000, 5)] for x, y in xy]}
                        if layer == "building":
                            h = props.get("render_height")
                            entry["height"] = float(h) if h else None
                        else:
                            entry["kind"] = props.get("class")
                        bucket.append(entry)
        result = {"buildings": buildings, "roads": roads, "ramps": sorted(ramps, key=lambda r: r["s_m"])}
        self._chunks[key] = result
        return result
