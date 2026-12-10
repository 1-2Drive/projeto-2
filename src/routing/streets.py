"""Real street geometry of a trip: the road path, the buildings and the neighbouring streets, from OpenStreetMap.

The METR-LA graph only knows where the sensors are, so its edges are straight lines. For the 3D drive each
route's sensors are map-matched to the real road with OSRM (so the path follows the planner's choice without
detours), and the buildings and side streets come from OpenFreeMap vector tiles (OpenStreetMap data, with
building heights). Results are cached in memory and nothing is invented: if a service is unreachable the
caller gets an error.
"""

from __future__ import annotations

import gzip
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import mvt
from .network import Network, to_km

OSRM = "https://router.project-osrm.org/match/v1/driving/"
TILES = "https://tiles.openfreemap.org/planet"
TILE_Z = 14
MATCH_RADIUS_M = 40
MATCH_BATCH = 10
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


class Streets:
    def __init__(self, net: Network) -> None:
        self.net = net
        self._roads: Dict[str, dict] = {}
        self._chunks: Dict[Tuple[str, int], dict] = {}
        self._tiles: Dict[Tuple[int, int], dict] = {}
        self._ver = ""

    def road(self, nodes: Sequence[str]) -> dict:
        """Street path (km plane, metres along it) and street names of the route through `nodes`."""
        key = ",".join(nodes)
        if key in self._roads:
            return self._roads[key]
        if self.net.origin is None:
            raise ValueError("the network has no geographic origin")
        coords = []
        for nid in nodes:
            n = self.net.nodes[nid]
            lat, lon = _lat_lon(self.net, n.x, n.y)
            coords.append(f"{lon:.6f},{lat:.6f}")
        matchings: List[dict] = []
        for i in range(0, max(len(coords) - 1, 1), MATCH_BATCH - 1):  # the public OSRM caps a trace at ~10 points
            part = coords[i:i + MATCH_BATCH]
            if len(part) < 2:
                break
            query = {"overview": "full", "geometries": "geojson", "steps": "true", "gaps": "ignore", "tidy": "true", "radiuses": ";".join([str(MATCH_RADIUS_M)] * len(part))}
            data = _get(OSRM + ";".join(part) + "?" + urllib.parse.urlencode(query))
            if data.get("code") != "Ok" or not data.get("matchings"):
                raise RuntimeError(f"OSRM could not match the route to a road ({data.get('code')})")
            matchings += data["matchings"]
        pts: List[Tuple[float, float]] = []
        names: List[dict] = []
        dist = 0.0
        for m in matchings:  # a route that leaves the road network splits into several matchings
            pts += [_to_xy(self.net, lat, lon) for lon, lat in m["geometry"]["coordinates"]]
            for leg in m["legs"]:
                for st in leg["steps"]:
                    if st.get("name"):
                        names.append({"from_m": round(dist), "name": st["name"], "ref": st.get("ref", "")})
                    dist += st["distance"]
        keep = [pts[0]] + [q for p0, q in zip(pts, pts[1:]) if math.hypot(q[0] - p0[0], q[1] - p0[1]) > 1e-6]
        cum = [0.0]
        for a, b in zip(keep, keep[1:]):
            cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]) * 1000)
        out = {"points": [[round(x, 5), round(y, 5)] for x, y in keep], "cum_m": [round(c, 1) for c in cum], "length_m": round(cum[-1], 1), "streets": names}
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
            return {"buildings": [], "roads": []}
        seg = pts[sel]
        steps = np.hypot(*np.diff(seg, axis=0).T)
        dense = np.concatenate([np.linspace(a, b, max(int(d // 4), 1), endpoint=False) for a, b, d in zip(seg[:-1], seg[1:], steps)] + [seg[-1:]])
        probe = [_lat_lon(self.net, x / 1000, y / 1000) for x, y in dense[:: max(1, len(dense) // 30)]]
        margin = BUILDING_RADIUS_M / 111000
        tiles = {_tile_of(la + dy, lo_ + dx) for la, lo_ in probe for dy in (-margin, margin) for dx in (-margin, margin)}
        buildings: List[dict] = []
        roads: List[dict] = []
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
                        entry: dict = {"ring": [[round(x / 1000, 5), round(y / 1000, 5)] for x, y in xy]}
                        if layer == "building":
                            h = props.get("render_height")
                            entry["height"] = float(h) if h else None
                        else:
                            entry["kind"] = props.get("class")
                        bucket.append(entry)
        result = {"buildings": buildings, "roads": roads}
        self._chunks[key] = result
        return result
