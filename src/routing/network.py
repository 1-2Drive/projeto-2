"""Road network of the trip mode (real: METR-LA sensors and their road-network adjacency) and the search over it.

Nodes are the loop detectors of METR-LA at their real coordinates. A directed edge i -> j exists when
the DCRNN adjacency (computed by the dataset authors from road-network distances) links the two
sensors; only the nearest few links of each sensor are kept so the map stays a road graph and not
a web of shortcuts. The network knows no traffic: the travel time of every edge is given by the
caller (it comes from the ML speed forecaster).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

MIN_SPEED_KMH = 2.0
MAX_SPEED_KMH = 130.0  # bound of the A* heuristic (straight line at this speed never overestimates)
LINKS_PER_SENSOR = 5

# Real places of the area (lat, lon) used as origins/destinations; each is snapped to the nearest sensor.
PLACES: List[Tuple[str, float, float]] = [
    ("Downtown LA", 34.0522, -118.2437),
    ("Hollywood", 34.0928, -118.3287),
    ("Koreatown", 34.0617, -118.3010),
    ("Silver Lake", 34.0869, -118.2702),
    ("Glendale", 34.1425, -118.2551),
    ("Burbank", 34.1808, -118.3090),
    ("Universal City", 34.1381, -118.3534),
    ("North Hollywood", 34.1870, -118.3813),
    ("Studio City", 34.1396, -118.3871),
    ("Sherman Oaks", 34.1508, -118.4489),
    ("Van Nuys", 34.1899, -118.4514),
    ("Westwood", 34.0633, -118.4458),
    ("Culver City", 34.0211, -118.3965),
    ("Pasadena", 34.1478, -118.1445),
    ("Sun Valley", 34.2169, -118.3700),
]
PLACE_SNAP_KM = 2.5


@dataclass(frozen=True)
class Node:
    id: str
    name: str
    x: float
    y: float
    kind: str  # "city" or "junction"


@dataclass(frozen=True)
class Edge:
    id: str
    a: str
    b: str
    name: str
    kind: str
    length_km: float
    speed_limit_kmh: float  # free-flow speed of the road (from the data)
    path: Tuple[Tuple[float, float], ...]

    def point_at(self, fraction: float) -> Tuple[float, float, float]:
        """(x, y, heading as the maths angle in degrees, 0 = east, counter-clockwise) at `fraction` of the edge from a to b."""
        (x0, y0), (x1, y1) = self.path[0], self.path[-1]
        f = min(1.0, max(0.0, fraction))
        heading = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 360.0
        return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, heading


@dataclass
class Network:
    nodes: Dict[str, Node] = field(default_factory=dict)
    edges: Dict[str, Edge] = field(default_factory=dict)
    out: Dict[str, List[Tuple[str, str]]] = field(default_factory=dict)  # node -> [(edge id, neighbour)]
    origin: Optional[Tuple[float, float]] = None  # (lat, lon) of the km plane's origin, for real-world look-ups
    geometry: Dict[str, list] = field(default_factory=dict)  # edge id -> real road path (km plane), when known

    def edge_between(self, a: str, b: str) -> Edge:
        for eid, nb in self.out[a]:
            if nb == b:
                return self.edges[eid]
        raise KeyError((a, b))

    def to_json(self) -> dict:
        xs = [n.x for n in self.nodes.values()]
        ys = [n.y for n in self.nodes.values()]
        return {
            "nodes": [{"id": n.id, "name": n.name, "x": round(n.x, 3), "y": round(n.y, 3), "kind": n.kind} for n in self.nodes.values()],
            "edges": [
                {"id": e.id, "a": e.a, "b": e.b, "name": e.name, "kind": e.kind, "length_km": round(e.length_km, 3),
                 "speed_limit_kmh": round(e.speed_limit_kmh, 1), "path": [[round(c, 3) for c in p] for p in e.path]}
                for e in self.edges.values()
            ],
            "coast": [],
            "bounds": {"minX": min(xs), "minY": min(ys), "maxX": max(xs), "maxY": max(ys)},
        }


def to_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> Tuple[np.ndarray, np.ndarray]:
    """Local plane in km (x east, y north) around (lat0, lon0)."""
    return (np.asarray(lon) - lon0) * 111.32 * math.cos(math.radians(lat0)), (np.asarray(lat) - lat0) * 110.57


def build_real_network(sensor_ids: Sequence[str], lat: np.ndarray, lon: np.ndarray, adjacency: np.ndarray,
                       free_flow_kmh: np.ndarray) -> Tuple[Network, Dict[str, int]]:
    """Directed graph over the sensors; returns the network and node id -> sensor column."""
    lat0, lon0 = float(np.mean(lat)), float(np.mean(lon))
    x, y = to_km(lat, lon, lat0, lon0)
    n = len(sensor_ids)
    dist = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    links = []
    for i in range(n):
        cand = [j for j in np.flatnonzero(adjacency[i] > 0) if j != i and dist[i, j] > 0.02]
        links += [(i, int(j)) for j in sorted(cand, key=lambda j: dist[i, j])[:LINKS_PER_SENSOR]]
    graph = csr_matrix((np.ones(len(links)), tuple(zip(*links))), shape=(n, n))
    _, comp = connected_components(graph, directed=True, connection="strong")
    keep = comp == np.bincount(comp).argmax()
    links = [(i, j) for i, j in links if keep[i] and keep[j]]

    place_xy = [(name, *to_km(np.array(la), np.array(lo), lat0, lon0)) for name, la, lo in PLACES]
    city_of: Dict[int, str] = {}
    for name, px, py in place_xy:
        d = np.where(keep, np.hypot(x - px, y - py), np.inf)
        j = int(d.argmin())
        if d[j] <= PLACE_SNAP_KM and j not in city_of:
            city_of[j] = name

    def nearest_place(px: float, py: float) -> str:
        return min(place_xy, key=lambda p: math.hypot(p[1] - px, p[2] - py))[0]

    tertiles = np.quantile(free_flow_kmh[keep], [1 / 3, 2 / 3])
    net, col = Network(origin=(lat0, lon0)), {}
    for i in np.flatnonzero(keep):
        nid = str(sensor_ids[i])
        net.nodes[nid] = Node(nid, city_of.get(int(i), f"Sensor {nid}"), float(x[i]), float(y[i]), "city" if int(i) in city_of else "junction")
        net.out[nid] = []
        col[nid] = int(i)
    for i, j in links:
        a, b = str(sensor_ids[i]), str(sensor_ids[j])
        ff = float(0.5 * (free_flow_kmh[i] + free_flow_kmh[j]))
        kind = "motorway" if ff >= tertiles[1] else "primary" if ff >= tertiles[0] else "secondary"
        eid = f"{a}>{b}"
        name = f"Road near {nearest_place(0.5 * (x[i] + x[j]), 0.5 * (y[i] + y[j]))}"
        edge = Edge(eid, a, b, name, kind, float(dist[i, j]), ff, ((float(x[i]), float(y[i])), (float(x[j]), float(y[j]))))
        net.edges[eid] = edge
        net.out[a].append((eid, b))
    return net, col


TravelTime = Callable[[Edge], float]  # minutes needed to drive the edge end to end


def _heuristic(net: Network, goal: str) -> Callable[[str], float]:
    g = net.nodes[goal]
    return lambda n: math.hypot(net.nodes[n].x - g.x, net.nodes[n].y - g.y) * 60.0 / MAX_SPEED_KMH


HEADING_MIN_KM = 0.1  # shorter links (crossovers between two sensors at the same place) carry no heading of their own
U_TURN_COS = -0.5  # a turn sharper than 120 degrees is a U-turn: a freeway cannot be driven back the other way
ARRIVE_RADIUS_KM = 1.5  # a destination sensor only reachable by turning back: arrive at the closest one around it


def _unit(dx: float, dy: float) -> Tuple[float, float]:
    d = math.hypot(dx, dy) or 1.0
    return dx / d, dy / d


def _end_direction(net: Network, a: str, b: str, at_start: bool) -> Tuple[float, float]:
    """Travel direction where the link a->b starts (or ends): over its first (last) ~150 m of real road, else the
    straight line between the sensors. Cached per link (A* asks for the same ones millions of times); the cache
    follows the geometry dict, so assigning a new one invalidates it."""
    geo_id, cache = net.__dict__.get("_dir_cache", (None, None))
    if geo_id != id(net.geometry):
        cache = {}
        net.__dict__["_dir_cache"] = (id(net.geometry), cache)
    key = (a, b, at_start)
    if key not in cache:
        cache[key] = _compute_end_direction(net, a, b, at_start)
    return cache[key]


def _compute_end_direction(net: Network, a: str, b: str, at_start: bool) -> Tuple[float, float]:
    geo = net.geometry.get(f"{a}>{b}")
    if geo and len(geo) >= 2:
        pts = geo if at_start else geo[::-1]
        far = next((q for q in pts[1:] if math.dist(q, pts[0]) >= 0.15), pts[-1])
        d = _unit(far[0] - pts[0][0], far[1] - pts[0][1])
        return d if at_start else (-d[0], -d[1])
    na, nb = net.nodes[a], net.nodes[b]
    return _unit(nb.x - na.x, nb.y - na.y)


def astar(net: Network, start: str, goal: str, minutes: TravelTime, banned_nodes=frozenset(),
          banned_edges=frozenset(), came_from: Optional[str] = None,
          arrive_radius_km: float = 0.0) -> Optional[Tuple[float, List[str]]]:
    """Cheapest path (minutes, node ids). The heuristic (straight line at the top speed) never overestimates.

    The search never turns back: the state is (node, last link long enough to have a heading), a link starting
    more than 120 degrees away from where that one ends (real road direction when known) is not taken, even
    through a short crossover between the two carriageways, and no sensor is visited twice. `came_from` is the
    node the car arrives from, so a re-plan cannot turn back either. A destination sensor on the carriageway that
    can only be reached by turning back is replaced by the closest sensor within ARRIVE_RADIUS_KM of it."""
    h = _heuristic(net, goal)
    g_node = net.nodes[goal]

    def arrived(n: str) -> bool:
        return n == goal or (arrive_radius_km > 0 and math.hypot(net.nodes[n].x - g_node.x, net.nodes[n].y - g_node.y) <= arrive_radius_km)

    def heading_after(state_ref, a: str, b: str):
        return (a, b) if net.edge_between(a, b).length_km >= HEADING_MIN_KM else state_ref

    bit = net.__dict__.get("_node_bit")
    if bit is None or len(bit) != len(net.nodes):
        bit = net.__dict__["_node_bit"] = {n: 1 << k for k, n in enumerate(net.nodes)}
    ref0 = (came_from, start) if came_from is not None else None
    s0 = (start, ref0)
    best = {s0: 0.0}
    came: Dict[tuple, tuple] = {}
    seen = {s0: bit[start]}  # sensors on the path to each state, as a bit mask
    heap = [(h(start), 0.0, 0, s0)]
    tie = 1
    while heap:
        _, g, _, state = heapq.heappop(heap)
        if g > best.get(state, math.inf):
            continue
        node, ref = state
        if arrived(node):
            path = [state]
            while path[-1] != s0:
                path.append(came[path[-1]])
            return g, [s[0] for s in path[::-1]]
        rdir = _end_direction(net, *ref, at_start=False) if ref is not None else None
        visited = seen[state]
        for eid, nb in net.out[node]:
            if nb in banned_nodes or visited & bit[nb] or (node, nb) in banned_edges:
                continue
            e = net.edges[eid]
            if rdir is not None and e.length_km >= HEADING_MIN_KM:
                d = _end_direction(net, node, nb, at_start=True)
                if rdir[0] * d[0] + rdir[1] * d[1] < U_TURN_COS:
                    continue
            nstate = (nb, heading_after(ref, node, nb))
            ng = g + minutes(e)
            if ng < best.get(nstate, math.inf):
                best[nstate] = ng
                came[nstate] = state
                seen[nstate] = visited | bit[nb]
                heapq.heappush(heap, (ng + h(nb), ng, tie, nstate))
                tie += 1
    if arrive_radius_km == 0:
        return astar(net, start, goal, minutes, banned_nodes, banned_edges, came_from, ARRIVE_RADIUS_KM)
    return None


def path_minutes(net: Network, nodes: Sequence[str], minutes: TravelTime) -> float:
    return sum(minutes(net.edge_between(a, b)) for a, b in zip(nodes, nodes[1:]))


def diverse_routes(net: Network, start: str, goal: str, minutes: TravelTime, count: int = 3, attempts: int = 8,
                   penalty: float = 1.8, max_overlap: float = 0.7,
                   came_from: Optional[str] = None) -> List[Tuple[float, List[str]]]:
    """The cheapest path plus alternatives found with the penalty method.

    After each route, every edge between two sensors of the routes already chosen costs `penalty` times
    more, so the next A* looks for a different road (not just the same road skipping one sensor). Routes
    that still share more than `max_overlap` of their sensors with a chosen one are dropped. The returned
    cost is always the real forecast time, never the penalised one.
    """
    used: set = set()
    chosen: List[Tuple[float, List[str]]] = []

    def cost(e: Edge) -> float:
        return minutes(e) * (penalty if e.a in used and e.b in used else 1.0)

    for _ in range(attempts):
        found = astar(net, start, goal, cost, came_from=came_from)
        if found is None:
            break
        path = found[1]
        used |= set(path)
        nodes = set(path)
        if all(len(nodes & set(c[1])) / len(nodes) <= max_overlap for c in chosen):
            chosen.append((path_minutes(net, path, minutes), path))
        if len(chosen) == count:
            break
    return chosen
