"""Road network of the trip mode, and the search over it (A* and Yen's k shortest paths).

The map is a stylised region (coordinates in km, x east, y north): four corridors between the
two ends plus connectors, so that a trip has several alternative routes and can switch between
them. Long roads are cut into segments of at most MAX_SEGMENT_KM so a traffic incident only
affects a short stretch of the network. The travel time of every edge is given by the caller
(it comes from the ML speed forecaster), the network itself knows no traffic.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

MAX_SEGMENT_KM = 6.0
CURVE_FACTOR = 1.2  # road length over straight distance
SPEED_LIMIT_KMH = {"motorway": 80.0, "primary": 65.0, "secondary": 50.0}
MIN_SPEED_KMH = 2.0

# (id, name, x, y); cities first, then named junctions.
PLACES: List[Tuple[str, str, float, float]] = [
    ("porto", "Porto", 0, 0),
    ("maia", "Maia", -2, 9),
    ("vconde", "Vila do Conde", -7, 15),
    ("povoa", "Póvoa de Varzim", -9, 22),
    ("trofa", "Trofa", 8, 15),
    ("stirso", "Santo Tirso", 16, 17),
    ("famalicao", "Famalicão", 14, 29),
    ("vizela", "Vizela", 30, 24),
    ("guimaraes", "Guimarães", 32, 36),
    ("esposende", "Esposende", -9, 41),
    ("barcelos", "Barcelos", 2, 40),
    ("braga", "Braga", 16, 47),
    ("a3n", "A3 · Nó de Famalicão", 11, 30),
    ("a3m", "A3 · Nó da Trofa", 5, 19),
]

# (name, kind, waypoints)
ROADS: List[Tuple[str, str, List[str]]] = [
    ("A3", "motorway", ["porto", "maia", "a3m", "a3n", "braga"]),
    ("N14", "primary", ["porto", "maia", "trofa", "famalicao", "braga"]),
    ("A7 · EN105", "primary", ["porto", "stirso", "vizela", "guimaraes", "braga"]),
    ("N13 · Litoral", "secondary", ["porto", "vconde", "povoa", "esposende", "barcelos", "braga"]),
    ("EN206", "secondary", ["trofa", "stirso"]),
    ("EN204", "secondary", ["famalicao", "vizela"]),
    ("EN103", "secondary", ["barcelos", "famalicao"]),
    ("EN13", "secondary", ["maia", "vconde"]),
    ("EN14", "secondary", ["a3m", "trofa"]),
    ("EN15", "secondary", ["a3n", "famalicao"]),
]

COAST: List[Tuple[float, float]] = [(-9, -8), (-12, 4), (-12.5, 14), (-14, 24), (-13, 34), (-14, 44), (-12, 54), (-6, 62)]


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
    speed_limit_kmh: float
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

    def edge_between(self, a: str, b: str) -> Edge:
        for eid, nb in self.out[a]:
            if nb == b:
                return self.edges[eid]
        raise KeyError((a, b))

    def to_json(self) -> dict:
        xs = [n.x for n in self.nodes.values()] + [p[0] for p in COAST]
        ys = [n.y for n in self.nodes.values()] + [p[1] for p in COAST]
        return {
            "nodes": [{"id": n.id, "name": n.name, "x": n.x, "y": n.y, "kind": n.kind} for n in self.nodes.values()],
            "edges": [
                {"id": e.id, "a": e.a, "b": e.b, "name": e.name, "kind": e.kind, "length_km": round(e.length_km, 3),
                 "speed_limit_kmh": e.speed_limit_kmh, "path": [list(p) for p in e.path]}
                for e in self.edges.values()
            ],
            "coast": [list(p) for p in COAST],
            "bounds": {"minX": min(xs), "minY": min(ys), "maxX": max(xs), "maxY": max(ys)},
        }


def build_network() -> Network:
    net = Network()
    base = {pid: (name, x, y) for pid, name, x, y in PLACES}
    for pid, (name, x, y) in base.items():
        net.nodes[pid] = Node(pid, name, float(x), float(y), "junction" if pid.startswith("a3") else "city")
        net.out[pid] = []
    seen: Dict[frozenset, str] = {}
    for road, kind, way in ROADS:
        for a, b in zip(way, way[1:]):
            key = frozenset((a, b))
            if key in seen:  # two roads share the stretch: keep the first
                continue
            seen[key] = road
            (_, xa, ya), (_, xb, yb) = base[a], base[b]
            length = math.hypot(xb - xa, yb - ya) * CURVE_FACTOR
            parts = max(1, math.ceil(length / MAX_SEGMENT_KM))
            prev = a
            for k in range(1, parts + 1):
                if k == parts:
                    cur = b
                else:
                    cur = f"{a}-{b}-{k}"
                    f = k / parts
                    net.nodes[cur] = Node(cur, f"{road} km {k}", xa + (xb - xa) * f, ya + (yb - ya) * f, "junction")
                    net.out[cur] = []
                n0, n1 = net.nodes[prev], net.nodes[cur]
                eid = f"{prev}>{cur}"
                edge = Edge(eid, prev, cur, road, kind, length / parts, SPEED_LIMIT_KMH[kind], ((n0.x, n0.y), (n1.x, n1.y)))
                net.edges[eid] = edge
                net.out[prev].append((eid, cur))
                net.out[cur].append((eid, prev))
                prev = cur
    return net


TravelTime = Callable[[Edge], float]  # minutes needed to drive the edge end to end


def _heuristic(net: Network, goal: str, fastest_kmh: float) -> Callable[[str], float]:
    g = net.nodes[goal]
    return lambda n: math.hypot(net.nodes[n].x - g.x, net.nodes[n].y - g.y) * 60.0 / fastest_kmh


def astar(net: Network, start: str, goal: str, minutes: TravelTime, banned_nodes=frozenset(), banned_edges=frozenset(),
          fastest_kmh: float = max(SPEED_LIMIT_KMH.values())) -> Optional[Tuple[float, List[str]]]:
    """Cheapest path (minutes, node ids). The heuristic (straight line at the top speed) never overestimates."""
    h = _heuristic(net, goal, fastest_kmh)
    best = {start: 0.0}
    came: Dict[str, str] = {}
    heap = [(h(start), 0.0, start)]
    while heap:
        _, g, node = heapq.heappop(heap)
        if g > best.get(node, math.inf):
            continue
        if node == goal:
            path = [node]
            while path[-1] != start:
                path.append(came[path[-1]])
            return g, path[::-1]
        for eid, nb in net.out[node]:
            if nb in banned_nodes or (node, nb) in banned_edges:
                continue
            ng = g + minutes(net.edges[eid])
            if ng < best.get(nb, math.inf):
                best[nb] = ng
                came[nb] = node
                heapq.heappush(heap, (ng + h(nb), ng, nb))
    return None


def path_minutes(net: Network, nodes: Sequence[str], minutes: TravelTime) -> float:
    return sum(minutes(net.edge_between(a, b)) for a, b in zip(nodes, nodes[1:]))


def k_shortest(net: Network, start: str, goal: str, minutes: TravelTime, k: int = 3,
               fastest_kmh: float = max(SPEED_LIMIT_KMH.values())) -> List[Tuple[float, List[str]]]:
    """Yen's algorithm: the k cheapest loop-free paths, in increasing cost."""
    first = astar(net, start, goal, minutes, fastest_kmh=fastest_kmh)
    if first is None:
        return []
    found = [first]
    candidates: List[Tuple[float, List[str]]] = []
    while len(found) < k:
        last = found[-1][1]
        for i in range(len(last) - 1):
            spur, root = last[i], last[: i + 1]
            banned_edges = {(p[i], p[i + 1]) for _, p in found if p[: i + 1] == root and len(p) > i + 1}
            banned_edges |= {(b, a) for a, b in banned_edges}
            spur_path = astar(net, spur, goal, minutes, banned_nodes=frozenset(root[:-1]), banned_edges=frozenset(banned_edges), fastest_kmh=fastest_kmh)
            if spur_path is None:
                continue
            total = root[:-1] + spur_path[1]
            cost = path_minutes(net, total, minutes)
            if all(total != c[1] for c in candidates) and all(total != f[1] for f in found):
                candidates.append((cost, total))
        if not candidates:
            break
        candidates.sort(key=lambda c: c[0])
        found.append(candidates.pop(0))
    return found


def diverse_routes(net: Network, start: str, goal: str, minutes: TravelTime, count: int = 3, pool: int = 25,
                   max_overlap: float = 0.6) -> List[Tuple[float, List[str]]]:
    """The cheapest path plus alternatives that share at most `max_overlap` of their length with those already chosen."""
    cand = k_shortest(net, start, goal, minutes, pool)
    chosen: List[Tuple[float, List[str]]] = []
    for cost, path in cand:
        edges = {frozenset(p) for p in zip(path, path[1:])}
        if all(len(edges & {frozenset(p) for p in zip(c[1], c[1][1:])}) / len(edges) <= max_overlap for c in chosen):
            chosen.append((cost, path))
        if len(chosen) == count:
            break
    return chosen
