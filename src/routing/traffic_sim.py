"""Simulated traffic of the trip mode and the ML-driven trip session.

World (ground truth): on each edge, probe vehicles follow the IDM car-following model; random
incidents (accidents, roadworks) create a slow zone. Nothing in the planner reads an incident
flag: the planner only sees the ML forecast of each probe's speed (from its own speed and gap),
aggregated per edge. The incident icons are only what the driver would see on the map.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .network import Edge, Network, MIN_SPEED_KMH, astar, diverse_routes, path_minutes
from .traffic_model import TrafficModel

IDM_T, IDM_S0, IDM_A, IDM_B = 1.4, 2.5, 1.2, 2.0
VEH_LEN = 4.5
INCIDENT_RATE_PER_MIN = 0.15
OFFER_MIN_SAVING_MIN = 3.0
SLOW_RATIO, JAM_RATIO = 0.7, 0.35
ZONE_LEN_M = 250.0
ZONE_SPEED = {"accident": 1.5, "roadworks": 7.0}
LABELS = ["fastest", "balanced", "relaxed"]


@dataclass
class Incident:
    id: str
    edge: str
    pos_m: float
    kind: str
    ends_s: float
    started_s: float


class TrafficWorld:
    def __init__(self, net: Network, model: TrafficModel, seed: int = 0):
        self.net, self.model = net, model
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.incidents: List[Incident] = []
        self.pos: Dict[str, np.ndarray] = {}
        self.vel: Dict[str, np.ndarray] = {}
        self.v0: Dict[str, np.ndarray] = {}
        self.past: Dict[str, np.ndarray] = {}
        self.acc: Dict[str, np.ndarray] = {}
        for eid, e in net.edges.items():
            n = int(max(4, min(40, round(10 * e.length_km))))
            self.pos[eid] = np.sort(self.rng.uniform(0, e.length_km * 1000, n))
            self.v0[eid] = e.speed_limit_kmh / 3.6 * self.rng.uniform(0.8, 1.0, n)
            self.vel[eid] = self.v0[eid] * 0.9
            self.past[eid] = self.vel[eid].copy()
            self.acc[eid] = np.zeros(n)
        self.forecast: Dict[str, float] = {}
        self.observed: Dict[str, float] = {}
        self._refresh()

    # ---- ground-truth dynamics -------------------------------------------------
    def _zone(self, eid: str) -> Optional[Incident]:
        return next((i for i in self.incidents if i.edge == eid), None)

    def _advance_edge(self, eid: str, dt: float) -> None:
        length = self.net.edges[eid].length_km * 1000
        order = np.argsort(self.pos[eid])
        pos, v, base = self.pos[eid][order], self.vel[eid][order], self.v0[eid][order]
        past = self.past[eid][order]
        v0 = base.copy()
        zone = self._zone(eid)
        if zone is not None:
            slow = ZONE_SPEED[zone.kind]
            inside = np.abs(pos - zone.pos_m) < ZONE_LEN_M / 2
            approach = (pos < zone.pos_m - ZONE_LEN_M / 2) & (pos > zone.pos_m - ZONE_LEN_M / 2 - 60)
            v0 = np.where(inside, np.minimum(v0, slow), v0)
            v0 = np.where(approach, np.minimum(v0, max(slow, 6.0)), v0)
        n = len(pos)
        lead_pos = np.roll(pos, -1) + np.where(np.arange(n) == n - 1, length, 0)
        lead_v = np.roll(v, -1)
        gap = np.maximum(lead_pos - pos - VEH_LEN, 0.1)
        s_star = IDM_S0 + np.maximum(0, v * IDM_T + v * (v - lead_v) / (2 * math.sqrt(IDM_A * IDM_B)))
        acc = np.clip(IDM_A * (1 - (v / np.maximum(v0, 0.5)) ** 4 - (s_star / gap) ** 2), -6, IDM_A)
        new_v = np.maximum(0.0, v + acc * dt)
        self.pos[eid], self.vel[eid], self.v0[eid] = (pos + new_v * dt) % length, new_v, base
        self.past[eid] = past * 0.7 + new_v * 0.3
        self.acc[eid] = (new_v - v) / dt

    def advance(self, seconds: float, protect: set, refresh: bool = True) -> None:
        dt = 1.0 if seconds <= 60 else 2.0
        steps = max(1, int(seconds / dt))
        for _ in range(steps):
            self.t += dt
            self.incidents = [i for i in self.incidents if i.ends_s > self.t]
            if self.rng.random() < INCIDENT_RATE_PER_MIN * dt / 60.0:
                free = [eid for eid in self.net.edges if eid not in protect and self._zone(eid) is None]
                eid = free[int(self.rng.integers(len(free)))]
                kind = "accident" if self.rng.random() < 0.6 else "roadworks"
                dur = float(self.rng.uniform(12, 30)) * 60
                length = self.net.edges[eid].length_km * 1000
                self.incidents.append(Incident(uuid.uuid4().hex[:6], eid, float(self.rng.uniform(0.3, 0.8) * length), kind, self.t + dur, self.t))
            for eid in self.net.edges:
                self._advance_edge(eid, dt)
        if refresh:
            self._refresh()
        else:
            self._observe()

    # ---- what the planner may see: ML forecasts --------------------------------
    def _observe(self) -> None:
        for eid, v in self.vel.items():
            self.observed[eid] = max(MIN_SPEED_KMH, len(v) / float(np.sum(1.0 / np.maximum(v * 3.6, 0.5))))

    def _refresh(self) -> None:
        """One batched ML forecast for every probe vehicle of the network, then the harmonic mean per edge."""
        self._observe()
        cols, sizes, ids = [], [], list(self.net.edges)
        for eid in ids:
            length = self.net.edges[eid].length_km * 1000
            order = np.argsort(self.pos[eid])
            p, vv = self.pos[eid][order], self.vel[eid][order]
            n = len(p)
            lp = np.roll(p, -1) + np.where(np.arange(n) == n - 1, length, 0)
            lv = np.roll(vv, -1)
            gap = np.minimum(np.maximum(lp - p - VEH_LEN, 0.0), 100.0)
            cols.append(np.column_stack([vv, self.past[eid][order], self.acc[eid][order], gap, lv, vv - lv]))
            sizes.append(n)
        pred = np.clip(self.model.model.predict(np.vstack(cols)), 0.0, None)
        start = 0
        for eid, n in zip(ids, sizes):
            seg = pred[start:start + n]
            start += n
            self.forecast[eid] = max(MIN_SPEED_KMH, n / float(np.sum(1.0 / np.maximum(seg * 3.6, 0.5))))

    def minutes(self, e: Edge) -> float:
        return e.length_km / min(self.forecast[e.id], e.speed_limit_kmh) * 60.0


@dataclass
class Trip:
    id: str
    origin: str
    destination: str
    arrive_by: Optional[float]
    routes: List[dict]
    selected: str
    nodes: List[str]
    idx: int = 0
    frac: float = 0.0
    t_s: float = 0.0
    arrived: bool = False
    offer: Optional[dict] = None
    accepted: int = 0
    declined: int = 0
    declined_sigs: set = field(default_factory=set)


class TripManager:
    def __init__(self, net: Network, model: TrafficModel):
        self.net, self.model = net, model
        self.worlds: Dict[str, TrafficWorld] = {}
        self.trips: Dict[str, Trip] = {}

    # ---- planning ---------------------------------------------------------------
    def _route_json(self, world: TrafficWorld, rid: str, nodes: List[str]) -> dict:
        edges = [self.net.edge_between(a, b) for a, b in zip(nodes, nodes[1:])]
        return {"id": rid, "nodes": nodes, "edges": [e.id for e in edges],
                "length_km": round(sum(e.length_km for e in edges), 2),
                "eta_min": round(path_minutes(self.net, nodes, world.minutes), 1)}

    def plan(self, origin: str, destination: str, arrive_by: Optional[float]) -> dict:
        if origin not in self.net.nodes or destination not in self.net.nodes or origin == destination:
            raise ValueError("origem/destino inválidos")
        world = TrafficWorld(self.net, self.model, seed=int(uuid.uuid4().int % 2**31))
        world.advance(120, set())
        found = diverse_routes(self.net, origin, destination, world.minutes)
        routes = []
        for i, (_, nodes) in enumerate(found):
            r = self._route_json(world, LABELS[min(i, 2)], nodes)
            r["on_time"] = None if arrive_by is None else r["eta_min"] <= arrive_by
            routes.append(r)
        routes.sort(key=lambda r: r["eta_min"])
        for i, r in enumerate(routes):
            r["id"] = r["label"] = LABELS[0] if i == 0 else LABELS[2] if i == len(routes) - 1 else LABELS[1]
        on_time = [r for r in routes if r["on_time"]]
        selected = (on_time[-1] if on_time else routes[0]) if arrive_by is not None else routes[0]
        tid = uuid.uuid4().hex[:10]
        self.worlds[tid] = world
        self.trips[tid] = Trip(tid, origin, destination, arrive_by, routes, selected["id"], list(selected["nodes"]))
        return {"trip_id": tid, "routes": routes, "selected": selected["id"]}

    def select(self, tid: str, rid: str) -> dict:
        trip = self.trips[tid]
        route = next(r for r in trip.routes if r["id"] == rid)
        trip.selected, trip.nodes, trip.idx, trip.frac = rid, list(route["nodes"]), 0, 0.0
        return {"selected": rid}

    # ---- simulation -------------------------------------------------------------
    def step(self, tid: str, seconds: float) -> dict:
        trip, world = self.trips[tid], self.worlds[tid]
        if trip.arrived or trip.offer is not None:
            return self._state(trip, world)
        seconds = float(min(max(seconds, 1.0), 900.0))
        # advance the ego along the route at the observed traffic speed
        remaining, sub = seconds, 10.0
        while remaining > 0 and not trip.arrived:
            dt = min(sub, remaining)
            world.advance(dt, self._protected(trip), refresh=False)
            e = self.net.edge_between(trip.nodes[trip.idx], trip.nodes[trip.idx + 1])
            v = min(world.observed[e.id], e.speed_limit_kmh) / 3.6
            trip.frac += v * dt / (e.length_km * 1000)
            trip.t_s += dt
            remaining -= dt
            while trip.frac >= 1.0 and not trip.arrived:
                trip.frac = trip.frac - 1.0 if trip.idx + 2 < len(trip.nodes) else 1.0
                if trip.idx + 2 >= len(trip.nodes):
                    trip.arrived = True
                else:
                    trip.idx += 1
        world._refresh()
        if not trip.arrived:
            trip.offer = self._maybe_offer(trip, world)
        return self._state(trip, world)

    def _protected(self, trip: Trip) -> set:
        ahead = trip.nodes[trip.idx: trip.idx + 3]
        return {e.id for a, b in zip(ahead, ahead[1:]) for e in [self.net.edge_between(a, b)]}

    def _remaining(self, world: TrafficWorld, nodes: List[str], idx: int, frac: float) -> float:
        first = self.net.edge_between(nodes[idx], nodes[idx + 1])
        return world.minutes(first) * (1 - frac) + path_minutes(self.net, nodes[idx + 1:], world.minutes)

    def _maybe_offer(self, trip: Trip, world: TrafficWorld) -> Optional[dict]:
        end = trip.nodes[trip.idx + 1]
        cur_edge = self.net.edge_between(trip.nodes[trip.idx], end)
        cur = self._remaining(world, trip.nodes, trip.idx, trip.frac)
        best = astar(self.net, end, trip.destination, world.minutes, banned_nodes=frozenset(trip.nodes[: trip.idx + 1]))
        if best is None:
            return None
        new_nodes = trip.nodes[: trip.idx + 1] + best[1]
        sig = tuple(new_nodes)
        new = world.minutes(cur_edge) * (1 - trip.frac) + best[0]
        if new_nodes == trip.nodes or cur - new < OFFER_MIN_SAVING_MIN or sig in trip.declined_sigs:
            return None
        # the slowest stretch of the current route, as forecast by the ML model
        ahead = [self.net.edge_between(a, b) for a, b in zip(trip.nodes[trip.idx + 1:], trip.nodes[trip.idx + 2:])]
        ahead = [e for e in ahead if e.id not in {x.id for x in [self.net.edge_between(a, b) for a, b in zip(new_nodes[trip.idx + 1:], new_nodes[trip.idx + 2:])]}]
        culprit = min(ahead, key=lambda e: world.forecast[e.id] / e.speed_limit_kmh) if ahead else cur_edge
        inc = next((i for i in world.incidents if i.edge == culprit.id), None)
        what = {"accident": "Acidente", "roadworks": "Obras"}.get(inc.kind if inc else "", "Trânsito lento")
        edges = [self.net.edge_between(a, b) for a, b in zip(new_nodes[trip.idx:], new_nodes[trip.idx + 1:])]
        return {
            "id": uuid.uuid4().hex[:8], "saves_min": round(cur - new, 1),
            "reason": f"{what} em {culprit.name}",
            "incident_edge": culprit.id, "current_eta_min": round(cur, 1), "new_eta_min": round(new, 1),
            "sig": sig,
            "new_route": {"id": "alternative", "nodes": new_nodes[trip.idx:], "edges": [e.id for e in edges],
                          "length_km": round(sum(e.length_km for e in edges), 2), "eta_min": round(new, 1)},
        }

    def respond(self, tid: str, offer_id: str, accept: bool) -> dict:
        trip, world = self.trips[tid], self.worlds[tid]
        o = trip.offer
        if o is not None and o["id"] == offer_id:
            if accept:
                trip.nodes = trip.nodes[: trip.idx] + o["new_route"]["nodes"]
                trip.accepted += 1
            else:
                trip.declined_sigs.add(o["sig"])
                trip.declined += 1
            trip.offer = None
        return self._state(trip, world)

    # ---- state ------------------------------------------------------------------
    def _state(self, trip: Trip, world: TrafficWorld) -> dict:
        net = self.net
        i = min(trip.idx, len(trip.nodes) - 2)
        e = net.edge_between(trip.nodes[i], trip.nodes[i + 1])
        forward = e.a == trip.nodes[i]
        x, y, h = e.point_at(trip.frac if forward else 1 - trip.frac)
        if not forward:
            h = (h + 180) % 360
        route_edges = [net.edge_between(a, b) for a, b in zip(trip.nodes[i:], trip.nodes[i + 1:])]
        remaining_km = e.length_km * (1 - trip.frac) + sum(r.length_km for r in route_edges[1:])
        edges = []
        for eid, ed in net.edges.items():
            pred = world.forecast[eid]
            ratio = pred / ed.speed_limit_kmh
            edges.append({"id": eid, "speed_kmh": round(world.observed[eid], 1), "predicted_kmh": round(pred, 1),
                          "free_kmh": ed.speed_limit_kmh, "status": "jam" if ratio < JAM_RATIO else "slow" if ratio < SLOW_RATIO else "free"})
        incidents = []
        for inc in world.incidents:
            ie = net.edges[inc.edge]
            f = inc.pos_m / (ie.length_km * 1000)
            px, py, _ = ie.point_at(f)
            incidents.append({"id": inc.id, "edge": inc.edge, "x": px, "y": py, "kind": inc.kind,
                              "minutes_active": round((world.t - inc.started_s) / 60.0, 1)})
        offer = None
        if trip.offer:
            offer = {k: v for k, v in trip.offer.items() if k != "sig"}
        return {
            "t_s": round(trip.t_s, 1), "arrived": trip.arrived,
            "car": {"x": x, "y": y, "edge": e.id, "heading_deg": h,
                    "speed_kmh": 0.0 if trip.arrived else round(min(world.observed[e.id], e.speed_limit_kmh), 1)},
            "route_id": trip.selected, "route_edges": [r.id for r in route_edges],
            "remaining_km": round(0.0 if trip.arrived else remaining_km, 2),
            "eta_min": 0.0 if trip.arrived else round(self._remaining(world, trip.nodes, i, trip.frac), 1),
            "edges": edges, "incidents": incidents, "offer": offer,
            "summary": {"minutes": round(trip.t_s / 60.0, 1), "accepted": trip.accepted, "declined": trip.declined} if trip.arrived else None,
        }
