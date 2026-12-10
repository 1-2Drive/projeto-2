"""Trip sessions over the REAL traffic of METR-LA (replay of the held-out test period).

The ground truth is the dataset itself: the car drives each edge at the speed the sensors really
measured at that moment (linearly interpolated between the 5-minute samples). The planner never
reads the future: at every sample it sees only the speeds up to "now", and the ML forecaster
(+15 min) turns them into the speed expected on every edge. Routes, ETAs and reroute offers all
come from A* / Yen over those forecasts. Nothing is injected: a slow stretch is real congestion.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .network import MIN_SPEED_KMH, Edge, Network, astar, build_real_network, diverse_routes, path_minutes
from .real_traffic import STEP_S, RealTraffic

OFFER_MIN_SAVING_MIN = 1.0
OFFER_MIN_SAVING_PCT = 0.04
SLOW_RATIO, JAM_RATIO = 0.7, 0.4
CONGESTION_RATIO = 0.4
MAX_STEP_S = 30.0
OFFER_CHECK_S = 60.0  # the best alternative is looked for every simulated minute
RUSH_HOURS = (range(7, 10), range(16, 19))
LABELS = ["fastest", "balanced", "relaxed"]


class LiveTraffic:
    """The replay clock plus what the planner may know at that clock."""

    def __init__(self, rt: RealTraffic, net: Network, col: Dict[str, int], start: float):
        self.rt, self.net, self.ds = rt, net, rt.ds
        self.t = float(start)
        self.ia = {eid: col[e.a] for eid, e in net.edges.items()}
        self.ib = {eid: col[e.b] for eid, e in net.edges.items()}
        self.idx = -1
        self.pending: Dict[int, np.ndarray] = {}  # +15 min forecasts waiting for their target sample
        self.err_n, self.err_model, self.err_base = 0, 0.0, 0.0
        self.refresh()

    def advance(self, seconds: float) -> bool:
        """Move the clock; True if a new 5-minute sample became available (forecasts refreshed)."""
        self.t += seconds / STEP_S
        return self.refresh()

    def refresh(self) -> bool:
        idx = int(self.t)
        if idx == self.idx:
            return False
        self.idx = idx
        self.observed_s = self.ds.X[idx]
        lag = int(15 * 60 // STEP_S)
        if self.err_n == 0 and not self.pending:
            # Back-test the hour before the trip starts, so the live check is meaningful from the first second.
            for p in range(idx - lag - 11, idx - lag + 1):
                old = self.rt.forecaster.predict(self.ds, p)[15]
                self.err_n += 1
                self.err_model += float(np.mean(np.abs(old - self.ds.X[p + lag])))
                self.err_base += float(np.mean(np.abs(self.ds.X[p] - self.ds.X[p + lag])))
        if idx - lag in self.pending:  # score the forecast made 15 min ago against what the sensors now read
            old = self.pending.pop(idx - lag)
            self.err_n += 1
            self.err_model += float(np.mean(np.abs(old - self.observed_s)))
            self.err_base += float(np.mean(np.abs(self.ds.X[idx - lag] - self.observed_s)))
        pred = self.rt.forecaster.predict(self.ds, idx)[15]
        self.pending[idx] = np.asarray(pred, dtype=float)
        self.forecast: Dict[str, float] = {}
        self.observed: Dict[str, float] = {}
        for eid in self.net.edges:
            a, b = self.ia[eid], self.ib[eid]
            self.forecast[eid] = max(MIN_SPEED_KMH, 2.0 / (1.0 / pred[a] + 1.0 / pred[b]))
            self.observed[eid] = max(MIN_SPEED_KMH, 2.0 / (1.0 / self.observed_s[a] + 1.0 / self.observed_s[b]))
        return True

    def truth_kmh(self, eid: str) -> float:
        """Speed really measured on the edge now (interpolated between the two samples around the clock)."""
        i, f = int(self.t), self.t - int(self.t)
        row = (1 - f) * self.ds.X[i] + f * self.ds.X[min(i + 1, self.ds.T - 1)]
        a, b = self.ia[eid], self.ib[eid]
        return max(MIN_SPEED_KMH, 2.0 / (1.0 / row[a] + 1.0 / row[b]))

    def minutes(self, e: Edge) -> float:
        return e.length_km / self.forecast[e.id] * 60.0

    def clock(self) -> str:
        return f"{self.ds.index[self.idx] + pd.Timedelta(seconds=(self.t - self.idx) * STEP_S):%a %H:%M}"

    def congestion(self, limit: int = 12) -> List[dict]:
        """Sensors that really read a very low speed (below 40 % of their free-flow) and for how long."""
        ratio = self.observed_s / self.ds.free_flow
        out = []
        for s in np.flatnonzero(ratio < CONGESTION_RATIO):
            k = 0
            while k < 24 and self.idx - k >= 0 and self.ds.X[self.idx - k, s] / self.ds.free_flow[s] < CONGESTION_RATIO:
                k += 1
            out.append((float(ratio[s]), int(s), k))
        return [{"sensor": s, "ratio": r, "minutes": k * STEP_S / 60.0} for r, s, k in sorted(out)[:limit]]


@dataclass
class Trip:
    id: str
    origin: str
    destination: str
    arrive_by: Optional[float]
    routes: List[dict]
    selected: str
    nodes: List[str]
    live: LiveTraffic
    planned_min: float
    idx: int = 0
    frac: float = 0.0
    t_s: float = 0.0
    arrived: bool = False
    offer: Optional[dict] = None
    accepted: int = 0
    declined: int = 0
    last_check_s: float = 0.0
    alt: Optional[dict] = None
    declined_sigs: set = field(default_factory=set)


class TripManager:
    def __init__(self, rt: RealTraffic):
        self.rt = rt
        ds = rt.ds
        self.net, self.col = build_real_network(ds.sensor_ids, ds.lat, ds.lon, ds.adjacency, ds.free_flow)
        self.trips: Dict[str, Trip] = {}
        self.rng = np.random.default_rng()

    def start_step(self, start: Optional[str]) -> float:
        """Replay start: the given timestamp, or a random weekday rush hour of the test period."""
        ds = self.rt.ds
        if start is not None:
            return float(ds.index.get_indexer([pd.Timestamp(start)], method="nearest")[0])
        test = np.arange(ds.t_val, ds.T - 24 * 12)
        hours = ds.index[test].hour
        ok = test[(ds.index[test].dayofweek < 5) & (np.isin(hours, list(RUSH_HOURS[0]) + list(RUSH_HOURS[1])))]
        # among the rush hours, the ones where the network really is congested (top quartile of the share of slow sensors)
        slow = (ds.X[ok] / ds.free_flow < CONGESTION_RATIO).mean(axis=1)
        return float(self.rng.choice(ok[slow >= np.quantile(slow, 0.75)]))

    # ---- planning ---------------------------------------------------------------
    def _route_json(self, live: LiveTraffic, rid: str, nodes: List[str]) -> dict:
        edges = [self.net.edge_between(a, b) for a, b in zip(nodes, nodes[1:])]
        return {"id": rid, "nodes": nodes, "edges": [e.id for e in edges],
                "length_km": round(sum(e.length_km for e in edges), 2),
                "eta_min": round(path_minutes(self.net, nodes, live.minutes), 1)}

    def plan(self, origin: str, destination: str, arrive_by: Optional[float], start: Optional[str] = None) -> dict:
        if origin not in self.net.nodes or destination not in self.net.nodes or origin == destination:
            raise ValueError("origem/destino inválidos")
        live = LiveTraffic(self.rt, self.net, self.col, self.start_step(start))
        found = diverse_routes(self.net, origin, destination, live.minutes)
        if not found:
            raise ValueError("sem rota entre origem e destino")
        routes = []
        for _, nodes in found:
            r = self._route_json(live, "", nodes)
            r["on_time"] = None if arrive_by is None else r["eta_min"] <= arrive_by
            routes.append(r)
        routes.sort(key=lambda r: r["eta_min"])
        for i, r in enumerate(routes):
            r["id"] = r["label"] = LABELS[0] if i == 0 else LABELS[2] if i == len(routes) - 1 else LABELS[1]
        on_time = [r for r in routes if r["on_time"]]
        selected = (on_time[-1] if on_time else routes[0]) if arrive_by is not None else routes[0]
        tid = uuid.uuid4().hex[:10]
        self.trips[tid] = Trip(tid, origin, destination, arrive_by, routes, selected["id"], list(selected["nodes"]), live, selected["eta_min"])
        return {"trip_id": tid, "routes": routes, "selected": selected["id"], "clock": live.clock()}

    def select(self, tid: str, rid: str) -> dict:
        trip = self.trips[tid]
        route = next(r for r in trip.routes if r["id"] == rid)
        trip.selected, trip.nodes, trip.idx, trip.frac, trip.planned_min = rid, list(route["nodes"]), 0, 0.0, route["eta_min"]
        return {"selected": rid}

    # ---- replay -----------------------------------------------------------------
    def step(self, tid: str, seconds: float) -> dict:
        trip, live = self.trips[tid], self.trips[tid].live
        if trip.arrived or trip.offer is not None:
            return self._state(trip)
        remaining = float(min(max(seconds, 1.0), 1800.0))
        while remaining > 0 and not trip.arrived and trip.offer is None:
            dt = min(MAX_STEP_S, remaining)
            trip.t_s += dt
            remaining -= dt
            left_m = dt * live.truth_kmh(self.net.edge_between(trip.nodes[trip.idx], trip.nodes[trip.idx + 1]).id) / 3.6
            while left_m > 0 and not trip.arrived:
                e = self.net.edge_between(trip.nodes[trip.idx], trip.nodes[trip.idx + 1])
                to_end = (1.0 - trip.frac) * e.length_km * 1000
                if left_m < to_end:
                    trip.frac += left_m / (e.length_km * 1000)
                    break
                left_m -= to_end
                if trip.idx + 2 >= len(trip.nodes):
                    trip.arrived, trip.frac = True, 1.0
                else:
                    trip.idx, trip.frac = trip.idx + 1, 0.0
            live.advance(dt)
            if not trip.arrived and trip.t_s - trip.last_check_s >= OFFER_CHECK_S:
                trip.last_check_s = trip.t_s
                trip.offer = self._maybe_offer(trip)
        return self._state(trip)

    def _remaining(self, live: LiveTraffic, nodes: List[str], idx: int, frac: float) -> float:
        first = self.net.edge_between(nodes[idx], nodes[idx + 1])
        return live.minutes(first) * (1 - frac) + path_minutes(self.net, nodes[idx + 1:], live.minutes)

    def _maybe_offer(self, trip: Trip) -> Optional[dict]:
        live = trip.live
        end = trip.nodes[trip.idx + 1]
        cur_edge = self.net.edge_between(trip.nodes[trip.idx], end)
        cur = self._remaining(live, trip.nodes, trip.idx, trip.frac)
        best = astar(self.net, end, trip.destination, live.minutes, banned_nodes=frozenset(trip.nodes[: trip.idx + 1]))
        if best is None:
            return None
        new_nodes = trip.nodes[: trip.idx + 1] + best[1]
        sig = tuple(new_nodes)
        new = live.minutes(cur_edge) * (1 - trip.frac) + best[0]
        saving = cur - new
        trip.alt = {"eta_min": round(new, 1), "saves_min": round(saving, 1), "same_route": new_nodes == trip.nodes}
        if new_nodes == trip.nodes or saving < max(OFFER_MIN_SAVING_MIN, OFFER_MIN_SAVING_PCT * cur) or sig in trip.declined_sigs:
            return None
        keep = {self.net.edge_between(a, b).id for a, b in zip(new_nodes[trip.idx + 1:], new_nodes[trip.idx + 2:])}
        ahead = [e for e in (self.net.edge_between(a, b) for a, b in zip(trip.nodes[trip.idx + 1:], trip.nodes[trip.idx + 2:])) if e.id not in keep]
        culprit = min(ahead, key=lambda e: live.forecast[e.id] / e.speed_limit_kmh) if ahead else cur_edge
        edges = [self.net.edge_between(a, b) for a, b in zip(new_nodes[trip.idx:], new_nodes[trip.idx + 1:])]
        return {
            "id": uuid.uuid4().hex[:8], "saves_min": round(saving, 1),
            "reason": f"Trânsito lento · {culprit.name} · {live.forecast[culprit.id]:.0f} km/h previstos",
            "incident_edge": culprit.id, "current_eta_min": round(cur, 1), "new_eta_min": round(new, 1),
            "sig": sig,
            "new_route": {"id": "alternative", "nodes": new_nodes[trip.idx:], "edges": [e.id for e in edges],
                          "length_km": round(sum(e.length_km for e in edges), 2), "eta_min": round(new, 1)},
        }

    def respond(self, tid: str, offer_id: str, accept: bool) -> dict:
        trip = self.trips[tid]
        o = trip.offer
        if o is not None and o["id"] == offer_id:
            if accept:
                trip.nodes = trip.nodes[: trip.idx] + o["new_route"]["nodes"]
                trip.accepted += 1
            else:
                trip.declined_sigs.add(o["sig"])
                trip.declined += 1
            trip.offer = None
        return self._state(trip)

    # ---- state ------------------------------------------------------------------
    def _state(self, trip: Trip) -> dict:
        net, live = self.net, trip.live
        i = min(trip.idx, len(trip.nodes) - 2)
        e = net.edge_between(trip.nodes[i], trip.nodes[i + 1])
        x, y, h = e.point_at(trip.frac)
        route_edges = [net.edge_between(a, b) for a, b in zip(trip.nodes[i:], trip.nodes[i + 1:])]
        remaining_km = e.length_km * (1 - trip.frac) + sum(r.length_km for r in route_edges[1:])
        edges = []
        for eid, ed in net.edges.items():
            pred, free = live.forecast[eid], ed.speed_limit_kmh
            ratio = pred / free
            edges.append({"id": eid, "speed_kmh": round(live.observed[eid], 1), "predicted_kmh": round(pred, 1),
                          "free_kmh": round(free, 1), "status": "jam" if ratio < JAM_RATIO else "slow" if ratio < SLOW_RATIO else "free"})
        incidents = []
        for c in live.congestion():
            sid = live.ds.sensor_ids[c["sensor"]]
            if sid in net.nodes and net.out[sid]:
                n = net.nodes[sid]
                incidents.append({"id": sid, "edge": net.out[sid][0][0], "x": n.x, "y": n.y,
                                  "kind": "congestion", "minutes_active": round(c["minutes"], 1)})
        offer = {k: v for k, v in trip.offer.items() if k != "sig"} if trip.offer else None
        ahead, dist = [], e.length_km * (1 - trip.frac)
        for r in route_edges[1:]:
            ahead.append((live.forecast[r.id] / r.speed_limit_kmh, r, dist))
            dist += r.length_km
        worst = min(ahead, key=lambda t: t[0]) if ahead else None
        insight = {
            "edge": {"name": e.name, "observed_kmh": round(live.observed[e.id], 1), "predicted_kmh": round(live.forecast[e.id], 1),
                     "free_kmh": round(e.speed_limit_kmh, 1)},
            "ahead": {"slow_edges": sum(1 for t in ahead if t[0] < SLOW_RATIO), "jam_edges": sum(1 for t in ahead if t[0] < JAM_RATIO),
                      "edges": len(ahead),
                      "worst": None if worst is None else {"name": worst[1].name, "predicted_kmh": round(live.forecast[worst[1].id], 1),
                                                          "free_kmh": round(worst[1].speed_limit_kmh, 1), "in_km": round(worst[2], 1)}},
            "forecast_check": {"samples": live.err_n,
                               "mae_kmh": round(live.err_model / live.err_n, 2) if live.err_n else None,
                               "persistence_mae_kmh": round(live.err_base / live.err_n, 2) if live.err_n else None},
            "planner": {"nodes": len(net.nodes), "edges": len(net.edges), "alternatives": len(trip.routes),
                        "best_alternative": trip.alt, "checks_every_s": OFFER_CHECK_S},
        }
        return {
            "insight": insight,
            "t_s": round(trip.t_s, 1), "arrived": trip.arrived, "clock": live.clock(),
            "car": {"x": x, "y": y, "edge": e.id, "heading_deg": h,
                    "speed_kmh": 0.0 if trip.arrived else round(live.truth_kmh(e.id), 1)},
            "route_id": trip.selected, "route_edges": [r.id for r in route_edges],
            "remaining_km": round(0.0 if trip.arrived else remaining_km, 2),
            "eta_min": 0.0 if trip.arrived else round(self._remaining(live, trip.nodes, i, trip.frac), 1),
            "edges": edges, "incidents": incidents, "offer": offer,
            "summary": {"minutes": round(trip.t_s / 60.0, 1), "planned_min": trip.planned_min,
                        "accepted": trip.accepted, "declined": trip.declined} if trip.arrived else None,
        }
