"""Trip sessions over the REAL traffic of METR-LA (replay of the held-out test period).

The ground truth is the dataset itself: the car drives each edge at the speed the sensors really
measured at that moment (linearly interpolated between the 5-minute samples). The planner never
reads the future: at every sample it sees only the speeds up to "now", and the ML forecaster
(+15 min) turns them into the speed expected on every edge. Routes, ETAs and reroute offers all
come from A* / Yen over those forecasts. Nothing is injected: a slow stretch is real congestion.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .network import MIN_SPEED_KMH, Edge, Network, astar, build_real_network, diverse_routes, path_minutes, to_km
from .pems import Incident, PemsLive, now_la
from .real_traffic import HORIZONS, N_LAGS, STEP_S, RealTraffic

OFFER_MIN_SAVING_MIN = 1.0
OFFER_MIN_SAVING_PCT = 0.04
SLOW_RATIO, JAM_RATIO = 0.7, 0.4
CONGESTION_RATIO = 0.4
MAX_STEP_S = 30.0
OFFER_TIMEOUT_S = 20.0  # like Waze, an unanswered offer keeps the current route
FIRST_REPLAN_S = 60.0  # the replay starts this long before the next 5-minute sample, so the first re-plan comes soon
REPLAY_STEP_S = 1.0  # trip seconds the app advances per 1 s poll (TRIP_STEP_SECONDS in the web app): real time
SLOWDOWN_LOOKBACK = 3  # samples (15 min): a sudden real drop, the speed-only analogue of incident detection
SLOWDOWN_RATIO, SLOWDOWN_KMH, SLOWDOWN_FREE = 0.5, 30.0, 0.5
MINE_CANDIDATES = 250
RUSH_HOURS = (range(7, 10), range(16, 19))
LABELS = ["fastest", "balanced", "relaxed"]
EDGE_PATHS = Path("data/processed/metr_la_edge_paths.json")  # real road geometry of the links (build_edge_paths.py)
FLOW_PROFILE = Path("data/processed/metr_la_flow_profile.npz")  # PeMS flow and lanes per sensor (build_flow_profile.py)


class FlowProfile:
    """Typical flow (veh/h, all lanes) of each sensor by weekday and 5-minute slot, and its lane count (PeMS D7).

    METR-LA measures speed only; the flow of the same stations (LargeST, 2019, same months) says how many cars
    pass, so the 3D drive can show the real traffic density (flow / speed) instead of a guess."""

    def __init__(self, sensor_ids: List[str], path: Path = FLOW_PROFILE):
        z = np.load(path, allow_pickle=False)
        pos = {str(s): k for k, s in enumerate(z["ids"])}
        order = [pos[s] for s in sensor_ids]
        self.flow = z["flow_vph"][order].reshape(len(order), -1)  # sensors x (7*288), Monday 00:00 first
        self.lanes = z["lanes"][order].astype(int)
        self.source = str(z["source"])

    def at(self, when: pd.Timestamp) -> np.ndarray:
        """Flow of every sensor at `when` (weekday and time of day), interpolated between 5-minute slots."""
        slots = self.flow.shape[1]
        pos = (when.day_of_week * 1440 + when.hour * 60 + when.minute + when.second / 60) / 5
        i, f = int(pos) % slots, pos - int(pos)
        return (1 - f) * self.flow[:, i] + f * self.flow[:, (i + 1) % slots]


class LiveTraffic:
    """The replay clock plus what the planner may know at that clock."""

    def __init__(self, rt: RealTraffic, net: Network, col: Dict[str, int], start: float, forecast=None, ds=None):
        self.rt, self.net, self.ds = rt, net, rt.ds if ds is None else ds
        self.forecast_at = forecast or (lambda i: self.rt.forecaster.predict(self.ds, i)[15])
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
        # Summed steps must not miss a sample by float rounding; live, the clock may run past the newest sample.
        idx = min(int(self.t + 1e-9), self.ds.T - 1)
        if idx == self.idx:
            return False
        self.idx = idx
        self.observed_s = self.ds.X[idx]
        lag = int(15 * 60 // STEP_S)
        if self.err_n == 0 and not self.pending:
            # Back-test the hour before the trip starts, so the live check is meaningful from the first second.
            for p in range(max(idx - lag - 11, N_LAGS - 1), idx - lag + 1):
                old = self.forecast_at(p)
                self.err_n += 1
                self.err_model += float(np.mean(np.abs(old - self.ds.X[p + lag])))
                self.err_base += float(np.mean(np.abs(self.ds.X[p] - self.ds.X[p + lag])))
        if idx - lag in self.pending:  # score the forecast made 15 min ago against what the sensors now read
            old = self.pending.pop(idx - lag)
            self.err_n += 1
            self.err_model += float(np.mean(np.abs(old - self.observed_s)))
            self.err_base += float(np.mean(np.abs(self.ds.X[idx - lag] - self.observed_s)))
        pred = self.forecast_at(idx)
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
        i = min(int(self.t), self.ds.T - 1)
        f = min(self.t - i, 1.0)
        row = (1 - f) * self.ds.X[i] + f * self.ds.X[min(i + 1, self.ds.T - 1)]
        a, b = self.ia[eid], self.ib[eid]
        return max(MIN_SPEED_KMH, 2.0 / (1.0 / row[a] + 1.0 / row[b]))

    def minutes(self, e: Edge) -> float:
        return e.length_km / self.forecast[e.id] * 60.0

    def now(self) -> pd.Timestamp:
        return self.ds.index[self.idx] + pd.Timedelta(seconds=(self.t - self.idx) * STEP_S)

    def clock(self) -> str:
        return f"{self.now():%a %H:%M}"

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

    def slowdowns(self) -> List[dict]:
        """Sensors whose measured speed suddenly collapsed in the last 15 min (halved, by 30+ km/h, now under half of
        free flow): the signature incident-detection algorithms look for. Only measured data, no labels invented."""
        if self.idx < SLOWDOWN_LOOKBACK:
            return []
        before, now = self.ds.X[self.idx - SLOWDOWN_LOOKBACK], self.observed_s
        hit = (now <= SLOWDOWN_RATIO * before) & (before - now >= SLOWDOWN_KMH) & (now < SLOWDOWN_FREE * self.ds.free_flow)
        return [{"sensor": int(s), "before_kmh": float(before[s]), "now_kmh": float(now[s])} for s in np.flatnonzero(hit)]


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
    gap: float = 0.0  # minutes the driver already accepted to lose against the best route (0 after a reroute)
    replan: Optional[dict] = None
    replans: int = 0
    last_fc: Dict[str, float] = field(default_factory=dict)
    replay: Optional[dict] = None
    is_live: bool = False


CHP_SNAP_KM = 0.15  # a CHP incident further than this from every sensor link is not on the network
CHP_DIRECTION = re.compile(r"\b(?:I|SR|US|HWY|RT)?-?\d{1,3}\s+([NSEW])\b", re.I)
CHP_ACCIDENT = re.compile(r"collision|^11(?:79|80|81|82|83)|^2000[12]", re.I)


def snap_incidents(net: Network, incidents: List[Incident], max_km: float = CHP_SNAP_KM) -> List[dict]:
    """Each CHP incident on the nearest sensor link (its real road geometry) within ``max_km`` whose direction of
    travel matches the incident's carriageway ("I405 N / ..."), with the point on that road and its fraction."""
    if not incidents or net.origin is None:
        return []
    segs = []
    for eid, e in net.edges.items():
        pts = np.asarray(net.geometry.get(eid) or e.path, dtype=float)
        if len(pts) < 2:
            continue
        d = np.diff(pts, axis=0)
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
        for k in range(len(d)):
            segs.append((eid, pts[k], d[k], cum[k], cum[-1]))
    p0 = np.array([s[1] for s in segs])
    dv = np.array([s[2] for s in segs])
    ln2 = np.maximum((dv ** 2).sum(1), 1e-12)
    out = []
    for inc in incidents:
        x, y = to_km(np.array(inc.lat), np.array(inc.lon), *net.origin)
        t = np.clip(((x - p0[:, 0]) * dv[:, 0] + (y - p0[:, 1]) * dv[:, 1]) / ln2, 0, 1)
        q = p0 + t[:, None] * dv
        dist = np.hypot(q[:, 0] - x, q[:, 1] - y)
        m = CHP_DIRECTION.search(inc.where)
        if m:
            axis = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}[m.group(1).upper()]
            dist = np.where(dv[:, 0] * axis[0] + dv[:, 1] * axis[1] > 0, dist, np.inf)
        k = int(np.argmin(dist))
        if dist[k] > max_km:
            continue
        eid, _, _, c0, total = segs[k]
        frac = float((c0 + t[k] * np.sqrt(ln2[k])) / total) if total > 0 else 0.0
        out.append({**inc.to_json(), "edge": eid, "x": float(q[k, 0]), "y": float(q[k, 1]), "frac": round(frac, 3),
                    "kind": "accident" if CHP_ACCIDENT.search(inc.kind) else "hazard", "source": "CHP"})
    return out


class TripManager:
    def __init__(self, rt: RealTraffic):
        self.rt = rt
        ds = rt.ds
        self.net, self.col = build_real_network(ds.sensor_ids, ds.lat, ds.lon, ds.adjacency, ds.free_flow)
        if EDGE_PATHS.exists():  # the planner then never turns back on the real road
            self.net.geometry = {k: v for k, v in json.loads(EDGE_PATHS.read_text()).items() if v and k in self.net.edges}
        self.flow = FlowProfile(ds.sensor_ids) if FLOW_PROFILE.exists() else None
        self.trips: Dict[str, Trip] = {}
        self.rng = np.random.default_rng()
        self._eids = list(self.net.edges)
        self._ia = np.array([self.col[self.net.edges[e].a] for e in self._eids])
        self._ib = np.array([self.col[self.net.edges[e].b] for e in self._eids])
        self._len = np.array([self.net.edges[e].length_km for e in self._eids])
        self._fc: Dict[int, np.ndarray] = {}
        self.feed: Optional[PemsLive] = None  # live PeMS + CHP (attach_live), for trips that start now
        self._live_fc: Dict[int, np.ndarray] = {}
        self._chp: tuple = (None, [])
        self.starts = self._congested_starts()
        self.prefetch(np.concatenate([self.starts + k for k in range(3)]))

    # ---- forecasts (+15 min, batched and cached per 5-minute sample) ---------------
    def prefetch(self, idxs) -> None:
        ds = self.rt.ds
        need = np.array(sorted({int(i) for i in idxs if int(i) not in self._fc and 0 <= int(i) < ds.T}), dtype=int)
        model = self.rt.forecaster.models[15]
        for part in np.array_split(need, max(1, len(need) // 300)) if need.size else []:
            pred = np.clip(model.predict(ds.features(part, HORIZONS[15])), 2.0, 130.0).reshape(len(part), ds.S)
            self._fc.update({int(i): row for i, row in zip(part, pred)})

    def forecast(self, idx: int) -> np.ndarray:
        if idx not in self._fc:
            self.prefetch([idx])
        return self._fc[idx]

    def _minutes_fn(self, sensor_kmh: np.ndarray):
        v = np.maximum(MIN_SPEED_KMH, 2.0 / (1.0 / sensor_kmh[self._ia] + 1.0 / sensor_kmh[self._ib]))
        table = dict(zip(self._eids, self._len / v * 60.0))
        return lambda e: table[e.id]

    def _congested_starts(self) -> np.ndarray:
        """Weekday rush hours of the test period where the network really is congested (top quartile of slow sensors)."""
        ds = self.rt.ds
        test = np.arange(ds.t_val, ds.T - 24 * 12)
        hours = ds.index[test].hour
        ok = test[(ds.index[test].day_of_week < 5) & (np.isin(hours, list(RUSH_HOURS[0]) + list(RUSH_HOURS[1])))]
        slow = (ds.X[ok] / ds.free_flow < CONGESTION_RATIO).mean(axis=1)
        return ok[slow >= np.quantile(slow, 0.75)]

    @staticmethod
    def _choose(etas: List[float], arrive_by: Optional[float]) -> int:
        """Index of the route the planner picks: the fastest, or with a deadline the slowest one still on time."""
        if arrive_by is None:
            return int(np.argmin(etas))
        on_time = [i for i, e in enumerate(etas) if e <= arrive_by]
        return max(on_time, key=lambda i: etas[i]) if on_time else int(np.argmin(etas))

    @staticmethod
    def _needed(cur_min: float) -> float:
        return max(OFFER_MIN_SAVING_MIN, OFFER_MIN_SAVING_PCT * cur_min)

    def _pick_start(self, origin: str, destination: str, arrive_by: Optional[float]):
        """A real moment of the test period at which, at the next 5-minute sample, the forecasts make another route
        clearly better than the one the planner picks now; among those, the one with the biggest real saving. Each
        candidate is confirmed by a dry run of the replay itself. Nothing is altered: the replay just starts there,
        so the re-planning has something real to react to. Falls back to any congested rush hour."""
        scored = []
        for idx in self.rng.permutation(self.starts)[:MINE_CANDIDATES]:
            idx = int(idx)
            f0 = self._minutes_fn(self.forecast(idx))
            if arrive_by is None:  # the planner takes the fastest route: one A*, the alternatives only for the winners
                fastest = astar(self.net, origin, destination, f0)
                if fastest is None:
                    continue
                found, gap, nodes = None, 0.0, fastest[1]
            else:
                found = diverse_routes(self.net, origin, destination, f0)
                if len(found) < 2:
                    continue
                etas = [c for c, _ in found]
                k_sel = self._choose(etas, arrive_by)
                gap = etas[k_sel] - min(etas)
                nodes = found[k_sel][1]
            if len(nodes) < 3:
                continue
            first = self.net.edge_between(nodes[0], nodes[1])
            f1 = self._minutes_fn(self.forecast(idx + 1))
            cur = path_minutes(self.net, nodes[1:], f1)
            best = astar(self.net, nodes[1], destination, f1, banned_nodes={origin}, came_from=origin)
            if best is not None:
                saving = cur - best[0] - gap
                if saving >= self._needed(cur + f1(first)) and (found or len(diverse_routes(self.net, origin, destination, f0)) >= 2):
                    scored.append((saving, idx))
        for _, idx in sorted(scored, reverse=True)[:12]:
            if self._offers_first(origin, destination, arrive_by, idx):
                return idx, 1
        return int(self.rng.choice(self.starts)), 0

    def _offers_first(self, origin: str, destination: str, arrive_by: Optional[float], idx: int) -> bool:
        """Dry run of the replay itself up to its first re-plan: does the real replanner offer a reroute there?"""
        trip = self._build(origin, destination, arrive_by, idx, 1)
        if trip is None:
            return False
        for _ in range(int(FIRST_REPLAN_S / REPLAY_STEP_S) + 2):  # exactly as the app polls
            self._advance(trip, REPLAY_STEP_S)
            if trip.replan is not None:
                break
        return trip.offer is not None

    # ---- planning ---------------------------------------------------------------
    def _route_json(self, live: LiveTraffic, rid: str, nodes: List[str]) -> dict:
        edges = [self.net.edge_between(a, b) for a, b in zip(nodes, nodes[1:])]
        return {"id": rid, "nodes": nodes, "edges": [e.id for e in edges],
                "length_km": round(sum(e.length_km for e in edges), 2),
                "eta_min": round(path_minutes(self.net, nodes, live.minutes), 1)}

    def plan(self, origin: str, destination: str, arrive_by: Optional[float], start: Optional[str] = None,
             live: bool = False) -> dict:
        if origin not in self.net.nodes or destination not in self.net.nodes or origin == destination:
            raise ValueError("origem/destino inválidos")
        ds = self.rt.ds
        if live:
            if self.feed is None or not self.feed.ready:
                raise ValueError("live PeMS data not available yet")
            idx, k = -1, 0
        elif start is not None:
            idx, k = int(ds.index.get_indexer([pd.Timestamp(start)], method="nearest")[0]), 0
        else:
            idx, k = self._pick_start(origin, destination, arrive_by)
        trip = self._build(origin, destination, arrive_by, idx, k)
        if trip is None:
            raise ValueError("sem rota entre origem e destino")
        self.trips[trip.id] = trip
        return {"trip_id": trip.id, "routes": trip.routes, "selected": trip.selected, "clock": trip.live.clock(),
                "replay": trip.replay}

    def _build(self, origin: str, destination: str, arrive_by: Optional[float], idx: int, k: int) -> Optional[Trip]:
        if idx < 0:  # now, on the live feed: the clock is the real time of Los Angeles
            view = self.feed.view
            ahead = max(0.0, (now_la() - view.index[-1]).total_seconds() / STEP_S)
            live = LiveTraffic(self.rt, self.net, self.col, view.T - 1 + ahead, self.live_forecast, ds=view)
        else:
            lag = int(15 * 60 // STEP_S)
            self.prefetch(range(idx - lag - 11, idx + 8))
            live = LiveTraffic(self.rt, self.net, self.col, idx + 1 - FIRST_REPLAN_S / STEP_S, self.forecast)
        found = diverse_routes(self.net, origin, destination, live.minutes)
        if not found:
            return None
        routes = []
        for _, nodes in found:
            r = self._route_json(live, "", nodes)
            r["on_time"] = None if arrive_by is None else r["eta_min"] <= arrive_by
            routes.append(r)
        routes.sort(key=lambda r: r["eta_min"])
        for i, r in enumerate(routes):
            r["id"] = r["label"] = LABELS[0] if i == 0 else LABELS[2] if i == len(routes) - 1 else LABELS[1]
        selected = routes[self._choose([r["eta_min"] for r in routes], arrive_by)]
        tid = uuid.uuid4().hex[:10]
        if idx < 0:
            c = self.feed.view.counts()
            replay = {"start": live.clock(), "live": True, "model": self.feed.model_info["name"],
                      "reason": (f"Live PeMS District 7 sensors: {c['measured']} measured now, {c['imputed']} PeMS-imputed, "
                                 f"{c['fallback']} last value / usual speed")}
        else:
            replay = {"start": live.clock(),
                      "reason": (f"Real moment of the test period: the sensors' data changes the best route within {5 * k} min"
                                 if k else "Real congested rush hour of the test period")}
        return Trip(tid, origin, destination, arrive_by, routes, selected["id"], list(selected["nodes"]), live,
                    selected["eta_min"], gap=selected["eta_min"] - routes[0]["eta_min"], replay=replay, is_live=idx < 0)

    # ---- live (PeMS now + CHP) -----------------------------------------------------
    def bbox(self, margin: float = 0.05) -> tuple:
        ds = self.rt.ds
        return (float(ds.lat.min()) - margin, float(ds.lat.max()) + margin, float(ds.lon.min()) - margin, float(ds.lon.max()) + margin)

    def attach_live(self, feed: PemsLive) -> None:
        self.feed = feed

    def live_forecast(self, idx: int) -> np.ndarray:
        """+15 min forecast from the live sensors' last hour (rows never change once added): the model retrained on PeMS
        2026 when scripts/validate_pems_2026.py saved it, else the METR-LA 2012 one."""
        if idx not in self._live_fc:
            view = self.feed.view
            model = self.feed.model if self.feed.model is not None else self.rt.forecaster.models[15]
            pred = model.predict(view.features(np.array([idx]), HORIZONS[15]))
            self._live_fc[idx] = np.clip(pred, 2.0, 130.0)
        return self._live_fc[idx]

    def live_status(self) -> dict:
        return {"available": False, "error": "live feed not started"} if self.feed is None else self.feed.status()

    def chp_incidents(self) -> List[dict]:
        if self.feed is None:
            return []
        raw = self.feed.incidents
        if self._chp[0] is not raw:  # snap once per CHP refresh
            self._chp = (raw, snap_incidents(self.net, raw))
        return self._chp[1]

    def select(self, tid: str, rid: str) -> dict:
        trip = self.trips[tid]
        route = next(r for r in trip.routes if r["id"] == rid)
        trip.selected, trip.nodes, trip.idx, trip.frac, trip.planned_min = rid, list(route["nodes"]), 0, 0.0, route["eta_min"]
        trip.gap = route["eta_min"] - min(r["eta_min"] for r in trip.routes)
        return {"selected": rid}

    # ---- replay -----------------------------------------------------------------
    def step(self, tid: str, seconds: float) -> dict:
        """Advance the replay; the car keeps driving while an offer waits for an answer (it expires like in Waze)."""
        trip = self.trips[tid]
        if not trip.arrived:
            self._advance(trip, seconds)
        return self._state(trip)

    def _advance(self, trip: Trip, seconds: float) -> None:
        live = trip.live
        remaining = float(min(max(seconds, 1.0), 1800.0))
        had_offer = trip.offer is not None
        while remaining > 0 and not trip.arrived:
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
            if trip.offer is not None and (trip.t_s - trip.offer["t_s"] > OFFER_TIMEOUT_S or trip.idx != trip.offer["idx"]):
                self._close_offer(trip, accept=False)
            if live.advance(dt) and not trip.arrived:
                self._replan(trip)
            if trip.offer is not None and not had_offer:
                break  # hand the new offer to the driver now

    def _remaining(self, live: LiveTraffic, nodes: List[str], idx: int, frac: float) -> float:
        first = self.net.edge_between(nodes[idx], nodes[idx + 1])
        return live.minutes(first) * (1 - frac) + path_minutes(self.net, nodes[idx + 1:], live.minutes)

    def _replan(self, trip: Trip) -> None:
        """Every new 5-minute sample: the forecaster refreshes every road, and A* (penalty method) recomputes up to three
        routes from the next sensor to the destination. A reroute is offered when one beats the current route by more
        than the driver already accepted plus a minimum saving."""
        net, live, i = self.net, trip.live, trip.idx
        cur_edge = net.edge_between(trip.nodes[i], trip.nodes[i + 1])
        head = live.minutes(cur_edge) * (1 - trip.frac)
        rest = trip.nodes[i + 1:]
        cur = head + path_minutes(net, rest, live.minutes)
        behind = set(trip.nodes[: i + 1])
        cands = [{"nodes": rest, "eta": cur, "current": True}]
        if len(rest) > 1:
            found = diverse_routes(net, rest[0], trip.destination, live.minutes, came_from=trip.nodes[i])
            fwd = astar(net, rest[0], trip.destination, live.minutes, banned_nodes=behind, came_from=trip.nodes[i])
            for c, nodes in ([fwd] if fwd else []) + found:
                if nodes != rest and not behind & set(nodes) and all(nodes != c2["nodes"] for c2 in cands):
                    cands.append({"nodes": nodes, "eta": head + c, "current": False})
            cands = cands[:3]
        cands.sort(key=lambda c: c["eta"])
        best = cands[0]
        saving = cur - best["eta"]
        need = trip.gap + self._needed(cur)
        offer = not best["current"] and saving >= need and trip.offer is None
        trip.replans += 1

        def edges_of(nodes):
            return [cur_edge] + [net.edge_between(a, b) for a, b in zip(nodes, nodes[1:])]

        if offer:
            keep = {e.id for e in edges_of(best["nodes"])}
            ahead = [e for e in edges_of(rest)[1:] if e.id not in keep] or [cur_edge]
            culprit = min(ahead, key=lambda e: live.forecast[e.id] / e.speed_limit_kmh)
            was = trip.last_fc.get(culprit.id)
            now = live.forecast[culprit.id]
            change = f"fell from {was:.0f} to {now:.0f} km/h" if was is not None and was - now >= 1 else f"is {now:.0f} km/h"
            why = f"The +15 min forecast on {culprit.name} {change} (free flow {culprit.speed_limit_kmh:.0f})."
            if trip.is_live:
                chp = next((c for c in self.chp_incidents() if c["edge"] in {e.id for e in edges_of(rest)}), None)
                if chp is not None:
                    why += f" CHP reports on your route: {chp['type']} ({chp['where']}, {chp['time']})."
            new_nodes = trip.nodes[: i + 1] + best["nodes"]
            new_edges = edges_of(best["nodes"])
            trip.offer = {
                "id": uuid.uuid4().hex[:8], "saves_min": round(saving, 1), "reason": why,
                "incident_edge": culprit.id, "current_eta_min": round(cur, 1), "new_eta_min": round(best["eta"], 1),
                "t_s": trip.t_s, "idx": i,
                "new_route": {"id": "alternative", "nodes": new_nodes[i:], "edges": [e.id for e in new_edges],
                              "length_km": round(sum(e.length_km for e in new_edges), 2), "eta_min": round(best["eta"], 1)},
            }
        elif best["current"]:
            nxt = cands[1]["eta"] - cur if len(cands) > 1 else None
            why = "Your route is still the fastest" + (f" (next best +{nxt:.1f} min)." if nxt is not None else ".")
        else:
            why = f"Another route saves {saving:.1f} min, less than the {need:.1f} min needed to switch."
        trip.last_fc = dict(live.forecast)
        trip.replan = {
            "n": trip.replans, "clock": live.clock(), "decision": "offer" if offer else "keep", "why": why,
            "saves_min": round(saving, 1), "needed_min": round(need, 1),
            "candidates": [{"edges": [e.id for e in edges_of(c["nodes"])], "eta_min": round(c["eta"], 1),
                            "length_km": round(sum(e.length_km for e in edges_of(c["nodes"])) - cur_edge.length_km * trip.frac, 1),
                            "current": c["current"]} for c in cands],
        }

    def _close_offer(self, trip: Trip, accept: bool) -> None:
        o = trip.offer
        if accept:
            trip.nodes = trip.nodes[: trip.idx] + o["new_route"]["nodes"]
            trip.accepted += 1
            trip.gap = 0.0
        else:
            trip.declined += 1
            trip.gap = o["saves_min"]  # only offer again if the alternative gets even better
        trip.offer = None

    def respond(self, tid: str, offer_id: str, accept: bool) -> dict:
        trip = self.trips[tid]
        if trip.offer is not None and trip.offer["id"] == offer_id:
            self._close_offer(trip, accept)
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
        flow = None if self.flow is None else self.flow.at(live.now())
        for eid, ed in net.edges.items():
            obs, free = live.observed[eid], ed.speed_limit_kmh
            ratio = obs / free
            row = {"id": eid, "speed_kmh": round(obs, 1), "predicted_kmh": round(live.forecast[eid], 1),
                   "free_kmh": round(free, 1), "status": "jam" if ratio < JAM_RATIO else "slow" if ratio < SLOW_RATIO else "free"}
            if flow is not None:
                a, b = live.ia[eid], live.ib[eid]
                row["flow_vph"] = round(float(flow[a] + flow[b]) / 2)
                row["net_vph"] = round(float(flow[b] - flow[a]))  # joining minus leaving traffic (ramps) on the link
                row["lanes"] = int(min(self.flow.lanes[a], self.flow.lanes[b]))
            edges.append(row)
        incidents, seen = [], set()
        for c in live.slowdowns():
            sid = live.ds.sensor_ids[c["sensor"]]
            if sid in net.nodes and net.out[sid]:
                n = net.nodes[sid]
                seen.add(sid)
                incidents.append({"id": sid, "edge": net.out[sid][0][0], "x": n.x, "y": n.y, "kind": "slowdown",
                                  "speed_kmh": round(c["now_kmh"]), "before_kmh": round(c["before_kmh"]),
                                  "minutes_active": SLOWDOWN_LOOKBACK * STEP_S / 60.0})
        for c in live.congestion():
            sid = live.ds.sensor_ids[c["sensor"]]
            if sid in net.nodes and net.out[sid] and sid not in seen:
                n = net.nodes[sid]
                incidents.append({"id": sid, "edge": net.out[sid][0][0], "x": n.x, "y": n.y, "kind": "congestion",
                                  "speed_kmh": round(float(live.observed_s[c["sensor"]])),
                                  "minutes_active": round(c["minutes"], 1)})
        if trip.is_live:  # real incidents CHP has open right now, on the sensor link they are on
            now = now_la()
            for c in self.chp_incidents():
                try:
                    age = max(0.0, (now - pd.Timestamp(datetime.strptime(c["time"], "%b %d %Y %I:%M%p"))).total_seconds() / 60)
                except ValueError:
                    age = 0.0
                incidents.append({**c, "speed_kmh": round(live.observed[c["edge"]]), "minutes_active": round(age)})
        offer = None
        if trip.offer:
            offer = {k: v for k, v in trip.offer.items() if k not in ("t_s", "idx")}
            offer["expires_in_s"] = round(max(OFFER_TIMEOUT_S - (trip.t_s - trip.offer["t_s"]), 0.0))
        ahead, dist = [], e.length_km * (1 - trip.frac)
        for r in route_edges[1:]:
            ahead.append((live.observed[r.id] / r.speed_limit_kmh, r, dist))
            dist += r.length_km
        worst = min(ahead, key=lambda t: t[0]) if ahead else None
        near, km = [e] + [t[1] for t in ahead], 0.0
        horizon = []
        for r in near:
            horizon.append(r)
            km += r.length_km
            if km >= 8.0:
                break
        hours_now = sum(r.length_km / live.observed[r.id] for r in horizon)
        hours_fc = sum(r.length_km / live.forecast[r.id] for r in horizon)
        insight = {
            "edge": {"name": e.name, "observed_kmh": round(live.observed[e.id], 1), "predicted_kmh": round(live.forecast[e.id], 1),
                     "free_kmh": round(e.speed_limit_kmh, 1)},
            "ml": {"km": round(km, 1), "now_kmh": round(km / hours_now, 1), "forecast_kmh": round(km / hours_fc, 1)},
            "ahead": {"slow_edges": sum(1 for t in ahead if t[0] < SLOW_RATIO), "jam_edges": sum(1 for t in ahead if t[0] < JAM_RATIO),
                      "edges": len(ahead),
                      "worst": None if worst is None else {"name": worst[1].name, "observed_kmh": round(live.observed[worst[1].id], 1),
                                                          "free_kmh": round(worst[1].speed_limit_kmh, 1), "in_km": round(worst[2], 1)}},
            "forecast_check": {"samples": live.err_n,
                               "mae_kmh": round(live.err_model / live.err_n, 2) if live.err_n else None,
                               "persistence_mae_kmh": round(live.err_base / live.err_n, 2) if live.err_n else None},
            "planner": {"nodes": len(net.nodes), "edges": len(net.edges), "replans": trip.replans,
                        "next_replan_s": round(max(live.idx + 1 - live.t, 0.0) * STEP_S or STEP_S - (live.t % 1) * STEP_S),
                        "last": None if trip.replan is None else {k: trip.replan[k] for k in ("clock", "decision", "why", "saves_min")}},
        }
        return {
            "insight": insight, "replan": trip.replan, "replay": trip.replay,
            "t_s": round(trip.t_s, 1), "arrived": trip.arrived, "clock": live.clock(),
            "flow_source": None if self.flow is None else self.flow.source,
            "live": self.live_status() if trip.is_live else None,
            "car": {"x": x, "y": y, "edge": e.id, "heading_deg": h,
                    "speed_kmh": 0.0 if trip.arrived else round(live.truth_kmh(e.id), 1)},
            "route_id": trip.selected, "route_edges": [r.id for r in route_edges],
            "edge_frac": round(trip.frac, 4),
            "remaining_km": round(0.0 if trip.arrived else remaining_km, 2),
            "eta_min": 0.0 if trip.arrived else round(self._remaining(live, trip.nodes, i, trip.frac), 1),
            "edges": edges, "incidents": incidents, "offer": offer,
            "summary": {"minutes": round(trip.t_s / 60.0, 1), "planned_min": trip.planned_min,
                        "accepted": trip.accepted, "declined": trip.declined} if trip.arrived else None,
        }
