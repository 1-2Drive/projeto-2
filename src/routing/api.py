"""HTTP routes of the trip mode (see scripts/serve_sandbox.py)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse

from .pems import PemsLive, load_model_2026
from .real_traffic import RealTraffic
from .streets import Streets
from .traffic_sim import TripManager

EDGE_PATHS = Path("data/processed/metr_la_edge_paths.json")
EDGE_NAMES = Path("data/processed/metr_la_edge_names.json")
VALIDATION = Path("data/processed/pems2026_validation.json")  # scripts/validate_pems_2026.py


def validation_summary() -> dict | None:
    """The 2012 model scored on 2026 PeMS readings (+15 min), for the model panel."""
    if not VALIDATION.exists():
        return None
    v = json.loads(VALIDATION.read_text())
    a = v["horizons"]["15min"]["all"]
    return {"period": v["test_period"], "sensors": v["sensors_well_measured"], "points": v["horizons"]["15min"]["n_points"],
            "mae_kmh": a["histgb_2012"]["mae_kmh"], "persistence_mae_kmh": a["persistence"]["mae_kmh"],
            "retrained_mae_kmh": a["histgb_retrained_2026"]["mae_kmh"], "historical_mae_kmh": a["historical_avg_2012"]["mae_kmh"]}


def add_routes(app: FastAPI, traffic: RealTraffic, lock, bad_request) -> None:
    trips = TripManager(traffic)
    network_json = trips.net.to_json()
    network_json["origin"] = {"lat": trips.net.origin[0], "lon": trips.net.origin[1]}
    if EDGE_PATHS.exists():  # real road geometry of the sensor links (scripts/build_edge_paths.py)
        real = json.loads(EDGE_PATHS.read_text())
        for e in network_json["edges"]:
            e["matched"] = bool(real.get(e["id"]))  # False: no clean road geometry, drawn as a dashed connector
            if e["matched"]:
                e["path"] = real[e["id"]]
    if not os.environ.get("PTP_NO_LIVE"):  # live PeMS + CHP poller for trips that start now
        trips.attach_live(PemsLive(traffic.ds, trips.bbox(), lock, model_2026=load_model_2026()))
        trips.feed.start()
    streets = Streets(trips.net, json.loads(EDGE_NAMES.read_text()) if EDGE_NAMES.exists() else None)

    @app.get("/route/network")
    def network() -> JSONResponse:
        return JSONResponse(network_json)

    @app.post("/route/streets")
    def street_path(request: Request, body: Dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            return JSONResponse(streets.road([str(n) for n in body["nodes"]]))
        except (KeyError, ValueError) as err:
            return bad_request(request, err)

    @app.post("/route/buildings")
    def street_buildings(request: Request, body: Dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            return JSONResponse(streets.buildings([str(n) for n in body["nodes"]], int(body["chunk"])))
        except Exception as err:
            return bad_request(request, err)

    @app.get("/route/metrics")
    def metrics() -> JSONResponse:
        return JSONResponse({**traffic.metrics, "validation_2026": validation_summary()})

    @app.get("/route/live")
    def live_status() -> JSONResponse:
        return JSONResponse(trips.live_status())

    @app.post("/route/trip")
    def plan(request: Request, body: Dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            arrive = body.get("arrive_by_min")
            with lock:
                return JSONResponse(trips.plan(str(body["origin"]), str(body["destination"]), None if arrive is None else float(arrive),
                                               body.get("start"), live=bool(body.get("live", False))))
        except (ValueError, KeyError, TypeError) as err:
            return bad_request(request, err)

    @app.post("/route/{trip_id}/select")
    def select(trip_id: str, request: Request, body: Dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            with lock:
                return JSONResponse(trips.select(trip_id, str(body["route_id"])))
        except (ValueError, KeyError, TypeError, StopIteration) as err:
            return bad_request(request, err)

    @app.post("/route/{trip_id}/step")
    def step(trip_id: str, request: Request, body: Dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            with lock:
                return JSONResponse(trips.step(trip_id, float(body["seconds"])))
        except (ValueError, KeyError, TypeError) as err:
            return bad_request(request, err)

    @app.post("/route/{trip_id}/offer")
    def offer(trip_id: str, request: Request, body: Dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            with lock:
                return JSONResponse(trips.respond(trip_id, str(body["offer_id"]), bool(body["accept"])))
        except (ValueError, KeyError, TypeError) as err:
            return bad_request(request, err)
