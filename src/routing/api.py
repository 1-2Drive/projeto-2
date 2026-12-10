"""HTTP routes of the trip mode (see scripts/serve_sandbox.py)."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse

from .network import build_network
from .traffic_model import TrafficModel
from .traffic_sim import TripManager


def add_routes(app: FastAPI, traffic: TrafficModel, lock, bad_request) -> None:
    net = build_network()
    trips = TripManager(net, traffic)
    network_json = net.to_json()

    @app.get("/route/network")
    def network() -> JSONResponse:
        return JSONResponse(network_json)

    @app.get("/route/metrics")
    def metrics() -> JSONResponse:
        return JSONResponse(traffic.metrics)

    @app.post("/route/trip")
    def plan(request: Request, body: Dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            arrive = body.get("arrive_by_min")
            with lock:
                return JSONResponse(trips.plan(str(body["origin"]), str(body["destination"]), None if arrive is None else float(arrive)))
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
