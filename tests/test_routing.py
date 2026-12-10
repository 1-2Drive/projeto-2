import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.routing.api import add_routes
from src.routing.network import astar
from src.routing.real_traffic import load_real_traffic


@pytest.fixture(scope="module")
def traffic():
    return load_real_traffic()


def test_forecaster_beats_persistence_on_real_data(traffic):
    m = traffic.metrics
    assert m["dataset"].startswith("METR-LA")
    assert m["mae_kmh"] < m["baseline_mae_kmh"] and m["r2"] > 0.5


def test_routes_are_distinct(traffic):
    from threading import Lock

    app = FastAPI()
    add_routes(app, traffic, Lock(), lambda r, e: None)
    c = TestClient(app)
    nodes = [n["id"] for n in c.get("/route/network").json()["nodes"] if n["kind"] == "city"]
    plan = c.post("/route/trip", json={"origin": nodes[0], "destination": nodes[-1]}).json()
    assert len(plan["routes"]) >= 2
    assert len({tuple(r["nodes"]) for r in plan["routes"]}) == len(plan["routes"])


def test_trip_endpoints_end_to_end(traffic):
    from threading import Lock

    app = FastAPI()
    add_routes(app, traffic, Lock(), lambda r, e: None)
    c = TestClient(app)
    assert c.get("/route/network").json()["edges"]
    nodes = [n["id"] for n in c.get("/route/network").json()["nodes"] if n["kind"] == "city"]
    plan = c.post("/route/trip", json={"origin": nodes[0], "destination": nodes[-1]}).json()
    assert plan["selected"] in {r["id"] for r in plan["routes"]}
    tid = plan["trip_id"]
    for _ in range(200):
        s = c.post(f"/route/{tid}/step", json={"seconds": 150}).json()
        if s["offer"]:
            s = c.post(f"/route/{tid}/offer", json={"offer_id": s["offer"]["id"], "accept": True}).json()
            assert s["offer"] is None
        if s["arrived"]:
            break
    assert s["arrived"] and s["summary"]["minutes"] > 5
