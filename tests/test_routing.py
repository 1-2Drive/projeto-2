import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.routing.api import add_routes
from src.routing.network import astar, build_network, diverse_routes
from src.routing.traffic_model import train_traffic_model


@pytest.fixture(scope="module")
def traffic():
    return train_traffic_model()


def test_traffic_model_beats_persistence(traffic):
    m = traffic.metrics
    assert m["mae_kmh"] < m["baseline_mae_kmh"] and m["improvement_pct"] > 20 and m["r2"] > 0.5


def test_routes_are_distinct_and_astar_is_optimal():
    net = build_network()
    cost = lambda e: e.length_km / e.speed_limit_kmh * 60
    routes = diverse_routes(net, "porto", "braga", cost)
    assert len(routes) >= 2 and routes[0][0] <= routes[1][0]
    assert routes[0][1][0] == "porto" and routes[0][1][-1] == "braga"
    assert astar(net, "porto", "braga", cost)[0] == pytest.approx(routes[0][0])


def test_trip_endpoints_end_to_end(traffic):
    from threading import Lock

    app = FastAPI()
    add_routes(app, traffic, Lock(), lambda r, e: None)
    c = TestClient(app)
    assert c.get("/route/network").json()["edges"]
    plan = c.post("/route/trip", json={"origin": "porto", "destination": "braga", "arrive_by_min": 75}).json()
    assert plan["selected"] in {r["id"] for r in plan["routes"]}
    tid = plan["trip_id"]
    for _ in range(200):
        s = c.post(f"/route/{tid}/step", json={"seconds": 150}).json()
        if s["offer"]:
            s = c.post(f"/route/{tid}/offer", json={"offer_id": s["offer"]["id"], "accept": True}).json()
            assert s["offer"] is None
        if s["arrived"]:
            break
    assert s["arrived"] and s["summary"]["minutes"] > 20
