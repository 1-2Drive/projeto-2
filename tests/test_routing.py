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
    assert s["flow_source"] and all(e["flow_vph"] >= 0 and e["lanes"] >= 1 for e in s["edges"])
    assert sum(e["flow_vph"] > 0 for e in s["edges"]) > len(s["edges"]) / 2


def test_replan_on_new_sample_and_offer_expires_without_stopping_the_car(traffic):
    from src.routing.traffic_sim import FIRST_REPLAN_S, OFFER_TIMEOUT_S, TripManager

    tm = TripManager(traffic)
    cities = [n for n, v in tm.net.nodes.items() if v.kind == "city"]
    for o, d in [(a, b) for a in cities for b in cities if a != b][:12]:
        tid = tm.plan(o, d, None)["trip_id"]
        s = tm.step(tid, FIRST_REPLAN_S)
        assert s["replan"] is not None and s["replan"]["n"] == 1
        assert any(c["current"] for c in s["replan"]["candidates"])
        if s["offer"]:
            km = s["remaining_km"]
            s = tm.step(tid, OFFER_TIMEOUT_S + 1)
            assert s["offer"] is None and s["remaining_km"] < km
            assert tm.trips[tid].declined == 1
            return
    pytest.fail("no reroute offer in any mined real moment")


def test_edge_path_filter_rejects_block_corners_keeps_ramps():
    import math
    from scripts.build_edge_paths import sharp_turns, usable

    box = [[0, 0], [0, 0.3], [0.4, 0.3], [0.4, 0.0], [0.8, 0.0]]  # round a city block
    ramp = [[math.sin(t / 20 * math.pi / 2) * 0.3, (1 - math.cos(t / 20 * math.pi / 2)) * 0.3] for t in range(21)]
    assert sharp_turns(box) >= 2 and not usable(box)
    assert sharp_turns(ramp) == 0 and usable(ramp)


def test_routes_and_3d_road_never_turn_back(traffic):
    """Every route between the places is found without U-turns or revisits, and its stitched real road never
    reverses, with each node's distance along it non-decreasing."""
    import itertools

    from src.routing.network import diverse_routes
    from src.routing.route_geometry import reversals, route_path
    from src.routing.traffic_sim import TripManager

    net = TripManager(traffic).net
    if not net.geometry:
        pytest.skip("no edge geometry cache")
    cities = [n.id for n in net.nodes.values() if n.kind == "city"]
    minutes = lambda e: e.length_km / e.speed_limit_kmh * 60  # noqa: E731
    for a, b in itertools.permutations(cities[:6], 2):
        found = diverse_routes(net, a, b, minutes)
        assert found
        for _, nodes in found:
            assert len(set(nodes)) == len(nodes)
            road = route_path(net, nodes, net.geometry)
            assert reversals(road["points"]) == 0
            assert len(road["anchors_m"]) == len(nodes)
            assert all(x <= y for x, y in zip(road["anchors_m"], road["anchors_m"][1:]))


def test_ramp_detects_on_and_off_ramps_driven_with_the_route():
    import numpy as np

    from src.routing.streets import _ramp

    path = np.stack([np.arange(0, 1000, 5.0), np.zeros(200)], axis=1)  # eastbound route along y = 0
    s = path[:, 0].copy()
    on = np.array([[400.0, -60], [450, -30], [500, -3]])  # joins from y < 0 (the right of an eastbound road)
    assert _ramp(on, path, s, (False, False)) == {"s_m": 500.0, "kind": "on", "side": 1}
    off = np.array([[600.0, 3], [650, 30], [700, 60]])  # leaves to the left
    assert _ramp(off, path, s, (False, False)) == {"s_m": 600.0, "kind": "off", "side": -1}
    assert _ramp(on[::-1], path, s, (False, False)) is None  # drawn against the route: the other carriageway
    assert _ramp(on, path, s, (False, True)) is None  # its end is a tile cut, not where it joins
