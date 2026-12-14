import os

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.routing.api import add_routes
from src.routing.network import astar
from src.routing.real_traffic import load_real_traffic

os.environ.setdefault("PTP_NO_LIVE", "1")  # never poll the live PeMS / CHP feeds from the tests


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


STATION_LINE = "12/01/2026 07:05:00,716328,7,5,N,ML,.4,40,0,520,.12,56.9,10,130,.03,57.1,0\n"
KML = """<kml><Document>
<Placemark><description><![CDATA[<div>CHP Incident 261211LA0001</div>
<h2 class="iw-title">1183-Trfc Collision-Unkn Inj</h2>
<p class="iw-text">Dec 11 2026  6:46AM <br> {where}</p>]]></description>
<Point><coordinates>{lon},{lat},0</coordinates></Point></Placemark>
<Placemark><description><![CDATA[<div>CHP Incident 261211SA0113</div><h2 class="iw-title">1125-Traffic Hazard</h2>
<p class="iw-text">Dec 11 2026  6:40AM <br> I80 W / Madison Ave</p>]]></description>
<Point><coordinates>-121.36,38.65,0</coordinates></Point></Placemark>
</Document></kml>"""


def test_pems_parsers_keep_measured_flags_and_chp_fields():
    from src.routing import pems

    (row,) = pems.parse_station_5min([STATION_LINE, "bad"], {"716328"})
    assert row[1] == "716328" and row[2] == pytest.approx(56.9 * 1.609344) and row[3] == 40
    ts, live = pems.parse_5minagg("12/11/2026 08:15:00\n716328,572,.17,56.9,208,3.7,56.9,,.46,0,0\n715900,,,,,,,,0,0,0\n")
    assert ts.hour == 8 and live["716328"][1] == 0 and live["715900"][0] != live["715900"][0]  # imputed; NaN
    inc = pems.parse_chp_kml(KML.format(where="I5 N / Main St", lat=34.05, lon=-118.24), (33.5, 34.5, -119, -117.5))
    assert [(i.id, i.kind, i.where) for i in inc] == [("261211LA0001", "1183-Trfc Collision-Unkn Inj", "I5 N / Main St")]


def test_live_trip_runs_on_the_feed_and_shows_chp_incidents_on_their_carriageway(traffic):
    import numpy as np

    from src.routing import pems
    from src.routing.network import to_km
    from src.routing.traffic_sim import TripManager

    tm = TripManager(traffic)
    feed = pems.PemsLive(traffic.ds, tm.bbox())
    tm.attach_live(feed)
    cities = [n for n, v in tm.net.nodes.items() if v.kind == "city"]
    with pytest.raises(ValueError):
        tm.plan(cities[0], cities[-1], None, live=True)  # nothing received yet
    ds, start = traffic.ds, pems.now_la().floor("5min") - pd.Timedelta(minutes=65)
    for k in range(13):  # one hour of rows in the feed's layout (values taken from the dataset)
        readings = {sid: (float(ds.X[5000 + k, j]), 10 * (j % 2)) for j, sid in enumerate(ds.sensor_ids)}
        assert feed.view.add(start + pd.Timedelta(minutes=5 * k), readings)
        assert feed.ready  # the lag window before the first sample is the 2012 average of those moments
    assert not feed.view.add(start, {})  # older than the newest row
    assert feed.view.padded == 11 and feed.status()["samples"] == 13
    assert (feed.view.source[:11] == pems.FALLBACK).all() and feed.view.counts()["measured"] == ds.S // 2

    # A collision on a link's real road, written with that carriageway's direction; the same spot the other way is not on it.
    eid, e = next((i, e) for i, e in tm.net.edges.items() if abs(e.path[1][1] - e.path[0][1]) > 2 * abs(e.path[1][0] - e.path[0][0]))
    pts = np.asarray(tm.net.geometry.get(eid) or e.path)
    mid = pts[len(pts) // 2]
    lat = tm.net.origin[0] + mid[1] / 110.57
    lon = tm.net.origin[1] + mid[0] / (111.32 * np.cos(np.radians(tm.net.origin[0])))
    assert np.allclose(to_km(np.array(lat), np.array(lon), *tm.net.origin), mid, atol=1e-6)
    d = "N" if e.path[1][1] > e.path[0][1] else "S"
    other = {"N": "S", "S": "N"}[d]
    feed.incidents = pems.parse_chp_kml(KML.format(where=f"I5 {d} / Main St", lat=lat, lon=lon), tm.bbox())
    (snap,) = tm.chp_incidents()
    assert snap["kind"] == "accident" and snap["source"] == "CHP" and tm.net.edges[snap["edge"]].b in {e.b, e.a}
    wrong = pems.parse_chp_kml(KML.format(where=f"I5 {other} / Main St", lat=lat, lon=lon), tm.bbox())
    from src.routing.traffic_sim import snap_incidents

    assert all(s["edge"] != eid for s in snap_incidents(tm.net, wrong))

    plan = tm.plan(cities[0], cities[-1], None, live=True)
    trip = tm.trips[plan["trip_id"]]
    assert trip.is_live and plan["replay"]["live"] and "measured" in plan["replay"]["reason"]
    assert abs((trip.live.now() - pems.now_la()).total_seconds()) < 120  # the clock is the real time of LA
    s = tm.step(plan["trip_id"], 30)
    assert s["live"]["available"] and s["t_s"] == 30 and not s["arrived"]
    assert any(i.get("source") == "CHP" for i in s["incidents"])
    idx = trip.live.idx
    readings = {sid: (float(ds.X[5013, j]), 10) for j, sid in enumerate(ds.sensor_ids)}
    feed.view.add(start + pd.Timedelta(minutes=65), readings)  # a new sample arrives: the trip re-plans on it
    s = tm.step(plan["trip_id"], 1)
    assert trip.live.idx > idx and s["replan"] is not None and s["replan"]["n"] >= 1


def test_live_forecast_uses_the_model_retrained_on_2026_and_its_tables(traffic):
    import numpy as np

    from src.routing import pems
    from src.routing.traffic_sim import TripManager

    class Const:
        def predict(self, X):
            return np.full(len(X), 42.0)

    ds = traffic.ds
    tab26 = np.full_like(ds.hist_tab, 77.0)
    bundle = {"models": {15: Const()}, "hist_tab": tab26, "sensor_mean": ds.sensor_mean, "trained_on": "2026-11-01 .. 2026-11-24",
              "test_period": "2026-11-25 .. 2026-12-09", "mae_kmh": 3.3}
    tm = TripManager(traffic)
    feed = pems.PemsLive(ds, tm.bbox(), model_2026=bundle)
    tm.attach_live(feed)
    feed.view.add(pems.now_la().floor("5min"), {})
    assert (feed.view.X[:feed.view.padded] == 77.0).all()  # lag window padded with the 2026 usual speeds
    assert np.allclose(tm.live_forecast(feed.view.T - 1), 42.0)
    assert feed.status()["model"]["name"] == "HistGB retrained on PeMS 2026"
    assert pems.PemsLive(ds, tm.bbox()).status()["model"]["name"].endswith("METR-LA 2012")
