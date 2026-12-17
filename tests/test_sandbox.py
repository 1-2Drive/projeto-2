"""Tests for the closed-loop sandbox decisions (src/sandbox, scripts/serve_sandbox.py)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from waymo_open_dataset.protos import scenario_pb2

from src.features.pandas_feature_pipeline import PandasFeaturePipeline
from src.models.benchmark_models import BenchmarkModels
from src.models.trajectory_predictor import MLTrajectoryPredictor, QuantileTrajectoryPredictor
from src.sandbox.live_decision import (
    DT,
    HORIZON_STEPS,
    PLANNER_CONFIG,
    obstacles_near_path,
    decide,
    live_extractor,
    live_samples,
    observation_to_scenario,
    STOP_CLEARANCE,
    plan_route,
    predict_obstacles,
    signal_constraints,
    signals_on_route,
)
from src.planning.geometry import ReferencePath

ROOT = Path(__file__).resolve().parent.parent


def _motion(n, x0, y0, speed, heading, turn=0.0):
    """States of a vehicle driving with a constant speed and yaw rate, at 10 Hz."""
    out = []
    x, y, h = x0, y0, heading
    for _ in range(n):
        out.append((x, y, speed * np.cos(h), speed * np.sin(h), h))
        x += speed * np.cos(h) * 0.1
        y += speed * np.sin(h) * 0.1
        h += turn * 0.1
    return out


AGENTS = {  # id: (type, length, width, states over 41 steps)
    0: ("VEHICLE", 5.1, 2.0, _motion(41, 0, 0, 10, 0)),  # the ego
    5: ("VEHICLE", 4.5, 1.9, _motion(41, 20, 0, 8, 0)),  # ahead, same lane
    6: ("VEHICLE", 4.6, 1.8, _motion(41, 35, 3.6, 9, np.pi, turn=0.05)),  # oncoming, turning
    7: ("VEHICLE", 4.4, 1.8, _motion(41, 45, 0.2, 7, 0)),  # ahead of 5: its lead vehicle
    8: ("VEHICLE", 4.5, 1.9, _motion(41, 15, -5, 0, np.pi / 2)),  # parked
    9: ("PEDESTRIAN", 0.6, 0.6, _motion(41, 10, 6, 1.4, -np.pi / 2)),
}


# A red light ahead of 5 and 7 (lane along +x, stop point at x = 60): not for 6, which drives the other way.
SIGNAL = {"x": 60.0, "y": 0.0, "heading": 0.0, "state": "STOP"}


def _recorded_scenario(with_signal=False):
    sc = scenario_pb2.Scenario()
    sc.scenario_id, sc.sdc_track_index, sc.current_time_index = "recorded", 0, 10
    for tid, (kind, length, width, states) in AGENTS.items():
        tr = sc.tracks.add()
        tr.id, tr.object_type = tid, {"VEHICLE": 1, "PEDESTRIAN": 2}[kind]
        for x, y, vx, vy, h in states:
            st = tr.states.add()
            st.center_x, st.center_y, st.velocity_x, st.velocity_y, st.heading = x, y, vx, vy, h
            st.length, st.width, st.height, st.valid = length, width, 1.6, True
    if with_signal:  # as Waymo records it: a map lane and its state at every step
        lane = sc.map_features.add()
        lane.id = 77
        for x in range(40, 81, 2):
            p = lane.lane.polyline.add()
            p.x, p.y = float(x), 0.0
        for _ in range(41):
            ls = sc.dynamic_map_states.add().lane_states.add()
            ls.lane, ls.state = 77, 4  # LANE_STATE_STOP
            ls.stop_point.x, ls.stop_point.y = SIGNAL["x"], SIGNAL["y"]
    return sc


def _observation(t_curr=10, **extra):
    """What the browser would send at step t_curr: the last 11 states of everyone."""
    window = slice(t_curr - 10, t_curr + 1)
    agents = [
        {"id": tid, "type": kind, "length": length, "width": width, "history": [list(s) for s in states[window]]}
        for tid, (kind, length, width, states) in AGENTS.items() if tid != 0
    ]
    ego_kind, ego_len, ego_wid, ego_states = AGENTS[0]
    obs = {
        "ego": {"length": ego_len, "width": ego_wid, "history": [list(s) for s in ego_states[window]]},
        "agents": agents,
        "path": [[float(x), 0.0] for x in range(0, 61)],
        "max_speed": 12.5,
        "stop_s": None,
        "source": "ml",
    }
    obs.update(extra)
    return obs


def test_live_features_equal_the_extractor_on_the_same_history():
    reference = live_extractor().samples_at(_recorded_scenario(with_signal=True), 10)  # with the recorded future
    ref = PandasFeaturePipeline.add_vectorized_kinematic_features(live_extractor().samples_to_dataframe(reference))
    live = live_samples(observation_to_scenario(_observation(signals=[SIGNAL])))
    assert sorted(live["track_id"]) == sorted(ref["track_id"]) == [5, 6, 7]  # moving vehicles only
    ref, live = ref.sort_values("track_id").reset_index(drop=True), live.sort_values("track_id").reset_index(drop=True)
    features = [c for c in ref.columns if not c.startswith("future_") and c != "scenario_id"]
    pd.testing.assert_frame_equal(live[features], ref[features], check_exact=False, rtol=1e-12, atol=1e-9)
    # the lead vehicle of 5 is 7, as the extractor finds it
    assert live.loc[live["track_id"] == 5, "lead_gap"].iloc[0] < 100
    # the red light: ahead of 5 and 7, not of 6 (oncoming)
    by_id = live.set_index("track_id")
    assert by_id.loc[5, "signal_stop"] == 1 and by_id.loc[7, "signal_stop"] == 1
    assert by_id.loc[5, "signal_dist"] == pytest.approx(60 - 28)
    assert by_id.loc[6, "signal_stop"] == 0 and by_id.loc[6, "signal_dist"] == 100
    assert live["future_dx_1s"].isna().all()  # no future in live mode


def test_observation_with_a_gap_in_the_history_is_left_to_constant_velocity():
    obs = _observation()
    obs["agents"][0]["history"][3] = None  # track 5 not seen 0.7 s ago
    samples = live_samples(observation_to_scenario(obs))
    assert 5 not in set(samples["track_id"])
    traj, used, _ = predict_obstacles(obs, samples, None)
    assert used[5] == "cv" and len(traj[5]) == 31


def test_stopped_vehicles_and_pedestrians_get_constant_velocity():
    obs = _observation()
    traj, used, _ = predict_obstacles(obs, live_samples(observation_to_scenario(obs)), None)
    assert used[8] == "cv" and traj[8][0] == traj[8][30]  # parked: stays put
    assert used[9] == "cv"
    np.testing.assert_allclose(np.subtract(traj[9][30], traj[9][0]), [0, -1.4 * 3], atol=1e-9)


def _small_models():
    df = pd.read_csv(ROOT / "data" / "processed" / "predict_to_plan_samples.csv", dtype={"scenario_id": str}).iloc[:3000]
    ml = MLTrajectoryPredictor(model_type="gradient_boosting", max_iter=30, max_depth=4).fit(df)
    quantile = QuantileTrajectoryPredictor(max_iter=30, max_depth=4).fit(df)
    return BenchmarkModels(ml=ml, quantile=quantile, best_params={}, train_ids=set(), df_test=df.iloc[:0])


def test_moving_vehicles_get_the_ml_trajectory_and_its_interval():
    obs = _observation()
    models = _small_models()
    traj, used, intervals = predict_obstacles(obs, live_samples(observation_to_scenario(obs)), models)
    assert {tid for tid, s in used.items() if s == "ml"} == {5, 6, 7}
    assert set(intervals) == {5, 6, 7} and set(intervals[5]) == {"heading", "1s", "3s"}
    assert intervals[5]["3s"]["fwd"][0] <= intervals[5]["3s"]["fwd"][1]
    _, used_cv, _ = predict_obstacles(obs, live_samples(observation_to_scenario(obs)), models, source="cv")
    assert set(used_cv.values()) == {"cv"}


def test_the_plan_stops_before_the_stop_line():
    obs = _observation(stop_s=30.0)  # the line is 30 m ahead of the ego's centre
    obs["agents"] = []  # nothing else on the road
    s, v, a, xy, _, _, _ = plan_route(obs, {})
    assert len(s) == 31
    front = 5.1 / 2
    brake = -min(PLANNER_CONFIG.accelerations)
    assert s[-1] + v[-1] ** 2 / (2 * brake) + front <= 30.0 + 1e-9  # it can still stop with its front before the line
    assert v[-1] < v[0]  # it brakes
    free = plan_route({**obs, "stop_s": None}, {})[0]
    assert max(free) > max(s)  # without the red light it keeps going


def test_stopped_just_behind_a_car_the_plan_stays_put_and_does_not_drive_into_it():
    # Stopped 0.9 m (bumper to bumper) behind a stopped car, inside the planner's 1 m margin, with a
    # red light further on: with the old planner every plan collided from the start, and the
    # cheapest one drove on into the car and through the red light.
    still = [[0.0, 0.0, 0.0, 0.0, 0.0]] * 11
    car_x = 5.1 / 2 + 0.9 + 4.5 / 2
    obs = {
        "ego": {"length": 5.1, "width": 2.0, "history": still},
        "agents": [{"id": 5, "type": "VEHICLE", "length": 4.5, "width": 1.9, "history": [[car_x, 0.0, 0.0, 0.0, 0.0]] * 11}],
        "path": [[float(x), 0.0] for x in range(0, 61)],
        "max_speed": 12.5,
        "stop_s": 12.0,
        "source": "cv",
    }
    trajectories = {5: [(car_x, 0.0)] * 31}
    s, v, _, _, _, plan, _ = plan_route(obs, trajectories)
    # Inside the margin the car is checked with its real size: the ego may close up a little, but its
    # front never reaches the car's rear bumper.
    assert plan.feasible and max(s) < 0.9
    # Once the car has driven away, the ego goes up to the red light and stops before it.
    s, v, _, _, _, _, _ = plan_route(obs, {5: [(car_x + 30.0, 0.0)] * 31})
    assert 1.0 < s[-1] and s[-1] + v[-1] ** 2 / (2 * -min(PLANNER_CONFIG.accelerations)) + 5.1 / 2 <= 12.0 + 1e-9


def test_a_creeping_ego_with_a_centimetre_to_the_car_ahead_brakes_to_a_stop():
    # The search grid is 0.5 m: a plan that creeps less than a cell cannot be seen to touch a car whose
    # real box is already 1 cm away. The plan is checked at its exact positions.
    car_x = 5.1 / 2 + 4.5 / 2 + 0.01
    creeping = [[0.24 * (k - 10) / 10, 0.0, 0.24, 0.0, 0.0] for k in range(11)]
    obs = {
        "ego": {"length": 5.1, "width": 2.0, "history": creeping},
        "agents": [{"id": 5, "type": "VEHICLE", "length": 4.5, "width": 1.9, "history": [[car_x, 0.0, 0.0, 0.0, 0.0]] * 11}],
        "path": [[float(x), 0.0] for x in range(0, 61)],
        "max_speed": 12.5,
        "source": "cv",
    }
    s, v, _, _, _, _, _ = plan_route(obs, {5: [(car_x, 0.0)] * 31})
    assert v[-1] == 0.0 and v[0] > v[5] and s[-1] - s[0] < 0.2


def _light(x, state, heading=0.0, y=0.0, red_from=None):
    """A light at x on the route; red_from: the step it turns red (None: holds its present state)."""
    light = {"x": x, "y": y, "heading": heading, "state": state}
    if red_from is not None:
        light["must_stop"] = [k >= red_from for k in range(HORIZON_STEPS + 1)]
    return light


def _driving(v=10.0, **extra):
    obs = _observation(**extra)
    obs["agents"] = []
    obs["ego"]["history"] = [[0.0, 0.0, v, 0.0, 0.0]] * 11
    return obs


BRAKE = -min(PLANNER_CONFIG.accelerations)


def test_the_planner_stops_for_a_red_light_on_its_route():
    # No stop_s from the browser: the red light 30 m ahead is a stop line of the planner.
    s, v, _, _, _, plan, stop = plan_route(_driving(signals=[_light(30.0, "STOP", red_from=0)]), {})
    assert plan.feasible and stop == (29.5, "red")
    assert s[-1] + v[-1] ** 2 / (2 * BRAKE) + 5.1 / 2 <= 29.5 + 1e-9  # it can still stop before the line
    # without must_stop the present state is held: the same
    assert plan_route(_driving(signals=[_light(30.0, "STOP")]), {})[6] == (29.5, "red")
    green = plan_route(_driving(signals=[_light(30.0, "GO", red_from=99)]), {})
    assert green[6] is None and max(green[0]) > max(s)  # on green it drives through


def test_on_yellow_the_planner_chooses_to_go_or_stop():
    # 10 m to the line, red in 2 s: the whole car is over it in time, so it goes on.
    s, _, _, _, _, plan, stop = plan_route(_driving(signals=[_light(10.0, "CAUTION", red_from=20)]), {})
    assert plan.feasible and stop is None
    assert s[19] > 10.0  # its centre is over the line before step 20, when it turns red
    # 40 m to the line, red in 2 s: it cannot clear it, so it stops before it.
    s, v, _, _, _, plan, stop = plan_route(_driving(signals=[_light(40.0, "CAUTION", red_from=20)]), {})
    assert plan.feasible and stop == (39.5, "red")
    assert s[-1] + v[-1] ** 2 / (2 * BRAKE) + 5.1 / 2 <= 39.5 + 1e-9


def test_only_the_lights_of_the_ego_lane_count():
    path = ReferencePath(np.array([[float(x), 0.0] for x in range(61)]))
    others = [_light(30.0, "STOP", heading=np.pi), _light(30.0, "STOP", y=3.6), _light(30.0, "STOP", heading=np.pi / 2, y=-8.0), _light(-1.0, "STOP")]
    assert signals_on_route(path, others) == []  # oncoming, next lane, cross street, behind
    lights = signals_on_route(path, [_light(50.0, "GO", red_from=10), _light(30.0, "STOP")])
    assert [(st, state) for st, _, state in lights] == [(30.0, "STOP"), (50.0, "GO")]
    assert lights[1][1].tolist() == [k >= 10 for k in range(HORIZON_STEPS + 1)]
    # two lines per light: the front waits 0.5 m before it, the centre may not cross it while red
    assert [c.station for c in signal_constraints(lights[:1], 5.1, 10.0)] == [29.5, 30.0 + 5.1 / 2]


def test_the_plan_respects_the_speed_limit():
    obs = _observation(max_speed=5.0)
    obs["agents"] = []
    v = plan_route(obs, {})[1]
    assert max(v) <= 10.0 + 1e-9  # it starts at 10 m/s and does not accelerate above the limit
    assert v[-1] <= 5.0 + 1e-9


def test_decide_returns_a_json_decision():
    out = decide(_observation(stop_s=40.0), None)
    json.dumps(out)
    assert len(out["plan"]) == 31 and out["plan"][0]["k"] == 0
    assert set(out["predictions"]) == {"5", "6", "7", "8", "9"}  # the stop line is not a prediction
    assert out["feasible"] is True
    assert out["ml_agents"] == 0  # no model: constant velocity for everyone
    assert set(out["timing_ms"]) == {"features", "predict", "point_models", "uncertainty_cone", "plan"}
    assert out["stop_s"] == 40.0 and out["stop_reason"] == "stop"


def test_decide_plans_the_alternative_paths_with_the_same_predictions():
    obs = _observation(stop_s=40.0)
    side = [[x, 3.6] for x, _ in obs["path"]]
    out = decide({**obs, "alt_paths": [obs["path"], side]}, None)
    same, beside = out["alternatives"]
    assert same["mean_v"] == pytest.approx(np.mean([p["v"] for p in out["plan"]]), abs=1e-3)
    assert same["feasible"] is out["feasible"] and same["min_distance"] == out["min_distance"]
    assert beside["mean_v"] > 0 and "alternatives" in json.dumps(out)
    assert decide(obs, None)["alternatives"] == []


def test_the_ego_is_track_zero_and_histories_have_eleven_steps():
    obs = _observation()
    obs["agents"][0]["id"] = 0
    with pytest.raises(ValueError):
        observation_to_scenario(obs)
    obs = _observation()
    obs["ego"]["history"] = obs["ego"]["history"][1:]
    with pytest.raises(ValueError):
        observation_to_scenario(obs)


def test_http_server_answers_decisions_with_cors():
    from fastapi.testclient import TestClient

    spec = importlib.util.spec_from_file_location("serve_sandbox", ROOT / "scripts" / "serve_sandbox.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = TestClient(module.create_app(None, {"ok": True}))
    origin = {"Origin": "http://localhost:4200"}  # the Angular dev server

    assert client.get("/health").json() == {"ok": True}
    res = client.post("/decide", json=_observation(), headers=origin)
    assert res.status_code == 200
    assert res.headers["access-control-allow-origin"] == "*"
    assert len(res.json()["plan"]) == 31
    pre = client.options("/decide", headers={**origin, "Access-Control-Request-Method": "POST",
                                             "Access-Control-Request-Headers": "Content-Type"})
    assert pre.status_code == 200 and "POST" in pre.headers["access-control-allow-methods"]
    bad = client.post("/decide", json={"ego": {}})
    assert bad.status_code == 400 and "error" in bad.json()
    not_json = client.post("/decide", content=b"not json", headers={"Content-Type": "application/json"})
    assert not_json.status_code == 400 and "error" in not_json.json()


def test_only_obstacles_that_reach_the_path_go_to_the_planner_and_the_plan_is_the_same():
    obs = _observation()
    path = np.asarray(obs["path"], dtype=float)
    traj, _, _ = predict_obstacles(obs, live_samples(observation_to_scenario(obs)), None)
    far = {**traj, 99: [(30.0, 40.0)] * 31}  # a car in another street
    near = obstacles_near_path(path, far)
    assert 99 not in near and 5 in near  # 5 drives on the path

    from src.planning.geometry import ReferencePath
    from src.planning.predictions import headings_from_motion
    from src.planning.speed_planner import PredictedObstacles, SpeedPlanner

    def plan(o):
        pos = np.array([o[t] for t in o], dtype=float)
        pred = PredictedObstacles(pos, headings_from_motion(pos, np.zeros(len(o)), 0.05), np.tile([4.5, 1.9], (len(o), 1)), np.ones(pos.shape[:2], bool))
        p = SpeedPlanner(PLANNER_CONFIG).plan(ReferencePath(path), 0.0, 10.0, (5.1, 2.0), pred, DT, speed_limit=12.5)
        return p.stations.tolist(), p.speeds.tolist()
    assert plan(far) == plan(near)


def test_a_car_in_the_next_lane_is_clear_and_one_ahead_is_followed_with_a_gap():
    path = [[float(x), 0.0] for x in range(61)]
    obs = {"ego": {"length": 5.1, "width": 2.0, "history": [[0, 0, 8, 0, 0]] * 11}, "agents": [], "path": path, "max_speed": 12.0}
    beside = {1: [(5.0 + 8 * 0.1 * k, 3.6) for k in range(31)]}  # same speed, next lane
    s_free = plan_route(obs, {})[0]
    s_beside = plan_route({**obs, "agents": [{"id": 1, "length": 4.5, "width": 1.9, "history": [[5, 3.6, 8, 0, 0]] * 11}]}, beside)[0]
    assert np.array_equal(s_beside, s_free)  # not an obstacle
    ahead = {2: [(14.0 + 4 * 0.1 * k, 0.0) for k in range(31)]}  # slower car 14 m ahead, same lane
    s, v, *_ = plan_route({**obs, "agents": [{"id": 2, "length": 4.5, "width": 1.9, "history": [[14, 0, 4, 0, 0]] * 11}]}, ahead)
    gap = [ahead[2][k][0] - s[k] - (5.1 + 4.5) / 2 for k in range(31)]
    assert min(gap) >= PLANNER_CONFIG.longitudinal_margin - 1e-6  # bumpers never closer than the planner's margin



PED_CSV = Path("data/processed/pedestrian_samples.csv")


@pytest.fixture(scope="module")
def ped_models():
    if not PED_CSV.exists():
        pytest.skip("run scripts/preprocess_pedestrians.py first")
    from src.models.pedestrian_models import train_pedestrian_models

    return train_pedestrian_models(pd.read_csv(PED_CSV).head(8000), n_splits=3)


@pytest.mark.parametrize('kind,speed,sign_x,sign_y,has_intent', [
    ('CYCLIST', 0.0, 0.0, 1.0, False),
    ('CYCLIST', 0.0, 4.0, 1.0, False),   # sign on the kerb, to the side
    ('CYCLIST', 0.0, 8.0, 1.0, True),    # too far to the side: another road
    ('CYCLIST', 1.0, 0.0, 1.0, True),
    ('CYCLIST', 0.0, 0.0, 4.0, True),    # already past it
    ('PEDESTRIAN', 0.0, 0.0, 1.0, True),
])
def test_stopped_cyclist_at_stop_keeps_learned_prediction_without_synthetic_crossing(kind, speed, sign_x, sign_y, has_intent):
    from types import SimpleNamespace
    from src.sandbox.pedestrians import predict_pedestrians

    models = SimpleNamespace(
        threshold=0.5, walk_speed=1.3,
        crossing=SimpleNamespace(predict_proba=lambda df: np.ones(len(df))),
        trajectory=SimpleNamespace(predict_displacements=lambda df: {h: np.zeros((len(df), 2)) for h in ['1s', '3s']}),
    )
    obs = {
        'ego': {'history': [[0, 0, 0, 0, 0]] * 11},
        'agents': [{'id': 9, 'type': kind, 'history': [[0, 3 + speed * (10-i) / 10, 0, -speed, -np.pi / 2] for i in range(11)]}],
        'crosswalks': [[[-4, 0], [4, 0], [4, 1], [-4, 1]]],
        'lanes': [[[0, 0], [0, 20]]],
        'signals': [{'x': sign_x, 'y': sign_y, 'heading': -np.pi / 2, 'stop_sign': True}],
    }
    prediction = predict_pedestrians(obs, models if kind == 'PEDESTRIAN' else None,
                                     models if kind == 'CYCLIST' else None)[9]
    assert (prediction['intent'] is not None) == has_intent
    assert prediction['uses_crosswalk'] == has_intent
    assert prediction['trajectory'] == [(0.0, 3.0)] * 31


def _crossing_observation(walking):
    """The ego drives +x; a zebra spans the road at x=40; a pedestrian stands at its kerb, walking or not."""
    obs = _observation()
    speed = 1.3 if walking else 0.0
    ped = {"id": 9, "type": "PEDESTRIAN", "length": 0.6, "width": 0.6,
           "history": [list(s) for s in _motion(11, 41.0, 12.0, speed, -np.pi / 2)]}
    if not walking:
        ped["history"] = [[41.0, 12.0, 0.0, 0.0, -np.pi / 2]] * 11
    obs["agents"] = [ped]
    obs["crosswalks"] = [[[38.0, -5.0], [42.0, -5.0], [42.0, 5.0], [38.0, 5.0]]]
    obs["lanes"] = [[[float(x), 0.0] for x in range(0, 81, 4)]]
    return obs


def test_pedestrian_features_match_the_training_columns():
    from src.models.pedestrian_models import FEATURES
    from src.sandbox.pedestrians import pedestrian_features

    df = pedestrian_features(_crossing_observation(True))
    assert len(df) == 1 and set(FEATURES) <= set(df.columns)
    assert df["crosswalk_dist"].iloc[0] > 0 and df["in_crosswalk"].iloc[0] == 0
    assert df["crosswalk_closing_speed"].iloc[0] > 0  # walking towards the zebra


def test_the_models_see_a_walking_pedestrian_as_more_likely_to_cross_than_a_standing_one(ped_models):
    from src.sandbox.pedestrians import predict_pedestrians

    walking = predict_pedestrians(_crossing_observation(True), ped_models)[9]
    standing = predict_pedestrians(_crossing_observation(False), ped_models)[9]
    assert walking["p_cross"] > standing["p_cross"]
    assert len(walking["trajectory"]) == 31


def test_a_pedestrian_about_to_cross_ahead_slows_the_ego_down(ped_models):
    obs = _crossing_observation(True)
    obs["ego"]["history"] = [list(s) for s in _motion(11, 0, 0, 8, 0)]
    with_ped = decide(obs, None, ped_models)
    without = decide({**obs, "agents": []}, None, ped_models)
    assert with_ped["pedestrians"]["9"]["p_cross"] >= 0.0
    assert with_ped["plan"][-1]["s"] <= without["plan"][-1]["s"]


@pytest.mark.parametrize("past", [0.0, 0.01, 0.3, 1.5])
def test_a_standing_ego_past_the_waiting_point_does_not_creep_on(past):
    """The front is `past` metres beyond the point STOP_CLEARANCE before a red line."""
    length = 5.1
    line = length / 2 + STOP_CLEARANCE - past
    obs = {
        "ego": {"history": [[0.0, 0.0, 0.0, 0.0, 0.0]] * 11, "length": length, "width": 2.0},
        "path": [[float(x), 0.0] for x in range(61)],
        "signals": [{"x": line, "y": 0.0, "heading": 0.0, "state": "STOP"}],
    }
    stations = plan_route(obs, {})[0]
    assert stations[-1] == pytest.approx(0.0, abs=1e-6)
