"""Tests for the 3D web UI export (src/visualization/web_export.py)."""

import pytest

from waymo_open_dataset.protos import map_pb2, scenario_pb2

from src.visualization.web_export import (
    MAP_COLUMNS,
    TRACK_COLUMNS,
    TRAFFIC_LIGHT_COLUMNS,
    map_frame,
    scenario_origin,
    tracks_frame,
    traffic_lights_frame,
)


def _state(track, x, y, z=1.0, heading=0.0, valid=True, length=4.5, width=1.9, height=1.6):
    st = track.states.add()
    st.center_x, st.center_y, st.center_z = x, y, z
    st.heading, st.valid = heading, valid
    st.length, st.width, st.height = length, width, height
    st.velocity_x, st.velocity_y = 10.0, 0.0
    return st


@pytest.fixture
def scenario():
    """2 tracks over 3 steps (the vehicle is not seen at step 1), 1 lane, 1 crosswalk, 1 stop sign."""
    sc = scenario_pb2.Scenario()
    sc.scenario_id = "synthetic"
    sc.timestamps_seconds.extend([0.0, 0.1, 0.2])
    sc.current_time_index = 1
    sc.sdc_track_index = 0

    ego = sc.tracks.add()
    ego.id, ego.object_type = 7, scenario_pb2.Track.TYPE_VEHICLE
    for step in range(3):
        _state(ego, 100.0 + step, 200.0, z=5.0, heading=0.1, length=4.88, width=2.02)

    car = sc.tracks.add()
    car.id, car.object_type = 12, scenario_pb2.Track.TYPE_PEDESTRIAN
    _state(car, 110.0, 203.0, z=5.5)
    _state(car, 0.0, 0.0, valid=False)
    _state(car, 111.234567, 203.0, z=5.5, heading=1.23456789)

    lane = sc.map_features.add()
    lane.id = 1
    lane.lane.type = map_pb2.LaneCenter.TYPE_SURFACE_STREET
    for x in (90.0, 100.0, 110.0):
        p = lane.lane.polyline.add()
        p.x, p.y, p.z = x, 200.0, 5.0

    crosswalk = sc.map_features.add()
    crosswalk.id = 2
    for x, y in ((105, 195), (108, 195), (108, 205), (105, 205)):
        p = crosswalk.crosswalk.polygon.add()
        p.x, p.y, p.z = x, y, 5.0

    stop = sc.map_features.add()
    stop.id = 3
    stop.stop_sign.lane.append(1)
    stop.stop_sign.position.x, stop.stop_sign.position.y, stop.stop_sign.position.z = 109.0, 198.0, 5.0

    for step, state in enumerate((map_pb2.TrafficSignalLaneState.LANE_STATE_GO,
                                  map_pb2.TrafficSignalLaneState.LANE_STATE_CAUTION,
                                  map_pb2.TrafficSignalLaneState.LANE_STATE_ARROW_STOP)):
        dyn = sc.dynamic_map_states.add()
        ls = dyn.lane_states.add()
        ls.lane, ls.state = 1, state
        ls.stop_point.x, ls.stop_point.y, ls.stop_point.z = 108.0, 200.0, 5.0
    return sc


def test_origin_is_the_sdc_at_the_current_step(scenario):
    origin = scenario_origin(scenario)
    assert (origin.x, origin.y, origin.z) == (101.0, 200.0, 5.0)


def test_tracks_frame(scenario):
    df = tracks_frame(scenario)
    assert list(df.columns) == TRACK_COLUMNS
    # 3 ego states + 2 valid pedestrian states (the invalid one is left out)
    assert len(df) == 5
    ped = df[df["track_id"] == 12]
    assert list(ped["step"]) == [0, 2]
    assert set(ped["object_type"]) == {"PEDESTRIAN"}
    assert set(ped["is_sdc"]) == {0}
    # relative to the origin, rounded to the centimetre; heading to 1e-4
    last = ped.iloc[-1]
    assert (last["x"], last["y"], last["z"]) == (10.23, 3.0, 0.5)
    assert last["heading"] == 1.2346
    ego = df[df["is_sdc"] == 1]
    assert list(ego["track_id"].unique()) == [7]
    assert ego[ego["step"] == 1][["x", "y", "z"]].iloc[0].tolist() == [0.0, 0.0, 0.0]
    assert (ego["length"].iloc[0], ego["width"].iloc[0]) == (4.88, 2.02)


def test_map_frame(scenario):
    df = map_frame(scenario)
    assert list(df.columns) == MAP_COLUMNS
    lane = df[df["feature_type"] == "lane"]
    assert list(lane["point_idx"]) == [0, 1, 2]
    assert set(lane["subtype"]) == {"SURFACE_STREET"}
    assert lane["x"].tolist() == [-11.0, -1.0, 9.0]
    crosswalk = df[df["feature_type"] == "crosswalk"]
    assert len(crosswalk) == 4 and set(crosswalk["subtype"]) == {""}
    stop = df[df["feature_type"] == "stop_sign"]
    assert stop[["x", "y", "z"]].iloc[0].tolist() == [8.0, -2.0, 0.0]


def test_traffic_lights_frame(scenario):
    df = traffic_lights_frame(scenario)
    assert list(df.columns) == TRAFFIC_LIGHT_COLUMNS
    assert df["state"].tolist() == ["GO", "CAUTION", "ARROW_STOP"]
    assert df["step"].tolist() == [0, 1, 2]
    assert df[["x", "y", "z"]].iloc[0].tolist() == [7.0, 0.0, 0.0]


def test_scenario_without_traffic_lights_gives_an_empty_frame_with_the_columns():
    sc = scenario_pb2.Scenario()
    ego = sc.tracks.add()
    _state(ego, 0.0, 0.0)
    sc.dynamic_map_states.add()
    df = traffic_lights_frame(sc)
    assert df.empty and list(df.columns) == TRAFFIC_LIGHT_COLUMNS


# --- Planning frames ----------------------------------------------------------------------

import numpy as np  # noqa: E402

from src.planning.astar_planner import PlanResult  # noqa: E402
from src.planning.benchmark_planning import UI_PLAN_MODES, SceneInputs, path_positions  # noqa: E402
from src.visualization.web_export import (  # noqa: E402
    EGO_PATH_COLUMNS,
    PLAN_COLUMNS,
    PLAN_SUMMARY_COLUMNS,
    PREDICTION_COLUMNS,
    UNCERTAINTY_COLUMNS,
    Origin,
    PlannedScene,
    planning_frames,
)


def test_path_positions_follow_the_path_and_shift_to_the_left():
    path = np.column_stack([np.linspace(0, 10, 11), np.zeros(11)])  # along +x
    xy = path_positions(path, [0.0, 2.5, 20.0], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(xy, [[0.0, 0.0], [2.5, 1.0], [10.0, 0.0]])  # left of +x is +y; s past the end clamps


def _planned_scene():
    path = np.column_stack([100.0 + np.linspace(0, 59, 60), np.full(60, 50.0)])  # straight, along +x
    k = np.arange(31)
    s = list(0.8 * k)
    preds = {src: {5: [(110.0 + 0.1 * i, 50.0) for i in k]} for src in ("reactive", "cv", "ml", "oracle")}
    results = {}
    for mode in UI_PLAN_MODES:
        d = list(np.linspace(0, 1.5, 31)) if mode.mode_id == "ml_2d" else []
        results[mode.name] = PlanResult(
            mode=mode.name, success=True, collision_occurred=mode.mode_id == "reactive", min_distance_to_obstacle=2.0,
            emergency_braking_events=1, total_travel_distance=24.0, average_speed=8.0,
            obb_collision_occurred=mode.mode_id == "cv", trajectory_s=s, trajectory_v=[8.0] * 31,
            trajectory_a=[0.0] * 31, trajectory_d=d, max_lateral_displacement=1.5 if d else 0.0,
        )
    intervals = {h: {"fwd": (np.array([1.0]), np.array([3.0])), "lat": (np.array([-0.5]), np.array([0.5]))}
                 for h in ("1s", "3s")}
    inputs = SceneInputs(ego_speed=8.0, ego_heading=0.0, ego_path=path, predictions=preds, headings={5: 0.25})
    return PlannedScene(scene_step=20, track_ids=[5], inputs=inputs, results=results, intervals=intervals)


def test_planning_frames_columns_and_origin():
    frames = planning_frames([_planned_scene()], Origin(100.0, 50.0, 0.0))
    expected = {"ego_paths": EGO_PATH_COLUMNS, "predictions": PREDICTION_COLUMNS, "ml_uncertainty": UNCERTAINTY_COLUMNS,
                "plans": PLAN_COLUMNS, "plan_summary": PLAN_SUMMARY_COLUMNS}
    assert {name: list(df.columns) for name, df in frames.items()} == expected
    assert frames["ego_paths"][["x", "y"]].iloc[0].tolist() == [0.0, 0.0]
    assert len(frames["predictions"]) == 4 * 31
    assert frames["predictions"][["x", "y"]].iloc[0].tolist() == [10.0, 0.0]
    unc = frames["ml_uncertainty"]
    assert unc["horizon_s"].tolist() == [1, 3] and set(unc["heading"]) == {0.25}
    summary = frames["plan_summary"].set_index("mode")
    assert list(summary.index) == ["reactive", "cv", "ml", "ml_2d", "oracle"]
    assert summary.loc["cv", "obb_collision"] == 1 and summary.loc["ml", "obb_collision"] == 0
    assert summary.loc["reactive", "clearance_violation"] == 1


def test_plan_positions_include_the_lateral_offset():
    plans = planning_frames([_planned_scene()], Origin(100.0, 50.0, 0.0))["plans"]
    one_d = plans[plans["mode"] == "ml"]
    two_d = plans[plans["mode"] == "ml_2d"]
    assert len(one_d) == len(two_d) == 31
    assert (one_d["d"] == 0).all() and (one_d["y"] == 0).all()
    # the path runs along +x, so the offset d to the left shows up as y
    np.testing.assert_allclose(two_d["y"], two_d["d"])
    np.testing.assert_allclose(two_d["x"], one_d["x"].to_numpy())
    assert two_d["d"].iloc[-1] == 1.5
