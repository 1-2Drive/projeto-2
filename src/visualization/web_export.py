"""
Serialization of Waymo scenarios for the 3D web UI (README_UI_3D.md, section 3).

Pure functions: they take a scenario_pb2.Scenario and return DataFrames with the columns
of the CSV files the UI reads. Positions are relative to the scenario origin, the
position of the self-driving car (SDC) at current_time_index, and are rounded to the
centimetre. Headings are in radians, rounded to 1e-4.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from waymo_open_dataset.protos import map_pb2, scenario_pb2

from src.data.scenario_parser import OBJECT_TYPE_NAMES
from src.planning.astar_planner import PlanResult
from src.planning.benchmark_planning import PREDICTION_SOURCES, UI_PLAN_MODES, PlanMode, SceneInputs, path_positions

POSITION_DECIMALS = 2
HEADING_DECIMALS = 4

TRACK_COLUMNS = ["track_id", "object_type", "is_sdc", "step", "x", "y", "z", "heading", "length", "width", "height"]
MAP_COLUMNS = ["feature_id", "feature_type", "subtype", "point_idx", "x", "y", "z"]
TRAFFIC_LIGHT_COLUMNS = ["step", "lane_id", "state", "x", "y", "z"]
EGO_PATH_COLUMNS = ["scene_step", "point_idx", "x", "y"]
PREDICTION_COLUMNS = ["scene_step", "track_id", "source", "k", "x", "y"]
UNCERTAINTY_COLUMNS = ["scene_step", "track_id", "horizon_s", "heading", "fwd_lo", "fwd_hi", "lat_lo", "lat_hi"]
PLAN_COLUMNS = ["scene_step", "mode", "k", "s", "d", "v", "a", "x", "y"]
PLAN_SUMMARY_COLUMNS = [
    "scene_step", "mode", "obb_collision", "clearance_violation", "initial_overlap",
    "min_distance", "emergency_brakes", "avg_speed", "max_lateral",
]

# feature_type in map.csv -> name of the field in MapFeature that holds the points
_POLYLINE_FEATURES = ("lane", "road_line", "road_edge")
_POLYGON_FEATURES = ("crosswalk", "speed_bump", "driveway")


@dataclass(frozen=True)
class Origin:
    """Scenario origin: the SDC position at current_time_index, in map coordinates."""

    x: float
    y: float
    z: float


def scenario_origin(scenario: scenario_pb2.Scenario) -> Origin:
    state = scenario.tracks[scenario.sdc_track_index].states[scenario.current_time_index]
    return Origin(state.center_x, state.center_y, state.center_z)


def _enum_name(enum_type, value: int, prefixes: tuple) -> str:
    """Enum value name without its prefix, e.g. LANE_STATE_STOP -> STOP."""
    name = enum_type.Name(value)
    for prefix in prefixes:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def lane_type_name(value: int) -> str:
    return _enum_name(map_pb2.LaneCenter.LaneType, value, ("TYPE_",))


def road_line_type_name(value: int) -> str:
    return _enum_name(map_pb2.RoadLine.RoadLineType, value, ("TYPE_",))


def road_edge_type_name(value: int) -> str:
    return _enum_name(map_pb2.RoadEdge.RoadEdgeType, value, ("TYPE_ROAD_EDGE_", "TYPE_"))


def signal_state_name(value: int) -> str:
    return _enum_name(map_pb2.TrafficSignalLaneState.State, value, ("LANE_STATE_",))


def _round_positions(df: pd.DataFrame, extra: dict = None) -> pd.DataFrame:
    decimals = {"x": POSITION_DECIMALS, "y": POSITION_DECIMALS, "z": POSITION_DECIMALS}
    decimals.update(extra or {})
    return df.round(decimals)


def tracks_frame(scenario: scenario_pb2.Scenario, origin: Origin = None) -> pd.DataFrame:
    """tracks.csv: one row per track and valid step (invalid states are left out)."""
    origin = origin or scenario_origin(scenario)
    rows = []
    for idx, track in enumerate(scenario.tracks):
        object_type = OBJECT_TYPE_NAMES.get(track.object_type, "OTHER")
        is_sdc = int(idx == scenario.sdc_track_index)
        for step, st in enumerate(track.states):
            if not st.valid:
                continue
            rows.append((
                track.id, object_type, is_sdc, step,
                st.center_x - origin.x, st.center_y - origin.y, st.center_z - origin.z,
                st.heading, st.length, st.width, st.height,
            ))
    df = pd.DataFrame(rows, columns=TRACK_COLUMNS)
    return _round_positions(df, {"heading": HEADING_DECIMALS, "length": 2, "width": 2, "height": 2})


def map_frame(scenario: scenario_pb2.Scenario, origin: Origin = None) -> pd.DataFrame:
    """
    map.csv: one row per point of a map feature. feature_type is lane, road_line, road_edge,
    crosswalk, speed_bump, driveway or stop_sign (a single point at the sign). subtype is
    the lane type, the road line type or the road edge type, and empty for the others.
    """
    origin = origin or scenario_origin(scenario)
    rows = []

    def add(feature_id, feature_type, subtype, points):
        for i, p in enumerate(points):
            rows.append((feature_id, feature_type, subtype, i, p.x - origin.x, p.y - origin.y, p.z - origin.z))

    for feature in scenario.map_features:
        kind = feature.WhichOneof("feature_data")
        if kind == "lane":
            add(feature.id, kind, lane_type_name(feature.lane.type), feature.lane.polyline)
        elif kind == "road_line":
            add(feature.id, kind, road_line_type_name(feature.road_line.type), feature.road_line.polyline)
        elif kind == "road_edge":
            add(feature.id, kind, road_edge_type_name(feature.road_edge.type), feature.road_edge.polyline)
        elif kind in _POLYGON_FEATURES:
            add(feature.id, kind, "", getattr(feature, kind).polygon)
        elif kind == "stop_sign":
            add(feature.id, kind, "", [feature.stop_sign.position])
    return _round_positions(pd.DataFrame(rows, columns=MAP_COLUMNS))


def traffic_lights_frame(scenario: scenario_pb2.Scenario, origin: Origin = None) -> pd.DataFrame:
    """traffic_lights.csv: one row per traffic signal and step, placed at its stop point."""
    origin = origin or scenario_origin(scenario)
    rows = []
    for step, dyn in enumerate(scenario.dynamic_map_states):
        for ls in dyn.lane_states:
            p = ls.stop_point
            rows.append((step, ls.lane, signal_state_name(ls.state), p.x - origin.x, p.y - origin.y, p.z - origin.z))
    return _round_positions(pd.DataFrame(rows, columns=TRAFFIC_LIGHT_COLUMNS))


@dataclass
class PlannedScene:
    """One planning scene of a scenario, ready to be written."""

    scene_step: int  # current_time_step of the scene
    track_ids: List[int]  # obstacles of the scene, in the order of `intervals`
    inputs: SceneInputs  # reference path, predictions and headings (map coordinates)
    results: Dict[str, PlanResult]  # benchmark mode name -> evaluated plan
    # QuantileTrajectoryPredictor.predict_intervals() of the scene's obstacles (None: no cone)
    intervals: Optional[Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]] = None


def planning_frames(
    scenes: Sequence[PlannedScene], origin: Origin, modes: Sequence[PlanMode] = UI_PLAN_MODES
) -> Dict[str, pd.DataFrame]:
    """
    ego_paths, predictions, ml_uncertainty, plans and plan_summary (section 3 of
    README_UI_3D.md) for the planning scenes of one scenario. Modes are written with their
    UI identifier (reactive, cv, ml, ml_2d, oracle).
    """
    ego_rows, pred_rows, unc_rows, plan_rows, summary_rows = [], [], [], [], []
    for scene in scenes:
        step = scene.scene_step
        for i, (x, y) in enumerate(scene.inputs.ego_path):
            ego_rows.append((step, i, x - origin.x, y - origin.y))

        for source in PREDICTION_SOURCES:
            for tid, traj in scene.inputs.predictions[source].items():
                for k, (x, y) in enumerate(traj):
                    pred_rows.append((step, tid, source, k, x - origin.x, y - origin.y))

        if scene.intervals is not None:
            for horizon_key, axes in scene.intervals.items():
                horizon = int(horizon_key.rstrip("s"))
                (fwd_lo, fwd_hi), (lat_lo, lat_hi) = axes["fwd"], axes["lat"]
                for i, tid in enumerate(scene.track_ids):
                    unc_rows.append((
                        step, tid, horizon, scene.inputs.headings[tid],
                        fwd_lo[i], fwd_hi[i], lat_lo[i], lat_hi[i],
                    ))

        for mode in modes:
            res = scene.results[mode.name]
            d_traj = res.trajectory_d or [0.0] * len(res.trajectory_s)
            xy = path_positions(scene.inputs.ego_path, res.trajectory_s, d_traj)
            for k, (s, d, v, a) in enumerate(zip(res.trajectory_s, d_traj, res.trajectory_v, res.trajectory_a)):
                plan_rows.append((step, mode.mode_id, k, s, d, v, a, xy[k, 0] - origin.x, xy[k, 1] - origin.y))
            summary_rows.append((
                step, mode.mode_id, int(res.obb_collision_occurred), int(res.collision_occurred),
                int(res.initial_overlap_detected), res.min_distance_to_obstacle, res.emergency_braking_events,
                res.average_speed, res.max_lateral_displacement,
            ))

    two = POSITION_DECIMALS
    return {
        "ego_paths": pd.DataFrame(ego_rows, columns=EGO_PATH_COLUMNS).round({"x": two, "y": two}),
        "predictions": pd.DataFrame(pred_rows, columns=PREDICTION_COLUMNS).round({"x": two, "y": two}),
        "ml_uncertainty": pd.DataFrame(unc_rows, columns=UNCERTAINTY_COLUMNS).round(
            {"heading": HEADING_DECIMALS, "fwd_lo": two, "fwd_hi": two, "lat_lo": two, "lat_hi": two}
        ),
        "plans": pd.DataFrame(plan_rows, columns=PLAN_COLUMNS).round(
            {"s": two, "d": two, "v": two, "a": two, "x": two, "y": two}
        ),
        "plan_summary": pd.DataFrame(summary_rows, columns=PLAN_SUMMARY_COLUMNS),
    }
