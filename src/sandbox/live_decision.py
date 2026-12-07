"""
Live decisions for the closed-loop sandbox.

The browser simulates a city and sends, every half second, an observation: the last second of every
road user around the ego at 10 Hz, the ego's route ahead, its speed limit and the stop line it must
respect (a red light, a blocked exit or its destination). This module answers with the decision of
the Predict-to-Plan pipeline, using the code of the benchmark unchanged:

1. the observation becomes a scenario_pb2.Scenario with 11 steps (1 s of history + the present);
2. SequenceExtractor.samples_at(..., require_future=False) and PandasFeaturePipeline compute the
   same features as for training;
3. build_obstacle_predictions gives the ML trajectory (tuned HistGB) of every vehicle the extractor
   accepts; the others (stopped vehicles, pedestrians, cyclists) get constant velocity;
4. AStarTrajectoryPlanner plans the speed along the route, with the stop line as a stopped obstacle.

Observation (JSON):
    {"ego": {"length", "width", "history": [[x, y, vx, vy, heading] | null] * 11},
     "agents": [{"id", "type": "VEHICLE"|"PEDESTRIAN"|"CYCLIST"|"OTHER", "length", "width", "history": [...] * 11}],
     "path": [[x, y], ...], "max_speed": m/s, "stop_s": m | null, "source": "ml"|"cv",
     "signals": [{"x", "y", "heading", "state": "STOP"|"CAUTION"|"GO"|"UNKNOWN"}]}
stop_s is the distance along the path, from the ego's centre, of the line where its front must stop.
signals (optional) are the traffic lights around: the stop point of each controlled lane, the lane's
direction there and its present state. They become a Waymo map lane and its lane state, so that the
extractor computes the signal features of the vehicles as it does on recorded scenarios.
History entries are oldest first; the last one is the present. Map coordinates in metres.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from waymo_open_dataset.protos import map_pb2, scenario_pb2

from src.features.pandas_feature_pipeline import PandasFeaturePipeline
from src.models.benchmark_models import BenchmarkModels
from src.planning.astar_planner import AStarTrajectoryPlanner
from src.planning.benchmark_planning import DT, HORIZON_STEPS, build_obstacle_predictions, path_positions
from src.preprocessing.sequence_extractor import SequenceExtractor

HISTORY_STEPS = 10  # 1 s at 10 Hz, as the extractor expects
CURRENT = HISTORY_STEPS
OBJECT_TYPES = {"VEHICLE": 1, "PEDESTRIAN": 2, "CYCLIST": 3, "OTHER": 4}
SAFETY_RADIUS = 3.5  # the benchmark's planner
# The benchmark merges search states on a 0.5 m x 0.5 m/s grid, which hides braking (a braking step
# changes the speed by 0.15-0.3 m/s): the sandbox, which must stop at red lights, uses 0.1 m/s and a
# larger node budget (about 100 ms per plan). See AStarTrajectoryPlanner.state_resolution.
STATE_RESOLUTION = (0.5, 0.1)
MAX_EXPANSIONS = 20000
# The benchmark's A* only rewards progress in its search heuristic, so the plan it returns keeps the
# initial speed (a stopped ego never starts). The sandbox adds a cost for driving below the speed
# limit, and requires the last state of a plan to be able to stop before the obstacles.
# See AStarTrajectoryPlanner.w_speed and .terminal_braking.
W_SPEED = 0.3
# The sandbox checks oriented boxes (as the benchmark's evaluation does) instead of the planner's
# 3.5 m circle, which lets two cars in the same lane overlap. BOX_MARGIN grows every box on each
# side, so the planner keeps at least 2 x BOX_MARGIN between bumpers.
BOX_MARGIN = 0.5
STOP_BOX = (0.2, 9.0)  # the stop line: thin along the path, wider than the road
NEAR_PATH = 6.5  # m: farther than this from the path, no box can touch the ego's
STOP_LINE_ID = -1  # track id of the virtual obstacle on the stop line
DEFAULT_HEIGHT = {"VEHICLE": 1.6, "PEDESTRIAN": 1.8, "CYCLIST": 1.7, "OTHER": 1.5}
SIGNAL_STATES = {
    "UNKNOWN": map_pb2.TrafficSignalLaneState.LANE_STATE_UNKNOWN,
    "STOP": map_pb2.TrafficSignalLaneState.LANE_STATE_STOP,
    "CAUTION": map_pb2.TrafficSignalLaneState.LANE_STATE_CAUTION,
    "GO": map_pb2.TrafficSignalLaneState.LANE_STATE_GO,
}
SIGNAL_LANE_ID0 = 1_000_000  # map ids of the signal lanes (no clash with track ids)
SIGNAL_LANE_HALF = 5.0  # m of lane drawn on each side of the stop point, for its direction


def live_extractor() -> SequenceExtractor:
    """The extractor settings of scripts/run_predict_to_plan.py."""
    return SequenceExtractor(history_steps=10, future_steps=30, max_distance_to_ego=50.0, min_agent_speed=1.0, step_stride=10)


def _add_track(scenario: scenario_pb2.Scenario, track_id: int, kind: str, length: float, width: float, history) -> None:
    if len(history) != HISTORY_STEPS + 1:
        raise ValueError(f"track {track_id}: history must have {HISTORY_STEPS + 1} entries, got {len(history)}")
    track = scenario.tracks.add()
    track.id = int(track_id)
    track.object_type = OBJECT_TYPES.get(kind, OBJECT_TYPES["OTHER"])
    for entry in history:
        st = track.states.add()
        if entry is None:
            st.valid = False
            continue
        x, y, vx, vy, heading = entry
        st.center_x, st.center_y, st.center_z = float(x), float(y), 0.0
        st.velocity_x, st.velocity_y = float(vx), float(vy)
        st.heading = float(heading)
        st.length, st.width, st.height = float(length), float(width), DEFAULT_HEIGHT.get(kind, 1.6)
        st.valid = True


def observation_to_scenario(obs: Dict[str, Any]) -> scenario_pb2.Scenario:
    """The observation as a Waymo scenario: the ego is track 0 (the SDC), the present is step 10."""
    sc = scenario_pb2.Scenario()
    sc.scenario_id = "sandbox"
    sc.timestamps_seconds.extend([round(i * DT, 1) for i in range(HISTORY_STEPS + 1)])
    sc.current_time_index = CURRENT
    sc.sdc_track_index = 0
    ego = obs["ego"]
    _add_track(sc, 0, "VEHICLE", ego.get("length", 5.1), ego.get("width", 2.0), ego["history"])
    for agent in obs.get("agents", []):
        if int(agent["id"]) == 0:
            raise ValueError("track id 0 is reserved for the ego")
        _add_track(sc, agent["id"], agent.get("type", "VEHICLE"), agent.get("length", 4.5), agent.get("width", 1.9), agent["history"])
    _add_signals(sc, obs.get("signals") or [])
    return sc


def _add_signals(scenario: scenario_pb2.Scenario, signals) -> None:
    """
    Each signal as Waymo has it: a short straight map lane through the stop point, in the lane's
    direction, and its state at every step (the present one, held over the second of history).
    """
    states = [scenario.dynamic_map_states.add() for _ in range(HISTORY_STEPS + 1)]
    for i, sig in enumerate(signals):
        state = str(sig.get("state", "UNKNOWN")).upper()
        if state not in SIGNAL_STATES:
            raise ValueError(f"signal {i}: unknown state {sig.get('state')!r}")
        x, y, h = float(sig["x"]), float(sig["y"]), float(sig["heading"])
        lane = scenario.map_features.add()
        lane.id = SIGNAL_LANE_ID0 + i
        for k in (-1, 1):
            p = lane.lane.polyline.add()
            p.x, p.y = x + k * SIGNAL_LANE_HALF * np.cos(h), y + k * SIGNAL_LANE_HALF * np.sin(h)
        for dms in states:
            ls = dms.lane_states.add()
            ls.lane = lane.id
            ls.state = SIGNAL_STATES[state]
            ls.stop_point.x, ls.stop_point.y = x, y


def live_samples(scenario: scenario_pb2.Scenario) -> pd.DataFrame:
    """Feature rows of the vehicles the benchmark would predict, at the present step."""
    extractor = live_extractor()
    df = extractor.samples_to_dataframe(extractor.samples_at(scenario, CURRENT, require_future=False))
    if df.empty:
        return df
    return PandasFeaturePipeline.add_vectorized_kinematic_features(df)


def _current(entry_history) -> Optional[Tuple[float, float, float, float, float]]:
    return entry_history[-1] if entry_history and entry_history[-1] is not None else None


def constant_velocity(x: float, y: float, vx: float, vy: float) -> List[Tuple[float, float]]:
    return [(x + vx * (k * DT), y + vy * (k * DT)) for k in range(HORIZON_STEPS + 1)]


def predict_obstacles(
    obs: Dict[str, Any], samples: pd.DataFrame, models: Optional[BenchmarkModels], source: str = "ml"
) -> Tuple[Dict[int, List[Tuple[float, float]]], Dict[int, str], Dict[int, Dict[str, Any]]]:
    """
    3 s trajectory (31 points) of every road user with a present state: the ML one for the vehicles
    in `samples` (when source == "ml"), constant velocity for the others.
    Returns (trajectories, source used per track, ML interval per track).
    """
    trajectories: Dict[int, List[Tuple[float, float]]] = {}
    used: Dict[int, str] = {}
    for agent in obs.get("agents", []):
        cur = _current(agent["history"])
        if cur is None:
            continue
        x, y, vx, vy, _ = cur
        trajectories[int(agent["id"])] = constant_velocity(x, y, vx, vy)
        used[int(agent["id"])] = "cv"

    intervals: Dict[int, Dict[str, Any]] = {}
    if source == "ml" and models is not None and not samples.empty:
        preds, headings = build_obstacle_predictions(samples, models.ml)
        for tid, traj in preds["ml"].items():
            trajectories[tid] = traj
            used[tid] = "ml"
        bounds = models.quantile.predict_intervals(samples)
        for i, tid in enumerate(samples["track_id"].astype(int)):
            intervals[tid] = {
                "heading": headings[tid],
                **{h: {"fwd": [float(b["fwd"][0][i]), float(b["fwd"][1][i])], "lat": [float(b["lat"][0][i]), float(b["lat"][1][i])]}
                   for h, b in bounds.items()},
            }
    return trajectories, used, intervals


def obstacles_near_path(path: np.ndarray, obstacles: Dict[int, List[Tuple[float, float]]], radius: float = NEAR_PATH):
    """
    The obstacles whose predicted trajectory comes within `radius` of the reference path. The ego
    only ever stands on the path, so the others can never touch its box: leaving them out gives the
    same plan, much faster (the A* checks every obstacle at every node).
    """
    if not obstacles:
        return {}
    seg_a, seg_b = path[:-1], path[1:]
    d = seg_b - seg_a
    len2 = np.maximum((d ** 2).sum(axis=1), 1e-12)
    keep = {}
    for tid, traj in obstacles.items():
        pts = np.asarray(traj, dtype=float)  # (31, 2)
        # distance from every predicted point to every path segment
        rel = pts[:, None, :] - seg_a[None, :, :]
        u = np.clip((rel * d[None, :, :]).sum(axis=2) / len2[None, :], 0.0, 1.0)
        closest = seg_a[None, :, :] + u[:, :, None] * d[None, :, :]
        if np.min(np.linalg.norm(pts[:, None, :] - closest, axis=2)) < radius:
            keep[tid] = traj
    return keep


def _path_heading(path: np.ndarray, s: float) -> Tuple[float, float, float]:
    """Point and direction of the path at arc length s (extended straight past its end)."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.insert(np.cumsum(seg), 0, 0.0)
    i = int(np.clip(np.searchsorted(cum, s), 1, len(cum) - 1))
    d = path[i] - path[i - 1]
    h = float(np.arctan2(d[1], d[0]))
    f = (s - cum[i - 1]) / max(seg[i - 1], 1e-9)
    p = path[i - 1] + f * d
    return float(p[0]), float(p[1]), h


def plan_route(obs: Dict[str, Any], obstacles: Dict[int, List[Tuple[float, float]]]):
    """
    Speed plan along the route: the benchmark's A* search, capped at the route's speed limit, with
    the sandbox options (finer state grid, speed term, braking check, oriented boxes).
    """
    path = np.asarray(obs["path"], dtype=float)
    if len(path) < 2:
        raise ValueError("path needs at least two points")
    cur = _current(obs["ego"]["history"])
    if cur is None:
        raise ValueError("the ego has no present state")
    ego_v = float(np.hypot(cur[2], cur[3]))
    ego = obs["ego"]
    planner = AStarTrajectoryPlanner(
        horizon_steps=HORIZON_STEPS,
        dt=DT,
        max_speed=float(obs.get("max_speed", 12.5)),
        safety_radius=SAFETY_RADIUS,
        max_expansions=MAX_EXPANSIONS,
        state_resolution=STATE_RESOLUTION,
        w_speed=W_SPEED,
        terminal_braking=True,
        ego_box=(float(ego.get("length", 5.1)), float(ego.get("width", 2.0))),
        box_margin=BOX_MARGIN,
    )
    blocked = obstacles_near_path(path, obstacles)
    sizes = {int(a["id"]): (float(a.get("length", 4.5)), float(a.get("width", 1.9))) for a in obs.get("agents", [])}
    headings = {int(a["id"]): float(_current(a["history"])[4]) for a in obs.get("agents", []) if _current(a["history"])}
    if obs.get("stop_s") is not None:
        sx, sy, sh = _path_heading(path, float(obs["stop_s"]) + STOP_BOX[0] / 2)
        blocked[STOP_LINE_ID] = [(sx, sy)] * (HORIZON_STEPS + 1)
        sizes[STOP_LINE_ID] = STOP_BOX
        headings[STOP_LINE_ID] = sh
    s, v, a = planner.plan_trajectory(
        ego_init_v=ego_v,
        ego_path_xy=path,
        predicted_obstacles=blocked,
        obstacle_boxes={tid: sizes.get(tid, (4.5, 1.9)) for tid in blocked},
        obstacle_headings=headings,
    )
    xy = path_positions(path, s)
    # Closest predicted approach along the plan (centre to centre), the stop line excluded
    min_dist = float("inf")
    for k, (px, py) in enumerate(xy):
        for tid, traj in obstacles.items():
            ox, oy = traj[min(k, len(traj) - 1)]
            min_dist = min(min_dist, float(np.hypot(px - ox, py - oy)))
    return s, v, a, xy, min_dist, planner


def decide(obs: Dict[str, Any], models: Optional[BenchmarkModels]) -> Dict[str, Any]:
    """The decision for one observation, as a JSON-serialisable dictionary."""
    t0 = time.perf_counter()
    scenario = observation_to_scenario(obs)
    samples = live_samples(scenario)
    t1 = time.perf_counter()
    source = obs.get("source", "ml")
    trajectories, used, intervals = predict_obstacles(obs, samples, models, source)
    t2 = time.perf_counter()
    s, v, a, xy, min_dist, planner = plan_route(obs, trajectories)
    t3 = time.perf_counter()
    return {
        "plan": [
            {"k": k, "s": round(float(s[k]), 3), "v": round(float(v[k]), 3), "a": float(a[k]), "x": round(float(xy[k, 0]), 3), "y": round(float(xy[k, 1]), 3)}
            for k in range(len(s))
        ],
        "predictions": {str(tid): {"source": used[tid], "points": [[round(px, 3), round(py, 3)] for px, py in traj]} for tid, traj in trajectories.items()},
        "uncertainty": {str(tid): u for tid, u in intervals.items()},
        "min_distance": None if not np.isfinite(min_dist) else round(min_dist, 2),
        "clearance_violation": bool(np.isfinite(min_dist) and min_dist < SAFETY_RADIUS),
        "ml_agents": sum(1 for s_ in used.values() if s_ == "ml"),
        "expansions": planner.last_expansions,
        "timing_ms": {
            "features": round((t1 - t0) * 1000, 2),
            "predict": round((t2 - t1) * 1000, 2),
            "plan": round((t3 - t2) * 1000, 2),
        },
    }
