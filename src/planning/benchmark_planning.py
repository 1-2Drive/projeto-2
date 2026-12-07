"""
Per-scene planning logic of the Predict-to-Plan benchmark.

A "scene" is one (scenario_id, current_time_step) group of obstacle samples: every
obstacle around the ego vehicle at one instant. For each scene the benchmark

1. builds the ego reference path (a straight line along the current heading),
2. builds four predictions of every obstacle over the 3 s horizon (31 points at 10 Hz):
   reactive (stationary), constant velocity, ML and oracle (the recorded future),
3. plans with each mode of PLAN_MODES and evaluates every plan against the oracle.

scripts/run_predict_to_plan.py (the benchmark table) and scripts/export_web_scenarios.py
(the 3D UI) both use these functions, so the two always show the same plans.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.planning.astar_planner import (
    AStarTrajectoryPlanner,
    DijkstraTrajectoryPlanner,
    GreedyTrajectoryPlanner,
    PlanResult,
)

HORIZON_STEPS = 30  # 3.0 s at 10 Hz
DT = 0.1
OBB_SAFETY_MARGIN = 0.1
LAT_OPTIONS = [-1.5, 0.0, 1.5]

Trajectory = List[Tuple[float, float]]
PREDICTION_SOURCES = ("reactive", "cv", "ml", "oracle")


@dataclass(frozen=True)
class PlanMode:
    """One row of the planning benchmark."""

    name: str  # name in the benchmark table
    mode_id: Optional[str]  # identifier used by the 3D UI; None = benchmark-only baseline
    planner: str  # key in the dictionary returned by make_planners()
    source: str  # which obstacle prediction the planner sees (one of PREDICTION_SOURCES)


PLAN_MODES: Tuple[PlanMode, ...] = (
    PlanMode("Uninformed (1D Reactive)", "reactive", "astar", "reactive"),
    PlanMode("Constant Velocity (1D)", "cv", "astar", "cv"),
    PlanMode("ML Predicted (1D A*)", "ml", "astar", "ml"),
    PlanMode("ML Predicted (2D Frenet A*)", "ml_2d", "astar_2d", "ml"),
    PlanMode("Dijkstra Baseline (1D, h=0)", None, "dijkstra", "ml"),
    PlanMode("Greedy Baseline (1D, f=h)", None, "greedy", "ml"),
    PlanMode("Oracle (1D Ground Truth)", "oracle", "astar", "oracle"),
)

# The five A* modes shown by the 3D UI, in the order of its buttons.
UI_PLAN_MODES: Tuple[PlanMode, ...] = tuple(m for m in PLAN_MODES if m.mode_id is not None)


@dataclass
class SceneInputs:
    """Everything the planners need for one scene."""

    ego_speed: float
    ego_heading: float
    ego_path: np.ndarray  # (n, 2) reference path in map coordinates
    predictions: Dict[str, Dict[int, Trajectory]]  # source -> track_id -> 31 (x, y) points
    headings: Dict[int, float]  # track_id -> obstacle heading at the current instant


def make_planners() -> Dict[str, AStarTrajectoryPlanner]:
    """The planners of the benchmark, with the benchmark's settings."""
    common = dict(horizon_steps=HORIZON_STEPS, dt=DT, max_speed=18.0, safety_radius=3.5)
    return {
        "astar": AStarTrajectoryPlanner(**common),
        "astar_2d": AStarTrajectoryPlanner(**common, max_expansions=3000),
        "dijkstra": DijkstraTrajectoryPlanner(**common),
        "greedy": GreedyTrajectoryPlanner(**common),
    }


def select_critical_scenes(df: pd.DataFrame) -> List[pd.DataFrame]:
    """
    Scenes with at least one obstacle ahead of the ego vehicle: closer than 25 m,
    less than 4 m to the side and more than 1 m ahead. Sorted by (scenario_id, step).
    """
    scenes = []
    for _, group in df.groupby(["scenario_id", "current_time_step"]):
        has_critical = (
            (group["distance_to_ego"] < 25.0) & (group["rel_y"].abs() < 4.0) & (group["rel_x"] > 1.0)
        ).any()
        if has_critical:
            scenes.append(group)
    return scenes


def build_ego_path(ego_row: pd.Series, length: float = 60.0, n: int = 60) -> np.ndarray:
    """Reference path of the ego: a straight line of `length` metres along its current heading."""
    heading = float(ego_row["ego_heading"])
    s_pts = np.linspace(0, length, n)
    return np.column_stack([
        ego_row["ego_x"] + s_pts * np.cos(heading),
        ego_row["ego_y"] + s_pts * np.sin(heading),
    ])


def _two_segment_trajectory(x0: float, y0: float, x1: float, y1: float, x3: float, y3: float) -> Trajectory:
    """31 points at 10 Hz: straight from the current position to +1 s, then straight to +3 s."""
    traj = []
    for step in range(HORIZON_STEPS + 1):
        if step <= 10:
            ratio = step / 10.0
            traj.append((x0 + (x1 - x0) * ratio, y0 + (y1 - y0) * ratio))
        else:
            ratio = (step - 10) / 20.0
            traj.append((x1 + (x3 - x1) * ratio, y1 + (y3 - y1) * ratio))
    return traj


def build_obstacle_predictions(
    scene_df: pd.DataFrame, ml_model=None
) -> Tuple[Dict[str, Dict[int, Trajectory]], Dict[int, float]]:
    """
    The four predictions of every obstacle in the scene, 31 points each (0 to 3 s):
    - reactive: the obstacle stays where it is;
    - cv: constant velocity;
    - ml: two straight segments through the model's +1 s and +3 s predictions
      (constant velocity when no model is given);
    - oracle: two straight segments through the recorded positions at +1 s and +3 s.
    Also returns each obstacle's current heading.
    """
    predictions: Dict[str, Dict[int, Trajectory]] = {source: {} for source in PREDICTION_SOURCES}
    headings: Dict[int, float] = {}

    ml_disp = ml_model.predict_displacements(scene_df) if ml_model is not None else None

    for i, (_, obs_row) in enumerate(scene_df.iterrows()):
        tid = int(obs_row["track_id"])
        ox0 = float(obs_row["agent_x"])
        oy0 = float(obs_row["agent_y"])
        ovx = float(obs_row["agent_vx"])
        ovy = float(obs_row["agent_vy"])
        headings[tid] = float(obs_row["agent_heading"])

        predictions["oracle"][tid] = _two_segment_trajectory(
            ox0, oy0,
            ox0 + float(obs_row["future_dx_1s"]), oy0 + float(obs_row["future_dy_1s"]),
            ox0 + float(obs_row["future_dx_3s"]), oy0 + float(obs_row["future_dy_3s"]),
        )
        predictions["reactive"][tid] = [(ox0, oy0)] * (HORIZON_STEPS + 1)
        predictions["cv"][tid] = [
            (ox0 + ovx * (step * DT), oy0 + ovy * (step * DT)) for step in range(HORIZON_STEPS + 1)
        ]
        if ml_disp is not None:
            predictions["ml"][tid] = _two_segment_trajectory(
                ox0, oy0,
                ox0 + float(ml_disp["1s"][i, 0]), oy0 + float(ml_disp["1s"][i, 1]),
                ox0 + float(ml_disp["3s"][i, 0]), oy0 + float(ml_disp["3s"][i, 1]),
            )
        else:
            predictions["ml"][tid] = predictions["cv"][tid]

    return predictions, headings


def prepare_scene(scene_df: pd.DataFrame, ml_model=None) -> SceneInputs:
    """Ego path and obstacle predictions of one scene."""
    ego_row = scene_df.iloc[0]
    predictions, headings = build_obstacle_predictions(scene_df, ml_model)
    return SceneInputs(
        ego_speed=float(ego_row["ego_speed"]),
        ego_heading=float(ego_row["ego_heading"]),
        ego_path=build_ego_path(ego_row),
        predictions=predictions,
        headings=headings,
    )


def run_modes(
    planners: Dict[str, AStarTrajectoryPlanner],
    inputs: SceneInputs,
    modes: Sequence[PlanMode] = PLAN_MODES,
) -> Dict[str, PlanResult]:
    """Plans the scene with every mode and evaluates each plan against the oracle."""
    gt_obstacles = inputs.predictions["oracle"]
    results: Dict[str, PlanResult] = {}
    for mode in modes:
        planner = planners[mode.planner]
        predicted = inputs.predictions[mode.source]
        d_traj = None
        if mode.planner == "astar_2d":
            s_tr, v_tr, a_tr, d_traj = planner.plan_trajectory_2d(
                ego_init_v=inputs.ego_speed,
                ego_path_xy=inputs.ego_path,
                predicted_obstacles=predicted,
                lat_options=LAT_OPTIONS,
                gt_headings=inputs.headings,
                use_obb=True,
            )
        else:
            s_tr, v_tr, a_tr = planner.plan_trajectory(
                ego_init_v=inputs.ego_speed,
                ego_path_xy=inputs.ego_path,
                predicted_obstacles=predicted,
            )
        results[mode.name] = planner.evaluate_plan_against_ground_truth(
            mode=mode.name,
            ego_path_xy=inputs.ego_path,
            s_traj=s_tr,
            v_traj=v_tr,
            a_traj=a_tr,
            gt_obstacles=gt_obstacles,
            ego_heading=inputs.ego_heading,
            gt_headings=inputs.headings,
            obb_safety_margin=OBB_SAFETY_MARGIN,
            d_traj=d_traj,
        )
    return results


def path_positions(ego_path: np.ndarray, s_traj: Sequence[float], d_traj: Optional[Sequence[float]] = None) -> np.ndarray:
    """
    Map positions (n, 2) of a plan: arc length s along the reference path plus the lateral
    offset d to the left of it. Same conversion as
    AStarTrajectoryPlanner.evaluate_plan_against_ground_truth, so the positions shown are
    the ones the collision check used.
    """
    seg = np.linalg.norm(np.diff(ego_path, axis=0), axis=1)
    s_coords = np.insert(np.cumsum(seg), 0, 0.0)
    total = s_coords[-1]
    out = np.empty((len(s_traj), 2))
    for k, s in enumerate(s_traj):
        d = d_traj[k] if d_traj is not None and k < len(d_traj) else 0.0
        if s <= 0:
            idx, point = 1, ego_path[0]
        elif s >= total:
            idx, point = len(s_coords) - 1, ego_path[-1]
        else:
            idx = int(np.clip(np.searchsorted(s_coords, s), 1, len(s_coords) - 1))
            ratio = (s - s_coords[idx - 1]) / max(1e-4, s_coords[idx] - s_coords[idx - 1])
            point = ego_path[idx - 1] + ratio * (ego_path[idx] - ego_path[idx - 1])
        if abs(d) < 1e-4:
            out[k] = point
            continue
        ds = max(1e-4, s_coords[idx] - s_coords[idx - 1])
        tx, ty = (ego_path[idx] - ego_path[idx - 1]) / ds
        out[k] = (point[0] - d * ty, point[1] + d * tx)  # normal to the left is (-ty, tx)
    return out


def plan_scene(
    planners: Dict[str, AStarTrajectoryPlanner],
    scene_df: pd.DataFrame,
    ml_model=None,
    modes: Sequence[PlanMode] = PLAN_MODES,
) -> Dict[str, PlanResult]:
    """Plans one scene with every mode: {benchmark name: PlanResult}."""
    return run_modes(planners, prepare_scene(scene_df, ml_model), modes)
