"""
Live decisions for the closed-loop sandbox.

The browser simulates a city and sends, every half second, an observation: the last second of every
road user around the ego at 10 Hz, the ego's route ahead, its speed limit, the traffic lights around
and the stop line of a blocked exit or of its destination. This module answers with the decision of
the Predict-to-Plan pipeline, using the code of the benchmark unchanged:

1. the observation becomes a scenario_pb2.Scenario with 11 steps (1 s of history + the present);
2. SequenceExtractor.samples_at(..., require_future=False) and PandasFeaturePipeline compute the
   same features as for training;
3. build_obstacle_predictions gives the ML trajectory (tuned HistGB) of every vehicle the extractor
   accepts; the others (stopped vehicles, pedestrians, cyclists) get constant velocity;
4. SpeedPlanner (the closed-loop planner, docs/planeador_ciclo_fechado.md) plans the speed along
   the route: collisions are forbidden, the stop lines are hard constraints on the front bumper
   (a traffic light's only in the steps it is red), and the plan is the cheapest of the
   discretised problem. Whether the ego stops at a light or goes through on yellow is the
   planner's choice: no rule decides it.

Observation (JSON):
    {"ego": {"length", "width", "history": [[x, y, vx, vy, heading] | null] * 11},
     "agents": [{"id", "type": "VEHICLE"|"PEDESTRIAN"|"CYCLIST"|"OTHER", "length", "width", "history": [...] * 11}],
     "path": [[x, y], ...], "max_speed": m/s, "stop_s": m | null, "source": "ml"|"cv",
     "signals": [{"x", "y", "heading", "state": "STOP"|"CAUTION"|"GO"|"UNKNOWN", "must_stop": [bool] * 31}]}
stop_s is the distance along the path, from the ego's centre, of a line where its front must stop
other than a traffic light (a blocked exit or the destination), with its stop_reason.
signals (optional) are the traffic lights around: the stop point of each controlled lane, the lane's
direction there, its present state and whether it is red at each step of the next 3 s (must_stop;
without it the present state is held, as the benchmark does with predictions). They become a Waymo
map lane and its lane state, so that the extractor computes the signal features of the vehicles as
it does on recorded scenarios; the lights on the route become stop constraints of the planner
(signal_constraints).
History entries are oldest first; the last one is the present. Map coordinates in metres.
"""

import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from waymo_open_dataset.protos import map_pb2, scenario_pb2

from src.features.pandas_feature_pipeline import PandasFeaturePipeline
from src.models.benchmark_models import BenchmarkModels
from src.planning.benchmark_planning import DT, HORIZON_STEPS, build_obstacle_predictions
from src.planning.geometry import ReferencePath, boxes_overlap
from src.planning.predictions import headings_from_motion
from src.planning.speed_planner import PlannerConfig, PredictedObstacles, SpeedPlanner, StopConstraint
from src.models.pedestrian_models import PedestrianModels
from src.preprocessing.sequence_extractor import SequenceExtractor
from src.models.stop_sign_model import StopSignModel
from src.preprocessing.stop_sign_extractor import FEATURES as STOP_FEATURES
from src.sandbox.pedestrians import INTENT_ID_OFFSET, predict_pedestrians

HISTORY_STEPS = 10  # 1 s at 10 Hz, as the extractor expects
CURRENT = HISTORY_STEPS
OBJECT_TYPES = {"VEHICLE": 1, "PEDESTRIAN": 2, "CYCLIST": 3, "OTHER": 4}
SAFETY_RADIUS = 3.5  # m between centres: below it a decision reports a clearance violation (as the benchmark)
# The closed-loop planner with its own settings, except the horizon: 3 s (31 points at 10 Hz), as
# the predictions of the benchmark's model, the uncertainty cone and the UI expect.
PLANNER_CONFIG = PlannerConfig(horizon=HORIZON_STEPS * DT)
NEAR_PATH = 6.5  # m: farther than this from the path, no obstacle can touch the ego's box
MIN_HEADING_STEP = 0.05  # m: below it an obstacle keeps its heading (as the closed-loop predictions)
DEFAULT_HEIGHT = {"VEHICLE": 1.6, "PEDESTRIAN": 1.8, "CYCLIST": 1.7, "OTHER": 1.5}
SIGNAL_STATES = {
    "UNKNOWN": map_pb2.TrafficSignalLaneState.LANE_STATE_UNKNOWN,
    "STOP": map_pb2.TrafficSignalLaneState.LANE_STATE_STOP,
    "CAUTION": map_pb2.TrafficSignalLaneState.LANE_STATE_CAUTION,
    "GO": map_pb2.TrafficSignalLaneState.LANE_STATE_GO,
}
SIGNAL_LANE_ID0 = 1_000_000  # map ids of the signal lanes (no clash with track ids)
SIGNAL_LANE_HALF = 5.0  # m of lane drawn on each side of the stop point, for its direction
SIGNAL_LATERAL = 1.0  # m: a stop point farther than this from the route belongs to another lane
SIGNAL_HEADING = np.radians(30.0)  # a lane more than this off the route's direction is not the ego's
STOP_CLEARANCE = 0.5  # m left between the ego's front and a light's line
STANDING_SPEED = 0.3  # m/s: the sandbox's STOP rule counts this as standing still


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
    obs: Dict[str, Any],
    samples: pd.DataFrame,
    models: Optional[BenchmarkModels],
    source: str = "ml",
    timings: Optional[Dict[str, float]] = None,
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
        # "none": the reactive baseline, which sees where everyone is but not where they are going
        trajectories[int(agent["id"])] = constant_velocity(x, y, 0.0 if source == "none" else vx, 0.0 if source == "none" else vy)
        used[int(agent["id"])] = "cv"

    intervals: Dict[int, Dict[str, Any]] = {}
    if source == "ml" and models is not None and not samples.empty:
        t_point = time.perf_counter()
        preds, headings = build_obstacle_predictions(samples, models.ml)
        for tid, traj in preds["ml"].items():
            trajectories[tid] = traj
            used[tid] = "ml"
        t_bounds = time.perf_counter()
        bounds = models.quantile.predict_intervals(samples)
        if timings is not None:
            timings["point_ms"] = (t_bounds - t_point) * 1000
            timings["intervals_ms"] = (time.perf_counter() - t_bounds) * 1000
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
    same plan, faster (the planner projects every obstacle on its station-time grid).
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


def signals_on_route(path: ReferencePath, signals) -> List[Tuple[float, np.ndarray, str]]:
    """
    The traffic lights on the route: (station of the stop point from the ego's centre, red at each
    of the HORIZON_STEPS + 1 steps, present state), nearest first. A light counts when its stop point
    is on the route (within SIGNAL_LATERAL) and its lane runs the route's way; once the ego's centre
    has crossed the line it no longer does.
    """
    out = []
    for sig in signals or []:
        station, lateral = path.project((float(sig["x"]), float(sig["y"])))
        if station <= 0.0 or lateral > SIGNAL_LATERAL:
            continue
        turn = (float(sig["heading"]) - float(path.heading(station)) + np.pi) % (2 * np.pi) - np.pi
        if abs(turn) > SIGNAL_HEADING:
            continue
        state = str(sig.get("state", "UNKNOWN")).upper()
        future = sig.get("must_stop")
        if future is None:
            red = np.full(HORIZON_STEPS + 1, state == "STOP")
        else:
            future = np.asarray(future, bool)[: HORIZON_STEPS + 1]
            red = np.concatenate([future, np.repeat(future[-1:], HORIZON_STEPS + 1 - len(future))])
        out.append((station, red, state))
    return sorted(out, key=lambda item: item[0])


def signal_constraints(lights, ego_length: float, ego_speed: float) -> List[StopConstraint]:
    """
    Two stop constraints per light, both only in the steps it is red: the front may not pass
    STOP_CLEARANCE before the line (where it waits), and the centre may not pass the line (the
    sandbox counts a red-light violation when the centre crosses it; the planner checks the front,
    so that line is half a length further on). Going through on yellow is then allowed only if the
    whole car is over the line before it turns red.

    A standing ego whose front is already past the waiting point stays where it is. Without that the
    planner drops the line it is past and creeps on until its centre reaches the signal, where a STOP
    can no longer be served.
    """
    half = ego_length / 2
    out = []
    for station, red, _ in lights:
        waiting = station - STOP_CLEARANCE
        if ego_speed <= STANDING_SPEED and waiting < half:
            waiting = half
        out += [StopConstraint(waiting, red), StopConstraint(station + half, red)]
    return out


def _plan_hits_obstacle(path: ReferencePath, plan, ego_size, predicted: PredictedObstacles) -> bool:
    """
    The search places the vehicle on a grid of cells, so a plan that creeps less than one cell
    can touch an obstacle that is already at the edge of its real box without the grid seeing it.
    This checks the plan at its exact positions against the real boxes of the obstacles ahead.
    """
    start_s, _ = path.frenet(predicted.positions[:, 0])
    ahead = start_s > 0.0
    if not ahead.any():
        return False
    xy = path.position(plan.stations, plan.offsets)
    heading = path.heading(plan.stations)
    steps = min(len(xy), predicted.positions.shape[1])
    positions = predicted.positions[ahead, :steps].transpose(1, 0, 2)  # (K, N, 2)
    hit = boxes_overlap(
        xy[:steps, None, :], heading[:steps, None], np.asarray(ego_size, float),
        positions, predicted.headings[ahead, :steps].T, predicted.sizes[None, ahead, :],
    )
    return bool(hit.any())


def _brake_in_place(plan, deceleration: float):
    """Stations and speeds of braking as hard as allowed from where the plan starts."""
    times = np.arange(len(plan.speeds)) * plan.dt
    speed = float(plan.speeds[0])
    travelled, speeds = SpeedPlanner._advance(speed, -deceleration, times)
    return plan.stations[0] + travelled, speeds


def plan_route(obs: Dict[str, Any], obstacles: Dict[int, List[Tuple[float, float]]]):
    """
    Speed plan along the route with the closed-loop planner (SpeedPlanner): no overlap with a
    predicted obstacle (with margins), the front bumper never past the stop line sent nor a traffic
    light's while it is red (signal_constraints), the road's speed limit, and the plan must end
    where the ego can still stop. Returns the stations, speeds and accelerations at 10 Hz (31
    points), their positions, the closest predicted approach, the MotionPlan and the stop that held
    the plan ((station of the front's line, reason) or None).
    """
    path_xy = np.asarray(obs["path"], dtype=float)
    if len(path_xy) < 2:
        raise ValueError("path needs at least two points")
    history = obs["ego"]["history"]
    cur = _current(history)
    if cur is None:
        raise ValueError("the ego has no present state")
    ego_v = float(np.hypot(cur[2], cur[3]))
    prev = history[-2] if len(history) > 1 else None
    start_acc = (ego_v - float(np.hypot(prev[2], prev[3]))) / DT if prev is not None else 0.0
    ego = obs["ego"]
    ego_size = (float(ego.get("length", 5.1)), float(ego.get("width", 2.0)))

    near = obstacles_near_path(path_xy, obstacles)
    agents = {int(a["id"]): a for a in obs.get("agents", [])}
    ids = list(near)
    if ids:
        positions = np.array([near[t] for t in ids], dtype=float)
        current_heading = np.array([float(_current(agents[t]["history"])[4]) if t in agents else 0.0 for t in ids])
        sizes = np.array([[float(agents[t].get("length", 4.5)), float(agents[t].get("width", 1.9))] if t in agents else [4.5, 1.9] for t in ids])
        predicted = PredictedObstacles(positions, headings_from_motion(positions, current_heading, MIN_HEADING_STEP), sizes, np.ones(positions.shape[:2], bool))
    else:
        predicted = PredictedObstacles.empty(HORIZON_STEPS)
    path = ReferencePath(path_xy)
    stops = []
    if obs.get("stop_s") is not None:
        stops.append(StopConstraint(float(obs["stop_s"]), np.ones(HORIZON_STEPS + 1, bool)))
    lights = signals_on_route(path, obs.get("signals"))
    stops += signal_constraints(lights, ego_size[0], ego_v)
    plan = SpeedPlanner(PLANNER_CONFIG).plan(
        path, 0.0, ego_v, ego_size, predicted, DT,
        speed_limit=float(obs.get("max_speed", 12.5)), stops=stops, start_acceleration=start_acc,
    )
    s, v = plan.stations, plan.speeds
    if ids and _plan_hits_obstacle(path, plan, ego_size, predicted):
        s, v = _brake_in_place(plan, PLANNER_CONFIG.emergency_deceleration)
        plan = replace(plan, stations=s, speeds=v, accelerations=np.diff(v) / DT, feasible=False)
    # What held the plan: the first line ahead the front ends behind, that still says stop then.
    held = [(float(obs["stop_s"]), obs.get("stop_reason") or "stop")] if obs.get("stop_s") is not None else []
    held += [(station - STOP_CLEARANCE, "red") for station, red, _ in lights if red.any()]
    front = s[-1] + ego_size[0] / 2
    held = [h for h in held if ego_size[0] / 2 <= h[0] and front <= h[0] + 1e-6]
    stop = min(held) if held else None
    a = np.append(plan.accelerations, plan.accelerations[-1] if len(plan.accelerations) else 0.0)
    xy = path.position(s)
    # Closest predicted approach along the plan (centre to centre), the stop line excluded
    min_dist = float("inf")
    for k, (px, py) in enumerate(xy):
        for tid, traj in obstacles.items():
            ox, oy = traj[min(k, len(traj) - 1)]
            min_dist = min(min_dist, float(np.hypot(px - ox, py - oy)))
    return s, v, a, xy, min_dist, plan, stop


def apply_stop_signs(obs: Dict[str, Any], trajectories, used, stop_model: Optional[StopSignModel]) -> None:
    """Vehicles approaching a stop sign: where the model says they stop, their trajectory brakes to a halt at it."""
    signs = np.array([[s["x"], s["y"]] for s in obs.get("signals") or [] if s.get("stop_sign")]).reshape(-1, 2)
    if stop_model is None or not len(signs):
        return
    rows, meta = [], []
    for agent in obs.get("agents", []):
        h = agent["history"]
        if agent.get("type", "VEHICLE") != "VEHICLE" or h[-1] is None or h[0] is None:
            continue
        x, y, vx, vy, hd = h[-1]
        speed = float(np.hypot(vx, vy))
        if speed < 0.5:
            continue
        heading = float(np.arctan2(vy, vx))
        c, s = np.cos(heading), np.sin(heading)
        d = signs - np.array([x, y])
        fwd, lat = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        ok = (fwd > 3) & (fwd < 40) & (np.abs(lat) < 8)
        if not ok.any():
            continue
        k = int(np.argmin(np.where(ok, fwd, np.inf)))
        past = float(np.hypot(h[0][2], h[0][3]))
        rows.append({"sign_fwd": fwd[k], "sign_lat": lat[k], "speed": speed, "speed_1s_ago": past, "accel_1s": speed - past,
                     "needed_decel": speed * speed / (2 * max(fwd[k], 1.0)), "heading_change": float((hd - h[0][4] + np.pi) % (2 * np.pi) - np.pi)})
        meta.append((int(agent["id"]), x, y, speed, heading, float(fwd[k])))
    if not rows:
        return
    prob = stop_model.predict_proba(pd.DataFrame(rows, columns=STOP_FEATURES))
    for p, (tid, x, y, v, hd, fwd) in zip(prob, meta):
        if p < stop_model.threshold:
            continue
        dist = max(fwd - 2.0, 0.5)
        a = min(v * v / (2 * dist), 6.0)
        traj = []
        for k in range(HORIZON_STEPS + 1):
            t = min(k * DT, v / a)
            r = v * t - 0.5 * a * t * t
            traj.append((x + np.cos(hd) * r, y + np.sin(hd) * r))
        trajectories[tid] = traj
        used[tid] = "ml"


def decide(obs: Dict[str, Any], models: Optional[BenchmarkModels], ped_models: Optional[PedestrianModels] = None, cyclist_models: Optional[PedestrianModels] = None, stop_model: Optional[StopSignModel] = None) -> Dict[str, Any]:
    """The decision for one observation, as a JSON-serialisable dictionary."""
    t0 = time.perf_counter()
    scenario = observation_to_scenario(obs)
    samples = live_samples(scenario)
    t1 = time.perf_counter()
    source = obs.get("source", "ml")
    parts: Dict[str, float] = {}
    trajectories, used, intervals = predict_obstacles(obs, samples, models, source, parts)
    pedestrians: Dict[int, Dict[str, Any]] = {}
    if source == "ml":
        apply_stop_signs(obs, trajectories, used, stop_model)
        pedestrians = predict_pedestrians(obs, ped_models, cyclist_models)
        by_id = {int(a["id"]): a for a in obs.get("agents", [])}
        extra = []
        for tid, ped in pedestrians.items():
            trajectories[tid] = ped["trajectory"]
            used[tid] = "ml"
            if ped["intent"] is not None:
                # The intent trajectory is one more (pedestrian-sized) obstacle for the planner.
                trajectories[tid + INTENT_ID_OFFSET] = ped["intent"]
                used[tid + INTENT_ID_OFFSET] = "ml"
                extra.append({**by_id[tid], "id": tid + INTENT_ID_OFFSET})
        obs = {**obs, "agents": list(obs.get("agents", [])) + extra}
    t2 = time.perf_counter()
    s, v, a, xy, min_dist, plan, stop = plan_route(obs, trajectories)
    # Other paths for the ego (e.g. the lanes beside it): the same predictions, one more plan each.
    alternatives = []
    for alt in obs.get("alt_paths") or []:
        _, v_alt, _, _, d_alt, plan_alt, _ = plan_route({**obs, "path": alt}, trajectories)
        alternatives.append(
            {
                "feasible": bool(plan_alt.feasible),
                "mean_v": round(float(np.mean(v_alt)), 3),
                "min_distance": None if not np.isfinite(d_alt) else round(d_alt, 2),
            }
        )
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
        "stop_s": None if stop is None else round(stop[0], 3),
        "stop_reason": None if stop is None else stop[1],
        "pedestrians": {str(t): {"p_cross": round(p["p_cross"], 3), "uses_crosswalk": p["uses_crosswalk"]} for t, p in pedestrians.items()},
        "ml_agents": sum(1 for s_ in used.values() if s_ == "ml"),
        "expansions": plan.expanded,
        "feasible": bool(plan.feasible),
        "alternatives": alternatives,
        "timing_ms": {
            "features": round((t1 - t0) * 1000, 2),
            "predict": round((t2 - t1) * 1000, 2),
            "point_models": round(parts.get("point_ms", 0.0), 2),
            "uncertainty_cone": round(parts.get("intervals_ms", 0.0), 2),
            "plan": round((t3 - t2) * 1000, 2),
        },
    }
