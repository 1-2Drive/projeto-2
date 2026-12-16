"""Pedestrians in the live decision: will they use a crosswalk, and where will they be.

The browser sends the crosswalks and the lane centre lines around the ego. For every pedestrian
the features are the ones of data/processed/pedestrian_samples.csv, computed from the same 1 s of
history, and the models of src/models/pedestrian_models.py answer. Nothing here decides who
stops: the two outputs become predicted trajectories for the planner.

  * trajectory: the model's displacement at 1 s and 3 s, joined linearly;
  * intent: if the probability of being on a crosswalk within 3 s reaches the learned threshold,
    a second trajectory walks to the nearest crosswalk (and through it) at the walking speed of
    the pedestrians who cross in the data.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.models.pedestrian_models import FEATURES, PedestrianModels
from src.planning.benchmark_planning import DT, HORIZON_STEPS
from src.preprocessing.pedestrian_extractor import WALKING_SPEED, nearest_crosswalk

INTENT_ID_OFFSET = 1_000_000  # the intent trajectory of pedestrian i is obstacle i + this


VULNERABLE = ("PEDESTRIAN", "CYCLIST")


def pedestrian_features(obs: Dict[str, Any], kind: str = "PEDESTRIAN") -> pd.DataFrame:
    """One row per pedestrian (or cyclist, `kind`) with a present state, with the columns of FEATURES (+ id, x, y, heading)."""
    ego = obs["ego"]["history"][-1]
    crosswalks = [np.asarray(c, dtype=float) for c in obs.get("crosswalks", [])]
    lane_pts = [np.asarray(l, dtype=float) for l in obs.get("lanes", []) if len(l)]
    lanes = np.vstack(lane_pts) if lane_pts else np.zeros((0, 2))
    rows = []
    for agent in obs.get("agents", []):
        h = agent["history"]
        if agent.get("type") != kind or h[-1] is None or h[0] is None:
            continue
        x, y, vx, vy, hd = h[-1]
        speed = float(np.hypot(vx, vy))
        heading = float(np.arctan2(vy, vx)) if speed > WALKING_SPEED else float(hd)
        here = np.array([[x, y]])
        if crosswalks:
            cw_dist, near = nearest_crosswalk(here, crosswalks)
            to_cw = near[0] - here[0]
            norm = float(np.hypot(*to_cw))
            direction = to_cw / norm if norm > 1e-6 else np.zeros(2)
            closing = float(vx * direction[0] + vy * direction[1])
        else:
            cw_dist, near, closing = np.array([99.0]), here, 0.0
        speeds = [np.hypot(e[2], e[3]) for e in h[:-1] if e is not None]
        dx, dy = x - ego[0], y - ego[1]
        rows.append({
            "id": int(agent["id"]), "x": float(x), "y": float(y), "heading": heading,
            "near_x": float(near[0][0]), "near_y": float(near[0][1]),
            "agent_speed": speed, "past_dx_1s": float(x - h[0][0]), "past_dy_1s": float(y - h[0][1]),
            "past_speed_mean": float(np.mean(speeds)) if speeds else speed,
            "past_heading_change": float((hd - h[0][4] + np.pi) % (2 * np.pi) - np.pi),
            "crosswalk_dist": float(cw_dist[0]), "in_crosswalk": int(cw_dist[0] == 0.0),
            "crosswalk_closing_speed": closing, "crosswalk_alignment": closing / speed if speed > WALKING_SPEED else 0.0,
            "lane_dist": float(np.min(np.linalg.norm(lanes - here[0], axis=1))) if len(lanes) else 99.0,
            "rel_x": float(np.cos(ego[4]) * dx + np.sin(ego[4]) * dy),
            "rel_y": float(-np.sin(ego[4]) * dx + np.cos(ego[4]) * dy),
            "distance_to_ego": float(np.hypot(dx, dy)),
            "ego_speed": float(np.hypot(ego[2], ego[3])),
        })
    return pd.DataFrame(rows)


def _line(points: List[tuple], times: List[float]) -> List[tuple]:
    """31 points at 10 Hz through (0, 0) and the given points at the given times."""
    t = np.arange(HORIZON_STEPS + 1) * DT
    xs = np.interp(t, [0.0] + times, [0.0] + [p[0] for p in points])
    ys = np.interp(t, [0.0] + times, [0.0] + [p[1] for p in points])
    return list(zip(xs, ys))


def predict_pedestrians(obs: Dict[str, Any], models: Optional[PedestrianModels], cyclist_models: Optional[PedestrianModels] = None) -> Dict[int, Dict[str, Any]]:
    """Per pedestrian (and cyclist) id: probability of using a crosswalk, whether that passes the
    threshold, the model trajectory and, if it does, the intent trajectory (31 world points each).
    Cyclists are answered by their own models, trained on the cyclists of the data."""
    out: Dict[int, Dict[str, Any]] = {}
    for kind, m in (("PEDESTRIAN", models), ("CYCLIST", cyclist_models)):
        if m is not None:
            features = pedestrian_features(obs, kind)
            predictions = _predict_kind(features, m)
            if kind == "CYCLIST":
                # Keep the learned trajectory, but do not add a synthetic walking-speed
                # crossing for a cyclist observed stationary at a STOP. That extra intent
                # could indefinitely block the vehicle to which the cyclist is yielding.
                signs = [s for s in obs.get("signals", []) if s.get("stop_sign")]
                for _, row in features.iterrows():
                    if row["agent_speed"] > 0.3 or row["past_speed_mean"] > 0.3:
                        continue
                    c, s = np.cos(row["heading"]), np.sin(row["heading"])
                    for sign in signs:
                        dx, dy = sign["x"] - row["x"], sign["y"] - row["y"]
                        # The City sends a sign at the end of its lane, facing its traffic. The
                        # heading keeps the other direction out, so a sign on the kerb (up to
                        # 5 m to the side) still counts.
                        facing = np.cos(sign.get("heading", row["heading"]) - row["heading"]) > 0.7
                        if facing and 0 <= c * dx + s * dy <= 6 and abs(-s * dx + c * dy) <= 5:
                            # Both: the ego reads the intent, the traffic reads uses_crosswalk.
                            predictions[int(row["id"])].update(intent=None, uses_crosswalk=False)
                            break
            out.update(predictions)
    return out


def _predict_kind(df: pd.DataFrame, models: PedestrianModels) -> Dict[int, Dict[str, Any]]:
    if df.empty:
        return {}
    prob = models.crossing.predict_proba(df)
    disp = models.trajectory.predict_displacements(df)
    out: Dict[int, Dict[str, Any]] = {}
    for i, row in df.reset_index(drop=True).iterrows():
        c, s = np.cos(row["heading"]), np.sin(row["heading"])
        local = _line([tuple(disp["1s"][i]), tuple(disp["3s"][i])], [1.0, 3.0])
        world = [(row["x"] + c * a - s * b, row["y"] + s * a + c * b) for a, b in local]
        intent = None
        uses = bool(prob[i] >= models.threshold)
        if uses:
            to = np.array([row["near_x"] - row["x"], row["near_y"] - row["y"]])
            norm = float(np.hypot(*to))
            if norm > 1e-6:
                u = to / norm
            else:  # already on it: carry on in the direction of motion
                u = np.array([c, s])
            speed = max(row["agent_speed"], models.walk_speed)
            intent = [(row["x"] + u[0] * speed * k * DT, row["y"] + u[1] * speed * k * DT) for k in range(HORIZON_STEPS + 1)]
        out[int(row["id"])] = {"p_cross": float(prob[i]), "uses_crosswalk": uses, "trajectory": world, "intent": intent, "target": [round(float(row["near_x"]), 3), round(float(row["near_y"]), 3)]}
    return out
