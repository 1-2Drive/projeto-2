"""Pedestrian samples from Waymo scenarios: who is about to use a crosswalk, and where they go.

One row per pedestrian and time step. The features describe the pedestrian's own motion, where
it is relative to the nearest crosswalk and lane, and where the ego vehicle is. Two kinds of
targets, both measured from the recorded future:
  * ``cross_3s``: the pedestrian is on a crosswalk at some moment in the next 3 s;
  * ``future_agent_d[xy]_{1,3,5}s``: the displacement in the pedestrian's own frame.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

PEDESTRIAN_TYPE = 2
WALKING_SPEED = 0.3  # m/s below which the velocity direction is not a direction


def point_polygon(points: np.ndarray, polygon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Distance of each point to the polygon outline (0 inside) and the nearest outline point."""
    a = polygon
    b = np.roll(polygon, -1, axis=0)
    ab = b - a
    denom = np.maximum((ab * ab).sum(axis=1), 1e-9)
    t = np.clip(((points[:, None, :] - a[None]) * ab[None]).sum(axis=2) / denom, 0.0, 1.0)
    closest = a[None] + t[..., None] * ab[None]
    d = np.linalg.norm(points[:, None, :] - closest, axis=2)
    j = d.argmin(axis=1)
    rows = np.arange(len(points))
    px, py = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    for (x1, y1), (x2, y2) in zip(a, b):
        crosses = (y1 > py) != (y2 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (px < x_at)
    return np.where(inside, 0.0, d[rows, j]), closest[rows, j]


def nearest_crosswalk(points: np.ndarray, crosswalks: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Distance to the nearest crosswalk and the nearest point on it, for each point."""
    best = np.full(len(points), np.inf)
    near = np.zeros_like(points)
    for polygon in crosswalks:
        d, c = point_polygon(points, polygon)
        better = d < best
        best = np.where(better, d, best)
        near[better] = c[better]
    return best, near


class PedestrianExtractor:
    COLUMNS = [
        "scenario_id", "track_id", "current_time_step", "ego_speed", "agent_x", "agent_y",
        "agent_vx", "agent_vy", "agent_speed", "agent_heading", "rel_x", "rel_y", "distance_to_ego",
        "past_dx_1s", "past_dy_1s", "past_speed_mean", "past_heading_change",
        "crosswalk_dist", "in_crosswalk", "crosswalk_closing_speed", "crosswalk_alignment", "lane_dist",
        "future_agent_dx_1s", "future_agent_dy_1s", "future_agent_dx_3s", "future_agent_dy_3s",
        "future_agent_dx_5s", "future_agent_dy_5s", "cross_3s",
    ]

    def __init__(self, history_steps: int = 10, step_stride: int = 10, max_distance_to_ego: float = 55.0, object_type: int = PEDESTRIAN_TYPE):
        self.object_type = object_type  # 2 pedestrians (default), 3 cyclists: same features and targets
        self.history_steps = history_steps
        self.step_stride = step_stride
        self.max_distance_to_ego = max_distance_to_ego

    @staticmethod
    def map_geometry(scenario) -> Tuple[List[np.ndarray], np.ndarray]:
        crosswalks = [
            np.array([[p.x, p.y] for p in f.crosswalk.polygon])
            for f in scenario.map_features
            if f.HasField("crosswalk") and len(f.crosswalk.polygon) >= 3
        ]
        lane_pts = [
            [[p.x, p.y] for p in f.lane.polyline]
            for f in scenario.map_features
            if f.HasField("lane") and len(f.lane.polyline) >= 2
        ]
        lanes = np.array([p for line in lane_pts for p in line]) if lane_pts else np.zeros((0, 2))
        return crosswalks, lanes

    def extract_from_scenario(self, scenario) -> List[dict]:
        crosswalks, lanes = self.map_geometry(scenario)
        if not crosswalks:
            return []
        tracks = scenario.tracks
        sdc = list(tracks[scenario.sdc_track_index].states)
        rows: List[dict] = []
        for idx, track in enumerate(tracks):
            if track.object_type != self.object_type:
                continue
            states = list(track.states)
            n = len(states)
            xy = np.array([[s.center_x, s.center_y] for s in states])
            valid = np.array([s.valid for s in states])
            inside = np.zeros(n, dtype=bool)
            if valid.any():
                dist_all, _ = nearest_crosswalk(xy, crosswalks)
                inside = (dist_all == 0.0) & valid
            for t in range(self.history_steps, n - 50, self.step_stride):
                row = self._row(scenario, idx, states, sdc, xy, valid, inside, crosswalks, lanes, t)
                if row is not None:
                    rows.append(row)
        return rows

    def _row(self, scenario, idx, states, sdc, xy, valid, inside, crosswalks, lanes, t) -> Optional[dict]:
        h = self.history_steps
        if not (sdc[t].valid and valid[t] and valid[t - h] and valid[t + 10] and valid[t + 30]):
            return None
        ego = sdc[t]
        dx, dy = xy[t, 0] - ego.center_x, xy[t, 1] - ego.center_y
        distance = float(np.hypot(dx, dy))
        if distance > self.max_distance_to_ego:
            return None
        s = states[t]
        vx, vy = s.velocity_x, s.velocity_y
        speed = float(np.hypot(vx, vy))
        heading = float(np.arctan2(vy, vx)) if speed > WALKING_SPEED else float(s.heading)
        c, sn = np.cos(heading), np.sin(heading)
        cw_dist, near = nearest_crosswalk(xy[t:t + 1], crosswalks)
        to_cw = near[0] - xy[t]
        norm = float(np.hypot(*to_cw))
        direction = to_cw / norm if norm > 1e-6 else np.zeros(2)
        closing = float(vx * direction[0] + vy * direction[1])
        alignment = closing / speed if speed > WALKING_SPEED else 0.0
        lane_dist = float(np.min(np.linalg.norm(lanes - xy[t], axis=1))) if len(lanes) else 99.0
        past = xy[t] - xy[t - h]
        speeds = [np.hypot(states[t - k].velocity_x, states[t - k].velocity_y) for k in range(h)]
        turn = (states[t].heading - states[t - h].heading + np.pi) % (2 * np.pi) - np.pi
        row = {
            "scenario_id": scenario.scenario_id, "track_id": int(idx), "current_time_step": t,
            "ego_speed": float(np.hypot(ego.velocity_x, ego.velocity_y)),
            "agent_x": float(xy[t, 0]), "agent_y": float(xy[t, 1]), "agent_vx": float(vx), "agent_vy": float(vy),
            "agent_speed": speed, "agent_heading": heading,
            "rel_x": float(np.cos(ego.heading) * dx + np.sin(ego.heading) * dy),
            "rel_y": float(-np.sin(ego.heading) * dx + np.cos(ego.heading) * dy),
            "distance_to_ego": distance,
            "past_dx_1s": float(past[0]), "past_dy_1s": float(past[1]),
            "past_speed_mean": float(np.mean(speeds)), "past_heading_change": float(turn),
            "crosswalk_dist": float(cw_dist[0]), "in_crosswalk": int(cw_dist[0] == 0.0),
            "crosswalk_closing_speed": closing, "crosswalk_alignment": alignment, "lane_dist": lane_dist,
        }
        for label, steps in (("1s", 10), ("3s", 30), ("5s", 50)):
            tt = t + steps
            if tt < len(states) and valid[tt]:
                d = xy[tt] - xy[t]
                row[f"future_agent_dx_{label}"] = float(c * d[0] + sn * d[1])
                row[f"future_agent_dy_{label}"] = float(-sn * d[0] + c * d[1])
            else:
                row[f"future_agent_dx_{label}"] = row[f"future_agent_dy_{label}"] = float("nan")
        row["cross_3s"] = int(inside[t:t + 31].any())
        return row

    def to_dataframe(self, rows: List[dict]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=self.COLUMNS)
