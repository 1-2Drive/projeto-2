"""Vehicles approaching a stop sign, from the Waymo scenarios (read only).

One row per vehicle and moment (every 1 s) with a stop sign 3-40 m ahead of it and roughly in its
way. Target: does it come to a stop (< 0.5 m/s) within 5 s, within 15 m of the sign? The features
are what the sandbox can compute from the same 1 s of history: distance ahead and aside of the
sign, speed, and the speed one second earlier.
"""

from typing import List, Optional

import numpy as np
import pandas as pd

VEHICLE_TYPE = 1
FEATURES = ["sign_fwd", "sign_lat", "speed", "speed_1s_ago", "accel_1s", "needed_decel", "heading_change"]


class StopSignExtractor:
    COLUMNS = ["scenario_id", "track_id", "current_time_step", *FEATURES, "stops_5s"]

    def __init__(self, history_steps: int = 10, step_stride: int = 10, max_fwd: float = 40.0, max_lat: float = 8.0):
        self.history_steps, self.step_stride, self.max_fwd, self.max_lat = history_steps, step_stride, max_fwd, max_lat

    @staticmethod
    def signs(scenario) -> np.ndarray:
        return np.array([[f.stop_sign.position.x, f.stop_sign.position.y] for f in scenario.map_features if f.HasField("stop_sign")]).reshape(-1, 2)

    def extract_from_scenario(self, scenario) -> List[dict]:
        signs = self.signs(scenario)
        if not len(signs):
            return []
        rows: List[dict] = []
        h = self.history_steps
        for idx, track in enumerate(scenario.tracks):
            if track.object_type != VEHICLE_TYPE:
                continue
            st = list(track.states)
            n = len(st)
            valid = np.array([s.valid for s in st])
            xy = np.array([[s.center_x, s.center_y] for s in st])
            speed = np.array([np.hypot(s.velocity_x, s.velocity_y) for s in st])
            for t in range(h, n - 50, self.step_stride):
                if not (valid[t] and valid[t - h] and valid[t : t + 51].all()):
                    continue
                row = self._row(scenario.scenario_id, idx, st, xy, speed, signs, t)
                if row is not None:
                    rows.append(row)
        return rows

    def _row(self, sid, idx, st, xy, speed, signs, t) -> Optional[dict]:
        heading = st[t].heading
        c, s = np.cos(heading), np.sin(heading)
        d = signs - xy[t]
        fwd, lat = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        ok = (fwd > 3) & (fwd < self.max_fwd) & (np.abs(lat) < self.max_lat)
        if not ok.any():
            return None
        k = int(np.argmin(np.where(ok, fwd, np.inf)))
        h = self.history_steps
        v = float(speed[t])
        turn = (heading - st[t - h].heading + np.pi) % (2 * np.pi) - np.pi
        stops = False
        near = np.hypot(*(xy[t : t + 51] - signs[k]).T)
        slow = np.where(speed[t : t + 51] < 0.5)[0]
        if len(slow):
            stops = bool(near[slow[0]] < 15.0)
        return {
            "scenario_id": sid, "track_id": int(idx), "current_time_step": t,
            "sign_fwd": float(fwd[k]), "sign_lat": float(lat[k]), "speed": v,
            "speed_1s_ago": float(speed[t - h]), "accel_1s": float(v - speed[t - h]),
            "needed_decel": float(v * v / (2 * max(fwd[k], 1.0))), "heading_change": float(turn),
            "stops_5s": int(stops),
        }

    def to_dataframe(self, rows: List[dict]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=self.COLUMNS)
