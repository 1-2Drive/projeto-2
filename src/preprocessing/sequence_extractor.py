"""
Sequence Extractor for Waymo Open Motion Dataset.
Extracts ego-relative trajectory observation windows (history) and future target displacements
for interactive obstacle vehicles to feed ML trajectory predictors.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class TrajectorySample:
    scenario_id: str
    track_id: int
    object_type: int
    current_time_step: int
    # Ego state at current_time_step
    ego_x: float
    ego_y: float
    ego_speed: float
    ego_heading: float
    # Target vehicle state
    agent_x: float
    agent_y: float
    agent_vx: float
    agent_vy: float
    agent_speed: float
    agent_heading: float
    # Ego-relative features
    rel_x: float
    rel_y: float
    rel_vx: float
    rel_vy: float
    rel_heading: float
    distance_to_ego: float
    # Historical motion features over past 10 steps (1.0 s)
    past_dx_1s: float
    past_dy_1s: float
    past_speed_mean: float
    past_heading_change: float
    # Road user directly ahead of the agent, in the agent's own lane corridor
    lead_gap: float
    lead_speed: float
    lead_closing_speed: float
    # Traffic signal of the agent's own lane ahead (the stop point of a controlled lane, Waymo
    # dynamic_map_states): distance along the lane to its stop point, and its state as flags.
    # No signal ahead: signal_dist = SIGNAL_NONE_DIST and the three flags are 0 (also for UNKNOWN).
    signal_dist: float
    signal_stop: int
    signal_caution: int
    signal_go: int
    # Future displacement ground truth (1s = 10 steps, 3s = 30 steps, 5s = 50 steps).
    # The 5s values are NaN when the agent is not observed 5s later (never extrapolated).
    future_dx_1s: float
    future_dy_1s: float
    future_dx_3s: float
    future_dy_3s: float
    future_dx_5s: float
    future_dy_5s: float
    # Future trajectory waypoints relative to agent's current position (agent frame)
    future_agent_dx_1s: float
    future_agent_dy_1s: float
    future_agent_dx_3s: float
    future_agent_dy_3s: float
    future_agent_dx_5s: float
    future_agent_dy_5s: float


class SequenceExtractor:
    """
    Extracts structured ML samples from scenario protobuf objects.
    Filters for relevant dynamic obstacle vehicles in the ego vehicle's neighborhood.
    """

    # "Vehicle ahead" search corridor, in the agent's own frame
    LEAD_MAX_DISTANCE = 60.0   # metres ahead
    LEAD_HALF_WIDTH = 1.8      # metres to each side (about half a lane)
    LEAD_NONE_GAP = 100.0      # gap reported when nobody is ahead

    # Traffic signal of the agent's lane ahead. A controlled lane's stop point counts when the agent
    # heads the way of the lane (within SIGNAL_MAX_HEADING), is on the lane's line (within
    # SIGNAL_HALF_WIDTH of it, measured across the lane) and the point is ahead (up to
    # SIGNAL_MAX_DISTANCE; down to -1 m, so a front just over the line still counts).
    SIGNAL_MAX_DISTANCE = 80.0
    SIGNAL_HALF_WIDTH = 1.8
    SIGNAL_MAX_HEADING = np.radians(45.0)
    SIGNAL_NONE_DIST = 100.0
    # Waymo map_pb2.TrafficSignalLaneState.State values
    SIGNAL_STOP_STATES = (1, 4, 7)      # ARROW_STOP, STOP, FLASHING_STOP
    SIGNAL_CAUTION_STATES = (2, 5, 8)   # ARROW_CAUTION, CAUTION, FLASHING_CAUTION
    SIGNAL_GO_STATES = (3, 6)           # ARROW_GO, GO

    def __init__(
        self,
        history_steps: int = 10,
        future_steps: int = 30,
        max_distance_to_ego: float = 60.0,
        min_agent_speed: float = 0.5,
        step_stride: int = 5,
        sample_period: float = 0.1,
    ):
        """
        Args:
            history_steps: Number of past steps to observe (10 steps = 1.0s at 10Hz).
            future_steps: Number of future steps to predict (30 steps = 3.0s, 50 steps = 5.0s).
            max_distance_to_ego: Radius in meters around SDC to consider obstacles.
            min_agent_speed: Threshold in m/s to filter out stationary/parked vehicles.
            step_stride: Stride between sampled time steps to avoid excessive temporal redundancy.
            sample_period: Seconds per observation step.
        """
        if history_steps < 1 or step_stride < 1 or future_steps < 1:
            raise ValueError("history_steps, future_steps and step_stride must be positive")
        if not np.isfinite(sample_period) or not 0 < sample_period <= 1:
            raise ValueError("sample_period must be positive and at most one second")
        self.horizon_offsets = tuple(round(horizon / sample_period) for horizon in (1, 3, 5))
        self.history_steps = history_steps
        self.future_steps = max(future_steps, self.horizon_offsets[1])
        self.max_distance_to_ego = max_distance_to_ego
        self.min_agent_speed = min_agent_speed
        self.step_stride = step_stride
        self._lane_cache: Tuple[Optional[str], Dict[int, np.ndarray]] = (None, {})

    def _lane_polylines(self, scenario) -> Dict[int, np.ndarray]:
        """Lane centre lines of the scenario's map, by lane id (cached for the last scenario)."""
        if self._lane_cache[0] != scenario.scenario_id or not self._lane_cache[1]:
            lanes = {
                int(f.id): np.array([[p.x, p.y] for p in f.lane.polyline])
                for f in scenario.map_features
                if f.HasField("lane") and len(f.lane.polyline) >= 2
            }
            self._lane_cache = (scenario.scenario_id, lanes)
        return self._lane_cache[1]

    def signals_at(self, scenario, t: int) -> np.ndarray:
        """
        The traffic signals at step t as rows (stop_x, stop_y, lane_heading, state): one per
        controlled lane with a stop point, the heading being the lane's direction at that point.
        """
        if t >= len(scenario.dynamic_map_states):
            return np.empty((0, 4))
        lanes = self._lane_polylines(scenario)
        rows = []
        for ls in scenario.dynamic_map_states[t].lane_states:
            if not ls.HasField("stop_point"):
                continue
            pts = lanes.get(int(ls.lane))
            if pts is None:
                continue
            sx, sy = ls.stop_point.x, ls.stop_point.y
            i = int(np.argmin(np.hypot(pts[:, 0] - sx, pts[:, 1] - sy)))
            a, b = (pts[i], pts[i + 1]) if i + 1 < len(pts) else (pts[i - 1], pts[i])
            rows.append((sx, sy, float(np.arctan2(b[1] - a[1], b[0] - a[0])), int(ls.state)))
        return np.array(rows, dtype=float).reshape(-1, 4)

    def signal_features(self, signals: np.ndarray, x: float, y: float, heading: float) -> Tuple[float, int, int, int]:
        """(signal_dist, signal_stop, signal_caution, signal_go) of an agent at (x, y, heading)."""
        none = (self.SIGNAL_NONE_DIST, 0, 0, 0)
        if not len(signals):
            return none
        h = signals[:, 2]
        dx = signals[:, 0] - x
        dy = signals[:, 1] - y
        lon = np.cos(h) * dx + np.sin(h) * dy  # along the lane, to the stop point
        lat = -np.sin(h) * dx + np.cos(h) * dy  # across the lane
        dh = np.abs((heading - h + np.pi) % (2 * np.pi) - np.pi)
        ok = (dh < self.SIGNAL_MAX_HEADING) & (lon > -1.0) & (lon < self.SIGNAL_MAX_DISTANCE) & (np.abs(lat) < self.SIGNAL_HALF_WIDTH)
        if not ok.any():
            return none
        # The nearest stop point ahead; lanes that share it (straight and turning) by the closest line.
        j = int(np.argmin(np.where(ok, lon + 0.01 * np.abs(lat), np.inf)))
        state = int(signals[j, 3])
        return (
            float(lon[j]),
            int(state in self.SIGNAL_STOP_STATES),
            int(state in self.SIGNAL_CAUTION_STATES),
            int(state in self.SIGNAL_GO_STATES),
        )

    def extract_from_scenario(self, scenario) -> List[TrajectorySample]:
        """
        Parses a single Waymo scenario protobuf into a list of TrajectorySamples.
        """
        samples = []
        sdc_index = scenario.sdc_track_index
        tracks = scenario.tracks
        if sdc_index < 0 or sdc_index >= len(tracks):
            return samples

        sdc_track = tracks[sdc_index]
        sdc_states = list(sdc_track.states)
        num_steps = len(sdc_states)

        # Ensure scenario has enough temporal depth
        min_required_steps = self.history_steps + self.future_steps
        if num_steps < min_required_steps:
            return samples

        # Loop through valid observation timestamps
        for t_curr in range(self.history_steps, num_steps - self.future_steps, self.step_stride):
            samples.extend(self.samples_at(scenario, t_curr))

        return samples

    def samples_at(self, scenario, t_curr: int, require_future: bool = True) -> List[TrajectorySample]:
        """
        Samples of every vehicle around the SDC at one time step.
        With require_future=False (live inference, where the future is unknown) agents without
        a recorded future are kept and their future targets are NaN; the features are the same.
        """
        samples: List[TrajectorySample] = []
        sdc_index = scenario.sdc_track_index
        tracks = scenario.tracks
        sdc_states = list(tracks[sdc_index].states)
        num_steps = len(sdc_states)

        sdc_state = sdc_states[t_curr]
        if not sdc_state.valid:
            return samples

        ego_x = sdc_state.center_x
        ego_y = sdc_state.center_y
        ego_heading = sdc_state.heading
        ego_vx = sdc_state.velocity_x
        ego_vy = sdc_state.velocity_y
        ego_speed = float(np.hypot(ego_vx, ego_vy))

        # Snapshot of every vehicle and cyclist observed at this instant (ego included).
        # Used to find who is driving directly ahead of each agent.
        snap = [
            (i, tr.states[t_curr]) for i, tr in enumerate(tracks)
            if tr.object_type in (1, 3) and t_curr < len(tr.states) and tr.states[t_curr].valid
        ]
        snap_idx = np.array([i for i, _ in snap])
        snap_xy = np.array([[st.center_x, st.center_y] for _, st in snap])
        snap_vel = np.array([[st.velocity_x, st.velocity_y] for _, st in snap])
        snap_len = np.array([st.length for _, st in snap])
        signals = self.signals_at(scenario, t_curr)

        # Iterate over all non-SDC tracks (focusing on vehicles: object_type == 1)
        for idx, track in enumerate(tracks):
            if idx == sdc_index:
                continue
            # object_type 1 = TYPE_VEHICLE
            if track.object_type != 1:
                continue

            states = list(track.states)
            t_1s, t_3s, t_5s = (t_curr + steps for steps in self.horizon_offsets)
            if require_future and t_3s >= len(states):
                continue
            curr_st = states[t_curr]
            if not curr_st.valid:
                continue

            # Distance check to SDC
            dx = curr_st.center_x - ego_x
            dy = curr_st.center_y - ego_y
            dist = float(np.hypot(dx, dy))
            if dist > self.max_distance_to_ego or dist < 1.0:
                continue

            agent_vx = curr_st.velocity_x
            agent_vy = curr_st.velocity_y
            agent_speed = float(np.hypot(agent_vx, agent_vy))
            if agent_speed < self.min_agent_speed:
                continue

            # Check if history is valid
            past_valid = all(states[t_curr - k].valid for k in range(1, self.history_steps + 1))
            if not past_valid:
                continue

            # Check future validity (at least at 1s, 3s)
            if require_future and not (states[t_1s].valid and states[t_3s].valid):
                continue

            # Compute past motion features
            past_st = states[t_curr - self.history_steps]
            past_dx = curr_st.center_x - past_st.center_x
            past_dy = curr_st.center_y - past_st.center_y
            past_speeds = [
                np.hypot(states[t_curr - k].velocity_x, states[t_curr - k].velocity_y)
                for k in range(self.history_steps)
            ]
            past_speed_mean = float(np.mean(past_speeds))
            past_heading_change = float(curr_st.heading - past_st.heading)
            # Normalize angle to [-pi, pi]
            past_heading_change = (past_heading_change + np.pi) % (2 * np.pi) - np.pi

            # Ego-relative transforms
            cos_ego = np.cos(ego_heading)
            sin_ego = np.sin(ego_heading)
            rel_x = cos_ego * dx + sin_ego * dy
            rel_y = -sin_ego * dx + cos_ego * dy

            dvx = agent_vx - ego_vx
            dvy = agent_vy - ego_vy
            rel_vx = cos_ego * dvx + sin_ego * dvy
            rel_vy = -sin_ego * dvx + cos_ego * dvy

            rel_heading = (curr_st.heading - ego_heading + np.pi) % (2 * np.pi) - np.pi

            # Global future displacements
            # (NaN when not recorded: only possible with require_future=False for 1 s and 3 s)
            fut_dx_1s, fut_dy_1s = self._future_displacement(states, curr_st, t_1s, num_steps)
            fut_dx_3s, fut_dy_3s = self._future_displacement(states, curr_st, t_3s, num_steps)

            # The 5s target only exists when the agent is really observed 5s later.
            # Otherwise it is left empty (NaN): no extrapolation and no shorter horizon.
            fut_dx_5s, fut_dy_5s = self._future_displacement(states, curr_st, t_5s, num_steps)

            # Agent-relative future displacements (rotated into agent's heading)
            cos_ag = np.cos(curr_st.heading)
            sin_ag = np.sin(curr_st.heading)

            # Road user directly ahead of this agent (in the agent's own frame)
            d_xy = snap_xy - np.array([curr_st.center_x, curr_st.center_y])
            lon = cos_ag * d_xy[:, 0] + sin_ag * d_xy[:, 1]
            lat = -sin_ag * d_xy[:, 0] + cos_ag * d_xy[:, 1]
            ahead = (
                (snap_idx != idx)
                & (lon > 1.0)
                & (lon < self.LEAD_MAX_DISTANCE)
                & (np.abs(lat) < self.LEAD_HALF_WIDTH)
            )
            agent_v_lon = cos_ag * agent_vx + sin_ag * agent_vy
            if ahead.any():
                j = int(np.argmin(np.where(ahead, lon, np.inf)))
                lead_gap = float(max(lon[j] - 0.5 * (curr_st.length + snap_len[j]), 0.0))
                lead_speed = float(cos_ag * snap_vel[j, 0] + sin_ag * snap_vel[j, 1])
                lead_closing_speed = float(agent_v_lon - lead_speed)
            else:
                lead_gap = self.LEAD_NONE_GAP
                lead_speed = float(agent_v_lon)
                lead_closing_speed = 0.0

            signal_dist, signal_stop, signal_caution, signal_go = self.signal_features(
                signals, curr_st.center_x, curr_st.center_y, curr_st.heading
            )

            fut_ag_dx_1s = cos_ag * fut_dx_1s + sin_ag * fut_dy_1s
            fut_ag_dy_1s = -sin_ag * fut_dx_1s + cos_ag * fut_dy_1s
            fut_ag_dx_3s = cos_ag * fut_dx_3s + sin_ag * fut_dy_3s
            fut_ag_dy_3s = -sin_ag * fut_dx_3s + cos_ag * fut_dy_3s
            fut_ag_dx_5s = cos_ag * fut_dx_5s + sin_ag * fut_dy_5s
            fut_ag_dy_5s = -sin_ag * fut_dx_5s + cos_ag * fut_dy_5s

            sample = TrajectorySample(
                scenario_id=scenario.scenario_id,
                track_id=track.id,
                object_type=track.object_type,
                current_time_step=t_curr,
                ego_x=ego_x,
                ego_y=ego_y,
                ego_speed=ego_speed,
                ego_heading=ego_heading,
                agent_x=curr_st.center_x,
                agent_y=curr_st.center_y,
                agent_vx=agent_vx,
                agent_vy=agent_vy,
                agent_speed=agent_speed,
                agent_heading=curr_st.heading,
                rel_x=rel_x,
                rel_y=rel_y,
                rel_vx=rel_vx,
                rel_vy=rel_vy,
                rel_heading=rel_heading,
                distance_to_ego=dist,
                past_dx_1s=past_dx,
                past_dy_1s=past_dy,
                past_speed_mean=past_speed_mean,
                past_heading_change=past_heading_change,
                lead_gap=lead_gap,
                lead_speed=lead_speed,
                lead_closing_speed=lead_closing_speed,
                signal_dist=signal_dist,
                signal_stop=signal_stop,
                signal_caution=signal_caution,
                signal_go=signal_go,
                future_dx_1s=fut_dx_1s,
                future_dy_1s=fut_dy_1s,
                future_dx_3s=fut_dx_3s,
                future_dy_3s=fut_dy_3s,
                future_dx_5s=fut_dx_5s,
                future_dy_5s=fut_dy_5s,
                future_agent_dx_1s=fut_ag_dx_1s,
                future_agent_dy_1s=fut_ag_dy_1s,
                future_agent_dx_3s=fut_ag_dx_3s,
                future_agent_dy_3s=fut_ag_dy_3s,
                future_agent_dx_5s=fut_ag_dx_5s,
                future_agent_dy_5s=fut_ag_dy_5s,
            )
            samples.append(sample)
        return samples

    @staticmethod
    def _future_displacement(states, curr_st, t: int, num_steps: int):
        """Displacement to the state at step t, or (nan, nan) when it is not recorded."""
        if t < min(num_steps, len(states)) and states[t].valid:
            return states[t].center_x - curr_st.center_x, states[t].center_y - curr_st.center_y
        return float("nan"), float("nan")

    def samples_to_dataframe(self, samples: List[TrajectorySample]) -> pd.DataFrame:
        """
        Converts a list of TrajectorySample dataclasses into a tabular pandas DataFrame.
        """
        if not samples:
            return pd.DataFrame()
        return pd.DataFrame([s.__dict__ for s in samples])
