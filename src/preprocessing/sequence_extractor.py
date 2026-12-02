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
    # Environmental interaction context (Traffic lights, Pedestrians, Crosswalks)
    traffic_light_dist: float
    is_red_light_ahead: float
    nearest_pedestrian_dist: float
    pedestrian_ahead_dist: float
    pedestrian_crossing: float
    dist_to_crosswalk: float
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

    # Traffic light search corridor ahead
    TRAFFIC_LIGHT_MAX_DISTANCE = 80.0
    TRAFFIC_LIGHT_HALF_WIDTH = 4.5

    # Pedestrian corridor ahead
    PEDESTRIAN_MAX_DISTANCE = 40.0
    PEDESTRIAN_HALF_WIDTH = 3.5

    # Crosswalk search corridor ahead
    CROSSWALK_MAX_DISTANCE = 60.0
    CROSSWALK_HALF_WIDTH = 5.0

    def __init__(
        self,
        history_steps: int = 10,
        future_steps: int = 30,
        max_distance_to_ego: float = 60.0,
        min_agent_speed: float = 0.5,
        step_stride: int = 5,
        target_object_types: Tuple[int, ...] = (1,),
    ):
        """
        Args:
            history_steps: Number of past steps to observe (10 steps = 1.0s at 10Hz).
            future_steps: Number of future steps to predict (30 steps = 3.0s, 50 steps = 5.0s).
            max_distance_to_ego: Radius in meters around SDC to consider obstacles.
            min_agent_speed: Threshold in m/s to filter out stationary/parked vehicles.
            step_stride: Stride between sampled time steps to avoid excessive temporal redundancy.
            target_object_types: Tuple of Waymo object types to extract (1=Vehicle, 2=Pedestrian).
        """
        self.history_steps = history_steps
        self.future_steps = future_steps
        self.max_distance_to_ego = max_distance_to_ego
        self.min_agent_speed = min_agent_speed
        self.step_stride = step_stride
        self.target_object_types = target_object_types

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

        # Pre-extract crosswalk polygon centroids from map features
        crosswalk_centroids = []
        for mf in getattr(scenario, "map_features", []):
            if mf.HasField("crosswalk") and mf.crosswalk.polygon:
                pts = [[p.x, p.y] for p in mf.crosswalk.polygon]
                if pts:
                    cx = sum(p[0] for p in pts) / len(pts)
                    cy = sum(p[1] for p in pts) / len(pts)
                    crosswalk_centroids.append([cx, cy])
        cw_xy = np.array(crosswalk_centroids) if crosswalk_centroids else np.empty((0, 2))

        # Loop through valid observation timestamps
        for t_curr in range(self.history_steps, num_steps - self.future_steps, self.step_stride):
            sdc_state = sdc_states[t_curr]
            if not sdc_state.valid:
                continue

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
                if tr.object_type in (1, 3) and tr.states[t_curr].valid
            ]
            snap_idx = np.array([i for i, _ in snap])
            snap_xy = np.array([[st.center_x, st.center_y] for _, st in snap])
            snap_vel = np.array([[st.velocity_x, st.velocity_y] for _, st in snap])
            snap_len = np.array([st.length for _, st in snap])

            # Extract traffic light stop points (states: 1=ARROW_STOP, 4=STOP, 7=FLASHING_STOP)
            red_stop_pts = []
            if hasattr(scenario, "dynamic_map_states") and t_curr < len(scenario.dynamic_map_states):
                dms = scenario.dynamic_map_states[t_curr]
                for ls in dms.lane_states:
                    if ls.state in (1, 4, 7) and (ls.stop_point.x != 0.0 or ls.stop_point.y != 0.0):
                        red_stop_pts.append([ls.stop_point.x, ls.stop_point.y])
            red_stop_xy = np.array(red_stop_pts) if red_stop_pts else np.empty((0, 2))

            # Snapshot of pedestrians observed at this instant (object_type == 2)
            ped_snap = [
                (i, tr.states[t_curr]) for i, tr in enumerate(tracks)
                if tr.object_type == 2 and t_curr < len(tr.states) and tr.states[t_curr].valid
            ]
            ped_xy = np.array([[st.center_x, st.center_y] for _, st in ped_snap]) if ped_snap else np.empty((0, 2))
            ped_vel = np.array([[st.velocity_x, st.velocity_y] for _, st in ped_snap]) if ped_snap else np.empty((0, 2))

            # Iterate over all non-SDC tracks (vehicles or configured target object types)
            for idx, track in enumerate(tracks):
                if idx == sdc_index:
                    continue
                if track.object_type not in self.target_object_types:
                    continue

                states = list(track.states)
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
                speed_thresh = 0.2 if track.object_type == 2 else self.min_agent_speed
                if agent_speed < speed_thresh:
                    continue

                # Check if history is valid
                past_valid = all(states[t_curr - k].valid for k in range(1, self.history_steps + 1))
                if not past_valid:
                    continue

                # Check future validity (at least at 1s, 3s)
                t_1s = t_curr + 10
                t_3s = t_curr + 30
                t_5s = t_curr + 50

                if not (states[t_1s].valid and states[t_3s].valid):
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
                fut_dx_1s = states[t_1s].center_x - curr_st.center_x
                fut_dy_1s = states[t_1s].center_y - curr_st.center_y
                fut_dx_3s = states[t_3s].center_x - curr_st.center_x
                fut_dy_3s = states[t_3s].center_y - curr_st.center_y

                # The 5s target only exists when the agent is really observed 5s later.
                # Otherwise it is left empty (NaN): no extrapolation and no shorter horizon.
                if t_5s < num_steps and states[t_5s].valid:
                    fut_dx_5s = states[t_5s].center_x - curr_st.center_x
                    fut_dy_5s = states[t_5s].center_y - curr_st.center_y
                else:
                    fut_dx_5s = float("nan")
                    fut_dy_5s = float("nan")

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

                fut_ag_dx_1s = cos_ag * fut_dx_1s + sin_ag * fut_dy_1s
                fut_ag_dy_1s = -sin_ag * fut_dx_1s + cos_ag * fut_dy_1s
                fut_ag_dx_3s = cos_ag * fut_dx_3s + sin_ag * fut_dy_3s
                fut_ag_dy_3s = -sin_ag * fut_dx_3s + cos_ag * fut_dy_3s
                fut_ag_dx_5s = cos_ag * fut_dx_5s + sin_ag * fut_dy_5s
                fut_ag_dy_5s = -sin_ag * fut_dx_5s + cos_ag * fut_dy_5s

                # 1. Traffic light stop line ahead in vehicle corridor
                if len(red_stop_xy) > 0:
                    d_stop = red_stop_xy - np.array([curr_st.center_x, curr_st.center_y])
                    lon_stop = cos_ag * d_stop[:, 0] + sin_ag * d_stop[:, 1]
                    lat_stop = -sin_ag * d_stop[:, 0] + cos_ag * d_stop[:, 1]
                    ahead_stop = (
                        (lon_stop > 1.0)
                        & (lon_stop < self.TRAFFIC_LIGHT_MAX_DISTANCE)
                        & (np.abs(lat_stop) < self.TRAFFIC_LIGHT_HALF_WIDTH)
                    )
                    if ahead_stop.any():
                        traffic_light_dist = float(np.min(lon_stop[ahead_stop]))
                        is_red_light_ahead = 1.0
                    else:
                        traffic_light_dist = self.LEAD_NONE_GAP
                        is_red_light_ahead = 0.0
                else:
                    traffic_light_dist = self.LEAD_NONE_GAP
                    is_red_light_ahead = 0.0

                # 2. Pedestrian proximity and crossing ahead in vehicle corridor
                if len(ped_xy) > 0:
                    d_peds = ped_xy - np.array([curr_st.center_x, curr_st.center_y])
                    nearest_pedestrian_dist = float(np.min(np.hypot(d_peds[:, 0], d_peds[:, 1])))

                    lon_ped = cos_ag * d_peds[:, 0] + sin_ag * d_peds[:, 1]
                    lat_ped = -sin_ag * d_peds[:, 0] + cos_ag * d_peds[:, 1]
                    ahead_ped = (
                        (lon_ped > 0.5)
                        & (lon_ped < self.PEDESTRIAN_MAX_DISTANCE)
                        & (np.abs(lat_ped) < self.PEDESTRIAN_HALF_WIDTH)
                    )
                    if ahead_ped.any():
                        pedestrian_ahead_dist = float(np.min(lon_ped[ahead_ped]))
                        k = int(np.argmin(np.where(ahead_ped, lon_ped, np.inf)))
                        v_lat_ped = -sin_ag * ped_vel[k, 0] + cos_ag * ped_vel[k, 1]
                        pedestrian_crossing = 1.0 if abs(v_lat_ped) > 0.2 or abs(lat_ped[k]) < 2.0 else 0.0
                    else:
                        pedestrian_ahead_dist = self.LEAD_NONE_GAP
                        pedestrian_crossing = 0.0
                else:
                    nearest_pedestrian_dist = self.LEAD_NONE_GAP
                    pedestrian_ahead_dist = self.LEAD_NONE_GAP
                    pedestrian_crossing = 0.0

                # 3. Crosswalk distance ahead in corridor
                if len(cw_xy) > 0:
                    d_cw = cw_xy - np.array([curr_st.center_x, curr_st.center_y])
                    lon_cw = cos_ag * d_cw[:, 0] + sin_ag * d_cw[:, 1]
                    lat_cw = -sin_ag * d_cw[:, 0] + cos_ag * d_cw[:, 1]
                    ahead_cw = (
                        (lon_cw > 1.0)
                        & (lon_cw < self.CROSSWALK_MAX_DISTANCE)
                        & (np.abs(lat_cw) < self.CROSSWALK_HALF_WIDTH)
                    )
                    if ahead_cw.any():
                        dist_to_crosswalk = float(np.min(lon_cw[ahead_cw]))
                    else:
                        dist_to_crosswalk = self.LEAD_NONE_GAP
                else:
                    dist_to_crosswalk = self.LEAD_NONE_GAP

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
                    traffic_light_dist=traffic_light_dist,
                    is_red_light_ahead=is_red_light_ahead,
                    nearest_pedestrian_dist=nearest_pedestrian_dist,
                    pedestrian_ahead_dist=pedestrian_ahead_dist,
                    pedestrian_crossing=pedestrian_crossing,
                    dist_to_crosswalk=dist_to_crosswalk,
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

    def samples_to_dataframe(self, samples: List[TrajectorySample]) -> pd.DataFrame:
        """
        Converts a list of TrajectorySample dataclasses into a tabular pandas DataFrame.
        """
        if not samples:
            return pd.DataFrame()
        return pd.DataFrame([s.__dict__ for s in samples])
