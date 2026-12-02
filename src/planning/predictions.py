"""
Sources of obstacle predictions for the planner.

Each source answers the same question: given a logged scene and a time step, where will
these objects be at each of the next K steps? Four answers are compared:

  StaticPrediction            nobody moves (planning without prediction)
  ConstantVelocityPrediction  everybody keeps the current velocity
  LearnedPrediction           a trained model for the moving vehicles with enough history,
                              constant velocity for the others
  OraclePrediction            what really happened (upper bound: perfect prediction)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.pandas_feature_pipeline import PandasFeaturePipeline
from src.planning.scene_log import SceneLog
from src.preprocessing.sequence_extractor import SequenceExtractor
from src.planning.speed_planner import PredictedObstacles


def headings_from_motion(positions: np.ndarray, current_heading: np.ndarray, min_step: float) -> np.ndarray:
    """Heading at each predicted step: the direction of travel, or the current heading while the object barely moves."""
    delta = np.diff(positions, axis=1)
    moved = np.hypot(delta[..., 0], delta[..., 1])
    direction = np.arctan2(delta[..., 1], delta[..., 0])
    headings = np.repeat(current_heading[:, None], positions.shape[1], axis=1).astype(float)
    for k in range(delta.shape[1]):
        headings[:, k + 1] = np.where(moved[:, k] >= min_step, direction[:, k], headings[:, k])
    return headings


class StaticPrediction:
    name = "nenhuma"
    knows_future_signals = False

    def predict(self, scene: SceneLog, step: int, agents: np.ndarray, num_steps: int, ego=None) -> PredictedObstacles:
        positions = np.repeat(scene.positions[agents, step][:, None, :], num_steps + 1, axis=1)
        headings = np.repeat(scene.headings[agents, step][:, None], num_steps + 1, axis=1)
        return PredictedObstacles(positions, headings, scene.sizes[agents], np.ones(headings.shape, bool))


class ConstantVelocityPrediction:
    name = "velocidade constante"
    knows_future_signals = False

    def __init__(self, min_heading_step: float = 0.05):
        self.min_heading_step = min_heading_step

    def predict(self, scene: SceneLog, step: int, agents: np.ndarray, num_steps: int, ego=None) -> PredictedObstacles:
        times = np.arange(num_steps + 1) * scene.dt
        positions = scene.positions[agents, step][:, None, :] + scene.velocities[agents, step][:, None, :] * times[None, :, None]
        # Same rule as the learned source, so that the two differ only in where they put the objects.
        headings = headings_from_motion(positions, scene.headings[agents, step], self.min_heading_step)
        return PredictedObstacles(positions, headings, scene.sizes[agents], np.ones(headings.shape, bool))


class OraclePrediction:
    name = "futuro real"
    knows_future_signals = True

    def predict(self, scene: SceneLog, step: int, agents: np.ndarray, num_steps: int, ego=None) -> PredictedObstacles:
        last = min(step + num_steps + 1, scene.num_steps)
        width = last - step
        positions = np.zeros((len(agents), num_steps + 1, 2))
        headings = np.zeros((len(agents), num_steps + 1))
        active = np.zeros((len(agents), num_steps + 1), bool)
        positions[:, :width] = scene.positions[agents, step:last]
        headings[:, :width] = scene.headings[agents, step:last]
        active[:, :width] = scene.valid[agents, step:last]  # unobserved steps and steps past the end stay inactive
        return PredictedObstacles(positions, headings, scene.sizes[agents], active)


VEHICLE, CYCLIST = 1, 3  # object types of the dataset


@dataclass
class FeatureSettings:
    """Which objects get a model prediction. The same values select the training samples."""

    history: float = 1.0  # seconds of past the model needs
    min_speed: float = 0.5  # m/s: slower vehicles are treated as stopped
    min_distance: float = 1.0  # metres from our vehicle
    max_distance: float = 55.0  # metres from our vehicle


def scene_features(scene: SceneLog, step: int, agents: np.ndarray, ego, settings: FeatureSettings) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Model inputs for the moving vehicles among `agents`, computed from what is known at `step`.

    Only the past and the present are used: an object qualifies if it is a vehicle, was observed
    during the whole history, is moving and is within range. `ego` is the pose of our vehicle as
    (position, heading, velocity); in a simulation that is the simulated vehicle, not the logged one.
    Returns the qualifying agents and one row of features for each, with the same definitions as
    the training samples (`SequenceExtractor`).
    """
    ego_position, ego_heading, ego_velocity = (np.asarray(x, float) for x in ego)
    agents = np.asarray(agents, int)
    history = scene.steps(settings.history)
    if step < history or not len(agents):
        return agents[:0], pd.DataFrame()
    position, velocity = scene.positions[agents, step], scene.velocities[agents, step]
    speed = np.hypot(*velocity.T)
    distance = np.hypot(*(position - ego_position).T)
    qualifies = (
        (np.asarray(scene.object_types)[agents] == VEHICLE)
        & scene.valid[agents, step - history : step + 1].all(axis=1)
        & (speed >= settings.min_speed)
        & (distance >= settings.min_distance)
        & (distance <= settings.max_distance)
    )
    agents = agents[qualifies]
    if not len(agents):
        return agents, pd.DataFrame()
    position, velocity, speed, distance = position[qualifies], velocity[qualifies], speed[qualifies], distance[qualifies]
    heading = scene.headings[agents, step]
    past = scene.positions[agents, step - history]
    past_speed = np.hypot(*scene.velocities[agents, step - history + 1 : step + 1].transpose(2, 0, 1)).mean(axis=1)
    wrap = lambda angle: (angle + np.pi) % (2 * np.pi) - np.pi  # noqa: E731

    cos_e, sin_e = np.cos(ego_heading), np.sin(ego_heading)
    delta, delta_v = position - ego_position, velocity - ego_velocity

    # Road user directly ahead of each agent, in the agent's own frame. Our own vehicle counts, where it is now.
    road_users = np.flatnonzero(np.isin(scene.object_types, (VEHICLE, CYCLIST)) & scene.valid[:, step])
    user_xy, user_v = scene.positions[road_users, step].copy(), scene.velocities[road_users, step].copy()
    is_ego = road_users == scene.ego_index
    user_xy[is_ego], user_v[is_ego] = ego_position, ego_velocity
    cos_a, sin_a = np.cos(heading), np.sin(heading)
    offset = user_xy[None, :, :] - position[:, None, :]
    ahead = cos_a[:, None] * offset[..., 0] + sin_a[:, None] * offset[..., 1]
    side = -sin_a[:, None] * offset[..., 0] + cos_a[:, None] * offset[..., 1]
    candidate = (
        (road_users[None, :] != agents[:, None])
        & (ahead > 1.0)
        & (ahead < SequenceExtractor.LEAD_MAX_DISTANCE)
        & (np.abs(side) < SequenceExtractor.LEAD_HALF_WIDTH)
    )
    nearest = np.argmin(np.where(candidate, ahead, np.inf), axis=1)
    has_lead = candidate.any(axis=1)
    rows = np.arange(len(agents))
    own_forward = cos_a * velocity[:, 0] + sin_a * velocity[:, 1]
    lead_forward = cos_a * user_v[nearest, 0] + sin_a * user_v[nearest, 1]
    gap = np.maximum(ahead[rows, nearest] - 0.5 * (scene.sizes[agents, 0] + scene.sizes[road_users[nearest], 0]), 0.0)

    # Traffic stop lines from scene.stop_lines showing stop at step
    red_stops = [sl.position for sl in scene.stop_lines if step < len(sl.must_stop) and sl.must_stop[step]]
    if red_stops:
        stop_xy = np.asarray(red_stops)
        d_stop = stop_xy[None, :, :] - position[:, None, :]
        lon_stop = cos_a[:, None] * d_stop[..., 0] + sin_a[:, None] * d_stop[..., 1]
        lat_stop = -sin_a[:, None] * d_stop[..., 0] + cos_a[:, None] * d_stop[..., 1]
        in_stop = (
            (lon_stop > 1.0)
            & (lon_stop < SequenceExtractor.TRAFFIC_LIGHT_MAX_DISTANCE)
            & (np.abs(lat_stop) < SequenceExtractor.TRAFFIC_LIGHT_HALF_WIDTH)
        )
        has_stop = in_stop.any(axis=1)
        min_stop = np.min(np.where(in_stop, lon_stop, np.inf), axis=1)
        tl_dist = np.where(has_stop, min_stop, SequenceExtractor.LEAD_NONE_GAP)
        is_red = np.where(has_stop, 1.0, 0.0)
    else:
        tl_dist = np.full(len(agents), SequenceExtractor.LEAD_NONE_GAP)
        is_red = np.zeros(len(agents))

    # Pedestrians in scene
    peds = np.flatnonzero((np.asarray(scene.object_types) == 2) & scene.valid[:, step])
    if len(peds):
        ped_xy = scene.positions[peds, step]
        d_ped = ped_xy[None, :, :] - position[:, None, :]
        dist_ped = np.hypot(d_ped[..., 0], d_ped[..., 1])
        nearest_p_dist = np.min(dist_ped, axis=1)

        lon_p = cos_a[:, None] * d_ped[..., 0] + sin_a[:, None] * d_ped[..., 1]
        lat_p = -sin_a[:, None] * d_ped[..., 0] + cos_a[:, None] * d_ped[..., 1]
        in_p = (
            (lon_p > 0.5)
            & (lon_p < SequenceExtractor.PEDESTRIAN_MAX_DISTANCE)
            & (np.abs(lat_p) < SequenceExtractor.PEDESTRIAN_HALF_WIDTH)
        )
        has_p = in_p.any(axis=1)
        min_p = np.min(np.where(in_p, lon_p, np.inf), axis=1)
        ped_a_dist = np.where(has_p, min_p, SequenceExtractor.LEAD_NONE_GAP)
        ped_cross = np.where(has_p, 1.0, 0.0)
    else:
        nearest_p_dist = np.full(len(agents), SequenceExtractor.LEAD_NONE_GAP)
        ped_a_dist = np.full(len(agents), SequenceExtractor.LEAD_NONE_GAP)
        ped_cross = np.zeros(len(agents))

    table = pd.DataFrame({
        "scenario_id": scene.scenario_id,
        "track_id": np.asarray(scene.track_ids)[agents],
        "current_time_step": step,
        "ego_speed": float(np.hypot(*ego_velocity)),
        "agent_x": position[:, 0], "agent_y": position[:, 1],
        "agent_vx": velocity[:, 0], "agent_vy": velocity[:, 1],
        "agent_speed": speed, "agent_heading": heading,
        "rel_x": cos_e * delta[:, 0] + sin_e * delta[:, 1],
        "rel_y": -sin_e * delta[:, 0] + cos_e * delta[:, 1],
        "rel_vx": cos_e * delta_v[:, 0] + sin_e * delta_v[:, 1],
        "rel_vy": -sin_e * delta_v[:, 0] + cos_e * delta_v[:, 1],
        "rel_heading": wrap(heading - ego_heading),
        "distance_to_ego": distance,
        "past_dx_1s": position[:, 0] - past[:, 0], "past_dy_1s": position[:, 1] - past[:, 1],
        "past_speed_mean": past_speed,
        "past_heading_change": wrap(heading - scene.headings[agents, step - history]),
        "lead_gap": np.where(has_lead, gap, SequenceExtractor.LEAD_NONE_GAP),
        "lead_speed": np.where(has_lead, lead_forward, own_forward),
        "lead_closing_speed": np.where(has_lead, own_forward - lead_forward, 0.0),
        "traffic_light_dist": tl_dist,
        "is_red_light_ahead": is_red,
        "nearest_pedestrian_dist": nearest_p_dist,
        "pedestrian_ahead_dist": ped_a_dist,
        "pedestrian_crossing": ped_cross,
        "dist_to_crosswalk": np.full(len(agents), SequenceExtractor.LEAD_NONE_GAP),
    })
    return agents, PandasFeaturePipeline.add_vectorized_kinematic_features(table)


class LearnedPrediction:
    """
    Predictions of a trained trajectory model (anything with `predict_displacements`).

    The model gives the displacement at a few horizons (for example 1, 3 and 5 s). Between
    them the position is interpolated linearly, and after the last one the object keeps the
    velocity of the last segment. Its inputs are computed on the spot from the past and the
    present of the scene (`scene_features`), relative to where our vehicle is now. Objects the
    model was not trained for (pedestrians, cyclists, stopped vehicles, vehicles seen for less
    than the history it needs) fall back to constant velocity.
    """

    name = "floresta aleatória"
    knows_future_signals = False

    def __init__(self, model, settings: FeatureSettings | None = None, min_heading_step: float = 0.05):
        self.model = model
        self.settings = settings or FeatureSettings()
        self.min_heading_step = min_heading_step
        self.fallback = ConstantVelocityPrediction(min_heading_step)

    @staticmethod
    def horizon_seconds(label: str) -> float:
        return float(re.fullmatch(r"([0-9.]+)s", label).group(1))

    def predict(self, scene: SceneLog, step: int, agents: np.ndarray, num_steps: int, ego=None) -> PredictedObstacles:
        prediction = self.fallback.predict(scene, step, agents, num_steps)
        if ego is None:  # outside a simulation: where the logged vehicle is
            ego = (scene.positions[scene.ego_index, step], scene.headings[scene.ego_index, step], scene.velocities[scene.ego_index, step])
        modelled, rows = scene_features(scene, step, agents, ego, self.settings)
        if not len(modelled):
            return prediction
        displacements = self.model.predict_displacements(rows)
        labels = sorted(displacements, key=self.horizon_seconds)
        knot_times = np.array([0.0] + [self.horizon_seconds(label) for label in labels])
        column_of = {int(agent): column for column, agent in enumerate(agents)}
        times = np.arange(num_steps + 1) * scene.dt
        for i, agent in enumerate(modelled):
            knots = np.vstack([[0.0, 0.0]] + [displacements[label][i] for label in labels])
            if not np.isfinite(knots).all():
                continue
            offset = np.stack([np.interp(times, knot_times, knots[:, d]) for d in range(2)], axis=-1)
            last_velocity = (knots[-1] - knots[-2]) / (knot_times[-1] - knot_times[-2])
            beyond = np.maximum(times - knot_times[-1], 0.0)
            prediction.positions[column_of[int(agent)]] = scene.positions[agent, step] + offset + beyond[:, None] * last_velocity
        prediction.headings = headings_from_motion(prediction.positions, scene.headings[agents, step], self.min_heading_step)
        return prediction
