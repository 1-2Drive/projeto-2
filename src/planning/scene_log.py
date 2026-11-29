"""
Complete logged scene, as plain NumPy arrays, for planning and its evaluation.

The training table keeps one row per obstacle with a few aggregated displacements.
Planning needs the whole scene: where every object really was at every time step,
how big it is, which lanes exist and what the traffic lights showed. `SceneLog`
holds exactly that, converted once from the Waymo `Scenario` protobuf, so the
planner and the simulator never touch TensorFlow or protobuf objects.

Nothing here is specific to one scenario type: all objects (vehicles, pedestrians,
cyclists, parked or moving) are kept, and the time step comes from the timestamps.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Signal states that mean "do not cross the stop line" (names from the Waymo map proto).
STOP_STATE_NAMES = ("LANE_STATE_STOP", "LANE_STATE_ARROW_STOP", "LANE_STATE_FLASHING_STOP")
MPH_TO_MS = 0.44704


@dataclass
class Lane:
    """Centre line of one lane and its speed limit (None when the map does not give one)."""

    lane_id: int
    polyline: np.ndarray  # (P, 2) points in map coordinates, in driving direction
    speed_limit: float | None  # m/s


@dataclass
class StopLine:
    """Stop point of a signal-controlled lane and whether it shows 'stop' at each time step."""

    lane_id: int
    position: np.ndarray  # (2,)
    must_stop: np.ndarray  # (T,) bool; False also where the state is unknown or not reported


@dataclass
class SceneLog:
    scenario_id: str
    dt: float  # seconds between time steps, measured from the timestamps
    track_ids: np.ndarray  # (N,)
    object_types: np.ndarray  # (N,) Waymo object type codes
    positions: np.ndarray  # (N, T, 2)
    headings: np.ndarray  # (N, T)
    velocities: np.ndarray  # (N, T, 2)
    sizes: np.ndarray  # (N, 2) length and width, median over the observed steps
    valid: np.ndarray  # (N, T) bool: the object was observed at that step
    ego_index: int
    lanes: list[Lane] = field(default_factory=list)
    stop_lines: list[StopLine] = field(default_factory=list)
    road_edges: list[np.ndarray] = field(default_factory=list)  # each (P, 2): the limits of the drivable road

    @property
    def num_steps(self) -> int:
        return self.valid.shape[1]

    def steps(self, seconds: float) -> int:
        """Number of time steps that best matches a duration."""
        return int(round(seconds / self.dt))

    def lane_by_id(self) -> dict[int, Lane]:
        return {lane.lane_id: lane for lane in self.lanes}

    @classmethod
    def from_proto(cls, scenario) -> SceneLog:
        """Converts a Waymo `Scenario` protobuf. Lanes of undefined type are skipped, as Waymo recommends."""
        from waymo_open_dataset.protos import (
            map_pb2,  # imported here so the rest works without protobuf
        )

        timestamps = np.asarray(scenario.timestamps_seconds, dtype=float)
        # A few scenarios have tracks shorter than the timestamp list: use the common length.
        num_steps = min([len(timestamps)] + [len(t.states) for t in scenario.tracks])
        dt = float(np.median(np.diff(timestamps[:num_steps])))

        n = len(scenario.tracks)
        positions = np.zeros((n, num_steps, 2))
        headings = np.zeros((n, num_steps))
        velocities = np.zeros((n, num_steps, 2))
        valid = np.zeros((n, num_steps), dtype=bool)
        sizes = np.zeros((n, 2))  # stays zero for objects that are never observed
        for i, track in enumerate(scenario.tracks):
            states = track.states[:num_steps]
            valid[i] = [s.valid for s in states]
            positions[i] = [(s.center_x, s.center_y) for s in states]
            headings[i] = [s.heading for s in states]
            velocities[i] = [(s.velocity_x, s.velocity_y) for s in states]
            if valid[i].any():
                dims = np.array([(s.length, s.width) for s in states])[valid[i]]
                sizes[i] = np.median(dims, axis=0)

        undefined = map_pb2.LaneCenter.LaneType.Value("TYPE_UNDEFINED")
        lanes, road_edges = [], []
        for feature in scenario.map_features:
            kind = feature.WhichOneof("feature_data")
            if kind == "road_edge" and len(feature.road_edge.polyline) > 1:
                road_edges.append(np.array([(p.x, p.y) for p in feature.road_edge.polyline]))
            if kind != "lane" or feature.lane.type == undefined:
                continue
            polyline = np.array([(p.x, p.y) for p in feature.lane.polyline])
            if len(polyline) < 2:
                continue
            limit = feature.lane.speed_limit_mph * MPH_TO_MS if feature.lane.speed_limit_mph > 0 else None
            lanes.append(Lane(int(feature.id), polyline, limit))

        stop_codes = {map_pb2.TrafficSignalLaneState.State.Value(name) for name in STOP_STATE_NAMES}
        signal_points: dict[int, np.ndarray] = {}
        signal_stop: dict[int, np.ndarray] = {}
        for step, dynamic_state in enumerate(scenario.dynamic_map_states[:num_steps]):
            for lane_state in dynamic_state.lane_states:
                lane_id = int(lane_state.lane)
                if lane_id not in signal_stop:
                    signal_stop[lane_id] = np.zeros(num_steps, dtype=bool)
                    signal_points[lane_id] = np.array([lane_state.stop_point.x, lane_state.stop_point.y])
                signal_stop[lane_id][step] = lane_state.state in stop_codes
        stop_lines = [StopLine(lane_id, signal_points[lane_id], signal_stop[lane_id]) for lane_id in signal_stop]

        return cls(
            scenario_id=str(scenario.scenario_id),
            dt=dt,
            track_ids=np.array([t.id for t in scenario.tracks]),
            object_types=np.array([t.object_type for t in scenario.tracks]),
            positions=positions,
            headings=headings,
            velocities=velocities,
            sizes=sizes,
            valid=valid,
            ego_index=int(scenario.sdc_track_index),
            lanes=lanes,
            stop_lines=stop_lines,
            road_edges=road_edges,
        )


def save_scene_logs(scenes: Iterable[SceneLog], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(list(scenes), handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_scene_logs(path: Path) -> list[SceneLog]:
    with open(path, "rb") as handle:
        return pickle.load(handle)
