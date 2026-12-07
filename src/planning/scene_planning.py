"""
Closed-loop evaluation of the speed planner on logged scenes.

One episode starts at a time step of a scene and lasts a few seconds. The vehicle follows
the path the logged vehicle really drove (so the planner only decides the speed) and, at
every replanning instant, it:

  1. asks a prediction source where the surrounding objects will be;
  2. plans a speed profile for the next seconds;
  3. executes only the first part of that plan, then plans again with fresh information.

While it drives, its box is checked at every time step against where every object
really was. The other objects replay the log: they do not react to our vehicle. So one
kind of contact is not counted against the planner: a follower in our lane running into
us while we are no further ahead than the logged vehicle was (in reality it would have
braked). Every other contact is, including being hit after pulling out in front of
somebody or after stopping across a junction.

A red signal forbids crossing its stop line, with one exception taken from the traffic
rules of the places where the data was recorded: where the path turns right just after
the line, the vehicle may go on once it has slowed down to a crawl at the line (right
turn on red). From then on only the predicted objects hold it back.

When the vehicle reaches the end of the logged path the episode stops: beyond that point
the road it would take is not known.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from src.planning.geometry import ReferencePath, boxes_overlap
from src.planning.scene_log import SceneLog
from src.planning.speed_planner import LateralCorridor, PlannerConfig, SpeedPlanner, StopConstraint


@dataclass
class SimulationConfig:
    duration: float = 8.0  # seconds simulated per episode
    replan_interval: float = 1.0  # seconds between plans
    episode_spacing: float = 4.0  # seconds between the starts of two episodes of the same scene
    perception_radius: float = 60.0  # metres around the vehicle within which objects are given to the planner
    min_start_speed: float = 1.0  # m/s: episodes start with the vehicle moving
    lane_match_distance: float = 2.5  # metres: how close a lane or stop line must be to count as ours
    lane_match_angle: float = 0.6  # radians: how aligned its direction must be with ours
    hard_brake: float = 3.0  # m/s^2: decelerations at or above this are counted as hard braking
    rear_hit_angle: float = 0.5  # radians: how aligned an object must be with us to count as following us
    logged_station_tolerance: float = 1.0  # metres ahead of the logged vehicle that still count as 'not ahead'
    road_edge_margin: float = 0.3  # metres kept between the side of the vehicle and the edge of the road
    corridor_spacing: float = 1.0  # metres between the stations where the road width is measured
    corridor_window: float = 3.0  # metres along the path over which the nearest road edge is searched
    right_turn_angle: float = 0.6  # radians the path must turn right after a stop line for 'right turn on red' to apply
    turn_lookahead: float = 30.0  # metres after the stop line over which that turn is measured
    turn_on_red_speed: float = 2.0  # m/s: the vehicle must be this slow at the line before turning right on red
    turn_on_red_distance: float = 3.0  # metres before the line within which that slow-down counts

    def episode_steps(self, scene: SceneLog) -> int:
        if not np.isfinite(self.duration) or not np.isfinite(scene.dt) or scene.dt <= 0:
            raise ValueError("duration and scene resolution must be finite, with a positive resolution")
        steps = scene.steps(self.duration)
        if steps < 1:
            raise ValueError("duration must cover at least one observation step")
        return steps

    def replan_steps(self, scene: SceneLog, planner: PlannerConfig) -> int:
        _, horizon = planner.time_grid(scene.dt)
        if not np.isfinite(self.replan_interval):
            raise ValueError("replan interval must be finite")
        interval = scene.steps(self.replan_interval)
        if not 1 <= interval <= horizon:
            raise ValueError("replan interval must be between one observation step and the planning horizon")
        return interval


@dataclass
class EpisodeResult:
    scenario_id: str
    start_step: int
    source: str
    at_fault_collision: bool  # the planner caused a collision
    other_collision: bool  # a follower ran into us because we were slower than the logged vehicle
    left_logged_path: bool  # the vehicle reached the end of the logged path and the episode stopped there
    simulated_time: float  # seconds actually simulated
    red_light_crossed: bool
    initial_overlaps: int  # objects already overlapping the vehicle at the start (excluded from the checks)
    progress: float  # metres driven
    logged_progress: float  # metres the logged vehicle drove in the same time
    hard_brake_steps: int
    infeasible_plans: int  # plans where no speed profile satisfied the hard constraints
    search_limits: int  # plans where the search with lateral moves ran out of budget
    followers_ignored: float  # objects coming from behind per plan, which the planner does not yield to
    mean_expanded: float  # search states expanded per plan
    mean_abs_acceleration: float  # m/s^2, a simple measure of how smooth the ride was
    max_lateral_offset: float = 0.0  # metres: furthest the vehicle moved sideways from the logged path
    mean_abs_jerk: float = 0.0  # m/s^3: change of acceleration per second driven, a measure of how jerky the ride was
    # Latency per replanning cycle, in milliseconds of wall-clock time on this computer.
    mean_prediction_ms: float = 0.0  # asking the prediction source where the objects will be
    mean_planning_ms: float = 0.0  # building the S-T grid and running the search
    max_cycle_ms: float = 0.0  # slowest cycle of the episode (prediction + planning)

    def as_dict(self) -> dict:
        return asdict(self)


def angle_difference(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + np.pi) % (2 * np.pi) - np.pi)


def logged_path(scene: SceneLog, start_step: int) -> ReferencePath:
    """The path the logged vehicle drove from `start_step` to the end of the scene (it continues straight after)."""
    ego = scene.ego_index
    steps = np.arange(start_step, scene.num_steps)
    points = scene.positions[ego, steps[scene.valid[ego, steps]]]
    path = ReferencePath(points) if len(points) > 1 else None
    if path is None or path.length == 0.0:
        return ReferencePath.from_pose(scene.positions[ego, start_step], scene.headings[ego, start_step], 1.0)
    return path


def logged_trail(scene: SceneLog) -> tuple[ReferencePath, np.ndarray]:
    """
    The whole path the logged vehicle drove in the scene, and its distance along that path at every step.

    Keeping the part already driven matters: whoever comes behind us is on it, and in a curve that is
    the only way to tell a follower from crossing traffic. Steps before the vehicle is first observed
    get station 0, and unobserved steps keep the last known one.
    """
    ego = scene.ego_index
    observed = np.flatnonzero(scene.valid[ego])
    stations = np.zeros(scene.num_steps)
    if len(observed) < 2:
        return ReferencePath.from_pose(scene.positions[ego, observed[0] if len(observed) else 0], scene.headings[ego, 0], 1.0), stations
    path = ReferencePath(scene.positions[ego, observed])
    if path.length == 0.0:
        return ReferencePath.from_pose(scene.positions[ego, observed[0]], scene.headings[ego, observed[0]], 1.0), stations
    # Station of each observed step: that of the last path vertex made from a step up to it.
    vertex = np.searchsorted(path.kept, np.arange(len(observed)), side="right") - 1
    stations[observed] = path.s[vertex]
    stations = stations[np.maximum.accumulate(np.where(scene.valid[ego], np.arange(scene.num_steps), 0))]
    return path, stations


def right_turn_after(path: ReferencePath, station: float, config: SimulationConfig) -> bool:
    """Whether the path turns right by at least `right_turn_angle` within `turn_lookahead` metres after `station`."""
    ahead = np.linspace(station, min(station + config.turn_lookahead, path.length), 16)
    turn = path.heading(ahead) - path.heading(station)  # headings are unwrapped along the path; right is negative
    return bool(turn.min() <= -config.right_turn_angle)


def speed_limit_at(scene: SceneLog, position: np.ndarray, heading: float, config: SimulationConfig) -> float | None:
    """Speed limit of the closest lane that runs in our direction, or None when no lane matches or it has no limit."""
    best_distance, best_limit = config.lane_match_distance, None
    for lane in scene.lanes:
        distances = np.hypot(*(lane.polyline - position).T)
        i = int(np.argmin(distances))
        if distances[i] >= best_distance:
            continue
        j = min(i, len(lane.polyline) - 2)
        direction = np.arctan2(*(lane.polyline[j + 1] - lane.polyline[j])[::-1])
        if angle_difference(direction, heading) < config.lane_match_angle:
            best_distance, best_limit = distances[i], lane.speed_limit
    return best_limit


def stop_lines_on_path(scene: SceneLog, path: ReferencePath, config: SimulationConfig) -> list[tuple]:
    """Signal stop lines that lie on our path and belong to a lane running in our direction: (station, stop line)."""
    lanes = scene.lane_by_id()
    found = []
    for stop_line in scene.stop_lines:
        station, distance = path.project(stop_line.position)
        lane = lanes.get(stop_line.lane_id)
        if distance > config.lane_match_distance or lane is None:
            continue
        nearest = int(np.argmin(np.hypot(*(lane.polyline - stop_line.position).T)))
        j = min(nearest, len(lane.polyline) - 2)
        direction = np.arctan2(*(lane.polyline[j + 1] - lane.polyline[j])[::-1])
        if angle_difference(direction, path.heading(station)) < config.lane_match_angle:
            found.append((station, stop_line))
    return found


def lateral_corridor(scene: SceneLog, path: ReferencePath, ego_width: float, limit: float, config: SimulationConfig) -> LateralCorridor:
    """
    Room to each side of the path before the vehicle would leave the road, from the road edges of the map.

    For every measuring station the nearest road edge on the left and on the right (within a short
    window along the path) is found; the centre of the vehicle may go as far as that edge minus half
    its width and a margin. Where the map has no edge on one side, `limit` applies. The path itself
    (offset 0) is always allowed: the logged vehicle drove there.
    """
    stations = np.arange(0.0, path.length + config.corridor_spacing, config.corridor_spacing)
    left, right = np.full(stations.shape, limit), np.full(stations.shape, -limit)
    if scene.road_edges and limit > 0:
        edge_points = np.vstack(scene.road_edges)
        edge_station, edge_side = path.frenet(edge_points)
        relevant = np.abs(edge_side) < limit + ego_width + config.road_edge_margin
        edge_station, edge_side = edge_station[relevant], edge_side[relevant]
        room = np.abs(edge_side) - ego_width / 2.0 - config.road_edge_margin
        for j, station in enumerate(stations):
            near = np.abs(edge_station - station) <= config.corridor_window
            on_left, on_right = near & (edge_side > 0), near & (edge_side < 0)
            if on_left.any():
                left[j] = min(limit, max(0.0, room[on_left].min()))
            if on_right.any():
                right[j] = -min(limit, max(0.0, room[on_right].min()))
    return LateralCorridor(stations, left, right)


def episode_start_steps(scene: SceneLog, config: SimulationConfig, replan_steps: Sequence[int]) -> list[int]:
    """Replanning steps at which an episode can start: vehicle observed and moving, and enough scene left."""
    ego, needed = scene.ego_index, config.episode_steps(scene)
    spacing = scene.steps(config.episode_spacing)
    starts, last = [], None
    for step in sorted(replan_steps):
        if step + needed >= scene.num_steps or not scene.valid[ego, step : step + needed + 1].all():
            continue
        if np.hypot(*scene.velocities[ego, step]) < config.min_start_speed:
            continue
        if last is None or step - last >= spacing:
            starts.append(int(step))
            last = step
    return starts


def hit_from_behind(scene: SceneLog, path: ReferencePath, agent: int, step: int, station: float, lateral: float, config: SimulationConfig) -> bool:
    """
    Whether `agent`, in contact with our vehicle at `step`, is somebody following us who ran into our back.
    Measured along the path we came by, so that a follower in a curve is recognised as one.
    """
    ego_size = scene.sizes[scene.ego_index]
    agent_station, agent_side = (float(x[0]) for x in path.frenet(scene.positions[[agent], step]))
    return bool(
        agent_station < station - ego_size[0] / 2
        and abs(agent_side - lateral) < (ego_size[1] + scene.sizes[agent, 1]) / 2
        and angle_difference(scene.headings[agent, step], path.heading(agent_station)) < config.rear_hit_angle
    )


def contact_starts(scene, others, step, position, heading, previous):
    """Return new contacts and keep a contact active until separation is observed."""
    alive = others[scene.valid[others, step]]
    touching = set(alive[boxes_overlap(
        position, heading, scene.sizes[scene.ego_index],
        scene.positions[alive, step], scene.headings[alive, step], scene.sizes[alive],
    )].tolist())
    return touching - previous, touching | (previous - set(alive.tolist()))


def replay_logged_driver(scene: SceneLog, start_step: int, config: SimulationConfig | None = None) -> dict:
    """
    The same checks applied to what the logged driver really did during one episode.

    The logged driver had no collision, so this is the test of the test: any at-fault collision
    reported here is an error of the evaluation (box sizes, path, contact rules), not of a planner.
    Red signals are reported too, with the same right-turn rule as for the planner.
    """
    config = config or SimulationConfig()
    ego, ego_size = scene.ego_index, scene.sizes[scene.ego_index]
    others = np.array([i for i in range(len(scene.track_ids)) if i != ego], dtype=int)
    path, logged_station = logged_trail(scene)
    stop_lines = stop_lines_on_path(scene, path, config)
    steps = range(start_step, min(start_step + config.episode_steps(scene), scene.num_steps - 1) + 1)
    _, contacts = contact_starts(scene, others, start_step, scene.positions[ego, start_step], scene.headings[ego, start_step], set())
    initial_overlaps = len(contacts)
    at_fault = from_behind = red = False
    released: set[int] = set()
    speeds = np.hypot(*scene.velocities[ego].T)
    for step in steps:
        front = logged_station[step] + ego_size[0] / 2
        for stop_station, stop_line in stop_lines:
            near = 0.0 <= stop_station - front <= config.turn_on_red_distance
            if near and speeds[step] <= config.turn_on_red_speed and right_turn_after(path, stop_station, config):
                released.add(id(stop_line))
            if step > start_step:
                crossing = logged_station[step - 1] + ego_size[0] / 2 <= stop_station < front and stop_line.must_stop[step]
                red |= bool(crossing and id(stop_line) not in released)
        hits, contacts = contact_starts(scene, others, step, scene.positions[ego, step], scene.headings[ego, step], contacts)
        for agent in hits:
            if hit_from_behind(scene, path, int(agent), step, float(logged_station[step]), 0.0, config):
                from_behind = True
            else:
                at_fault = True
    return {
        "scenario_id": scene.scenario_id, "start_step": int(start_step), "source": "condutor real",
        "at_fault_collision": at_fault, "other_collision": from_behind, "red_light_crossed": red,
        "initial_overlaps": initial_overlaps,
    }


def run_episode(
    scene: SceneLog,
    start_step: int,
    source,
    planner: SpeedPlanner,
    config: SimulationConfig | None = None,
    *,
    future_signals: bool | None = None,
) -> EpisodeResult:
    config = config or SimulationConfig()
    planner_config: PlannerConfig = planner.config
    ego = scene.ego_index
    ego_size = scene.sizes[ego]
    others = np.array([i for i in range(len(scene.track_ids)) if i != ego], dtype=int)
    if not 0 <= start_step < scene.num_steps - 1:
        raise ValueError("start_step must leave at least one observation step in the scene")
    path, logged_station = logged_trail(scene)
    start_station = float(logged_station[start_step])
    stop_lines = stop_lines_on_path(scene, path, config)
    turn_on_red = {id(stop_line): right_turn_after(path, stop_station, config) for stop_station, stop_line in stop_lines}
    released: set[int] = set()  # stop lines the vehicle has slowed down at and may now pass on red (right turn)
    lateral_limit = planner_config.max_lateral_offset
    corridor = lateral_corridor(scene, path, ego_size[1], lateral_limit, config) if lateral_limit > 0 else None

    total_steps = min(config.episode_steps(scene), scene.num_steps - 1 - start_step)
    replan_every = config.replan_steps(scene, planner_config)
    _, horizon_steps = planner_config.time_grid(scene.dt)
    if future_signals is None:
        future_signals = source.knows_future_signals
    station, speed, acceleration = start_station, float(np.hypot(*scene.velocities[ego, start_step])), 0.0
    lateral, widest = 0.0, 0.0  # offset to the left of the logged path
    _, contacts = contact_starts(scene, others, start_step, path.position(station), path.heading(station), set())
    initial_overlaps = len(contacts)

    at_fault = other_collision = red_crossed = left_path = False
    hard_brakes = infeasible = limits = steps_done = 0
    expanded, followers, executed_acc = [], [], []
    prediction_ms, planning_ms = [], []
    speed_limit = None

    def slowed_at_line() -> None:
        """Right turn on red: a line is released once the vehicle is slow enough just before it."""
        front = station + ego_size[0] / 2
        for stop_station, stop_line in stop_lines:
            near = 0.0 <= stop_station - front <= config.turn_on_red_distance
            if turn_on_red[id(stop_line)] and near and speed <= config.turn_on_red_speed:
                released.add(id(stop_line))

    for offset in range(0, total_steps, replan_every):
        step = start_step + offset
        position, heading = path.position(station, lateral), float(path.heading(station))
        near = scene.valid[others, step] & (np.hypot(*(scene.positions[others, step] - position).T) < config.perception_radius)
        velocity = speed * np.array([np.cos(heading), np.sin(heading)])
        t0 = time.perf_counter()
        obstacles = source.predict(scene, step, others[near], horizon_steps, ego=(position, heading, velocity))
        prediction_ms.append((time.perf_counter() - t0) * 1000.0)
        slowed_at_line()
        stops = []
        for stop_station, stop_line in stop_lines:
            if id(stop_line) in released:
                continue
            future = stop_line.must_stop[step : step + horizon_steps + 1]
            known = np.concatenate([future, np.repeat(future[-1:], horizon_steps + 1 - len(future))])
            stops.append(StopConstraint(stop_station, known if future_signals else np.full(horizon_steps + 1, future[0])))
        # Where no lane matches (inside a junction, say) the last known limit keeps applying.
        matched_limit = speed_limit_at(scene, position, heading, config)
        speed_limit = matched_limit if matched_limit is not None else speed_limit
        t0 = time.perf_counter()
        plan = planner.plan(
            path, station, speed, ego_size, obstacles, scene.dt,
            speed_limit=speed_limit, stops=stops, start_acceleration=acceleration,
            start_offset=lateral, corridor=corridor,
        )
        planning_ms.append((time.perf_counter() - t0) * 1000.0)
        infeasible += not plan.feasible
        limits += plan.limit_reached
        expanded.append(plan.expanded)
        followers.append(plan.followers)

        for k in range(1, min(replan_every, total_steps - offset) + 1):
            real_step = step + k
            new_station, new_speed = float(plan.stations[k]), float(plan.speeds[k])
            if new_station > path.length:
                left_path = True  # beyond this point the road the logged vehicle took is unknown
                break
            acceleration = float(plan.accelerations[k - 1])
            executed_acc.append(acceleration)
            hard_brakes += acceleration <= -config.hard_brake
            front_before, front_after = station + ego_size[0] / 2, new_station + ego_size[0] / 2
            for stop_station, stop_line in stop_lines:
                crossing = front_before <= stop_station < front_after and stop_line.must_stop[real_step]
                red_crossed |= bool(crossing and id(stop_line) not in released)
            station, speed, lateral = new_station, new_speed, float(plan.offsets[k])
            slowed_at_line()
            widest = max(widest, abs(lateral))
            steps_done = offset + k
            position, heading = path.position(station, lateral), float(path.heading(station))
            hits, contacts = contact_starts(scene, others, real_step, position, heading, contacts)
            for agent in hits:
                follower = hit_from_behind(scene, path, int(agent), real_step, station, lateral, config)
                # A replayed follower cannot brake for us. It only excuses the planner if we are not
                # ahead of where the logged vehicle was: otherwise we pulled out in front of it.
                not_ahead_of_log = station <= logged_station[real_step] + config.logged_station_tolerance
                if follower and not_ahead_of_log:
                    other_collision = True
                else:
                    at_fault = True
            if at_fault:
                break
        if at_fault or left_path:
            break

    executed = np.asarray(executed_acc) if executed_acc else np.zeros(1)
    # Sum of the changes of acceleration over the time driven. It does not depend on how long the
    # planner holds an action: one change of 2 m/s^2 counts the same in one step or spread over five.
    jerk = float(np.abs(np.diff(executed)).sum() / (len(executed) * scene.dt))
    return EpisodeResult(
        scenario_id=scene.scenario_id,
        start_step=int(start_step),
        source=source.name,
        at_fault_collision=bool(at_fault),
        other_collision=bool(other_collision),
        left_logged_path=bool(left_path),
        simulated_time=float(steps_done * scene.dt),
        red_light_crossed=bool(red_crossed),
        initial_overlaps=initial_overlaps,
        progress=float(station - start_station),
        logged_progress=float(logged_station[start_step + steps_done] - start_station),
        hard_brake_steps=int(hard_brakes),
        infeasible_plans=int(infeasible),
        search_limits=int(limits),
        followers_ignored=float(np.mean(followers)),
        mean_expanded=float(np.mean(expanded)),
        mean_abs_acceleration=float(np.mean(np.abs(executed))),
        max_lateral_offset=float(widest),
        mean_abs_jerk=jerk,
        mean_prediction_ms=float(np.mean(prediction_ms)),
        mean_planning_ms=float(np.mean(planning_ms)),
        max_cycle_ms=float(np.max(np.add(prediction_ms, planning_ms))),
    )
