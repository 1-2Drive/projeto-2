"""
Motion planner: best-first search over (time, distance along the path, lateral offset, speed).

The path is given (path-velocity decomposition). The planner chooses how fast to drive
along it and, when lateral movement is enabled, how far to move sideways from it (Frenet
coordinates: `s` along the path, `d` to its left). With `max_lateral_offset = 0` it is a
pure speed planner.

The moving obstacles are first projected on a station-time grid (the classic S-T graph,
with one layer per lateral offset): cell (k, j, i) is blocked when the vehicle, placed at
station j with offset i, would overlap a predicted obstacle at time step k. The search
then looks for the cheapest trajectory that never enters a blocked cell.

Hard constraints (a state that breaks them is never generated):
  * no overlap with a predicted obstacle, including a safety margin;
  * no crossing of a stop line while its signal says stop;
  * no leaving the road: the lateral offset stays inside the corridor given by the caller;
  * the plan must end in a state from which the vehicle can still stop in time;
  * speed never negative; no accelerating above the speed limit of the road.
Soft constraints (costs, all non-negative):
  * progress: time lost relative to the desired speed;
  * comfort: acceleration, its change (jerk) and lateral speed;
  * being away from the reference path;
  * exceeding the desired speed (only possible when the limit drops ahead).

Five search strategies share the same states, actions and costs, so they can be compared:
  "astar"    f = g + h. Every cost is non-negative and h is a lower bound of the progress
             cost still to pay, so the plan found is the cheapest of the discretised problem.
  "uniform"  f = g (uniform-cost search, i.e. Dijkstra). Same plan, more states expanded.
  "greedy"   f = h (greedy best-first). Fast, but the plan is not the cheapest in general.
  "bfs"      breadth-first: states in the order they were generated (a queue), ignoring the
             costs. Every plan has the same number of decision steps, so it expands the whole
             reachable space layer by layer before reaching the horizon.
  "dfs"      depth-first: the most recently generated state first (a stack), ignoring the
             costs. It dives straight to the horizon and backtracks only at dead ends.
The last three keep a closed set: a state is expanded at most once.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from src.planning.geometry import ReferencePath, boxes_overlap

SEARCH_STRATEGIES = ("astar", "uniform", "greedy", "bfs", "dfs")
UNINFORMED = ("uniform", "bfs", "dfs")  # strategies that do not use the heuristic
CLOSED_SET = ("greedy", "bfs", "dfs")  # strategies that expand each state at most once


@dataclass
class PlannerConfig:
    horizon: float = 5.0  # seconds planned ahead
    step: float = 0.5  # seconds between decisions (one action is held for a step)
    accelerations: Tuple[float, ...] = (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0)  # m/s^2, the longitudinal actions
    max_lateral_offset: float = 0.0  # metres the vehicle may move away from the path (0: speed planning only)
    lateral_speed: float = 1.0  # m/s sideways while changing offset (the lateral actions are left, keep, right)
    lateral_resolution: float = 0.5  # metres between lateral offsets of the grid
    emergency_deceleration: float = 6.0  # m/s^2, used only when no feasible plan exists
    lateral_acceleration_limit: float = 2.5  # m/s^2, sets the desired speed in curves
    curvature_window: float = 8.0  # metres over which the path curvature is measured
    default_speed_limit: float = 13.4  # m/s (30 mph), used where the map gives no limit
    longitudinal_margin: float = 1.0  # metres kept in front of and behind obstacles
    lateral_margin: float = 0.3  # metres kept at each side of obstacles
    follower_angle: float = 0.5  # radians: an object behind us heading along our path within this angle is a follower
    follower_corridor: float = 4.0  # metres to each side of the path within which an object behind us counts as a follower
    station_resolution: float = 0.5  # metres between stations of the S-T grid
    speed_resolution: float = 0.25  # m/s: states closer than this (and than station_resolution) are merged
    weight_progress: float = 1.0  # cost per metre of progress lost
    weight_acceleration: float = 0.3  # cost per (m/s^2)^2 per second
    weight_jerk: float = 0.1  # cost per (m/s^3)^2 per second
    weight_overspeed: float = 2.0  # cost per (m/s)^2 above the desired speed per second
    weight_lateral_offset: float = 0.3  # cost per m^2 away from the path per second
    weight_lateral_speed: float = 0.3  # cost per (m/s)^2 of sideways speed per second
    search: str = "astar"  # one of SEARCH_STRATEGIES
    max_expansions: int = 50_000  # safety stop for the search

    def __post_init__(self):
        if self.search not in SEARCH_STRATEGIES:
            raise ValueError(f"search must be one of {SEARCH_STRATEGIES}")

    def time_grid(self, dt: float) -> tuple[int, int]:
        """Return observation steps per action and per planning horizon."""
        if not np.isfinite([dt, self.step, self.horizon]).all() or min(dt, self.step, self.horizon) <= 0:
            raise ValueError("dt, step and horizon must be positive and finite")
        substeps = max(1, round(self.step / dt))
        num_steps = round(self.horizon / dt)
        if num_steps < substeps or num_steps % substeps:
            raise ValueError("horizon must contain a whole number of decision steps at the scene's time resolution")
        return substeps, num_steps

    def lateral_offsets(self) -> np.ndarray:
        """Lateral offsets of the grid, symmetric around the path (just [0] for a pure speed planner)."""
        steps = int(np.floor(self.max_lateral_offset / self.lateral_resolution + 1e-9))
        return np.arange(-steps, steps + 1) * self.lateral_resolution


@dataclass
class PredictedObstacles:
    """Where the planner believes each obstacle will be: one row per obstacle, one column per time step."""

    positions: np.ndarray  # (N, K + 1, 2)
    headings: np.ndarray  # (N, K + 1)
    sizes: np.ndarray  # (N, 2) length, width
    active: np.ndarray  # (N, K + 1) bool: the obstacle exists in the prediction at that step

    @classmethod
    def empty(cls, num_steps: int) -> "PredictedObstacles":
        return cls(np.zeros((0, num_steps + 1, 2)), np.zeros((0, num_steps + 1)), np.zeros((0, 2)), np.zeros((0, num_steps + 1), bool))


@dataclass
class StopConstraint:
    """A stop line at `station` along the path; `must_stop[k]` says whether it may not be crossed at step k."""

    station: float
    must_stop: np.ndarray  # (K + 1,) bool


@dataclass
class LateralCorridor:
    """How far the centre of the vehicle may be from the path at each station without leaving the road."""

    stations: np.ndarray  # (M,) increasing
    left: np.ndarray  # (M,) largest offset allowed (>= 0)
    right: np.ndarray  # (M,) smallest offset allowed (<= 0)


@dataclass
class MotionPlan:
    dt: float
    stations: np.ndarray  # (K + 1,) distance along the path at each time step
    speeds: np.ndarray  # (K + 1,)
    offsets: np.ndarray  # (K + 1,) lateral offset from the path, positive to the left
    accelerations: np.ndarray  # (K,) acceleration during each time step
    cost: float
    feasible: bool  # False: no plan satisfied the hard constraints and the emergency stop was returned
    expanded: int  # states expanded by the search
    ignored_obstacles: int  # obstacles already overlapping the vehicle at the first step (cannot be avoided)
    followers: int = 0  # objects coming from behind, which the planner does not yield to
    limit_reached: bool = False  # the search with lateral moves ran out of budget and was repeated without them


SpeedPlan = MotionPlan  # earlier name, kept for code that imports it


class SpeedPlanner:
    def __init__(self, config: Optional[PlannerConfig] = None):
        self.config = config or PlannerConfig()

    # ------------------------------------------------------------------ desired speed
    def desired_speed(self, path: ReferencePath, stations: np.ndarray, speed_limit: Optional[np.ndarray]) -> np.ndarray:
        """Speed the vehicle would like to hold at each station: the road limit, reduced in curves."""
        cfg = self.config
        limit = np.full(stations.shape, cfg.default_speed_limit) if speed_limit is None else np.asarray(speed_limit, float)
        curvature = path.curvature(stations, cfg.curvature_window)
        with np.errstate(divide="ignore"):
            curve_speed = np.sqrt(cfg.lateral_acceleration_limit / np.maximum(curvature, 1e-9))
        return np.minimum(limit, curve_speed)

    # ------------------------------------------------------------------ S-T grid
    def station_time_grid(
        self,
        path: ReferencePath,
        stations: np.ndarray,
        ego_size: Sequence[float],
        obstacles: PredictedObstacles,
        offsets: Optional[np.ndarray] = None,
        start_offset: float = 0.0,
        corridor: Optional[LateralCorridor] = None,
    ) -> Tuple[np.ndarray, int, int]:
        """blocked[k, j, i]: the vehicle at stations[j] with lateral offset offsets[i] at time step k overlaps a predicted obstacle or is off the road."""
        cfg = self.config
        offsets = np.zeros(1) if offsets is None else np.asarray(offsets, float)
        num_steps = obstacles.active.shape[1]
        blocked = np.zeros((num_steps, len(stations), len(offsets)), dtype=bool)
        ignored = followers = 0
        ego_heading = path.heading(stations)  # (J,)
        ego_size = np.asarray(ego_size, float)

        if len(obstacles.sizes):
            # Stations are a grid, so a position is known to half a cell: that half cell is added to the margin.
            margin = 2.0 * np.array([cfg.longitudinal_margin + cfg.station_resolution / 2.0, cfg.lateral_margin])
            sizes = obstacles.sizes + margin
            # An obstacle that is already inside the margin at the first step cannot be kept at that
            # margin: it is checked with its real size. If even the real boxes overlap, nothing the
            # planner does can avoid it, so it is left out (and counted).
            start_xy = path.position(stations[:1], np.array([start_offset]))[0]
            start = (start_xy, ego_heading[0], ego_size)
            first = (obstacles.positions[:, 0], obstacles.headings[:, 0])
            inside_margin = boxes_overlap(*start, *first, sizes) & obstacles.active[:, 0]
            touching = boxes_overlap(*start, *first, obstacles.sizes) & obstacles.active[:, 0]
            sizes = np.where(inside_margin[:, None], obstacles.sizes, sizes)
            # An object behind our rear bumper that travels along the path we came by is a follower:
            # keeping its distance is its job, exactly as on the road. Yielding to it would mean
            # braking (or finding no plan at all) because somebody faster is catching up. Position and
            # direction are measured along the path, so this also holds in a curve, where a follower
            # is neither straight behind us nor pointing the way we point.
            behind_s, behind_d = path.frenet(obstacles.positions[:, 0])
            turned = np.abs((obstacles.headings[:, 0] - path.heading(behind_s) + np.pi) % (2 * np.pi) - np.pi)
            follower = (
                obstacles.active[:, 0]
                & (behind_s < stations[0] - ego_size[0] / 2.0)
                & (np.abs(behind_d - start_offset) < cfg.follower_corridor)
                & (turned < cfg.follower_angle)
            )
            followers = int(follower.sum())
            keep = ~touching & ~follower
            ignored = int(touching.sum())
            # Every (station, offset) pose of the vehicle, as one flat list: (J * I, 2).
            grid_s, grid_d = np.meshgrid(stations, offsets, indexing="ij")
            ego_xy = path.position(grid_s.ravel(), grid_d.ravel())
            ego_dir = np.repeat(ego_heading, len(offsets))
            # Obstacles that never come near any of those poses cannot block anything.
            reach = np.hypot(*ego_size) / 2.0 + np.hypot(*sizes.T) / 2.0
            centre = (ego_xy.min(axis=0) + ego_xy.max(axis=0)) / 2.0
            radius = np.hypot(*(ego_xy - centre).T).max()
            distance = np.where(obstacles.active, np.hypot(*(obstacles.positions - centre).transpose(2, 0, 1)), np.inf).min(axis=1)
            keep &= distance < radius + reach
            for k in range(num_steps):
                rows = keep & obstacles.active[:, k]
                if not rows.any():
                    continue
                hit = boxes_overlap(
                    ego_xy[:, None, :], ego_dir[:, None], ego_size,
                    obstacles.positions[None, rows, k, :], obstacles.headings[None, rows, k], sizes[None, rows, :],
                )
                blocked[k] = hit.any(axis=1).reshape(len(stations), len(offsets))

        if corridor is not None:
            left = np.interp(stations, corridor.stations, corridor.left)
            right = np.interp(stations, corridor.stations, corridor.right)
            outside = (offsets[None, :] > left[:, None] + 1e-9) | (offsets[None, :] < right[:, None] - 1e-9)
            blocked |= outside[None, :, :]
        return blocked, ignored, followers

    # ------------------------------------------------------------------ search
    def plan(
        self,
        path: ReferencePath,
        start_station: float,
        start_speed: float,
        ego_size: Sequence[float],
        obstacles: PredictedObstacles,
        dt: float,
        speed_limit: Optional[float] = None,
        stops: Sequence[StopConstraint] = (),
        start_acceleration: float = 0.0,
        start_offset: float = 0.0,
        corridor: Optional[LateralCorridor] = None,
    ) -> MotionPlan:
        """
        dt is the time between the columns of `obstacles` (the resolution of the collision check).
        `speed_limit` is the limit of the road in m/s (None: the configured default).
        `corridor` limits the lateral offset to the road (None: only `max_lateral_offset` applies).
        """
        cfg = self.config
        substeps, num_steps = cfg.time_grid(dt)
        num_layers = num_steps // substeps
        step = substeps * dt
        if obstacles.active.shape[1] < num_steps + 1:
            raise ValueError("the obstacle prediction is shorter than the planning horizon")
        if any(len(stop.must_stop) < num_steps + 1 for stop in stops):
            raise ValueError("a stop signal is shorter than the planning horizon")

        limit = cfg.default_speed_limit if speed_limit is None else float(speed_limit)
        top_speed = max(start_speed, limit)
        strongest_brake = -min(cfg.accelerations)
        # Far enough to hold any reachable position plus the distance needed to stop after the horizon.
        reach = top_speed * cfg.horizon + top_speed**2 / (2.0 * strongest_brake) + cfg.station_resolution
        stations = start_station + np.arange(0.0, reach + cfg.station_resolution, cfg.station_resolution)
        desired = self.desired_speed(path, stations, np.full(stations.shape, limit))

        offsets = cfg.lateral_offsets()
        # The vehicle may start between two grid offsets (it was placed there by an earlier plan).
        start_lane = int(np.argmin(np.abs(offsets - start_offset)))
        lateral_moves = np.array([0]) if len(offsets) == 1 else np.array([-1, 0, 1])
        accelerations = np.asarray(cfg.accelerations, float)
        move_cells = max(1, int(round(cfg.lateral_speed * step / cfg.lateral_resolution)))
        blocked, ignored, followers = self.station_time_grid(
            path, stations, ego_size, obstacles, offsets, offsets[start_lane], corridor
        )
        blocked[0, 0, start_lane] = False  # where the vehicle already is
        # blocked_before[j, i]: number of blocked stations before j at the last predicted step (for the stopping check)
        blocked_before = np.concatenate([np.zeros((1, len(offsets)), int), np.cumsum(blocked[num_steps], axis=0)])
        speed_cap = max(limit, start_speed)  # hard: never accelerate beyond the limit of the road
        # A stop line limits how far the front bumper may be along the path. It is checked on the exact
        # stations of the search and not on the grid, because a cell is too coarse for it: the vehicle
        # may stop a few centimetres before the line, and the cell it is then in also holds positions
        # past the line. Blocking that cell would forbid standing still; leaving it free would let the
        # vehicle creep over the line. A line the bumper is already past no longer holds the vehicle;
        # one it is standing exactly on still does.
        half_length = float(ego_size[0]) / 2.0
        lines_ahead = [stop for stop in stops if start_station + half_length <= stop.station]

        # Lowest desired speed from each station onwards: the progress cost can never be smaller
        # than the one computed with it, which is what keeps the heuristic a lower bound.
        desired_ahead = np.minimum.accumulate(desired[::-1])[::-1]
        max_acceleration = max(cfg.accelerations)
        tau = (np.arange(substeps) + 1) * dt  # times inside one decision step
        fraction = tau / step

        last_cell = len(stations) - 1

        def cells_of(positions: np.ndarray) -> np.ndarray:
            return np.minimum(np.rint((positions - start_station) / cfg.station_resolution).astype(int), last_cell)

        mid_times = [(np.arange(num_layers - layer) + 0.5) * step for layer in range(num_layers + 1)]

        def heuristic(layer: int, station_cells, speeds_now) -> np.ndarray:
            """Lower bound of the progress cost still to pay from each of the given states."""
            station_cells, speeds_now = np.atleast_1d(station_cells), np.atleast_1d(speeds_now).astype(float)
            if cfg.search in UNINFORMED:
                return np.zeros(len(speeds_now))
            best_speed = speeds_now[:, None] + max_acceleration * mid_times[layer][None, :]
            return cfg.weight_progress * np.maximum(desired_ahead[station_cells][:, None] - best_speed, 0.0).sum(axis=1) * step

        def priority(cost: float, estimate: float, order: int) -> float:
            """Key of the priority queue. `order` counts the states generated so far."""
            if cfg.search == "bfs":
                return order  # first in, first out: a queue
            if cfg.search == "dfs":
                return -order  # last in, first out: a stack
            return estimate if cfg.search == "greedy" else cost + estimate

        def key(layer, station, speed, lane, action):
            return (layer, int(round(station / cfg.station_resolution)), int(round(speed / cfg.speed_resolution)), lane, action)

        # With lateral movement the search space is several times larger. If the search runs out of
        # its budget before reaching the horizon, it is repeated without lateral moves (a pure speed
        # plan at the current offset) before giving up: stopping hard is the last resort.
        attempts = [lateral_moves] if len(lateral_moves) == 1 else [lateral_moves, np.array([0])]
        expanded_total, limit_reached = 0, False
        for lateral_moves in attempts:
            counter = itertools.count()  # tie-breaker so the heap never compares states
            start_key = key(0, start_station, start_speed, start_lane, -1)
            best_cost = {start_key: 0.0}
            parents = {}
            closed = set()
            first_estimate = float(heuristic(0, 0, start_speed)[0])
            order = next(counter)
            queue = [(priority(0.0, first_estimate, order), order, 0.0, 0, start_station, start_speed, start_acceleration, start_lane, start_key)]
            expanded = 0
            goal = None

            while queue and expanded < cfg.max_expansions:
                _, _, cost, layer, station, speed, previous_acc, lane, node = heapq.heappop(queue)
                if cfg.search in CLOSED_SET:
                    if node in closed:
                        continue
                    closed.add(node)
                    if cfg.search != "greedy":
                        # bfs and dfs ignore costs when ordering, but the plan they return must carry
                        # the cost of the path stored in `parents`, which is the cheapest one seen.
                        cost = best_cost[node]
                elif cost > best_cost.get(node, np.inf):
                    continue  # a cheaper way to this state was found after it was queued
                if layer == num_layers:
                    goal = node
                    break
                expanded += 1
                step_rows = layer * substeps + 1 + np.arange(substeps)

                # All longitudinal actions at once: rows are actions, columns are the sub-steps of this decision step.
                travelled, speeds = self._advance(speed, accelerations[:, None], tau[None, :], speed_cap)
                next_stations, next_speeds = station + travelled[:, -1], speeds[:, -1]
                cells = cells_of(station + travelled)  # (A, S)
                here = cells[:, -1]
                effective = (next_speeds - speed) / step  # what the vehicle really does (it may stop or hit the limit)
                target = desired[here]
                longitudinal_cost = (
                    cfg.weight_progress * np.maximum(target - travelled[:, -1] / step, 0.0)
                    + cfg.weight_acceleration * effective**2
                    + cfg.weight_jerk * ((effective - previous_acc) / step) ** 2
                    + cfg.weight_overspeed * np.maximum(next_speeds - target, 0.0) ** 2
                ) * step
                estimates = heuristic(layer + 1, here, next_speeds)

                # All lateral moves at once. The offset changes linearly during the step and each
                # sub-step is checked in the nearest lateral cell.
                next_lanes = lane + lateral_moves * move_cells  # (M,)
                in_range = (next_lanes >= 0) & (next_lanes < len(offsets))
                safe_lanes = np.clip(next_lanes, 0, len(offsets) - 1)
                lanes = np.rint(lane + (safe_lanes[:, None] - lane) * fraction[None, :]).astype(int)  # (M, S)
                # hard: would hit an obstacle or leave the road
                allowed = ~blocked[step_rows[None, None, :], cells[:, None, :], lanes[None, :, :]].any(axis=2)  # (A, M)
                allowed &= in_range[None, :]
                # a vehicle cannot move sideways while standing still
                allowed &= (lateral_moves[None, :] == 0) | (travelled[:, -1:] > 0.0)
                front = station + travelled + half_length
                previous_front = np.column_stack([np.full(len(accelerations), station + half_length), front[:, :-1]])
                for stop in lines_ahead:
                    crossing = (previous_front <= stop.station) & (front > stop.station)
                    allowed &= ~(crossing & stop.must_stop[step_rows]).any(axis=1)[:, None]
                if layer + 1 == num_layers:
                    # hard: the plan may not end in a state from which a collision is unavoidable.
                    # Braking as hard as the actions allow, the vehicle must stop before anything
                    # that is blocked at the last predicted step...
                    stopping_point = next_stations + next_speeds**2 / (2.0 * strongest_brake)
                    stop_cells = cells_of(stopping_point)
                    ahead_blocked = blocked_before[stop_cells[:, None] + 1, safe_lanes[None, :]] - blocked_before[here[:, None], safe_lanes[None, :]]
                    allowed &= ahead_blocked == 0
                    for stop in lines_ahead:
                        # ...and with its front bumper not past a stop line that still says stop at that step.
                        if stop.must_stop[num_steps]:
                            passed = next_stations + half_length > stop.station
                            allowed &= (passed | (stopping_point + half_length <= stop.station))[:, None]
                lateral_rate = (offsets[safe_lanes] - offsets[lane]) / step
                lateral_cost = (
                    cfg.weight_lateral_speed * lateral_rate**2 + cfg.weight_lateral_offset * ((offsets[safe_lanes] + offsets[lane]) / 2.0) ** 2
                ) * step

                for action, move in np.argwhere(allowed):
                    next_lane = int(safe_lanes[move])
                    next_station, next_speed = float(next_stations[action]), float(next_speeds[action])
                    child = key(layer + 1, next_station, next_speed, next_lane, int(action))
                    new_cost = cost + float(longitudinal_cost[action] + lateral_cost[move])
                    if new_cost < best_cost.get(child, np.inf) and child not in closed:
                        best_cost[child] = new_cost
                        piece_offsets = offsets[lane] + (offsets[next_lane] - offsets[lane]) * fraction
                        parents[child] = (node, station + travelled[action], speeds[action], piece_offsets)
                        order = next(counter)
                        heapq.heappush(queue, (
                            priority(new_cost, float(estimates[action]), order), order, new_cost, layer + 1,
                            next_station, next_speed, float(effective[action]), next_lane, child,
                        ))

            expanded_total += expanded
            if goal is not None or expanded < cfg.max_expansions:
                break
            limit_reached = True
        expanded = expanded_total

        if goal is None:
            plan = self._emergency_stop(start_station, start_speed, offsets[start_lane], num_steps, dt, expanded, ignored, followers)
            plan.limit_reached = limit_reached
            return plan

        pieces = []
        node = goal
        while node in parents:
            node, piece_stations, piece_speeds, piece_offsets = parents[node]
            pieces.append((piece_stations, piece_speeds, piece_offsets))
        pieces.reverse()
        plan_stations = np.concatenate([[start_station]] + [p[0] for p in pieces])
        plan_speeds = np.concatenate([[start_speed]] + [p[1] for p in pieces])
        plan_offsets = np.concatenate([[offsets[start_lane]]] + [p[2] for p in pieces])
        return MotionPlan(
            dt, plan_stations, plan_speeds, plan_offsets, np.diff(plan_speeds) / dt,
            cost=best_cost[goal], feasible=True, expanded=expanded, ignored_obstacles=ignored, followers=followers,
            limit_reached=limit_reached,
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _advance(speed: float, acceleration, times: np.ndarray, speed_cap: float = np.inf):
        """
        Distance travelled and speed after each of `times`, holding one acceleration (`acceleration`
        and `times` broadcast, so several accelerations can be advanced at once). A vehicle that
        brakes to zero speed stays stopped (it does not start reversing), and one that reaches
        `speed_cap` while accelerating holds that speed.
        """
        acceleration = np.asarray(acceleration, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            until = np.where(
                acceleration < 0, speed / -acceleration,
                np.where(acceleration > 0, max(speed_cap - speed, 0.0) / acceleration, 0.0),
            )
        changing = np.minimum(times, until)
        end_speed = speed + acceleration * changing
        travelled = speed * changing + 0.5 * acceleration * changing**2 + end_speed * (times - changing)
        return travelled, end_speed

    def _emergency_stop(self, station, speed, offset, num_steps, dt, expanded, ignored, followers) -> MotionPlan:
        """No plan satisfies the hard constraints: brake as hard as the vehicle can, keeping the lateral offset."""
        times = np.arange(1, num_steps + 1) * dt
        travelled, speeds = self._advance(speed, -self.config.emergency_deceleration, times)
        stations = np.concatenate([[station], station + travelled])
        speeds = np.concatenate([[speed], speeds])
        return MotionPlan(
            dt, stations, speeds, np.full(num_steps + 1, float(offset)), np.diff(speeds) / dt,
            cost=float("inf"), feasible=False, expanded=expanded, ignored_obstacles=ignored, followers=followers,
        )
