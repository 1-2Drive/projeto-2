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

Eight search strategies share the same states, actions, costs and hard constraints (the same
successor function), so they can be compared:
  "astar"    f = g + h. Every cost is non-negative and h is a lower bound of the progress
             cost still to pay, so the plan found is the cheapest of the discretised problem.
  "uniform"  f = g (uniform-cost search, i.e. Dijkstra). Same plan, more states expanded.
             It is also what Winston calls "branch and bound": always extend the cheapest
             partial path, and stop when a complete one is the cheapest.
  "greedy"   f = h (greedy best-first). Fast, but the plan is not the cheapest in general.
  "bfs"      breadth-first: states in the order they were generated (a queue), ignoring the
             costs. Every plan has the same number of decision steps, so it expands the whole
             reachable space layer by layer before reaching the horizon.
  "dfs"      depth-first: the most recently generated state first (a stack), ignoring the
             costs. It dives straight to the horizon and backtracks only at dead ends.
  "weighted_astar"
             f = g + w * h with w = `search_weight` >= 1. The plan costs at most w times the
             cheapest one, and usually fewer states are expanded. w = 1 is A*.
  "idastar"  iterative-deepening A*: depth-first passes that cut every path whose f = g + h is
             above a threshold; the next pass uses the smallest f that was cut. It keeps only
             the current path in memory, and pays with expanding the same states again in
             every pass. It finds the cheapest sequence of actions (see below).
  "dfbnb"    depth-first branch and bound: depth-first, children cheapest-f first, a path is cut
             when g + h is not below the cost of the best complete plan found so far. When it
             finishes, the cheapest sequence of actions; when it runs out of budget it returns
             the best plan found (`limit_reached`), which is not proved the cheapest.
"greedy", "bfs" and "dfs" keep a closed set: a state is expanded at most once. "idastar" and
"dfbnb" keep no table of states at all: they search the tree of action sequences, so they do
not merge the states that the strategies with a queue merge (closer than the station and speed
resolutions). A* keeps one path per merged state, so it can miss a slightly cheaper sequence of
actions; the tree searches keep none, so their plan costs at most A*'s, and rarely a little less.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from src.planning.geometry import ReferencePath, boxes_overlap

SEARCH_STRATEGIES = ("astar", "uniform", "greedy", "bfs", "dfs", "weighted_astar", "idastar", "dfbnb")
UNINFORMED = ("uniform", "bfs", "dfs")  # strategies that do not use the heuristic
CLOSED_SET = ("greedy", "bfs", "dfs")  # strategies that expand each state at most once
DEPTH_FIRST_OPTIMAL = ("idastar", "dfbnb")  # tree searches that keep only the current path


class _OutOfBudget(Exception):
    """A depth-first search reached `max_expansions`."""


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
    search_weight: float = 1.0  # w of weighted A* (f = g + w * h), >= 1; only "weighted_astar" uses it
    max_expansions: int = 50_000  # safety stop for the search

    def __post_init__(self):
        if self.search not in SEARCH_STRATEGIES:
            raise ValueError(f"search must be one of {SEARCH_STRATEGIES}")
        if not np.isfinite(self.search_weight) or self.search_weight < 1.0:
            raise ValueError("search_weight must be a finite number >= 1 (below 1 the cost is no longer bounded)")
        if self.search_weight != 1.0 and self.search != "weighted_astar":
            raise ValueError("search_weight is used only by search='weighted_astar'")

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
    limit_reached: bool = False  # the search ran out of budget (with lateral moves it is repeated without them; dfbnb returns its best plan so far)
    stored_states: int = 0  # memory at the peak: states in the table of costs (best-first) or on the deepest path (idastar, dfbnb)


SpeedPlan = MotionPlan  # earlier name, kept for code that imports it


@dataclass
class SearchSpace:
    """What a plan is built on: the station grid, the S-T grid and the limits every trajectory must respect."""

    substeps: int  # observation steps per decision step
    num_steps: int  # observation steps in the horizon
    num_layers: int  # decision steps in the horizon
    step: float  # seconds per decision step
    start_station: float
    station_resolution: float
    stations: np.ndarray  # (J,) stations of the S-T grid
    desired: np.ndarray  # (J,) desired speed at each station
    offsets: np.ndarray  # (I,) lateral offsets of the grid
    start_lane: int  # index of the offset the vehicle starts at
    blocked: np.ndarray  # (K + 1, J, I) S-T grid
    blocked_before: np.ndarray  # (J + 1, I) blocked stations before each one at the last predicted step
    ignored: int  # obstacles already overlapping the vehicle at the first step
    followers: int  # objects coming from behind
    speed_cap: float  # never accelerate beyond this speed
    strongest_brake: float  # m/s^2, the strongest braking action (positive)
    half_length: float  # half the length of the vehicle
    lines_ahead: list  # stop lines the front bumper has not passed yet

    def cells_of(self, positions: np.ndarray) -> np.ndarray:
        """Index of the S-T grid station nearest to each position (the last one for anything beyond the grid)."""
        return np.minimum(np.rint((positions - self.start_station) / self.station_resolution).astype(int), len(self.stations) - 1)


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
        space = self._search_space(path, start_station, start_speed, ego_size, obstacles, dt, speed_limit, stops, start_offset, corridor)
        substeps, num_steps, num_layers, step = space.substeps, space.num_steps, space.num_layers, space.step
        desired, offsets, start_lane = space.desired, space.offsets, space.start_lane
        ignored, followers, speed_cap = space.ignored, space.followers, space.speed_cap
        cells_of = space.cells_of

        lateral_moves = np.array([0]) if len(offsets) == 1 else np.array([-1, 0, 1])
        accelerations = np.asarray(cfg.accelerations, float)
        move_cells = max(1, int(round(cfg.lateral_speed * step / cfg.lateral_resolution)))

        # Lowest desired speed from each station onwards: the progress cost can never be smaller
        # than the one computed with it, which is what keeps the heuristic a lower bound.
        desired_ahead = np.minimum.accumulate(desired[::-1])[::-1]
        max_acceleration = max(cfg.accelerations)
        tau = (np.arange(substeps) + 1) * dt  # times inside one decision step
        fraction = tau / step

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
            if cfg.search == "weighted_astar":
                return cost + cfg.search_weight * estimate
            return estimate if cfg.search == "greedy" else cost + estimate

        def key(layer, station, speed, lane, action):
            return (layer, int(round(station / cfg.station_resolution)), int(round(speed / cfg.speed_resolution)), lane, action)

        def successors(layer, station, speed, previous_acc, lane, lateral_moves) -> list:
            """
            The children of one state that break no hard constraint, in the order of the actions. Every
            strategy expands with this function, so they all search the same problem. One child is
            (key, cost of the step, estimate, station, speed, acceleration, lane, step), where `step`
            holds what `piece` needs to rebuild the trajectory of that decision step.
            """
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
            allowed = ~self._hits_blocked_cell(space, step_rows, cells, lanes)  # (A, M)
            allowed &= in_range[None, :]
            # a vehicle cannot move sideways while standing still
            allowed &= (lateral_moves[None, :] == 0) | (travelled[:, -1:] > 0.0)
            allowed &= ~self._crosses_red_line(space, station, station + travelled, step_rows)[:, None]
            if layer + 1 == num_layers:
                allowed &= self._can_stop_in_time(space, next_stations, next_speeds, here, safe_lanes)
            lateral_rate = (offsets[safe_lanes] - offsets[lane]) / step
            lateral_cost = (
                cfg.weight_lateral_speed * lateral_rate**2 + cfg.weight_lateral_offset * ((offsets[safe_lanes] + offsets[lane]) / 2.0) ** 2
            ) * step

            children = []
            for action, move in np.argwhere(allowed):
                next_lane = int(safe_lanes[move])
                next_station, next_speed = float(next_stations[action]), float(next_speeds[action])
                children.append((
                    key(layer + 1, next_station, next_speed, next_lane, int(action)),
                    float(longitudinal_cost[action] + lateral_cost[move]), float(estimates[action]),
                    next_station, next_speed, float(effective[action]), next_lane,
                    (station, travelled[action], speeds[action], lane, next_lane),
                ))
            return children

        def piece(step_made) -> tuple:
            """Stations, speeds and offsets at the time steps of one decision step (from `successors`)."""
            station, travelled, speeds, lane, next_lane = step_made
            return station + travelled, speeds, offsets[lane] + (offsets[next_lane] - offsets[lane]) * fraction

        def best_first(lateral_moves):
            """astar, uniform, greedy, bfs, dfs and weighted_astar: a priority queue over merged states."""
            counter = itertools.count()  # tie-breaker so the heap never compares states
            start_key = key(0, start_station, start_speed, start_lane, -1)
            best_cost = {start_key: 0.0}
            order = next(counter)
            # The state the cheapest known path reaches, for each merged state, and the queue entry that
            # holds that path. States closer than the resolutions share a key, so two paths to one key can
            # end at slightly different stations and speeds.
            best_state = {start_key: (0.0, start_station, start_speed, start_acceleration, start_lane, order)}
            # How each queue entry was made: (the entry it was expanded from, its decision step). The plan
            # is rebuilt along entries, not along keys: a key can later be reached more cheaply from another
            # station or speed, but the states already generated from it came from the entry expanded.
            # It holds one record per entry pushed, so it can be larger than the table of costs that
            # `stored_states` counts (about 1.1 times for A*, up to 3 times for bfs with sideways moves).
            made = {}
            closed = set()
            queue = [(priority(0.0, first_estimate, order), order, 0.0, 0, start_station, start_speed, start_acceleration, start_lane, start_key)]
            expanded = 0
            goal = None

            while queue and expanded < cfg.max_expansions:
                _, entry, cost, layer, station, speed, previous_acc, lane, node = heapq.heappop(queue)
                if cfg.search in CLOSED_SET:
                    if node in closed:
                        continue
                    closed.add(node)
                    # The queue only says which state to expand next. The entry popped may be an older,
                    # dearer way to it, so expand from the cheapest known path, the one the plan is rebuilt
                    # along: otherwise the cost reported is not the plan's and the plan jumps at this step.
                    cost, station, speed, previous_acc, lane, entry = best_state[node]
                elif cost > best_cost.get(node, np.inf):
                    continue  # a cheaper way to this state was found after it was queued
                if layer == num_layers:
                    goal = (entry, cost)
                    break
                expanded += 1
                for child, step_cost, estimate, next_station, next_speed, acceleration, next_lane, step_made in successors(
                    layer, station, speed, previous_acc, lane, lateral_moves
                ):
                    new_cost = cost + step_cost
                    if new_cost < best_cost.get(child, np.inf) and child not in closed:
                        best_cost[child] = new_cost
                        order = next(counter)
                        if cfg.search in CLOSED_SET:
                            best_state[child] = (new_cost, next_station, next_speed, acceleration, next_lane, order)
                        made[order] = (entry, piece(step_made))
                        heapq.heappush(queue, (
                            priority(new_cost, estimate, order), order, new_cost, layer + 1,
                            next_station, next_speed, acceleration, next_lane, child,
                        ))

            out_of_budget = goal is None and expanded >= cfg.max_expansions
            if goal is None:
                return None, None, expanded, len(best_cost), out_of_budget
            pieces = []
            entry, cost = goal
            while entry in made:
                entry, step_piece = made[entry]
                pieces.append(step_piece)
            pieces.reverse()
            return pieces, cost, expanded, len(best_cost), out_of_budget

        def ida_star(lateral_moves):
            """
            Depth-first passes, each cutting the paths whose f = g + h is above a threshold. The first
            threshold is the f of the start; the next is the smallest f that was cut. With an admissible
            h the threshold never passes the cheapest cost, so the first plan inside it is the cheapest.
            Every expansion is counted, also the ones repeated from one pass to the next.
            """
            path = []  # the decision steps from the start to the state being expanded: the only memory kept
            counts = {"expanded": 0, "deepest": 1}

            def search(cost, estimate, layer, station, speed, previous_acc, lane, threshold):
                """(smallest f above the threshold, None), or (cost, the steps of a plan) if one was found."""
                f = cost + estimate
                if f > threshold:
                    return f, None
                if layer == num_layers:
                    return cost, list(path)
                if counts["expanded"] >= cfg.max_expansions:
                    raise _OutOfBudget
                counts["expanded"] += 1
                smallest = np.inf
                for _, step_cost, child_estimate, next_station, next_speed, acceleration, next_lane, step_made in successors(
                    layer, station, speed, previous_acc, lane, lateral_moves
                ):
                    path.append(step_made)
                    counts["deepest"] = max(counts["deepest"], len(path) + 1)
                    value, found = search(cost + step_cost, child_estimate, layer + 1, next_station, next_speed, acceleration, next_lane, threshold)
                    path.pop()
                    if found is not None:
                        return value, found
                    smallest = min(smallest, value)
                return smallest, None

            threshold = first_estimate
            try:
                while True:
                    value, found = search(0.0, first_estimate, 0, start_station, start_speed, start_acceleration, start_lane, threshold)
                    if found is not None:
                        return [piece(s) for s in found], value, counts["expanded"], counts["deepest"], False
                    if not np.isfinite(value):
                        return None, None, counts["expanded"], counts["deepest"], False  # nothing was cut: there is no plan
                    threshold = value
            except _OutOfBudget:
                return None, None, counts["expanded"], counts["deepest"], True

        def branch_and_bound(lateral_moves):
            """
            Depth-first, the children with the lowest f = g + h first. The bound is the cost of the best
            complete plan found so far; a path whose f is not below it cannot lead to a cheaper plan
            and is cut. When the search ends, the best plan found is the cheapest. When it runs out of
            budget, it is the best one found so far.
            """
            path = []
            counts = {"expanded": 0, "deepest": 1}
            best = {"cost": np.inf, "steps": None}

            def search(cost, layer, station, speed, previous_acc, lane):
                if layer == num_layers:
                    best["cost"], best["steps"] = cost, list(path)  # only reached below the bound: cheaper than the best
                    return
                if counts["expanded"] >= cfg.max_expansions:
                    raise _OutOfBudget
                counts["expanded"] += 1
                children = successors(layer, station, speed, previous_acc, lane, lateral_moves)
                children.sort(key=lambda child: cost + child[1] + child[2])  # stable: ties keep the order of the actions
                for _, step_cost, estimate, next_station, next_speed, acceleration, next_lane, step_made in children:
                    if cost + step_cost + estimate >= best["cost"]:
                        break  # the children are in order of f: none of the rest can do better either
                    path.append(step_made)
                    counts["deepest"] = max(counts["deepest"], len(path) + 1)
                    search(cost + step_cost, layer + 1, next_station, next_speed, acceleration, next_lane)
                    path.pop()

            out_of_budget = False
            try:
                search(0.0, 0, start_station, start_speed, start_acceleration, start_lane)
            except _OutOfBudget:
                out_of_budget = True
            pieces = None if best["steps"] is None else [piece(s) for s in best["steps"]]
            return pieces, (best["cost"] if pieces is not None else None), counts["expanded"], counts["deepest"], out_of_budget

        search = {"idastar": ida_star, "dfbnb": branch_and_bound}.get(cfg.search, best_first)
        first_estimate = float(heuristic(0, 0, start_speed)[0])

        # With lateral movement the search space is several times larger. If the search runs out of
        # its budget before reaching the horizon, it is repeated without lateral moves (a pure speed
        # plan at the current offset) before giving up: stopping hard is the last resort.
        attempts = [lateral_moves] if len(lateral_moves) == 1 else [lateral_moves, np.array([0])]
        expanded_total, stored, limit_reached = 0, 0, False
        for lateral_moves in attempts:
            pieces, plan_cost, expanded, stored_now, out_of_budget = search(lateral_moves)
            expanded_total += expanded
            stored = max(stored, stored_now)
            limit_reached |= out_of_budget
            if pieces is not None or not out_of_budget:
                break
        expanded = expanded_total

        if pieces is None:
            plan = self._emergency_stop(start_station, start_speed, offsets[start_lane], num_steps, dt, expanded, ignored, followers)
            plan.limit_reached, plan.stored_states = limit_reached, stored
            return plan

        plan_stations = np.concatenate([[start_station]] + [p[0] for p in pieces])
        plan_speeds = np.concatenate([[start_speed]] + [p[1] for p in pieces])
        plan_offsets = np.concatenate([[offsets[start_lane]]] + [p[2] for p in pieces])
        return MotionPlan(
            dt, plan_stations, plan_speeds, plan_offsets, np.diff(plan_speeds) / dt,
            cost=plan_cost, feasible=True, expanded=expanded, ignored_obstacles=ignored, followers=followers,
            limit_reached=limit_reached, stored_states=stored,
        )

    # ------------------------------------------------------------------ hard constraints
    def _search_space(
        self,
        path: ReferencePath,
        start_station: float,
        start_speed: float,
        ego_size: Sequence[float],
        obstacles: PredictedObstacles,
        dt: float,
        speed_limit: Optional[float],
        stops: Sequence[StopConstraint],
        start_offset: float,
        corridor: Optional[LateralCorridor],
    ) -> SearchSpace:
        """The station grid, the S-T grid and the limits of one planning problem (the arguments are those of `plan`)."""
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
        return SearchSpace(
            substeps, num_steps, num_layers, step, start_station, cfg.station_resolution, stations, desired,
            offsets, start_lane, blocked, blocked_before, ignored, followers, speed_cap, strongest_brake,
            half_length, lines_ahead,
        )

    @staticmethod
    def _hits_blocked_cell(space: SearchSpace, step_rows: np.ndarray, cells: np.ndarray, lanes: np.ndarray) -> np.ndarray:
        """
        hit[a, m]: trajectory a (stations `cells[a]` at the time steps `step_rows`), moved sideways along
        `lanes[m]`, enters a blocked cell of the S-T grid (an obstacle or the edge of the road).
        """
        return space.blocked[step_rows[None, None, :], cells[:, None, :], lanes[None, :, :]].any(axis=2)

    @staticmethod
    def _crosses_red_line(space: SearchSpace, start, positions: np.ndarray, step_rows: np.ndarray) -> np.ndarray:
        """
        crossed[a]: trajectory a, from station `start` (one value, or one per trajectory) through
        `positions[a]` at the time steps `step_rows`, takes its front bumper over a stop line at a step
        when the line says stop.
        """
        front = positions + space.half_length
        start_front = np.broadcast_to(np.asarray(start, float) + space.half_length, (len(positions),))
        previous_front = np.column_stack([start_front, front[:, :-1]])
        crossed = np.zeros(len(positions), dtype=bool)
        for stop in space.lines_ahead:
            crossing = (previous_front <= stop.station) & (front > stop.station)
            crossed |= (crossing & stop.must_stop[step_rows]).any(axis=1)
        return crossed

    @staticmethod
    def _can_stop_in_time(space: SearchSpace, end_stations: np.ndarray, end_speeds: np.ndarray, end_cells: np.ndarray, lanes: np.ndarray) -> np.ndarray:
        """
        ok[a, m]: a plan ending at `end_stations[a]` with `end_speeds[a]`, at lateral offset `lanes[m]`, is
        not in a state from which a collision is unavoidable. Braking as hard as the actions allow, the
        vehicle must stop before anything that is blocked at the last predicted step, and with its front
        bumper not past a stop line that still says stop at that step.
        """
        stopping_point = end_stations + end_speeds**2 / (2.0 * space.strongest_brake)
        stop_cells = space.cells_of(stopping_point)
        ahead_blocked = space.blocked_before[stop_cells[:, None] + 1, lanes[None, :]] - space.blocked_before[end_cells[:, None], lanes[None, :]]
        ok = ahead_blocked == 0
        for stop in space.lines_ahead:
            if stop.must_stop[space.num_steps]:
                passed = end_stations + space.half_length > stop.station
                ok &= (passed | (stopping_point + space.half_length <= stop.station))[:, None]
        return ok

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
