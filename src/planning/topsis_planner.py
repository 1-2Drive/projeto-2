"""
Speed planner that chooses with TOPSIS among generated speed profiles, to compare with the A* search.

The path is given, as in SpeedPlanner, and only the speed along it is chosen (no lateral offset).

1. Candidates. Each candidate holds one acceleration a1 for the first k decision steps and another,
   a2, until the end of the horizon, for every a1 and a2 in the action set of PlannerConfig and every
   switching step k (every `switch_every` steps; k equal to the number of steps means a1 throughout).
   The decision steps, the actions and the motion (speed never negative, never accelerating beyond the
   speed cap, positions sampled at the resolution of the scene) are exactly those of SpeedPlanner:
   every candidate is a sequence of actions the search could also have chosen. Candidates that end up
   with the same trajectory (a vehicle that brakes to a stop, or reaches the speed cap, stays there
   whatever the action) are counted once.
2. Hard constraints. A candidate is dropped if it enters a blocked cell of SpeedPlanner's S-T grid
   (same margins, same followers and obstacles left out), crosses a stop line while it says stop, or
   ends in a state from which the vehicle could not stop in time. These are SpeedPlanner's own checks,
   called on the whole candidate.
3. Choice. The candidates left are ranked with TOPSIS (src/decision/multicriteria.py) on four criteria:
     safety      (m, benefit) smallest clearance over the horizon. At each planned time step the
                 clearance is the distance along the path, on the S-T grid, from the vehicle to the
                 nearest station where it would overlap a predicted obstacle enlarged by the safety
                 margins (a blocked cell), ahead or behind. The grid starts where the vehicle is when
                 planning starts, so "behind" only covers the stretch driven during the plan: an object
                 coming from further back never lowers the clearance, and followers are not in the grid
                 at all. It is capped at `clearance_cap`: beyond the
                 room needed to stop, more room does not make a plan safer, and without the cap an
                 empty road would have an infinite clearance.
     progress    (m) with `progress="distance"` (the default): distance travelled over the horizon,
                 a benefit. With `progress="shortfall"`: the progress cost of the A* search, the
                 sum over the 0.5 s decision steps of max(desired speed where the step ends -
                 average speed over the step, 0) * step, a cost (metres lost against the desired speed).
     comfort     (m/s^2, cost) mean absolute acceleration, at the resolution of the scene.
     smoothness  (m/s^3, cost) mean absolute jerk, at the resolution of the scene, counting the change
                 from the acceleration the vehicle had when planning started.
   The weights come from AHP pairwise judgments (`judgments`) unless given directly (`weights`).
   The decision matrix is normalised with min-max by default (`normalisation`; the lecture's three
   are available). With vector normalisation the free-road plans stayed below the limit: holding
   the speed is ideal on comfort and smoothness, and the distances travelled differ by little
   compared with their size, which the norm shrinks; min-max gives every criterion the same 0-1 range
   over the candidates (chosen on synthetic closed-loop cases, see docs/planeador_ciclo_fechado.md).
   The candidate with the largest closeness to the ideal is executed (the first generated, if tied).
4. No candidate left: the same emergency stop as SpeedPlanner, with `feasible=False`.

How it differs from the A* search: A* minimises a weighted sum of costs over every reachable
sequence of actions; TOPSIS only chooses among the generated two-phase candidates, and its scores
are relative to the other candidates of the same problem (normalisation, ideal and anti-ideal). In the returned MotionPlan, `cost` is 1 minus the TOPSIS closeness of the chosen
candidate and `expanded` is the number of candidates generated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from src.decision.multicriteria import NORMALISATIONS, ahp_weights, topsis
from src.planning.geometry import ReferencePath
from src.planning.speed_planner import (
    LateralCorridor,
    MotionPlan,
    PlannerConfig,
    PredictedObstacles,
    SearchSpace,
    SpeedPlanner,
    StopConstraint,
)

CRITERIA = ("safety", "progress", "comfort", "smoothness")
# How progress is measured: distance travelled (benefit) or speed shortfall, the A* progress cost (cost).
PROGRESS = ("distance", "shortfall")
# AHP judgments, rows and columns in the order of CRITERIA: safety is 3 times as important as progress
# and 5 times as important as comfort or smoothness; progress is twice as important as either; comfort
# and smoothness are equally important. Fixed before any result was seen.
DEFAULT_JUDGMENTS = (
    (1.0, 3.0, 5.0, 5.0),
    (1 / 3, 1.0, 2.0, 2.0),
    (1 / 5, 1 / 2, 1.0, 1.0),
    (1 / 5, 1 / 2, 1.0, 1.0),
)


@dataclass
class TopsisPlannerConfig:
    judgments: Tuple[Tuple[float, ...], ...] = DEFAULT_JUDGMENTS  # AHP pairwise comparisons of CRITERIA
    weights: Optional[Tuple[float, ...]] = None  # weights of CRITERIA used instead of the AHP ones (None: from the judgments)
    switch_every: int = 1  # decision steps between the instants at which a candidate may switch acceleration
    clearance_cap: float = 22.4  # metres: stopping distance from 13.4 m/s (the default limit) braking at 4 m/s^2 (the strongest action)
    normalisation: str = "min-max"  # TOPSIS normalisation of the decision matrix, one of NORMALISATIONS (the lecture's three)
    progress: str = "distance"  # progress criterion, one of PROGRESS

    def __post_init__(self):
        if self.normalisation not in NORMALISATIONS:
            raise ValueError(f"normalisation must be one of {NORMALISATIONS}")
        if self.progress not in PROGRESS:
            raise ValueError(f"progress must be one of {PROGRESS}")
        if self.switch_every < 1:
            raise ValueError("switch_every must be at least one decision step")
        if not self.clearance_cap > 0:
            raise ValueError("clearance_cap must be positive")
        if self.weights is not None and len(self.weights) != len(CRITERIA):
            raise ValueError(f"one weight per criterion: {CRITERIA}")


@dataclass
class TopsisDecision:
    """Every candidate of one planning problem and how TOPSIS ranked the feasible ones."""

    space: SearchSpace
    stations: np.ndarray  # (C, K + 1) distance along the path of each candidate
    speeds: np.ndarray  # (C, K + 1)
    feasible: np.ndarray  # (C,) bool: the candidate meets every hard constraint
    matrix: np.ndarray  # (F, len(CRITERIA)) decision matrix of the feasible candidates
    closeness: np.ndarray  # (F,) TOPSIS relative closeness to the ideal
    chosen: int  # row of `matrix` that is executed (-1: no feasible candidate)


class TopsisPlanner(SpeedPlanner):
    """Same interface and same hard constraints as SpeedPlanner; the plan is chosen with TOPSIS."""

    def __init__(self, config: Optional[PlannerConfig] = None, topsis: Optional[TopsisPlannerConfig] = None):
        super().__init__(config)
        if self.config.max_lateral_offset > 0:
            raise ValueError("the TOPSIS planner plans the speed only: max_lateral_offset must be 0")
        self.topsis = topsis or TopsisPlannerConfig()
        self.ahp = ahp_weights(self.topsis.judgments)
        if len(self.ahp.weights) != len(CRITERIA):
            raise ValueError(f"the AHP judgments must compare the {len(CRITERIA)} criteria {CRITERIA}")
        if self.topsis.weights is None and not self.ahp.consistent:
            raise ValueError(f"the AHP judgments are inconsistent (consistency ratio {self.ahp.consistency_ratio:.3f})")
        self.weights = np.asarray(self.ahp.weights if self.topsis.weights is None else self.topsis.weights, float)
        if not np.isfinite(self.weights).all() or (self.weights < 0).any() or self.weights.sum() <= 0:
            raise ValueError("the weights must be finite, non-negative and not all zero")
        # Larger is better for safety, and for progress measured as distance; smaller is better for a
        # speed shortfall, comfort and smoothness.
        self.benefit = (True, self.topsis.progress == "distance", False, False)

    # ------------------------------------------------------------------ candidates
    def candidates(self, space: SearchSpace, start_speed: float, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """Stations and speeds, at every time step, of every distinct two-phase candidate."""
        accelerations = [float(a) for a in self.config.accelerations]
        layers = space.num_layers
        switches = [k for k in range(1, layers + 1) if k % self.topsis.switch_every == 0 or k == layers]
        tau = (np.arange(space.substeps) + 1) * dt
        # State after each sequence of actions already advanced, so shared beginnings are computed once.
        ends = {(): (space.start_station, float(start_speed))}
        pieces = {}
        trajectories, seen = [], set()
        for first in accelerations:
            for switch in switches:
                for second in accelerations if switch < layers else [first]:
                    actions = tuple(first if layer < switch else second for layer in range(layers))
                    for layer in range(1, layers + 1):
                        if actions[:layer] in ends:
                            continue
                        station, speed = ends[actions[: layer - 1]]
                        travelled, speeds = self._advance(speed, actions[layer - 1], tau, space.speed_cap)
                        pieces[actions[:layer]] = (station + travelled, speeds)
                        ends[actions[:layer]] = (station + travelled[-1], speeds[-1])
                    stations = np.concatenate([[space.start_station]] + [pieces[actions[:layer]][0] for layer in range(1, layers + 1)])
                    speeds = np.concatenate([[float(start_speed)]] + [pieces[actions[:layer]][1] for layer in range(1, layers + 1)])
                    key = stations.tobytes() + speeds.tobytes()
                    if key not in seen:
                        seen.add(key)
                        trajectories.append((stations, speeds))
        return np.array([t[0] for t in trajectories]), np.array([t[1] for t in trajectories])

    def meets_hard_constraints(self, space: SearchSpace, stations: np.ndarray, speeds: np.ndarray) -> np.ndarray:
        """ok[c]: trajectory c (rows of `stations` and `speeds`, one column per time step) meets the hard constraints of SpeedPlanner."""
        steps = np.arange(1, space.num_steps + 1)
        cells = space.cells_of(stations[:, 1:])
        lanes = np.full((1, space.num_steps), space.start_lane)
        ok = ~self._hits_blocked_cell(space, steps, cells, lanes)[:, 0]
        ok &= ~self._crosses_red_line(space, stations[:, 0], stations[:, 1:], steps)
        ok &= self._can_stop_in_time(space, stations[:, -1], speeds[:, -1], cells[:, -1], np.array([space.start_lane]))[:, 0]
        return ok

    # ------------------------------------------------------------------ criteria
    def criteria(self, space: SearchSpace, stations: np.ndarray, speeds: np.ndarray, dt: float, start_acceleration: float) -> np.ndarray:
        """Decision matrix: one row per trajectory, one column per criterion of CRITERIA."""
        blocked = space.blocked[1:, :, space.start_lane]  # (K, J): planned time steps only
        index = np.arange(blocked.shape[1])
        far = np.iinfo(np.int64).max // 4
        before = np.maximum.accumulate(np.where(blocked, index, -far), axis=1)  # nearest blocked station at or behind
        after = np.minimum.accumulate(np.where(blocked, index, far)[:, ::-1], axis=1)[:, ::-1]  # ...at or ahead
        gap = np.minimum(index - before, after - index) * space.station_resolution  # (K, J) metres to the nearest blocked cell
        cells = space.cells_of(stations[:, 1:])  # (C, K)
        clearance = np.minimum(gap[np.arange(space.num_steps)[None, :], cells].min(axis=1), self.topsis.clearance_cap)

        if self.topsis.progress == "distance":
            progress = stations[:, -1] - stations[:, 0]
        else:
            # The A* progress cost, step by step: max(desired speed where the step ends - average speed, 0) * step.
            ends = stations[:, :: space.substeps]  # (C, layers + 1) stations at the decision steps
            average = np.diff(ends, axis=1) / space.step
            progress = (np.maximum(space.desired[space.cells_of(ends[:, 1:])] - average, 0.0) * space.step).sum(axis=1)
        acceleration = np.diff(speeds, axis=1) / dt
        comfort = np.abs(acceleration).mean(axis=1)
        jerk = np.abs(np.diff(np.column_stack([np.full(len(speeds), float(start_acceleration)), acceleration]), axis=1)) / dt
        return np.column_stack([clearance, progress, comfort, jerk.mean(axis=1)])

    # ------------------------------------------------------------------ choice
    def decide(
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
    ) -> TopsisDecision:
        """All the candidates of one problem, which ones are feasible, and which one TOPSIS chooses (arguments as in `plan`)."""
        space = self._search_space(path, start_station, start_speed, ego_size, obstacles, dt, speed_limit, stops, start_offset, corridor)
        stations, speeds = self.candidates(space, start_speed, dt)
        feasible = self.meets_hard_constraints(space, stations, speeds)
        if not feasible.any():
            return TopsisDecision(space, stations, speeds, feasible, np.zeros((0, len(CRITERIA))), np.zeros(0), -1)
        matrix = self.criteria(space, stations[feasible], speeds[feasible], dt, start_acceleration)
        ranked = topsis(matrix, self.weights, self.benefit, self.topsis.normalisation)
        return TopsisDecision(space, stations, speeds, feasible, matrix, ranked.closeness, int(np.argmin(ranked.ranking)))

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
        """Same arguments and result as SpeedPlanner.plan."""
        decision = self.decide(path, start_station, start_speed, ego_size, obstacles, dt, speed_limit, stops,
                               start_acceleration, start_offset, corridor)
        space = decision.space
        offset = float(space.offsets[space.start_lane])
        if decision.chosen < 0:
            return self._emergency_stop(start_station, start_speed, offset, space.num_steps, dt, len(decision.stations),
                                        space.ignored, space.followers)
        stations = decision.stations[decision.feasible][decision.chosen]
        speeds = decision.speeds[decision.feasible][decision.chosen]
        return MotionPlan(
            dt, stations, speeds, np.full(len(stations), offset), np.diff(speeds) / dt,
            cost=float(1.0 - decision.closeness[decision.chosen]), feasible=True, expanded=len(decision.stations),
            ignored_obstacles=space.ignored, followers=space.followers,
        )
