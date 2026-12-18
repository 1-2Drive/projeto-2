"""Tests for the speed planner, its geometry, the prediction sources and the closed-loop episode."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.planning.geometry import ReferencePath, boxes_overlap
from src.planning.locations import assert_disjoint, location_groups
from src.planning.predictions import (
    ConstantVelocityPrediction,
    FeatureSettings,
    LearnedPrediction,
    OraclePrediction,
    StaticPrediction,
    scene_features,
)
from src.planning.scene_log import Lane, SceneLog, StopLine
from src.planning.scene_planning import (
    SimulationConfig,
    lateral_corridor,
    episode_start_steps,
    logged_trail,
    replay_logged_driver,
    right_turn_after,
    run_episode,
)
from src.planning.speed_planner import (
    LateralCorridor,
    PlannerConfig,
    PredictedObstacles,
    SpeedPlanner,
    StopConstraint,
)

CAR = np.array([4.8, 2.0])
DT = 0.1
ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "data" / "processed" / "planning_scenes.pkl"
SAMPLES = ROOT / "data" / "processed" / "planning_samples.csv"


def run_script(name, *args, timeout=600):
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}"}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], cwd=ROOT, env=env,
                          capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)


def straight_path(length=200.0):
    return ReferencePath(np.array([[0.0, 0.0], [length, 0.0]]))


def obstacle_at(x, y, num_steps, speed=0.0, heading=0.0, size=CAR):
    times = np.arange(num_steps + 1) * DT
    positions = np.stack([x + speed * np.cos(heading) * times, y + speed * np.sin(heading) * times], -1)[None]
    return PredictedObstacles(positions, np.full((1, num_steps + 1), heading), size[None], np.ones((1, num_steps + 1), bool))


# ----------------------------------------------------------------------------- geometry
def test_boxes_overlap_cases():
    assert boxes_overlap([0, 0], 0.0, CAR, [3.0, 0.5], 0.0, CAR)  # nose into tail
    assert not boxes_overlap([0, 0], 0.0, CAR, [0.0, 3.5], 0.0, CAR)  # side by side in the next lane
    assert boxes_overlap([0, 0], 0.0, CAR, [0.0, 3.0], np.pi / 2, CAR)  # crossing car reaches our side
    assert not boxes_overlap([0, 0], 0.0, CAR, [0.0, 3.5], np.pi / 2, CAR)
    assert not boxes_overlap([0, 0], np.pi / 4, CAR, [3.2, -3.2], np.pi / 4, CAR)  # diagonal neighbours


def test_boxes_overlap_broadcasts():
    ego = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    others = np.array([[10.0, 1.0], [50.0, 0.0]])
    hits = boxes_overlap(ego[:, None, :], np.zeros((3, 1)), CAR, others[None], np.zeros((1, 2)), np.tile(CAR, (1, 2, 1)))
    assert hits.shape == (3, 2)
    assert hits.tolist() == [[False, False], [True, False], [False, False]]


def test_reference_path_follows_a_corner_and_continues_straight():
    path = ReferencePath(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]))
    assert path.length == pytest.approx(20.0)
    assert path.position(5.0) == pytest.approx([5.0, 0.0])
    assert path.position(15.0) == pytest.approx([10.0, 5.0])
    assert path.position(25.0) == pytest.approx([10.0, 15.0])  # beyond the end: straight on
    assert path.heading(0.0) == pytest.approx(0.0)
    assert path.heading(20.0) == pytest.approx(np.pi / 2)


def test_reference_path_ignores_repeated_points():
    path = ReferencePath(np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 0.0]]))
    assert len(path.points) == 3 and path.length == pytest.approx(2.0)


# ----------------------------------------------------------------------------- planner
def test_free_road_reaches_the_speed_limit():
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    plan = planner.plan(straight_path(), 0.0, 5.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=10.0)
    assert plan.feasible
    assert plan.speeds.max() <= 10.0 + 1e-6
    assert plan.speeds[-1] == pytest.approx(10.0, abs=0.5)


def test_stops_behind_a_stopped_vehicle():
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    plan = planner.plan(straight_path(), 0.0, 8.0, CAR, obstacle_at(30.0, 0.0, steps), DT, speed_limit=10.0)
    assert plan.feasible
    front = plan.stations + CAR[0] / 2
    tail = 30.0 - CAR[0] / 2
    assert front.max() < tail  # never reaches the tail of the other vehicle
    # ...and it ends slow enough to stop before it with the strongest braking action
    stopping = plan.speeds[-1] ** 2 / (2 * -min(planner.config.accelerations))
    assert front[-1] + stopping < tail
    assert plan.speeds[-1] < 8.0


def test_vehicle_in_the_next_lane_does_not_block():
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    plan = planner.plan(straight_path(), 0.0, 8.0, CAR, obstacle_at(20.0, 3.5, steps), DT, speed_limit=10.0)
    assert plan.feasible and plan.stations[-1] > 35.0


def test_plan_never_overlaps_the_predicted_obstacles():
    rng = np.random.default_rng(0)
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    path = straight_path()
    for _ in range(20):
        obstacles = obstacle_at(rng.uniform(15, 60), rng.uniform(-1, 1), steps, speed=rng.uniform(0, 6))
        plan = planner.plan(path, 0.0, rng.uniform(0, 12), CAR, obstacles, DT, speed_limit=12.0)
        if not plan.feasible:
            continue
        hit = boxes_overlap(path.position(plan.stations), path.heading(plan.stations), CAR, obstacles.positions[0], obstacles.headings[0], CAR)
        assert not hit.any()


@pytest.mark.slow
def test_astar_and_uniform_cost_search_agree():
    """With an admissible heuristic A* must find a plan as cheap as uniform-cost search, expanding fewer states."""
    rng = np.random.default_rng(1)
    astar, uniform = SpeedPlanner(PlannerConfig(search="astar")), SpeedPlanner(PlannerConfig(search="uniform"))
    steps = int(astar.config.horizon / DT)
    expanded = [0, 0]
    for _ in range(15):
        obstacles = obstacle_at(rng.uniform(15, 70), rng.uniform(-1, 1), steps, speed=rng.uniform(0, 8))
        args = (straight_path(), 0.0, float(rng.uniform(0, 12)), CAR, obstacles, DT)
        a, u = astar.plan(*args, speed_limit=12.0), uniform.plan(*args, speed_limit=12.0)
        assert a.feasible == u.feasible
        if a.feasible:
            assert a.cost == pytest.approx(u.cost, rel=1e-9)
        expanded[0] += a.expanded
        expanded[1] += u.expanded
    assert expanded[0] <= expanded[1]


def test_red_light_is_not_crossed_and_green_is():
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    empty = PredictedObstacles.empty(steps)
    red = planner.plan(straight_path(), 0.0, 8.0, CAR, empty, DT, speed_limit=10.0, stops=[StopConstraint(25.0, np.ones(steps + 1, bool))])
    assert red.feasible and (red.stations + CAR[0] / 2).max() <= 25.0
    green = planner.plan(straight_path(), 0.0, 8.0, CAR, empty, DT, speed_limit=10.0, stops=[StopConstraint(25.0, np.zeros(steps + 1, bool))])
    assert green.stations[-1] > 30.0


@pytest.mark.parametrize("gap", [0.24, 0.10, 0.01, 0.0])
def test_stopped_just_before_a_red_line_the_vehicle_stays_behind_it(gap):
    """A plan may stop with the front bumper anywhere up to the line, and the next plan starts from there."""
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    line = 50.0
    start = line - CAR[0] / 2 - gap  # stopped with the front bumper `gap` metres before the line
    red = [StopConstraint(line, np.ones(steps + 1, bool))]
    plan = planner.plan(straight_path(), start, 0.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=13.4, stops=red)
    assert plan.feasible  # waiting at the line is an ordinary plan, not an emergency stop
    assert (plan.stations + CAR[0] / 2).max() <= line


def test_lateral_planner_stopped_just_before_a_red_line_stays_behind_it():
    planner = SpeedPlanner(PlannerConfig(max_lateral_offset=1.5))
    steps = int(planner.config.horizon / DT)
    line = 50.0
    start = line - CAR[0] / 2 - 0.10
    red = [StopConstraint(line, np.ones(steps + 1, bool))]
    plan = planner.plan(straight_path(), start, 0.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=13.4, stops=red)
    assert plan.feasible
    assert (plan.stations + CAR[0] / 2).max() <= line


def test_red_line_already_behind_the_front_bumper_does_not_block():
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    line = 50.0
    start = line - CAR[0] / 2 + 0.10  # the front bumper is already 0.10 m past the line
    red = [StopConstraint(line, np.ones(steps + 1, bool))]
    plan = planner.plan(straight_path(), start, 0.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=13.4, stops=red)
    assert plan.feasible and plan.stations[-1] > start + 10.0  # nothing holds it back: it drives on


def test_stopped_just_before_a_green_line_the_vehicle_goes():
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    line = 50.0
    start = line - CAR[0] / 2 - 0.10
    green = [StopConstraint(line, np.zeros(steps + 1, bool))]
    plan = planner.plan(straight_path(), start, 0.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=13.4, stops=green)
    assert plan.feasible and plan.stations[-1] > start + 10.0


def test_stopped_at_a_line_that_turns_green_the_vehicle_waits_and_then_goes():
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    line = 50.0
    start = line - CAR[0] / 2 - 0.10
    red = np.arange(steps + 1) < 20  # the signal says stop during the first 2 s and go from then on
    plan = planner.plan(straight_path(), start, 0.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=13.4, stops=[StopConstraint(line, red)])
    front = plan.stations + CAR[0] / 2
    assert plan.feasible
    assert front[red].max() <= line  # behind the line at every step that says stop
    assert front[-1] > line  # and past it once it says go


def test_green_crossing_remains_valid_when_signal_later_turns_red():
    planner = SpeedPlanner()
    _, steps = planner.config.time_grid(DT)
    line = 5.0
    red = np.arange(steps + 1) >= 5
    plan = planner.plan(straight_path(), 0.0, 10.0, CAR, PredictedObstacles.empty(steps), DT,
                        stops=[StopConstraint(line, red)])
    assert plan.feasible
    first_crossing = np.flatnonzero(plan.stations + CAR[0] / 2 > line)[0]
    assert not red[first_crossing]
    assert red[-1]


def test_horizon_must_fit_the_decision_grid():
    planner = SpeedPlanner(PlannerConfig(horizon=4.9))
    with pytest.raises(ValueError, match="whole number of decision steps"):
        planner.config.time_grid(DT)


def test_plan_ends_slow_enough_to_stop_before_a_red_line():
    """The plan does not reach the line, but holding its speed the vehicle could no longer stop before it."""
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    line = 23.0  # holding 4 m/s for the 5 s of the plan would leave the front bumper 0.6 m before it
    red = [StopConstraint(line, np.ones(steps + 1, bool))]
    plan = planner.plan(straight_path(), 0.0, 4.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=4.0, stops=red)
    assert plan.feasible
    stopping = plan.speeds[-1] ** 2 / (2 * -min(planner.config.accelerations))
    assert plan.stations[-1] + CAR[0] / 2 + stopping <= line


def test_stop_signal_shorter_than_the_horizon_is_refused():
    """Like a prediction that ends before the horizon: the planner does not guess the missing steps."""
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    short = [StopConstraint(50.0, np.ones(steps // 2, bool))]
    with pytest.raises(ValueError, match="stop signal"):
        planner.plan(straight_path(), 0.0, 8.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=13.4, stops=short)


def test_unavoidable_situation_returns_the_emergency_stop():
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    plan = planner.plan(straight_path(), 0.0, 15.0, CAR, obstacle_at(8.0, 0.0, steps), DT, speed_limit=15.0)
    assert not plan.feasible
    braking = plan.speeds[:-1] > 1.0
    assert np.allclose(plan.accelerations[braking], -planner.config.emergency_deceleration)
    assert plan.speeds[-1] == 0.0 and plan.accelerations[-1] == 0.0  # once stopped it stays stopped


# ----------------------------------------------------------------------------- scenes
def make_scene(num_steps=120, lead_speed=8.0, lead_brakes_at=None, ego_speed=8.0, red_until=None, stop_line_at=40.0):
    """Ego driving east on a straight road with one vehicle 30 m ahead; optionally the lead brakes to a stop."""
    times = np.arange(num_steps) * DT
    positions = np.zeros((2, num_steps, 2))
    velocities = np.zeros((2, num_steps, 2))
    positions[0, :, 0] = ego_speed * times
    velocities[0, :, 0] = ego_speed
    lead_v = np.full(num_steps, lead_speed)
    if lead_brakes_at is not None:
        lead_v = np.maximum(lead_speed - 4.0 * np.maximum(times - lead_brakes_at, 0.0), 0.0)
    positions[1, :, 0] = 30.0 + np.concatenate([[0.0], np.cumsum(lead_v[:-1] * DT)])
    velocities[1, :, 0] = lead_v
    stop_lines = []
    if red_until is not None:
        stop_lines = [StopLine(1, np.array([stop_line_at, 0.0]), times < red_until)]
    return SceneLog(
        scenario_id="synthetic", dt=DT, track_ids=np.array([10, 20]), object_types=np.array([1, 1]),
        positions=positions, headings=np.zeros((2, num_steps)), velocities=velocities,
        sizes=np.tile(CAR, (2, 1)), valid=np.ones((2, num_steps), bool), ego_index=0,
        lanes=[Lane(1, np.array([[0.0, 0.0], [500.0, 0.0]]), 10.0)], stop_lines=stop_lines,
    )


def test_prediction_sources_shapes_and_values():
    scene = make_scene()
    agents = np.array([1])
    static = StaticPrediction().predict(scene, 10, agents, 50)
    constant = ConstantVelocityPrediction().predict(scene, 10, agents, 50)
    oracle = OraclePrediction().predict(scene, 10, agents, 50)
    assert static.positions.shape == constant.positions.shape == oracle.positions.shape == (1, 51, 2)
    assert static.positions[0, -1, 0] == pytest.approx(scene.positions[1, 10, 0])
    assert constant.positions[0, -1, 0] == pytest.approx(scene.positions[1, 60, 0])
    assert oracle.positions[0, -1, 0] == pytest.approx(scene.positions[1, 60, 0])
    late = OraclePrediction().predict(scene, scene.num_steps - 5, agents, 50)
    assert late.active[0, :5].all() and not late.active[0, 5:].any()  # nothing is known past the end of the log


def test_learned_prediction_interpolates_between_horizons():
    class FakeModel:
        def predict_displacements(self, rows):
            n = len(rows)
            return {"1s": np.tile([10.0, 0.0], (n, 1)), "3s": np.tile([30.0, 6.0], (n, 1)), "5s": np.tile([50.0, 12.0], (n, 1))}

    scene = make_scene()
    prediction = LearnedPrediction(FakeModel()).predict(scene, 10, np.array([1]), 60)
    start = scene.positions[1, 10]
    assert prediction.positions[0, 10] == pytest.approx(start + [10.0, 0.0])
    assert prediction.positions[0, 20] == pytest.approx(start + [20.0, 3.0])  # halfway between 1 s and 3 s
    assert prediction.positions[0, 60] == pytest.approx(start + [60.0, 15.0])  # after 5 s: keeps the last velocity
    too_early = LearnedPrediction(FakeModel()).predict(scene, 5, np.array([1]), 60)  # less than 1 s of history
    assert too_early.positions[0, 10, 0] == pytest.approx(scene.positions[1, 15, 0])  # constant-velocity fallback


def test_episode_with_perfect_prediction_does_not_hit_a_braking_lead():
    scene = make_scene(lead_brakes_at=2.0)
    config = SimulationConfig(duration=8.0)
    starts = episode_start_steps(scene, config, range(10, scene.num_steps, 10))
    assert starts
    result = run_episode(scene, starts[0], OraclePrediction(), SpeedPlanner(), config)
    assert not result.at_fault_collision
    assert result.progress < result.logged_progress  # the log drives through the stopped lead; the planner does not


def test_episode_stops_at_a_red_light():
    scene = make_scene(lead_speed=20.0, red_until=20.0)  # the lead leaves; the light stays red for the whole episode
    result = run_episode(scene, 10, ConstantVelocityPrediction(), SpeedPlanner(), SimulationConfig(duration=8.0))
    assert not result.red_light_crossed
    assert result.progress + CAR[0] / 2 <= 40.0 - scene.positions[0, 10, 0] + 1e-6


def test_waiting_at_a_red_light_never_crosses_it_and_every_plan_is_feasible():
    """
    In closed loop the vehicle stops where its plan ended, a few centimetres or decimetres before the
    line, and plans again from there every second. Moving the line over one cell of the station grid
    in 0.05 m steps, at two approach speeds, makes it stop at many different distances from the line.
    """
    config = SimulationConfig(duration=12.0)
    crossed, emergency_stops, away_from_the_line = [], [], []
    for ego_speed in (4.0, 8.0):
        start_bumper = ego_speed * 10 * DT + CAR[0] / 2  # the episode starts at step 10
        braking_distance = ego_speed**2 / (2 * 3.0)  # at 3 m/s^2: a line this close keeps the approach, and the test, short
        for shift in 0.05 * np.arange(11):
            line = float(start_bumper + braking_distance + 1.0 + shift)
            scene = make_scene(num_steps=198, lead_speed=20.0, ego_speed=ego_speed, red_until=100.0, stop_line_at=line)
            result = run_episode(scene, 10, ConstantVelocityPrediction(), SpeedPlanner(), config)
            case = f"approach at {ego_speed} m/s, line at {line:.2f} m"
            if result.red_light_crossed:
                crossed.append(case)
            if result.infeasible_plans:
                emergency_stops.append(case)
            if not -1e-6 <= line - (start_bumper + result.progress) < 1.0:  # where the front bumper ended
                away_from_the_line.append(case)
    assert crossed == []
    assert emergency_stops == []  # braking for the line and standing at it are ordinary plans
    assert away_from_the_line == []  # the vehicle did drive up to the line and wait there


def test_speed_limit_is_reached_exactly():
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    plan = planner.plan(straight_path(), 0.0, 13.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=13.4)
    assert plan.speeds.max() == pytest.approx(13.4)


def test_follower_does_not_make_the_plan_infeasible():
    """A faster vehicle catching up from behind is not something the planner yields to."""
    planner = SpeedPlanner()
    steps = int(planner.config.horizon / DT)
    plan = planner.plan(straight_path(), 50.0, 8.0, CAR, obstacle_at(30.0, 0.0, steps, speed=18.0), DT, speed_limit=10.0)
    assert plan.feasible and plan.followers == 1


def test_project_finds_points_between_vertices_and_past_the_end():
    path = ReferencePath(np.array([[0.0, 0.0], [20.0, 0.0], [40.0, 0.0]]))
    assert path.project([9.0, 1.0]) == pytest.approx((9.0, 1.0))
    assert path.project([46.0, -2.0]) == pytest.approx((46.0, 2.0))


def test_follower_hit_while_waiting_at_a_red_light_is_not_blamed():
    # The logged vehicle drives on; ours stops at the red light, and the replayed follower runs into it.
    scene = make_scene(lead_speed=20.0, red_until=20.0)
    scene.positions = np.concatenate([scene.positions, scene.positions[:1] - [12.0, 0.0]])
    scene.velocities = np.concatenate([scene.velocities, scene.velocities[:1]])
    scene.headings = np.concatenate([scene.headings, scene.headings[:1]])
    scene.valid = np.concatenate([scene.valid, scene.valid[:1]])
    scene.sizes = np.concatenate([scene.sizes, scene.sizes[:1]])
    scene.track_ids = np.append(scene.track_ids, 30)
    scene.object_types = np.append(scene.object_types, 1)
    result = run_episode(scene, 10, OraclePrediction(), SpeedPlanner(), SimulationConfig(duration=8.0))
    assert not result.red_light_crossed
    assert result.other_collision and not result.at_fault_collision


# ----------------------------------------------------------------------------- lateral movement and strategies
def test_lateral_planner_goes_around_a_stopped_vehicle_and_the_speed_planner_stops():
    steps = int(PlannerConfig().horizon / DT)
    parked = obstacle_at(30.0, -0.8, steps)  # stopped, slightly to the right of our path
    speed_only = SpeedPlanner().plan(straight_path(), 0.0, 8.0, CAR, parked, DT, speed_limit=10.0)
    lateral = SpeedPlanner(PlannerConfig(max_lateral_offset=2.0)).plan(straight_path(), 0.0, 8.0, CAR, parked, DT, speed_limit=10.0)
    assert speed_only.stations[-1] + CAR[0] / 2 < 30.0 - CAR[0] / 2  # can only stop behind it
    assert lateral.feasible and lateral.stations[-1] > 35.0  # passes it
    assert lateral.offsets.max() >= 1.5 and lateral.offsets.min() >= 0.0  # by moving to the left
    path = straight_path()
    hit = boxes_overlap(path.position(lateral.stations, lateral.offsets), path.heading(lateral.stations), CAR, parked.positions[0], parked.headings[0], CAR)
    assert not hit.any()


def test_lateral_planner_stays_on_the_path_when_nothing_is_in_the_way():
    planner = SpeedPlanner(PlannerConfig(max_lateral_offset=2.0))
    steps = int(planner.config.horizon / DT)
    plan = planner.plan(straight_path(), 0.0, 8.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=10.0)
    assert np.allclose(plan.offsets, 0.0)


def test_corridor_keeps_the_vehicle_on_the_road():
    planner = SpeedPlanner(PlannerConfig(max_lateral_offset=2.0))
    steps = int(planner.config.horizon / DT)
    parked = obstacle_at(30.0, -0.8, steps)
    # The road ends 0.5 m to our left: going around is not possible, so the planner stops behind the vehicle.
    narrow = LateralCorridor(np.array([0.0, 300.0]), np.array([0.5, 0.5]), np.array([-0.5, -0.5]))
    plan = planner.plan(straight_path(), 0.0, 8.0, CAR, parked, DT, speed_limit=10.0, corridor=narrow)
    assert plan.feasible and plan.offsets.max() <= 0.5
    assert plan.stations[-1] + CAR[0] / 2 < 30.0 - CAR[0] / 2


def test_corridor_is_measured_from_the_road_edges():
    scene = make_scene()
    scene.road_edges = [np.array([[-10.0, 3.0], [300.0, 3.0]]), np.array([[-10.0, -1.6], [300.0, -1.6]])]
    scene.road_edges = [np.column_stack([np.linspace(e[0, 0], e[1, 0], 400), np.full(400, e[0, 1])]) for e in scene.road_edges]
    path = straight_path()
    corridor = lateral_corridor(scene, path, CAR[1], 2.0, SimulationConfig())
    assert corridor.left[10] == pytest.approx(3.0 - CAR[1] / 2 - SimulationConfig().road_edge_margin)
    assert corridor.right[10] == pytest.approx(-(1.6 - CAR[1] / 2 - SimulationConfig().road_edge_margin))


@pytest.mark.slow
def test_search_strategies_compare_as_expected():
    """A* and uniform-cost search find the same cost; greedy is never cheaper and expands fewer states."""
    rng = np.random.default_rng(3)
    planners = {name: SpeedPlanner(PlannerConfig(search=name, max_lateral_offset=1.0)) for name in ("astar", "uniform", "greedy")}
    steps = int(PlannerConfig().horizon / DT)
    expanded = {name: 0 for name in planners}
    for _ in range(8):
        obstacles = obstacle_at(rng.uniform(15, 60), rng.uniform(-1, 1), steps, speed=rng.uniform(0, 6))
        args = (straight_path(), 0.0, float(rng.uniform(2, 12)), CAR, obstacles, DT)
        plans = {name: planner.plan(*args, speed_limit=12.0) for name, planner in planners.items()}
        if not plans["astar"].feasible:
            continue
        assert plans["astar"].cost == pytest.approx(plans["uniform"].cost, rel=1e-9)
        if plans["greedy"].feasible:
            assert plans["greedy"].cost >= plans["astar"].cost - 1e-9
        for name in planners:
            expanded[name] += plans[name].expanded
    assert expanded["greedy"] <= expanded["astar"] <= expanded["uniform"]


def test_breadth_and_depth_first_search_find_valid_plans():
    """bfs and dfs ignore the costs: their plans are valid but never cheaper than A*'s; bfs expands the most."""
    rng = np.random.default_rng(4)
    planners = {name: SpeedPlanner(PlannerConfig(search=name)) for name in ("astar", "bfs", "dfs")}
    steps = int(PlannerConfig().horizon / DT)
    path = straight_path()
    expanded = {name: 0 for name in planners}
    for _ in range(8):
        obstacles = obstacle_at(rng.uniform(15, 60), rng.uniform(-1, 1), steps, speed=rng.uniform(0, 6))
        args = (path, 0.0, float(rng.uniform(2, 12)), CAR, obstacles, DT)
        plans = {name: planner.plan(*args, speed_limit=12.0) for name, planner in planners.items()}
        if not plans["astar"].feasible:
            continue
        for name in ("bfs", "dfs"):
            plan = plans[name]
            if not plan.feasible:
                continue  # bfs may run out of its expansion budget
            assert plan.cost >= plans["astar"].cost - 1e-9
            hit = boxes_overlap(path.position(plan.stations), path.heading(plan.stations), CAR,
                                obstacles.positions[0], obstacles.headings[0], CAR)
            assert not hit.any()
            assert plan.speeds.max() <= 12.0 + 1e-6
        for name in planners:
            expanded[name] += plans[name].expanded
    assert expanded["astar"] <= expanded["bfs"]
    assert expanded["dfs"] <= expanded["bfs"]


def test_depth_first_search_reaches_the_horizon_quickly_on_a_free_road():
    """With nothing in the way no state is a dead end: dfs goes straight down, one state per decision step."""
    planner = SpeedPlanner(PlannerConfig(search="dfs"))
    steps = int(planner.config.horizon / DT)
    plan = planner.plan(straight_path(), 0.0, 5.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=10.0)
    assert plan.feasible
    assert plan.expanded == round(planner.config.horizon / planner.config.step)


def test_unknown_search_strategy_is_refused():
    with pytest.raises(ValueError):
        PlannerConfig(search="random")


# ----------------------------------------------------------------------------- weighted A*, IDA*, depth-first branch and bound
def search_problems(seed, count, horizon):
    """Random straight-road problems with one vehicle ahead, some of them with no plan at all: (args, kwargs) of `plan`."""
    rng = np.random.default_rng(seed)
    steps = round(horizon / DT)
    problems = []
    for _ in range(count):
        obstacles = obstacle_at(rng.uniform(6, 45), rng.uniform(-1, 1), steps, speed=rng.uniform(0, 6))
        args = (straight_path(), 0.0, float(rng.uniform(0, 14)), CAR, obstacles, DT)
        problems.append((args, {"speed_limit": 12.0, "start_acceleration": float(rng.choice([-1.0, 0.0, 1.0]))}))
    return problems


def plans_of(config, problems):
    planner = SpeedPlanner(config)
    return [planner.plan(*args, **kwargs) for args, kwargs in problems]


def test_weighted_astar_with_weight_one_returns_the_astar_plan():
    problems = search_problems(seed=10, count=8, horizon=3.0)
    astar = plans_of(PlannerConfig(search="astar", horizon=3.0), problems)
    weighted = plans_of(PlannerConfig(search="weighted_astar", search_weight=1.0, horizon=3.0), problems)
    for a, w in zip(astar, weighted):
        assert (a.feasible, a.cost, a.expanded) == (w.feasible, w.cost, w.expanded)
        assert np.array_equal(a.stations, w.stations) and np.array_equal(a.speeds, w.speeds)


@pytest.mark.parametrize("weight", [1.5, 2.0])
def test_weighted_astar_costs_at_most_the_weight_times_the_optimum(weight):
    problems = search_problems(seed=11, count=30, horizon=3.0)
    astar = plans_of(PlannerConfig(search="astar", horizon=3.0), problems)
    weighted = plans_of(PlannerConfig(search="weighted_astar", search_weight=weight, horizon=3.0), problems)
    solved = [(a, w) for a, w in zip(astar, weighted) if a.feasible]
    assert len(solved) >= 20
    for a, w in solved:
        assert w.feasible
        assert w.cost <= weight * a.cost + 1e-9


@pytest.mark.parametrize("weight", [1.5, 2.0])
def test_weighted_astar_expands_fewer_states_than_astar(weight):
    problems = search_problems(seed=11, count=30, horizon=3.0)
    astar = plans_of(PlannerConfig(search="astar", horizon=3.0), problems)
    weighted = plans_of(PlannerConfig(search="weighted_astar", search_weight=weight, horizon=3.0), problems)
    # strictly fewer, and some plans dearer than A*'s: a weighted A* that ignored its weight would fail here
    assert np.median([w.expanded for w in weighted]) < np.median([a.expanded for a in astar])
    assert any(w.cost > a.cost + 1e-9 for a, w in zip(astar, weighted) if a.feasible)


@pytest.mark.parametrize("settings", [
    {"search": "weighted_astar", "search_weight": 0.9},  # below 1 the bound on the cost is lost
    {"search": "weighted_astar", "search_weight": float("nan")},
    {"search": "weighted_astar", "search_weight": float("inf")},
    {"search": "astar", "search_weight": 2.0},  # the weight would be saved with the run but not used
])
def test_search_weight_that_cannot_be_used_is_refused(settings):
    with pytest.raises(ValueError, match="search_weight"):
        PlannerConfig(**settings)


def test_search_weight_is_a_command_line_option_of_the_closed_loop_evaluation():
    done = run_script("evaluate_closed_loop.py", "--help")
    assert done.returncode == 0, done.stderr
    assert "--search-weight" in done.stdout


@pytest.mark.slow  # trains a model and drives three real scenes
@pytest.mark.skipif(not (SCENES.exists() and SAMPLES.exists()), reason="needs data/processed/planning_scenes.pkl and planning_samples.csv (Waymo data, not in the repository)")
def test_search_weight_and_strategy_are_saved_with_the_run(tmp_path):
    """The .json of a run keeps the whole PlannerConfig, so the strategy and its weight are in it."""
    out = tmp_path / "weighted.csv"
    done = run_script("evaluate_closed_loop.py", "--search", "weighted_astar", "--search-weight", 1.5, "--max-scenes", 3,
                      "--splits", 2, "--bootstrap", 20, "--out", out)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    record = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["planeador"]["search"] == "weighted_astar"
    assert record["planeador"]["search_weight"] == 1.5



def assert_same_cost_and_feasibility_as_astar(search, problems, horizon):
    astar = plans_of(PlannerConfig(search="astar", horizon=horizon), problems)
    other = plans_of(PlannerConfig(search=search, horizon=horizon), problems)
    assert any(a.feasible for a in astar) and not all(a.feasible for a in astar)  # both kinds of problem are in the set
    for i, (a, o) in enumerate(zip(astar, other)):
        assert not o.limit_reached, i  # a budget stop would pass for "no plan, like A*"
        assert o.feasible == a.feasible, i
        if a.feasible:
            assert o.cost == pytest.approx(a.cost, rel=1e-9, abs=1e-9), i


@pytest.mark.parametrize("search", ["idastar", "dfbnb"])
def test_depth_first_optimal_searches_find_the_astar_cost(search):
    assert_same_cost_and_feasibility_as_astar(search, search_problems(seed=12, count=8, horizon=2.0), horizon=2.0)


@pytest.mark.slow
@pytest.mark.parametrize("search", ["idastar", "dfbnb"])
def test_depth_first_optimal_searches_find_the_astar_cost_on_thirty_problems(search):
    assert_same_cost_and_feasibility_as_astar(search, search_problems(seed=13, count=30, horizon=2.0), horizon=2.0)


# A problem where A* keeps, for a merged state (0.5 m, 0.25 m/s), a path that is not the one that
# continues best: (x, y, speed of the vehicle, speed of the ego, acceleration of the ego), 3 s horizon.
MERGED_STATE_PROBLEM = (23.55, -0.64, 5.45, 7.95, -1.0)


def test_tree_searches_can_be_cheaper_than_astar_because_astar_merges_close_states():
    """A* is optimal on the graph of merged states, not over every sequence of actions; dfbnb searches the latter."""
    x, y, obstacle_speed, ego_speed, ego_acceleration = MERGED_STATE_PROBLEM
    problem = (straight_path(), 0.0, ego_speed, CAR, obstacle_at(x, y, 30, speed=obstacle_speed), DT)
    plans = {name: SpeedPlanner(PlannerConfig(search=name, horizon=3.0)).plan(*problem, speed_limit=12.0, start_acceleration=ego_acceleration)
             for name in ("astar", "uniform", "dfbnb")}
    assert plans["astar"].cost == pytest.approx(plans["uniform"].cost, rel=1e-9)
    assert plans["dfbnb"].cost < plans["astar"].cost - 0.01
    assert plans["dfbnb"].cost == pytest.approx(lateral_plan_cost_from_its_steps(plans["dfbnb"], PlannerConfig(horizon=3.0), 12.0, ego_acceleration), abs=1e-6)


@pytest.mark.slow
def test_ida_star_and_branch_and_bound_agree_and_never_cost_more_than_astar():
    """Whatever the horizon: both find the cheapest sequence of actions, which costs at most what A* finds."""
    x, y, obstacle_speed, ego_speed, ego_acceleration = MERGED_STATE_PROBLEM
    merged = ((straight_path(), 0.0, ego_speed, CAR, obstacle_at(x, y, 30, speed=obstacle_speed), DT),
              {"speed_limit": 12.0, "start_acceleration": ego_acceleration})
    cases = [(3.0, merged)] + [(2.0, problem) for problem in search_problems(seed=14, count=10, horizon=2.0)]
    plans = {name: [SpeedPlanner(PlannerConfig(search=name, horizon=horizon, max_expansions=100_000)).plan(*args, **kwargs)
                    for horizon, (args, kwargs) in cases] for name in ("astar", "idastar", "dfbnb")}
    for i, (a, ida, bnb) in enumerate(zip(plans["astar"], plans["idastar"], plans["dfbnb"])):
        assert not ida.limit_reached and not bnb.limit_reached, i
        assert a.feasible == ida.feasible == bnb.feasible, i
        if a.feasible:
            assert ida.cost == pytest.approx(bnb.cost, rel=1e-9), i
            assert ida.cost <= a.cost + 1e-9, i


@pytest.mark.parametrize("search", ["idastar", "dfbnb"])
def test_depth_first_optimal_searches_report_no_plan_when_there_is_none(search):
    steps = round(PlannerConfig().horizon / DT)
    plan = SpeedPlanner(PlannerConfig(search=search)).plan(straight_path(), 0.0, 15.0, CAR, obstacle_at(8.0, 0.0, steps), DT, speed_limit=15.0)
    assert not plan.feasible and not plan.limit_reached


def test_ida_star_stops_at_the_expansion_limit():
    budget = 300
    steps = round(PlannerConfig().horizon / DT)
    planner = SpeedPlanner(PlannerConfig(search="idastar", max_expansions=budget))
    plan = planner.plan(straight_path(), 0.0, 9.0, CAR, obstacle_at(40.0, 0.3, steps, speed=3.0), DT, speed_limit=12.0)
    assert plan.limit_reached and not plan.feasible
    assert plan.expanded == budget


def test_ida_star_keeps_one_path_in_memory_and_astar_every_state_reached():
    planner = {name: SpeedPlanner(PlannerConfig(search=name, horizon=2.0)) for name in ("astar", "idastar")}
    steps = round(2.0 / DT)
    plans = {name: p.plan(straight_path(), 0.0, 9.0, CAR, obstacle_at(25.0, 0.3, steps, speed=3.0), DT, speed_limit=12.0)
             for name, p in planner.items()}
    layers = round(2.0 / PlannerConfig().step)
    assert plans["idastar"].feasible
    assert plans["idastar"].stored_states == layers + 1  # the start and one state per decision step
    assert plans["astar"].stored_states > 3 * (layers + 1)
    assert plans["idastar"].expanded > plans["astar"].expanded  # it pays for the memory with repeated expansions


def test_branch_and_bound_prunes_plans_that_only_tie_with_the_best_one():
    """
    At the speed limit holding, +1 and +2 m/s^2 all keep the limit and cost nothing: every plan made of them
    ties with the first one found. Once a plan of cost 0 is known, nothing can be cheaper, so the search
    goes straight down, one state per decision step.
    """
    planner = SpeedPlanner(PlannerConfig(search="dfbnb"))
    steps = round(planner.config.horizon / DT)
    plan = planner.plan(straight_path(), 0.0, 10.0, CAR, PredictedObstacles.empty(steps), DT, speed_limit=10.0)
    assert plan.feasible and plan.cost == 0.0
    assert plan.expanded == round(planner.config.horizon / planner.config.step)


def test_branch_and_bound_out_of_budget_returns_the_best_plan_found_so_far():
    steps = round(PlannerConfig().horizon / DT)
    problem = (straight_path(), 0.0, 9.0, CAR, obstacle_at(40.0, 0.3, steps, speed=3.0), DT)
    cfg = PlannerConfig(search="dfbnb", max_expansions=1000)  # the first plan is found after a few hundred
    plan = SpeedPlanner(cfg).plan(*problem, speed_limit=12.0)
    optimum = SpeedPlanner().plan(*problem, speed_limit=12.0)
    assert plan.limit_reached and plan.feasible  # a complete plan, not yet proved the cheapest
    assert plan.cost >= optimum.cost - 1e-9
    assert plan.cost == pytest.approx(plan_cost_from_its_steps(plan, cfg, 12.0), abs=1e-6)


ALL_STRATEGIES = ["astar", "uniform", "greedy", "bfs", "dfs", "weighted_astar", "idastar", "dfbnb"]


# IDA* repeats its expansions in every pass: at 3 s it runs out of its budget on these problems, so it is checked at 2 s.
SHORTER_HORIZON = {"idastar": 2.0}


def strategy_config(search, horizon, **settings):
    """PlannerConfig for one strategy; weighted A* with a weight above 1, so that it does differ from A*."""
    return PlannerConfig(search=search, search_weight=2.0 if search == "weighted_astar" else 1.0,
                         horizon=min(horizon, SHORTER_HORIZON.get(search, horizon)), **settings)


# Straight road with one vehicle ahead: (x, y, speed of the vehicle, speed of the ego). Short horizon
# so that the searches that ignore costs stay fast. On each of these problems the greedy search or
# the breadth-first search used to report a cost different from the cost of the plan it returned.
COST_CHECK_LIMIT = 12.0
COST_CHECK_PROBLEMS = [
    (16.3, -0.75, 4.02, 7.82),
    (45.8, 0.30, 4.13, 5.50),
    (32.6, 0.78, 1.36, 7.61),
    (33.2, -0.60, 0.54, 7.22),
]


def plan_cost_from_its_steps(plan, cfg, limit):
    """Cost of a plan on a straight road with a constant limit, from its own stations and speeds."""
    sub = round(cfg.step / plan.dt)
    total, previous = 0.0, 0.0
    for k in range((len(plan.speeds) - 1) // sub):
        i0, i1 = k * sub, (k + 1) * sub
        acceleration = (plan.speeds[i1] - plan.speeds[i0]) / cfg.step
        average_speed = (plan.stations[i1] - plan.stations[i0]) / cfg.step
        total += (
            cfg.weight_progress * max(limit - average_speed, 0.0)
            + cfg.weight_acceleration * acceleration**2
            + cfg.weight_jerk * ((acceleration - previous) / cfg.step) ** 2
            + cfg.weight_overspeed * max(plan.speeds[i1] - limit, 0.0) ** 2
        ) * cfg.step
        previous = acceleration
    return total


def step_is_an_action_from_where_the_last_one_ended(plan, cfg, k, speed_cap):
    """Whether decision step k is one of the allowed accelerations, applied from the end of step k - 1."""
    sub = round(cfg.step / plan.dt)
    i0 = k * sub
    times = (np.arange(sub) + 1) * plan.dt
    for acceleration in cfg.accelerations:
        travelled, speeds = SpeedPlanner._advance(plan.speeds[i0], acceleration, times, speed_cap)
        if np.allclose(plan.stations[i0 + 1 : i0 + sub + 1], plan.stations[i0] + travelled, atol=1e-6) and np.allclose(
            plan.speeds[i0 + 1 : i0 + sub + 1], speeds, atol=1e-6
        ):
            return True
    return False


@pytest.mark.parametrize("search", ALL_STRATEGIES)
def test_reported_cost_is_the_cost_of_the_plan_returned(search):
    cfg = strategy_config(search, horizon=3.0)
    steps = int(cfg.horizon / DT)
    for x, y, obstacle_speed, ego_speed in COST_CHECK_PROBLEMS:
        obstacles = obstacle_at(x, y, steps, speed=obstacle_speed)
        plan = SpeedPlanner(cfg).plan(straight_path(), 0.0, ego_speed, CAR, obstacles, DT, speed_limit=COST_CHECK_LIMIT)
        assert plan.feasible
        assert plan.cost == pytest.approx(plan_cost_from_its_steps(plan, cfg, COST_CHECK_LIMIT), abs=1e-6), (x, y, obstacle_speed, ego_speed)


# Same check with sideways moves allowed and the ego already accelerating or braking:
# (x, y, speed of the vehicle, speed of the ego, acceleration of the ego).
LATERAL_COST_CHECK_PROBLEMS = [
    (24.1, -0.04, 0.80, 8.14, -1.0),
    (31.5, -0.41, 0.01, 9.81, 1.0),
    (17.5, -0.64, 3.73, 8.27, 1.0),
]


def lateral_plan_cost_from_its_steps(plan, cfg, limit, start_acceleration):
    """Cost of a plan with sideways moves on a straight road, from its own stations, speeds and offsets."""
    sub = round(cfg.step / plan.dt)
    total, previous = 0.0, start_acceleration
    for k in range((len(plan.speeds) - 1) // sub):
        i0, i1 = k * sub, (k + 1) * sub
        acceleration = (plan.speeds[i1] - plan.speeds[i0]) / cfg.step
        average_speed = (plan.stations[i1] - plan.stations[i0]) / cfg.step
        lateral_speed = (plan.offsets[i1] - plan.offsets[i0]) / cfg.step
        mean_offset = (plan.offsets[i0] + plan.offsets[i1]) / 2.0
        total += (
            cfg.weight_progress * max(limit - average_speed, 0.0)
            + cfg.weight_acceleration * acceleration**2
            + cfg.weight_jerk * ((acceleration - previous) / cfg.step) ** 2
            + cfg.weight_overspeed * max(plan.speeds[i1] - limit, 0.0) ** 2
            + cfg.weight_lateral_speed * lateral_speed**2
            + cfg.weight_lateral_offset * mean_offset**2
        ) * cfg.step
        previous = acceleration
    return total


@pytest.mark.parametrize("search", [pytest.param(s, marks=pytest.mark.slow) if s == "idastar" else s for s in ALL_STRATEGIES])
def test_reported_cost_is_the_cost_of_the_plan_returned_with_sideways_moves(search):
    cfg = strategy_config(search, horizon=2.0, max_lateral_offset=1.0)
    steps = int(cfg.horizon / DT)
    for x, y, obstacle_speed, ego_speed, ego_acceleration in LATERAL_COST_CHECK_PROBLEMS:
        obstacles = obstacle_at(x, y, steps, speed=obstacle_speed)
        plan = SpeedPlanner(cfg).plan(
            straight_path(), 0.0, ego_speed, CAR, obstacles, DT, speed_limit=COST_CHECK_LIMIT, start_acceleration=ego_acceleration
        )
        assert plan.feasible
        expected = lateral_plan_cost_from_its_steps(plan, cfg, COST_CHECK_LIMIT, ego_acceleration)
        assert plan.cost == pytest.approx(expected, abs=1e-6), (x, y, obstacle_speed, ego_speed, ego_acceleration)


@pytest.mark.parametrize("search, weight, vehicles, ego_speed, ego_acceleration, limit", [
    ("weighted_astar", 2.0, [(31.59, 0.98, 3.54), (29.63, -0.36, 4.33), (13.78, 0.11, 8.29)], 7.88, -1.0, 12.46),
    ("astar", 1.0, [(36.66, 0.70, 6.83)], 7.37, 1.0, 13.51),
])
def test_reported_cost_is_the_cost_of_the_plan_returned_when_a_state_is_reached_again_more_cheaply(
    search, weight, vehicles, ego_speed, ego_acceleration, limit
):
    """
    The search expands a merged state, then finds a cheaper way to it from a slightly different station
    and speed. The plan must be rebuilt along the path that was really expanded, not along the newer one:
    otherwise it jumps and its cost is not the one reported. Coarse resolutions make such states common.
    """
    obstacles = [obstacle_at(x, y, 30, speed=v) for x, y, v in vehicles]
    obstacles = PredictedObstacles(*(np.concatenate([getattr(o, name) for o in obstacles]) for name in ("positions", "headings", "sizes", "active")))
    cfg = PlannerConfig(search=search, search_weight=weight, horizon=3.0, station_resolution=2.0, speed_resolution=1.0)
    plan = SpeedPlanner(cfg).plan(straight_path(), 0.0, ego_speed, CAR, obstacles, DT, speed_limit=limit, start_acceleration=ego_acceleration)
    assert plan.feasible
    assert plan.cost == pytest.approx(lateral_plan_cost_from_its_steps(plan, cfg, limit, ego_acceleration), abs=1e-6)
    assert all(step_is_an_action_from_where_the_last_one_ended(plan, cfg, k, max(limit, ego_speed)) for k in range(round(cfg.horizon / cfg.step)))


@pytest.mark.parametrize("search", ALL_STRATEGIES)
def test_every_step_of_the_plan_starts_where_the_previous_one_ended(search):
    cfg = strategy_config(search, horizon=3.0)
    steps = int(cfg.horizon / DT)
    for x, y, obstacle_speed, ego_speed in COST_CHECK_PROBLEMS:
        obstacles = obstacle_at(x, y, steps, speed=obstacle_speed)
        plan = SpeedPlanner(cfg).plan(straight_path(), 0.0, ego_speed, CAR, obstacles, DT, speed_limit=COST_CHECK_LIMIT)
        speed_cap = max(COST_CHECK_LIMIT, ego_speed)
        broken = [k for k in range(round(cfg.horizon / cfg.step)) if not step_is_an_action_from_where_the_last_one_ended(plan, cfg, k, speed_cap)]
        assert not broken, ((x, y, obstacle_speed, ego_speed), broken)


# ----------------------------------------------------------------------------- evaluation rules
def curve_scene(num_steps=120, radius=10.0, speed=4.0, follower_gap=7.0, red=False, crossing=False):
    """Ego driving round a right-hand bend with a vehicle following it at `follower_gap` metres along the bend."""
    times = np.arange(num_steps) * DT

    def on_bend(distance):
        # Straight east until x = 0, then a right-hand arc of the given radius, then straight south.
        arc = np.clip(distance, 0.0, radius * np.pi / 2)
        angle = arc / radius
        x = np.where(distance < 0, distance, radius * np.sin(angle))
        y = np.where(distance < 0, 0.0, -radius * (1 - np.cos(angle)))
        after = np.maximum(distance - radius * np.pi / 2, 0.0)
        return np.stack([x, y - after], -1), np.where(distance < 0, 0.0, -angle)

    count = 3 if crossing else 2
    positions, headings, velocities = np.zeros((count, num_steps, 2)), np.zeros((count, num_steps)), np.zeros((count, num_steps, 2))
    for i, lag in enumerate((0.0, follower_gap)):
        positions[i], headings[i] = on_bend(-20.0 + speed * times - lag)
        velocities[i] = speed * np.stack([np.cos(headings[i]), np.sin(headings[i])], -1)
    if crossing:  # somebody driving north across the end of the bend
        positions[2] = np.stack([np.full(num_steps, radius), -40.0 + 6.0 * times], -1)
        headings[2], velocities[2, :, 1] = np.pi / 2, 6.0
    stop_lines = [StopLine(1, np.array([-2.0, 0.0]), np.full(num_steps, True))] if red else []
    return SceneLog(
        scenario_id="bend", dt=DT, track_ids=np.arange(count) + 1, object_types=np.ones(count, int),
        positions=positions, headings=headings, velocities=velocities,
        sizes=np.tile(CAR, (count, 1)), valid=np.ones((count, num_steps), bool), ego_index=0,
        lanes=[Lane(1, np.array([[-60.0, 0.0], [0.0, 0.0]]), 10.0)], stop_lines=stop_lines,
    )


def test_logged_trail_gives_each_step_its_station():
    scene = make_scene(ego_speed=8.0)
    path, stations = logged_trail(scene)
    assert stations[0] == 0.0
    assert stations[50] == pytest.approx(8.0 * 5.0, abs=0.1)
    assert path.length == pytest.approx(8.0 * (scene.num_steps - 1) * DT, abs=0.1)


def test_follower_in_a_bend_is_not_an_obstacle_for_the_planner():
    scene = curve_scene()
    path, stations = logged_trail(scene)
    step = int(np.argmin(np.abs(stations - (20.0 + 8.0))))  # the ego is well inside the bend
    follower = ConstantVelocityPrediction().predict(scene, step, np.array([1]), 50)
    plan = SpeedPlanner().plan(path, float(stations[step]), 4.0, CAR, follower, DT, speed_limit=4.0)
    assert plan.followers == 1  # recognised although it points 40 degrees away from us
    assert plan.feasible


def test_logged_driver_replay_reports_no_collision_and_a_legal_right_turn():
    result = replay_logged_driver(curve_scene(red=True, speed=1.5, num_steps=198), 10, SimulationConfig(duration=8.0))
    assert not result["at_fault_collision"]
    assert not result["red_light_crossed"]  # slow at the line, then a right turn: allowed
    fast = replay_logged_driver(curve_scene(red=True, speed=6.0), 10, SimulationConfig(duration=8.0))
    assert fast["red_light_crossed"]  # same turn without slowing down: not allowed


def test_right_turn_is_recognised_only_on_a_bend():
    config = SimulationConfig()
    bend, _ = logged_trail(curve_scene())
    straight, _ = logged_trail(make_scene())
    assert right_turn_after(bend, 15.0, config)
    assert not right_turn_after(straight, 15.0, config)


def test_planner_turns_right_on_red_after_slowing_down():
    scene = curve_scene(red=True, speed=3.0, num_steps=198)
    config = SimulationConfig(duration=12.0)
    result = run_episode(scene, 10, ConstantVelocityPrediction(), SpeedPlanner(), config)
    assert not result.red_light_crossed
    assert result.progress > 20.0  # it did not stay at the line for ever
    straight = make_scene(num_steps=198, red_until=100.0, lead_speed=20.0)
    held = run_episode(straight, 10, ConstantVelocityPrediction(), SpeedPlanner(), config)
    assert held.progress < 40.0 and not held.red_light_crossed  # going straight, red still holds


def test_scene_features_use_only_the_past_and_the_given_ego_pose():
    scene = make_scene(lead_speed=6.0)
    ego = (scene.positions[0, 30], scene.headings[0, 30], scene.velocities[0, 30])
    agents, rows = scene_features(scene, 30, np.array([1]), ego, FeatureSettings())
    assert agents.tolist() == [1]
    assert rows.rel_x.iloc[0] == pytest.approx(scene.positions[1, 30, 0] - scene.positions[0, 30, 0])
    assert rows.past_dx_1s.iloc[0] == pytest.approx(6.0, abs=1e-6)
    assert rows.lead_gap.iloc[0] == 100.0  # nobody ahead of the lead vehicle
    # The scene after step 30 does not matter: cut it and the features stay the same.
    cut = make_scene(lead_speed=6.0, num_steps=31)
    _, rows_cut = scene_features(cut, 30, np.array([1]), ego, FeatureSettings())
    pd.testing.assert_frame_equal(rows, rows_cut)
    # A different ego pose changes the relative features only.
    moved = (ego[0] + np.array([5.0, 0.0]), ego[1], ego[2])
    _, rows_moved = scene_features(scene, 30, np.array([1]), moved, FeatureSettings())
    assert rows_moved.rel_x.iloc[0] == pytest.approx(rows.rel_x.iloc[0] - 5.0)
    assert rows_moved.agent_speed.iloc[0] == rows.agent_speed.iloc[0]
    # Stopped vehicles and vehicles without a full second of history get no model prediction.
    assert not len(scene_features(make_scene(lead_speed=0.0), 30, np.array([1]), ego, FeatureSettings())[0])
    assert not len(scene_features(scene, 5, np.array([1]), ego, FeatureSettings())[0])


def test_location_groups_link_scenes_of_the_same_place_whatever_the_origin():
    rng = np.random.default_rng(0)
    lanes = [np.cumsum(rng.normal(size=(15, 2)), axis=0) for _ in range(8)]

    def scene_with(name, shift, chosen):
        scene = make_scene()
        scene.scenario_id = name
        scene.lanes = [Lane(i, lanes[i] + shift, 10.0) for i in chosen]
        return scene

    here = scene_with("a", np.zeros(2), range(6))
    same_place = scene_with("b", np.array([1000.0, -250.0]), range(1, 7))  # another origin, five lanes in common
    same_place.lanes = [Lane(lane.lane_id, lane.polyline[1:-1], lane.speed_limit) for lane in same_place.lanes]
    elsewhere = scene_with("c", np.zeros(2), [6, 7])
    groups = location_groups([here, same_place, elsewhere])
    assert groups["a"] == groups["b"] != groups["c"]


def test_assert_disjoint_stops_a_leak():
    assert_disjoint(["a", "b"], ["c"])
    with pytest.raises(ValueError, match="Fuga de informação"):
        assert_disjoint(["a", "b"], ["b", "c"])


@pytest.mark.slow
def test_heuristic_never_overestimates():
    """A* is optimal only if its estimate is a lower bound: its plan must cost the same as uniform-cost search."""
    rng = np.random.default_rng(1)
    for _ in range(12):
        speed = float(rng.uniform(0.0, 12.0))
        obstacle = obstacle_at(float(rng.uniform(15.0, 60.0)), float(rng.uniform(-1.0, 1.0)), 50, speed=float(rng.uniform(0.0, 8.0)))
        limit = float(rng.uniform(6.0, 14.0))
        plans = {
            search: SpeedPlanner(PlannerConfig(search=search)).plan(straight_path(), 0.0, speed, CAR, obstacle, DT, speed_limit=limit)
            for search in ("astar", "uniform")
        }
        assert plans["astar"].feasible == plans["uniform"].feasible
        if plans["astar"].feasible:
            assert plans["astar"].cost == pytest.approx(plans["uniform"].cost, rel=1e-9)
            assert plans["astar"].expanded <= plans["uniform"].expanded


# ----------------------------------------------------------------------------- compare_search_strategies.py
def test_search_comparison_refuses_the_final_test_scenes(tmp_path):
    sealed = tmp_path / "test_scenes.pkl"
    sealed.write_bytes(b"not read")  # it exists: the refusal is by name, before anything is loaded
    done = run_script("compare_search_strategies.py", "--scenes", sealed)
    assert done.returncode == 2, done.stdout[-2000:] + done.stderr[-2000:]
    assert "test_scenes.pkl" in done.stderr


@pytest.mark.slow  # runs every strategy, IDA* and branch and bound included, on real problems
@pytest.mark.skipif(not SCENES.exists(), reason="needs data/processed/planning_scenes.pkl (Waymo data, not in the repository)")
def test_search_comparison_reports_every_strategy(tmp_path):
    out = tmp_path / "strategies.csv"
    done = run_script("compare_search_strategies.py", "--max-problems", 3, "--horizon", 2.0, "--search-weights", 1.5, 2.0,
                      "--out", out)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    table = pd.read_csv(out)
    assert list(table["estratégia"]) == ["astar", "custo uniforme (branch and bound)", "greedy", "bfs", "dfs",
                                         "weighted_astar w=1.5", "weighted_astar w=2", "idastar", "dfbnb"]
    for column in ("custo / ótimo (média)", "planos ótimos (%)", "estados expandidos (mediana)", "tempo (ms, mediana)",
                   "estados guardados (mediana)", "limite atingido (%)"):
        assert column in table.columns, column
    astar_row = table.set_index("estratégia").loc["astar"]
    assert astar_row["planos ótimos (%)"] == 100.0
