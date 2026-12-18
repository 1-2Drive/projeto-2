"""
Tests for the TOPSIS planner (src/planning/topsis_planner.py), its options in
scripts/evaluate_closed_loop.py and scripts/compare_planners.py.

The planner generates speed profiles, drops those that break the hard constraints of the A*
speed planner and chooses one of the rest with TOPSIS. The hard constraints must be exactly
those of SpeedPlanner, so several tests compare the two on the same problem.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.planning.geometry import ReferencePath, boxes_overlap
from src.planning.speed_planner import PlannerConfig, PredictedObstacles, SpeedPlanner, StopConstraint
from src.decision.multicriteria import NORMALISATIONS
from src.planning.topsis_planner import CRITERIA, PROGRESS, TopsisPlanner, TopsisPlannerConfig

ROOT = Path(__file__).resolve().parents[1]
CAR = np.array([4.8, 2.0])
DT = 0.1
STEPS = round(PlannerConfig().horizon / DT)
HALF = CAR[0] / 2
ONLY = {name: tuple(1.0 if other == name else 0.0 for other in CRITERIA) for name in CRITERIA}  # all the weight on one criterion
# Every normalisation and progress option: the hard constraints must hold whichever is chosen.
OPTIONS = [pytest.param(TopsisPlannerConfig(normalisation=n, progress=p), id=f"{n}-{p}") for p in PROGRESS for n in NORMALISATIONS]


def straight_path(length=200.0):
    return ReferencePath(np.array([[0.0, 0.0], [length, 0.0]]))


def obstacle_at(x, y, num_steps=STEPS, speed=0.0, heading=0.0, size=CAR):
    times = np.arange(num_steps + 1) * DT
    positions = np.stack([x + speed * np.cos(heading) * times, y + speed * np.sin(heading) * times], -1)[None]
    return PredictedObstacles(positions, np.full((1, num_steps + 1), heading), size[None], np.ones((1, num_steps + 1), bool))


def overlaps(path, plan, obstacles):
    """Whether the plan's box touches any predicted box at any step (real sizes, as the evaluation checks)."""
    ego_xy, ego_heading = path.position(plan.stations), path.heading(plan.stations)
    hit = boxes_overlap(ego_xy[None, :, :], ego_heading[None, :], CAR,
                        obstacles.positions, obstacles.headings, obstacles.sizes[:, None, :])
    return bool((hit & obstacles.active).any())


# ----------------------------------------------------------------------------- 1. speed limit
@pytest.mark.parametrize("start_speed", [0.0, 5.0, 12.0])
def test_free_road_plan_never_exceeds_the_speed_limit(start_speed):
    plan = TopsisPlanner().plan(straight_path(), 0.0, start_speed, CAR, PredictedObstacles.empty(STEPS), DT, speed_limit=12.0)
    assert plan.feasible
    assert plan.speeds.max() <= 12.0 + 1e-9


def test_above_the_limit_the_vehicle_never_accelerates():
    """Like SpeedPlanner: a vehicle already faster than the limit may hold its speed, never go faster."""
    plan = TopsisPlanner().plan(straight_path(), 0.0, 14.0, CAR, PredictedObstacles.empty(STEPS), DT, speed_limit=12.0)
    assert plan.speeds.max() <= 14.0 + 1e-9


def test_with_all_the_weight_on_progress_the_plan_reaches_the_limit_and_holds_it():
    """The candidates can reach the limit, and the speed cap holds them there."""
    planner = TopsisPlanner(topsis=TopsisPlannerConfig(weights=ONLY["progress"]))
    plan = planner.plan(straight_path(), 0.0, 5.0, CAR, PredictedObstacles.empty(STEPS), DT, speed_limit=12.0)
    assert plan.speeds.max() <= 12.0 + 1e-9
    assert plan.speeds[-1] == pytest.approx(12.0)


# Acceptance case 1 (free road reaches the limit) is checked in closed loop, as the vehicle drives:
# test_closed_loop_on_a_free_road_settles_at_the_speed_limit. A single 5 s plan from 5 m/s may end below
# the limit, because TOPSIS spreads the acceleration over the horizon; replanning every second reaches it.


# ----------------------------------------------------------------------------- 1b. closed loop (plan, drive 1 s, plan again)
LONG = 600.0  # metres: 15 s at the limit plus a whole horizon, with room to spare
SECONDS = 15


def drive(planner, start_speed, limit, obstacle=None, seconds=SECONDS):
    """
    Closed loop on a straight road, as run_episode does it: plan, drive the first second of the plan,
    plan again from where the vehicle is, with the acceleration it has. `obstacle(t)` gives the
    predicted obstacles from time t on (perfect prediction: the vehicle is checked against them).
    Returns the stations and speeds every 0.1 s, whether any box overlapped, and the plans with no solution.
    """
    path, station, speed, acceleration = straight_path(LONG), 0.0, float(start_speed), 0.0
    stations, speeds, touched, infeasible = [station], [speed], False, 0
    every = round(1.0 / DT)
    for second in range(seconds):
        obstacles = obstacle(second) if obstacle else PredictedObstacles.empty(STEPS)
        plan = planner.plan(path, station, speed, CAR, obstacles, DT, speed_limit=limit, start_acceleration=acceleration)
        infeasible += not plan.feasible
        driven = plan.stations[: every + 1]  # only the second that is executed is checked
        hit = boxes_overlap(path.position(driven)[None], path.heading(driven)[None], CAR, obstacles.positions[:, : every + 1],
                            obstacles.headings[:, : every + 1], obstacles.sizes[:, None, :])
        touched |= bool((hit & obstacles.active[:, : every + 1]).any())
        station, speed, acceleration = float(plan.stations[every]), float(plan.speeds[every]), float(plan.accelerations[every - 1])
        stations += list(plan.stations[1:every + 1])
        speeds += list(plan.speeds[1:every + 1])
    return np.array(stations), np.array(speeds), touched, infeasible


def stopped_car(x):
    return lambda second: obstacle_at(x, 0.0)


def car_ahead(x, speed):
    return lambda second: obstacle_at(x + speed * second, 0.0, speed=speed)


@pytest.mark.parametrize("start_speed", [0.0, 5.0, 10.0])
def test_closed_loop_on_a_free_road_settles_at_the_speed_limit(start_speed):
    """C1 and C2 of the selection protocol: within 15 s it gets to 12 m/s (less 0.25) and never above it."""
    _, speeds, _, infeasible = drive(TopsisPlanner(), start_speed, 12.0)
    assert infeasible == 0
    assert speeds.max() <= 12.0 + 1e-6
    assert speeds[-1] >= 11.75


@pytest.mark.parametrize("distance", [30.0, 60.0])
def test_closed_loop_stops_behind_a_stopped_car_without_touching_it(distance):
    """C3: from 8 m/s, limit 12 m/s, a stopped car 30 or 60 m ahead: it stops before it and never overlaps it."""
    stations, speeds, touched, _ = drive(TopsisPlanner(), 8.0, 12.0, stopped_car(distance))
    assert not touched
    assert (stations + HALF).max() < distance - HALF
    assert speeds[-1] < 0.1


def test_closed_loop_follows_a_slower_car_without_touching_it():
    """C4: a car 30 m ahead at 8 m/s, limit 12 m/s, from 8 m/s. No overlap (the gap it keeps is reported, not tested)."""
    _, _, touched, infeasible = drive(TopsisPlanner(), 8.0, 12.0, car_ahead(30.0, 8.0))
    assert not touched and infeasible == 0


# ----------------------------------------------------------------------------- 1c. progress and normalisation options
def test_progress_as_speed_shortfall_is_the_progress_cost_of_the_search():
    """
    The A* progress cost: over each 0.5 s step, max(desired speed - average speed, 0) * 0.5 s. Free road,
    limit 12 m/s: holding 10 m/s loses 2 m/s for 5 s = 10 m; standing still loses 60 m; a vehicle above
    the limit (14 m/s, which may hold its speed) loses nothing.
    """
    progress = CRITERIA.index("progress")
    shortfall = TopsisPlanner(topsis=TopsisPlannerConfig(progress="shortfall"))
    free = PredictedObstacles.empty(STEPS)

    def holding(decision, speed):
        row = np.flatnonzero((decision.speeds[decision.feasible] == speed).all(axis=1))
        assert len(row) == 1
        return decision.matrix[row[0], progress]

    assert holding(shortfall.decide(straight_path(), 0.0, 10.0, CAR, free, DT, speed_limit=12.0), 10.0) == pytest.approx(10.0)
    assert holding(shortfall.decide(straight_path(), 0.0, 0.0, CAR, free, DT, speed_limit=12.0), 0.0) == pytest.approx(60.0)
    assert holding(shortfall.decide(straight_path(), 0.0, 14.0, CAR, free, DT, speed_limit=12.0), 14.0) == pytest.approx(0.0)
    # Distance travelled, for comparison: holding 10 m/s goes 50 m.
    assert holding(TopsisPlanner(topsis=TopsisPlannerConfig(progress="distance")).decide(
        straight_path(), 0.0, 10.0, CAR, free, DT, speed_limit=12.0), 10.0) == pytest.approx(50.0)


@pytest.mark.parametrize("start_speed", [0.0, 6.0, 10.0])
def test_speed_shortfall_of_a_search_plan_is_its_progress_cost_on_a_curve(start_speed):
    """
    A 30 m radius bend lowers the desired speed (sqrt(2.5 * 30) = 8.7 m/s), so where each step is read
    matters. An A* that only pays for progress returns, as its cost, exactly the shortfall of its plan.
    """
    angles = np.linspace(0.0, np.pi / 2, 60)
    bend = np.column_stack([40.0 + 30.0 * np.sin(angles), 30.0 - 30.0 * np.cos(angles)])
    path = ReferencePath(np.vstack([[[0.0, 0.0], [20.0, 0.0]], bend, [[70.0, 30.0 + k] for k in range(5, 200, 5)]]))
    only_progress = PlannerConfig(weight_acceleration=0.0, weight_jerk=0.0, weight_overspeed=0.0)
    free = PredictedObstacles.empty(STEPS)
    searched = SpeedPlanner(only_progress).plan(path, 0.0, start_speed, CAR, free, DT, speed_limit=12.0)
    topsis = TopsisPlanner(only_progress, TopsisPlannerConfig(progress="shortfall"))
    space = topsis.decide(path, 0.0, start_speed, CAR, free, DT, speed_limit=12.0).space
    assert space.desired.min() < 9.0 < 12.0 == pytest.approx(space.desired.max())  # the bend is within reach
    shortfall = topsis.criteria(space, searched.stations[None], searched.speeds[None], DT, 0.0)[0, CRITERIA.index("progress")]
    assert shortfall == pytest.approx(searched.cost, abs=1e-9)


def test_speed_shortfall_is_a_cost_criterion():
    """With all the weight on progress, the least shortfall wins: on a free road, the plan that goes furthest."""
    args = (straight_path(), 0.0, 5.0, CAR, PredictedObstacles.empty(STEPS), DT)
    p = CRITERIA.index("progress")
    shortfall = TopsisPlanner(topsis=TopsisPlannerConfig(weights=ONLY["progress"], progress="shortfall")).decide(*args, speed_limit=12.0)
    distance = TopsisPlanner(topsis=TopsisPlannerConfig(weights=ONLY["progress"], progress="distance")).decide(*args, speed_limit=12.0)
    assert shortfall.matrix[shortfall.chosen, p] == shortfall.matrix[:, p].min()
    chosen = shortfall.stations[shortfall.feasible][shortfall.chosen]
    assert np.array_equal(chosen, distance.stations[distance.feasible][distance.chosen])


@pytest.mark.parametrize("settings", [{"normalisation": "x/max"}, {"progress": "distance to go"}])
def test_unknown_normalisation_or_progress_is_refused(settings):
    with pytest.raises(ValueError):
        TopsisPlannerConfig(**settings)


# ----------------------------------------------------------------------------- 2. stopped vehicle
@pytest.mark.parametrize("options", OPTIONS)
def test_stops_behind_a_stopped_vehicle_without_touching_its_predicted_box(options):
    path, stopped = straight_path(), obstacle_at(30.0, 0.0)
    plan = TopsisPlanner(topsis=options).plan(path, 0.0, 8.0, CAR, stopped, DT, speed_limit=10.0)
    assert plan.feasible
    tail = 30.0 - HALF
    front = plan.stations + HALF
    assert front.max() < tail
    assert not overlaps(path, plan, stopped)
    # ...and it ends slow enough to stop before it with the strongest braking action
    assert front[-1] + plan.speeds[-1] ** 2 / (2 * 4.0) < tail


# ----------------------------------------------------------------------------- 3. hard constraints
def random_problem(rng):
    """1 to 3 objects ahead, beside or crossing, and sometimes a stop line that is red for part of the horizon."""
    obstacles = []
    for _ in range(rng.integers(1, 4)):
        heading = float(rng.choice([0.0, np.pi / 2, np.pi]))
        y = float(rng.uniform(-1.5, 1.5)) if heading != np.pi / 2 else float(rng.uniform(-25, -5))
        obstacles.append(obstacle_at(float(rng.uniform(8, 60)), y, speed=float(rng.uniform(0, 8)), heading=heading))
    predicted = PredictedObstacles(
        np.concatenate([o.positions for o in obstacles]), np.concatenate([o.headings for o in obstacles]),
        np.concatenate([o.sizes for o in obstacles]), np.concatenate([o.active for o in obstacles]),
    )
    stops = []
    if rng.random() < 0.4:
        stops = [StopConstraint(float(rng.uniform(10, 45)), np.arange(STEPS + 1) < rng.integers(1, STEPS + 2))]
    return predicted, stops, float(rng.uniform(0, 12))


def test_chosen_plan_never_breaks_a_hard_constraint_on_random_problems():
    rng = np.random.default_rng(11)
    path, planner, limit = straight_path(), TopsisPlanner(), 12.0
    feasible = 0
    for case in range(30):
        obstacles, stops, speed = random_problem(rng)
        plan = planner.plan(path, 0.0, speed, CAR, obstacles, DT, speed_limit=limit, stops=stops)
        if not plan.feasible:
            continue
        feasible += 1
        assert not overlaps(path, plan, obstacles), case
        assert plan.speeds.max() <= max(limit, speed) + 1e-9, case
        assert plan.speeds.min() >= 0.0, case
        front = plan.stations + HALF
        for stop in stops:
            crossing = (front[:-1] <= stop.station) & (front[1:] > stop.station)
            assert not (crossing & stop.must_stop[1:]).any(), case
            if stop.must_stop[-1] and front[-1] <= stop.station:
                assert front[-1] + plan.speeds[-1] ** 2 / (2 * 4.0) <= stop.station + 1e-9, case
    assert feasible >= 20  # the check above ran on most of the problems


@pytest.mark.slow  # about 20 s: the A* on every problem
def test_hard_constraints_are_those_of_the_search():
    """Every A* plan passes the TOPSIS checks, and TOPSIS never finds a plan where A* finds none."""
    rng = np.random.default_rng(12)
    path, topsis, astar = straight_path(), TopsisPlanner(), SpeedPlanner()
    for case in range(12):
        obstacles, stops, speed = random_problem(rng)
        args = (path, 0.0, speed, CAR, obstacles, DT)
        searched = astar.plan(*args, speed_limit=12.0, stops=stops)
        decision = topsis.decide(*args, speed_limit=12.0, stops=stops)
        if searched.feasible:
            assert topsis.meets_hard_constraints(decision.space, searched.stations[None], searched.speeds[None])[0], case
        if decision.feasible.any():
            assert searched.feasible, case


# ----------------------------------------------------------------------------- 4. stop line
@pytest.mark.parametrize("options", OPTIONS)
def test_red_line_is_not_crossed_and_green_is(options):
    planner = TopsisPlanner(topsis=options)
    empty = PredictedObstacles.empty(STEPS)
    red = planner.plan(straight_path(), 0.0, 8.0, CAR, empty, DT, speed_limit=10.0, stops=[StopConstraint(30.0, np.ones(STEPS + 1, bool))])
    assert red.feasible and (red.stations + HALF).max() <= 30.0
    green = planner.plan(straight_path(), 0.0, 8.0, CAR, empty, DT, speed_limit=10.0, stops=[StopConstraint(30.0, np.zeros(STEPS + 1, bool))])
    assert green.feasible and green.stations[-1] + HALF > 30.0


# ----------------------------------------------------------------------------- 5. no feasible candidate
@pytest.mark.parametrize("options", OPTIONS)
def test_unavoidable_obstacle_gives_the_same_emergency_stop_as_the_search(options):
    args = (straight_path(), 0.0, 15.0, CAR, obstacle_at(8.0, 0.0), DT)
    topsis, searched = TopsisPlanner(topsis=options).plan(*args, speed_limit=15.0), SpeedPlanner().plan(*args, speed_limit=15.0)
    assert not topsis.feasible and not searched.feasible
    for field in ("stations", "speeds", "offsets", "accelerations"):
        assert np.array_equal(getattr(topsis, field), getattr(searched, field)), field


# ----------------------------------------------------------------------------- 6. weights
def test_weights_drive_the_choice():
    """A slower car ahead: the candidates differ on every criterion, and the weights decide which one wins."""
    args = (straight_path(), 0.0, 8.0, CAR, obstacle_at(25.0, 0.0, speed=4.0), DT)
    progress = TopsisPlanner(topsis=TopsisPlannerConfig(weights=ONLY["progress"])).decide(*args, speed_limit=12.0)
    comfort = TopsisPlanner(topsis=TopsisPlannerConfig(weights=ONLY["comfort"])).decide(*args, speed_limit=12.0)
    p, c = CRITERIA.index("progress"), CRITERIA.index("comfort")
    assert progress.matrix[progress.chosen, p] == progress.matrix[:, p].max()
    assert comfort.matrix[comfort.chosen, c] == comfort.matrix[:, c].min()
    assert progress.matrix[progress.chosen, p] > comfort.matrix[comfort.chosen, p]  # the two choices really differ


def test_safety_is_the_distance_along_the_path_to_the_nearest_blocked_position():
    """
    A stopped car at x = 20 m, our vehicle standing at 0. With the margins (1 m plus half a 0.5 m cell at
    each end) the two boxes would touch with our centre within (4.8 + 4.8 + 2 * 1.25) / 2 = 6.05 m of
    the car's: the nearest blocked station of the grid is 14.0 m, and standing still keeps 14.0 m.
    """
    safety = CRITERIA.index("safety")
    standing = TopsisPlanner().decide(straight_path(), 0.0, 0.0, CAR, obstacle_at(20.0, 0.0), DT, speed_limit=12.0)
    still = np.flatnonzero((standing.stations[standing.feasible] == 0.0).all(axis=1))
    assert len(still) == 1
    assert standing.matrix[still[0], safety] == pytest.approx(14.0)
    # A car in the next lane never blocks our path: every candidate gets the cap, so safety cannot decide.
    beside = TopsisPlanner().decide(straight_path(), 0.0, 8.0, CAR, obstacle_at(20.0, 3.5), DT, speed_limit=12.0)
    assert np.all(beside.matrix[:, safety] == TopsisPlannerConfig().clearance_cap)
    # With all the weight on safety, the candidate that keeps the most room is chosen.
    ahead = TopsisPlanner(topsis=TopsisPlannerConfig(weights=ONLY["safety"])).decide(
        straight_path(), 0.0, 8.0, CAR, obstacle_at(30.0, 0.0), DT, speed_limit=12.0)
    assert ahead.matrix[ahead.chosen, safety] == ahead.matrix[:, safety].max()
    assert ahead.matrix[:, safety].min() < ahead.matrix[:, safety].max()  # the candidates do differ on it


# ----------------------------------------------------------------------------- 7. physically coherent
def is_an_action_from_where_the_last_step_ended(stations, speeds, k, accelerations, cap):
    sub = round(PlannerConfig().step / DT)
    i0 = k * sub
    times = (np.arange(sub) + 1) * DT
    for acceleration in accelerations:
        travelled, step_speeds = SpeedPlanner._advance(speeds[i0], acceleration, times, cap)
        if np.allclose(stations[i0 + 1: i0 + sub + 1], stations[i0] + travelled, atol=1e-9) and np.allclose(
            speeds[i0 + 1: i0 + sub + 1], step_speeds, atol=1e-9
        ):
            return True
    return False


@pytest.mark.parametrize("start_speed", [0.5, 6.0, 11.5])  # stopping, cruising, capped at the limit
def test_every_decision_step_is_an_allowed_acceleration_from_where_the_last_one_ended(start_speed):
    planner = TopsisPlanner()
    decision = planner.decide(straight_path(), 0.0, start_speed, CAR, obstacle_at(40.0, 0.0, speed=3.0), DT, speed_limit=12.0)
    layers = round(planner.config.horizon / planner.config.step)
    for stations, speeds in zip(decision.stations, decision.speeds):  # every candidate, chosen or not
        assert stations[0] == 0.0 and speeds[0] == start_speed
        assert all(is_an_action_from_where_the_last_step_ended(stations, speeds, k, planner.config.accelerations, 12.0)
                   for k in range(layers))


# ----------------------------------------------------------------------------- 8. configuration (rule 4)
def script_env():
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}"}
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    return env


def run_script(name, *args, timeout=600):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], cwd=ROOT, env=script_env(),
                          capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)


def test_topsis_settings_are_command_line_options():
    done = run_script("evaluate_closed_loop.py", "--help")
    assert done.returncode == 0, done.stderr
    for option in ("--planner", "--topsis-judgments", "--topsis-weights", "--topsis-switch-every", "--topsis-clearance-cap",
                   "--topsis-normalisation", "--topsis-progress"):
        assert option in done.stdout, option


@pytest.mark.parametrize("settings", [
    {"judgments": ((1.0, 2.0, 3.0), (1 / 2, 1.0, 2.0), (1 / 3, 1 / 2, 1.0))},  # consistent, but three criteria
    {"weights": (0.0, 0.0, 0.0, 0.0)},
    {"weights": (-1.0, 1.0, 1.0, 1.0)},
    {"weights": (float("nan"), 1.0, 1.0, 1.0)},
])
def test_settings_that_cannot_weigh_the_four_criteria_are_refused_before_planning(settings):
    with pytest.raises(ValueError):
        TopsisPlanner(topsis=TopsisPlannerConfig(**settings))


def test_run_record_says_which_planner_ran_and_with_which_weights():
    from scripts.evaluate_closed_loop import planner_record

    record = planner_record("topsis", TopsisPlannerConfig())
    assert record["tipo"] == "topsis"
    assert record["topsis"]["switch_every"] == 1 and record["topsis"]["clearance_cap"] == 22.4
    assert record["topsis"]["normalisation"] == TopsisPlannerConfig().normalisation
    assert record["topsis"]["progress"] == TopsisPlannerConfig().progress
    assert np.allclose(record["topsis"]["judgments"], TopsisPlannerConfig().judgments)
    assert record["pesos"] == pytest.approx({"safety": 0.572, "progress": 0.209, "comfort": 0.109, "smoothness": 0.109}, abs=1e-3)
    assert record["razao_de_consistencia"] == pytest.approx(0.0015, abs=1e-4)
    json.dumps(record)  # it goes into the .json of the run
    assert planner_record("astar", TopsisPlannerConfig()) == {"tipo": "astar"}


# ----------------------------------------------------------------------------- 9. integration on real scenes
SCENES = ROOT / "data" / "processed" / "planning_scenes.pkl"
SAMPLES = ROOT / "data" / "processed" / "planning_samples.csv"


@pytest.mark.slow  # 30 to 45 s: trains a model and drives three real scenes
@pytest.mark.skipif(not (SCENES.exists() and SAMPLES.exists()), reason="needs data/processed/planning_scenes.pkl and planning_samples.csv (Waymo data, not in the repository)")
def test_closed_loop_evaluation_runs_with_the_topsis_planner_on_three_real_scenes(tmp_path):
    out = tmp_path / "closed_loop_results_topsis.csv"
    done = run_script("evaluate_closed_loop.py", "--planner", "topsis", "--max-scenes", 3, "--splits", 2,
                      "--bootstrap", 20, "--out", out)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    results = pd.read_csv(out)
    assert len(results) and set(results.planner) == {"topsis"}
    record = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["planeador_usado"]["tipo"] == "topsis"
    assert record["planeador_usado"]["topsis"]["clearance_cap"] == 22.4
    assert "futuro real" in done.stdout and "condutor real: 0 colisões" in done.stdout


# ----------------------------------------------------------------------------- 10. compare_planners.py
def episodes(planner, jerk_shift=0.0, collisions=()):
    """Four episodes in two locations, for two prediction sources; `collisions` lists (source, episode) that collide."""
    rows = []
    for source in ("velocidade constante", "floresta aleatória"):
        for i, (scenario, start, location) in enumerate([("a", 10, 0), ("a", 50, 0), ("b", 10, 1), ("c", 10, 1)]):
            rows.append({
                "scenario_id": scenario, "start_step": start, "source": source, "location": location, "planner": planner,
                "at_fault_collision": (source, i) in collisions, "other_collision": False, "red_light_crossed": False,
                "left_logged_path": False, "simulated_time": 8.0, "progress": 60.0 + i, "logged_progress": 60.0,
                "hard_brake_steps": 0, "mean_abs_acceleration": 0.5, "mean_abs_jerk": 1.0 + i + jerk_shift,
                "infeasible_plans": 0, "mean_planning_ms": 10.0,
            })
    return pd.DataFrame(rows)


def test_compare_planners_gives_paired_differences_per_prediction_source():
    from scripts.compare_planners import paired_differences

    table = paired_differences(episodes("astar"), episodes("topsis", jerk_shift=0.5, collisions={("floresta aleatória", 2)}), n_boot=200)
    jerk = table[(table.source == "velocidade constante") & (table.measure == "mean_abs_jerk")].iloc[0]
    assert jerk.astar == pytest.approx(2.5) and jerk.topsis == pytest.approx(3.0)
    assert jerk.difference == pytest.approx(0.5) and jerk.low == pytest.approx(0.5) and jerk.high == pytest.approx(0.5)
    hits = table.set_index(["source", "measure"]).loc[("floresta aleatória", "at_fault_collision")]
    assert hits.difference == pytest.approx(25.0)  # one more collision in four episodes: +25 percentage points
    assert hits.low <= 25.0 <= hits.high
    same = table.set_index(["source", "measure"]).loc[("velocidade constante", "at_fault_collision")]
    assert same.difference == 0.0 and same.low == 0.0 and same.high == 0.0


def test_compare_planners_refuses_results_that_do_not_cover_the_same_episodes(tmp_path):
    from scripts.compare_planners import paired_differences

    astar, topsis = episodes("astar"), episodes("topsis").iloc[1:]
    with pytest.raises(ValueError, match="mesmos episódios"):
        paired_differences(astar, topsis, n_boot=10)
    moved = episodes("topsis").assign(location=lambda d: np.where(d.scenario_id == "c", 0, d.location))
    with pytest.raises(ValueError, match="local"):
        paired_differences(astar, moved, n_boot=10)
    astar.to_csv(tmp_path / "astar.csv", index=False)
    topsis.to_csv(tmp_path / "topsis.csv", index=False)
    (tmp_path / "astar.json").write_text(json.dumps(run_record()), encoding="utf-8")
    (tmp_path / "topsis.json").write_text(json.dumps(run_record(planeador_usado={"tipo": "topsis"})), encoding="utf-8")
    done = run_script("compare_planners.py", "--astar", tmp_path / "astar.csv", "--topsis", tmp_path / "topsis.csv")
    assert done.returncode != 0 and "mesmos episódios" in done.stderr


def test_compare_planners_refuses_a_file_that_does_not_say_which_planner_ran():
    from scripts.compare_planners import paired_differences

    with pytest.raises(ValueError, match="planner"):
        paired_differences(episodes("astar"), episodes("astar").drop(columns="planner"), n_boot=10)  # an old A* file given as TOPSIS
    with pytest.raises(ValueError, match="planeador"):
        paired_differences(episodes("astar"), episodes("astar"), n_boot=10)


def run_record(**changes):
    record = {"planeador": {**{"search": "astar", "horizon": 5.0}, **changes.pop("planeador", {})},
              "simulacao": {"duration": 8.0}, "previsao": {"history": 1.0}, "modelo": {"model_type": "random_forest"},
              "partes": 5, "cenas": "planning_scenes.pkl", "commit": "abc", "planeador_usado": {"tipo": "astar"}}
    record.update(changes)
    return record


def test_compare_planners_refuses_runs_with_different_options():
    from scripts.compare_planners import check_runs

    check_runs(run_record(), run_record(planeador_usado={"tipo": "topsis"}, commit="def"))  # only the planner differs
    with pytest.raises(ValueError, match="partes"):
        check_runs(run_record(), run_record(partes=2))
    with pytest.raises(ValueError, match="horizon"):
        check_runs(run_record(), run_record(planeador={"horizon": 4.0}))
    with pytest.raises(ValueError, match="search"):
        check_runs(run_record(planeador={"search": "greedy"}), run_record())
