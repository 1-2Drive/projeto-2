"""
Tests for the ride-comfort measures of an episode (synthetic scenes, scripted vehicle) and for
the table the closed-loop evaluation prints for them.
"""

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_closed_loop import MEASURES, measure_lines
from src.planning.predictions import StaticPrediction
from src.planning.scene_log import SceneLog
from src.planning.scene_planning import SimulationConfig, run_episode
from src.planning.speed_planner import MotionPlan, PlannerConfig

DT = 0.1


def empty_road(num_steps=200, speed=8.0):
    """Our vehicle alone, logged driving east at a constant speed."""
    x = speed * DT * np.arange(num_steps)
    return SceneLog(
        scenario_id="synthetic", dt=DT, track_ids=np.array([1]), object_types=np.array([1]),
        positions=np.stack([x, np.zeros(num_steps)], -1)[None], headings=np.zeros((1, num_steps)),
        velocities=np.tile([speed, 0.0], (1, num_steps, 1)), sizes=np.array([[4.8, 2.0]]),
        valid=np.ones((1, num_steps), bool), ego_index=0, lanes=[],
    )


class PatternPlanner:
    """Returns the same acceleration pattern at every plan, and stations that stay on the logged path."""

    def __init__(self, pattern):
        self.config, self.pattern = PlannerConfig(), np.asarray(pattern, float)

    def plan(self, path, start_station, start_speed, ego_size, obstacles, dt, **_):
        steps = int(round(self.config.horizon / dt))
        accelerations = np.resize(self.pattern, steps)
        return MotionPlan(
            dt=dt, stations=start_station + 2.0 * dt * np.arange(steps + 1), speeds=np.full(steps + 1, 2.0),
            offsets=np.zeros(steps + 1), accelerations=accelerations, cost=0.0, feasible=True, expanded=0, ignored_obstacles=0,
        )


def jerk_of(pattern):
    return run_episode(empty_road(), 10, StaticPrediction(), PatternPlanner(pattern), SimulationConfig()).mean_abs_jerk


def test_steady_acceleration_has_no_jerk():
    assert jerk_of([0.0]) == 0.0
    assert jerk_of([1.5]) == 0.0


def test_jerk_is_the_change_of_acceleration_per_second():
    # +1, -1, +1, ... : a change of 2 m/s^2 at every 0.1 s step, 79 changes in 80 steps (8 s).
    assert jerk_of([1.0, -1.0]) == pytest.approx(2.0 * 79 / 8.0)


def test_jerk_does_not_depend_on_how_long_an_action_is_held():
    # One change of 2 m/s^2 per second, whether the plan steps are read as 0.1 s or held for 0.5 s.
    once_per_second = [1.0] * 5 + [-1.0] * 5
    assert jerk_of(once_per_second) == pytest.approx(2.0 * 15 / 8.0)   # 15 changes in 8 s
    assert jerk_of(once_per_second) < jerk_of([1.0, -1.0]) / 5


def test_an_episode_of_a_single_step_has_no_jerk():
    # Nothing to compare the one acceleration with: the measure is zero, not an error.
    result = run_episode(empty_road(num_steps=12), 10, StaticPrediction(), PatternPlanner([1.0, -1.0]), SimulationConfig())
    assert result.simulated_time == pytest.approx(DT) and result.mean_abs_jerk == 0.0


# ----------------------------------------------------------------------------- the table of the evaluation
def episode_results(jerk_by_source, places=6, per_place=4):
    """Results of several sources on the same episodes: every episode of a source has that source's jerk plus a per-episode offset."""
    rows = []
    for place in range(places):
        for episode in range(per_place):
            offset = 0.01 * episode                      # the same for every source: it cancels in paired differences
            for source, jerk in jerk_by_source.items():
                rows.append({"location": place, "scenario_id": f"s{place}_{episode}", "start_step": 10,
                             "source": source, "mean_abs_jerk": jerk + offset})
    return pd.DataFrame(rows)


def test_jerk_is_one_of_the_measures_with_a_confidence_interval():
    assert "mean_abs_jerk" in MEASURES
    label, unit = MEASURES["mean_abs_jerk"]
    assert "jerk" in label and unit == "m/s³"


def test_measure_table_gives_the_mean_per_source_and_the_paired_differences():
    results = episode_results({"brusca": 2.0, "suave": 0.5, "igual à suave": 0.5})
    lines = measure_lines(results, "mean_abs_jerk", "m/s³", ["brusca", "suave", "igual à suave"], n_boot=200)
    # Mean of each source: its jerk plus the mean offset (0.015).
    assert lines[0].split() == ["brusca", "2.02", "[2.02;", "2.02]"]      # 2.015, the same in every place: no spread
    assert lines[1].split()[:2] == ["suave", "0.52"]
    assert lines[3].strip() == "diferenças emparelhadas (m/s³; IC 95% por local):"
    # The offsets cancel: the difference is exactly 1.5 in every episode, so its interval excludes zero.
    assert lines[4].strip() == "brusca - suave: +1.50 [+1.50; +1.50]  <- o intervalo exclui o zero"
    assert lines[5].strip().startswith("brusca - igual à suave: +1.50")
    assert lines[6].strip() == "suave - igual à suave: +0.00 [+0.00; +0.00]"   # no difference: not flagged
    assert len(lines) == 3 + 1 + 3


def test_measure_table_does_not_flag_a_difference_that_changes_sign_between_places():
    results = episode_results({"a": 1.0, "b": 1.0}, places=8, per_place=1)
    results.loc[(results.source == "a") & (results.location % 2 == 0), "mean_abs_jerk"] += 0.4   # better in half the places,
    results.loc[(results.source == "a") & (results.location % 2 == 1), "mean_abs_jerk"] -= 0.4   # worse in the other half
    difference = measure_lines(results, "mean_abs_jerk", "m/s³", ["a", "b"], n_boot=500)[-1]
    assert "a - b: +0.00" in difference and "exclui o zero" not in difference
