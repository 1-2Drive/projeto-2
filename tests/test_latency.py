"""
Tests for the latency an episode records: the time spent asking for the prediction and the
time spent planning, in every replanning cycle (synthetic scene, planners that take a known time).
"""

import time

from src.planning.predictions import StaticPrediction
from src.planning.scene_planning import SimulationConfig, run_episode
from src.planning.speed_planner import PlannerConfig, SpeedPlanner
from tests.test_comfort_measures import PatternPlanner, empty_road


class SlowPlanner(PatternPlanner):
    """A planner that takes a known time to answer."""

    def __init__(self, seconds):
        super().__init__([0.0])
        self.seconds = seconds

    def plan(self, *args, **kwargs):
        time.sleep(self.seconds)
        return super().plan(*args, **kwargs)


class SlowPrediction(StaticPrediction):
    """A prediction source that takes a known time to answer."""

    def __init__(self, seconds):
        self.seconds = seconds

    def predict(self, *args, **kwargs):
        time.sleep(self.seconds)
        return super().predict(*args, **kwargs)


def test_latency_is_recorded_in_milliseconds():
    result = run_episode(empty_road(), 10, StaticPrediction(), SpeedPlanner(PlannerConfig()), SimulationConfig())
    assert result.mean_prediction_ms >= 0.0
    assert result.mean_planning_ms > 0.0
    assert result.max_cycle_ms >= result.mean_prediction_ms + result.mean_planning_ms - 1e-9


def test_planning_and_prediction_times_are_kept_apart():
    result = run_episode(empty_road(), 10, SlowPrediction(0.005), SlowPlanner(0.02), SimulationConfig())
    # sleep never returns early, and a cycle of an idle test should not take ten times longer
    assert 5.0 <= result.mean_prediction_ms < 50.0
    assert 20.0 <= result.mean_planning_ms < 200.0
    assert result.max_cycle_ms >= 25.0
