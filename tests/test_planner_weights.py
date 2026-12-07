"""Tests for the weight profiles of scripts/compare_planner_weights.py."""

import pytest

from scripts.compare_planner_weights import PROFILES, profile_config
from src.planning.speed_planner import PlannerConfig

WEIGHTS = ("weight_progress", "weight_acceleration", "weight_jerk", "weight_overspeed",
           "weight_lateral_offset", "weight_lateral_speed")


def test_base_profile_keeps_the_default_weights():
    base = PlannerConfig()
    assert profile_config(base, PROFILES["base"]) == base


def test_profiles_multiply_only_the_weights_they_name():
    base = PlannerConfig()
    for factors in PROFILES.values():
        config = profile_config(base, factors)
        for name in WEIGHTS:
            assert getattr(config, name) == pytest.approx(getattr(base, name) * factors.get(name, 1.0))
        # everything that is not a weight stays as it was
        assert config.accelerations == base.accelerations and config.horizon == base.horizon


def test_profiles_do_not_change_the_planner_defaults():
    before = PlannerConfig()
    for factors in PROFILES.values():
        profile_config(PlannerConfig(), factors)
    assert PlannerConfig() == before


def test_comfort_profiles_are_ordered():
    base = PlannerConfig()
    comfort = [profile_config(base, PROFILES[name]).weight_acceleration
               for name in ("sem conforto", "base", "conforto x3", "conforto x10")]
    assert comfort == sorted(comfort) and comfort[0] == 0.0
