"""
Tests for how MLTrajectoryPredictor uses threads when it predicts (mock data only).

A prediction for the few vehicles around us is faster on the calling thread than handed to
joblib workers, and gradient boosting is faster still on a single OpenMP thread. Large
batches keep the workers and threads that pay off for them. The predictions are the same
either way.
"""

import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_info

from src.models.trajectory_predictor import MLTrajectoryPredictor

# Small ensembles: these tests check behaviour, not accuracy.
SMALL = {"n_estimators": 10, "max_iter": 10}


@pytest.fixture
def samples():
    """120 synthetic rows from 12 scenes, with every column the predictors read."""
    rng = np.random.default_rng(7)
    n = 120
    heading = rng.uniform(-np.pi, np.pi, n)
    speed = rng.uniform(2, 12, n)
    vx, vy = speed * np.cos(heading), speed * np.sin(heading)
    turn = rng.normal(0, 0.05, n)                       # the vehicle keeps turning at its recent rate
    data = {
        "scenario_id": [f"scene_{i // 10}" for i in range(n)],
        "track_id": np.arange(n),
        "current_time_step": 20,
        "agent_vx": vx, "agent_vy": vy, "agent_speed": speed, "agent_heading": heading,
        "ego_speed": rng.uniform(0, 12, n),
        "rel_x": rng.uniform(-20, 30, n), "rel_y": rng.uniform(-8, 8, n),
        "rel_vx": rng.uniform(-3, 3, n), "rel_vy": rng.uniform(-1, 1, n),
        "rel_heading": rng.uniform(-0.5, 0.5, n), "distance_to_ego": rng.uniform(3, 40, n),
        "past_dx_1s": vx, "past_dy_1s": vy, "past_speed_mean": speed - rng.normal(0, 0.3, n),
        "past_heading_change": turn, "yaw_rate_1s": turn,
        "lead_gap": rng.uniform(2, 100, n), "lead_speed": rng.uniform(0, 12, n), "lead_closing_speed": rng.uniform(-3, 3, n),
        "closing_speed": rng.uniform(-2, 4, n), "ttc": rng.uniform(1, 99, n), "azimuth_angle": rng.uniform(-np.pi, np.pi, n),
    }
    data["agent_accel_est"] = data["agent_speed"] - data["past_speed_mean"]
    frame = pd.DataFrame(data)
    for horizon in (1, 3, 5):
        sideways = 4.0 * turn * horizon**2             # a learnable deviation from constant velocity
        frame[f"future_dx_{horizon}s"] = vx * horizon - np.sin(heading) * sideways + rng.normal(0, 0.05, n)
        frame[f"future_dy_{horizon}s"] = vy * horizon + np.cos(heading) * sideways + rng.normal(0, 0.05, n)
    frame.loc[frame.index[:15], ["future_dx_5s", "future_dy_5s"]] = np.nan   # some vehicles are not observed 5 s later
    frame["maneuver_class"] = np.where(turn > 0.03, "TURN_LEFT", np.where(turn < -0.03, "TURN_RIGHT", "STRAIGHT"))
    return frame


def backends_used(predictor, samples):
    """The joblib backend that is active each time one horizon's model predicts."""
    seen = []
    for model in predictor.models.values():
        original = model.predict

        def spy(X, original=original):
            seen.append(type(joblib.parallel.get_active_backend()[0]).__name__)
            return original(X)

        model.predict = spy
    predictor.predict_displacements(samples)
    return seen


@pytest.mark.parametrize("model_type", ["random_forest", "gradient_boosting"])
def test_small_batches_are_predicted_on_the_calling_thread(samples, model_type):
    predictor = MLTrajectoryPredictor(model_type=model_type, **SMALL).fit(samples)
    assert backends_used(predictor, samples.head(5)) == ["SequentialBackend"] * 3


def test_large_forest_batches_still_use_the_thread_pool(samples, monkeypatch):
    monkeypatch.setitem(MLTrajectoryPredictor.SEQUENTIAL_PREDICTION_UP_TO, "random_forest", 10)
    predictor = MLTrajectoryPredictor(model_type="random_forest", **SMALL).fit(samples)
    assert "SequentialBackend" not in backends_used(predictor, samples)            # 120 rows, above the limit of 10
    assert backends_used(predictor, samples.head(10)) == ["SequentialBackend"] * 3   # at the limit


def test_models_without_a_measured_gain_are_left_alone(samples):
    for model_type in ("decision_tree", "knn"):
        predictor = MLTrajectoryPredictor(model_type=model_type).fit(samples)
        assert "SequentialBackend" not in backends_used(predictor, samples.head(5))


@pytest.mark.parametrize("model_type", ["random_forest", "gradient_boosting"])
def test_predictions_do_not_depend_on_how_they_are_computed(samples, model_type, monkeypatch):
    predictor = MLTrajectoryPredictor(model_type=model_type, **SMALL).fit(samples)
    on_calling_thread = predictor.predict_displacements(samples)
    monkeypatch.setattr(MLTrajectoryPredictor, "SEQUENTIAL_PREDICTION_UP_TO", {})
    monkeypatch.setattr(MLTrajectoryPredictor, "SINGLE_OPENMP_THREAD_UP_TO", {})
    with_workers = predictor.predict_displacements(samples)
    for horizon in on_calling_thread:
        # The forest adds its trees in whatever order the threads finish, so the last bits may differ.
        assert np.allclose(on_calling_thread[horizon], with_workers[horizon], rtol=0, atol=1e-9)


def openmp_threads():
    """Threads the OpenMP runtimes loaded in this process may use right now (empty if there is none)."""
    return [pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "openmp"]


def openmp_threads_while_predicting(predictor, samples):
    seen = []
    for model in predictor.models.values():
        original = model.predict

        def spy(X, original=original):
            seen.append(openmp_threads())
            return original(X)

        model.predict = spy
    predictor.predict_displacements(samples)
    return seen


def test_gradient_boosting_uses_one_openmp_thread_for_small_batches_only(samples, monkeypatch):
    monkeypatch.setitem(MLTrajectoryPredictor.SINGLE_OPENMP_THREAD_UP_TO, "gradient_boosting", 10)
    predictor = MLTrajectoryPredictor(model_type="gradient_boosting", **SMALL).fit(samples)
    outside = openmp_threads()
    if not outside:
        pytest.skip("no OpenMP runtime is loaded")
    small = openmp_threads_while_predicting(predictor, samples.head(10))
    assert len(small) == 3 and all(set(threads) == {1} for threads in small)
    assert openmp_threads_while_predicting(predictor, samples) == [outside] * 3    # 120 rows: left as they were
    assert openmp_threads() == outside                                              # and restored afterwards


def test_the_forest_does_not_touch_the_openmp_threads(samples):
    predictor = MLTrajectoryPredictor(model_type="random_forest", **SMALL).fit(samples)
    outside = openmp_threads()
    assert openmp_threads_while_predicting(predictor, samples.head(5)) == [outside] * 3
