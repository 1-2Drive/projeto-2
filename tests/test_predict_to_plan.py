"""
Unit tests for the Predict-to-Plan subsystem:
- SequenceExtractor
- Trajectory Predictors (CV, CA, DecisionTree, RandomForest)
- AStarTrajectoryPlanner
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from waymo_open_dataset.protos.scenario_pb2 import Scenario

from scripts.run_predict_to_plan import load_benchmark_splits
from scripts.refresh_5s_targets import observed_targets
from src.features.pandas_feature_pipeline import PandasFeaturePipeline
from src.models.trajectory_predictor import (
    ConstantAccelerationPredictor,
    ConstantVelocityPredictor,
    ManeuverClassifier,
    MLTrajectoryPredictor,
    evaluate_maneuver_classifier,
    evaluate_trajectory_predictor,
    tune_trajectory_predictor,
)
from src.planning.astar_planner import (
    AStarTrajectoryPlanner,
    DijkstraTrajectoryPlanner,
    GreedyTrajectoryPlanner,
    check_obb_collision,
    compute_wilson_score_interval,
)
from src.preprocessing.sequence_extractor import SequenceExtractor, TrajectorySample


@pytest.fixture
def mock_trajectory_df():
    """Generates synthetic interactive trajectory samples for test validation."""
    np.random.seed(42)
    n = 100
    data = {
        "scenario_id": [f"scen_{i//10}" for i in range(n)],
        "track_id": list(range(n)),
        "object_type": [1] * n,
        "current_time_step": [20] * n,
        "ego_x": np.random.uniform(0, 10, n),
        "ego_y": np.random.uniform(0, 10, n),
        "ego_speed": np.random.uniform(5, 15, n),
        "ego_heading": np.random.uniform(-np.pi, np.pi, n),
        "agent_x": np.random.uniform(15, 30, n),
        "agent_y": np.random.uniform(15, 30, n),
        "agent_vx": np.random.uniform(2, 10, n),
        "agent_vy": np.random.uniform(0, 5, n),
        "agent_speed": np.random.uniform(2, 12, n),
        "agent_heading": np.random.uniform(-np.pi, np.pi, n),
        "rel_x": np.random.uniform(5, 25, n),
        "rel_y": np.random.uniform(-5, 5, n),
        "rel_vx": np.random.uniform(-2, 2, n),
        "rel_vy": np.random.uniform(-1, 1, n),
        "rel_heading": np.random.uniform(-0.5, 0.5, n),
        "distance_to_ego": np.random.uniform(5, 30, n),
        "past_dx_1s": np.random.uniform(2, 8, n),
        "past_dy_1s": np.random.uniform(0, 3, n),
        "past_speed_mean": np.random.uniform(2, 10, n),
        "past_heading_change": np.random.uniform(-0.1, 0.1, n),
        "lead_gap": np.random.uniform(2, 100, n),
        "lead_speed": np.random.uniform(0, 12, n),
        "lead_closing_speed": np.random.uniform(-3, 3, n),
        "closing_speed": np.random.uniform(-2, 4, n),
        "ttc": np.random.uniform(5, 50, n),
        "azimuth_angle": np.random.uniform(-np.pi, np.pi, n),
        "longitudinal_gap": np.random.uniform(5, 25, n),
        "lateral_gap": np.random.uniform(-5, 5, n),
        "yaw_rate_1s": np.random.uniform(-0.1, 0.1, n),
        "agent_accel_est": np.random.uniform(-1, 1, n),
        "traffic_light_dist": np.random.uniform(5, 100, n),
        "is_red_light_ahead": np.random.choice([0.0, 1.0], size=n),
        "nearest_pedestrian_dist": np.random.uniform(2, 50, n),
        "pedestrian_ahead_dist": np.random.uniform(5, 100, n),
        "pedestrian_crossing": np.random.choice([0.0, 1.0], size=n),
        "dist_to_crosswalk": np.random.uniform(5, 100, n),
    }

    # Ground truth future displacements
    data["future_dx_1s"] = data["agent_vx"] * 1.0 + np.random.normal(0, 0.1, n)
    data["future_dy_1s"] = data["agent_vy"] * 1.0 + np.random.normal(0, 0.1, n)
    data["future_dx_3s"] = data["agent_vx"] * 3.0 + np.random.normal(0, 0.3, n)
    data["future_dy_3s"] = data["agent_vy"] * 3.0 + np.random.normal(0, 0.3, n)
    data["future_dx_5s"] = data["agent_vx"] * 5.0 + np.random.normal(0, 0.5, n)
    data["future_dy_5s"] = data["agent_vy"] * 5.0 + np.random.normal(0, 0.5, n)
    data["future_agent_dx_3s"] = data["future_dx_3s"]
    data["future_agent_dy_3s"] = data["future_dy_3s"]
    data["maneuver_class"] = np.random.choice(
        ["STRAIGHT", "TURN_LEFT", "TURN_RIGHT", "DECELERATING", "ACCELERATING"], size=n
    )

    return pd.DataFrame(data)


def test_extractor_keeps_required_horizons_when_future_window_is_shorter():
    scenario = Scenario(scenario_id="test", sdc_track_index=0)
    scenario.timestamps_seconds.extend(np.arange(32) * 0.2)
    for track_id, offset in enumerate((0.0, 10.0)):
        track = scenario.tracks.add(id=track_id, object_type=1)
        for step in range(32):
            track.states.add(valid=True, center_x=offset + step * 0.4, velocity_x=2.0, length=4.0)
    extractor = SequenceExtractor(history_steps=5, future_steps=10, sample_period=0.2)
    samples = extractor.extract_from_scenario(scenario)
    assert samples
    assert samples[0].future_dx_1s == pytest.approx(2.0)
    assert samples[0].future_dx_3s == pytest.approx(6.0)
    assert samples[0].future_dx_5s == pytest.approx(10.0)

    requests = {(1, 5): (12.0, 0.0), (1, 10): (14.0, 0.0)}
    labels = dict(observed_targets(scenario, requests))
    assert labels[(1, 5)] == pytest.approx((10.0, 0.0, 10.0, 0.0))
    assert np.isnan(labels[(1, 10)]).all()


def test_constant_velocity_predictor(mock_trajectory_df):
    predictor = ConstantVelocityPredictor()
    metrics, preds = evaluate_trajectory_predictor(predictor, mock_trajectory_df)

    assert "1s" in preds and "3s" in preds and "5s" in preds
    assert preds["1s"].shape == (len(mock_trajectory_df), 2)
    assert metrics.ade_1s >= 0.0
    assert metrics.fde_3s >= 0.0


def test_constant_acceleration_predictor(mock_trajectory_df):
    predictor = ConstantAccelerationPredictor()
    metrics, preds = evaluate_trajectory_predictor(predictor, mock_trajectory_df)

    assert preds["3s"].shape == (len(mock_trajectory_df), 2)
    assert metrics.ade_3s > 0.0


def test_ml_trajectory_predictor_rf(mock_trajectory_df):
    train_df = mock_trajectory_df.iloc[:70]
    test_df = mock_trajectory_df.iloc[70:]

    predictor = MLTrajectoryPredictor(model_type="random_forest", n_estimators=20, max_depth=5)
    predictor.fit(train_df)
    metrics, preds = evaluate_trajectory_predictor(predictor, test_df)

    assert preds["3s"].shape == (len(test_df), 2)
    assert metrics.ade_3s < 10.0  # Reasonable error on synthetic data
    importances = predictor.get_feature_importances()
    assert importances is not None
    assert len(importances) == len(predictor.feature_cols)


def test_ml_trajectory_predictor_first_version_still_available(mock_trajectory_df):
    """frame="global", residual=False reproduces the first version (map frame, raw displacement)."""
    predictor = MLTrajectoryPredictor(
        model_type="random_forest", frame="global", residual=False, n_estimators=20, max_depth=5
    )
    predictor.fit(mock_trajectory_df.iloc[:70])
    assert predictor.feature_cols == PandasFeaturePipeline.FEATURE_COLS
    assert predictor.predict_displacements(mock_trajectory_df.iloc[70:])["5s"].shape == (30, 2)


def _rotate_scene(df, angle):
    """Rotates every global-frame column of the samples by `angle` (the scene seen from another compass direction)."""
    out = df.copy()
    c, s = np.cos(angle), np.sin(angle)
    for x_col, y_col in [
        ("agent_vx", "agent_vy"), ("past_dx_1s", "past_dy_1s"),
        ("future_dx_1s", "future_dy_1s"), ("future_dx_3s", "future_dy_3s"), ("future_dx_5s", "future_dy_5s"),
    ]:
        x, y = df[x_col].to_numpy(), df[y_col].to_numpy()
        out[x_col], out[y_col] = c * x - s * y, s * x + c * y
    out["agent_heading"] = df["agent_heading"] + angle
    out["ego_heading"] = df["ego_heading"] + angle
    return out


def test_agent_frame_prediction_does_not_depend_on_compass_direction(mock_trajectory_df):
    """
    Turning the whole scene by 90 degrees must turn the predictions by 90 degrees and nothing else:
    a vehicle going north and one going east are the same case for the agent-frame model.
    """
    train_df = mock_trajectory_df.iloc[:70]
    test_df = mock_trajectory_df.iloc[70:]
    angle = np.pi / 2

    predictor = MLTrajectoryPredictor(model_type="random_forest", n_estimators=20, max_depth=5).fit(train_df)
    preds = predictor.predict_displacements(test_df)["3s"]
    preds_rotated_scene = predictor.predict_displacements(_rotate_scene(test_df, angle))["3s"]

    c, s = np.cos(angle), np.sin(angle)
    expected = np.column_stack([c * preds[:, 0] - s * preds[:, 1], s * preds[:, 0] + c * preds[:, 1]])
    assert np.allclose(preds_rotated_scene, expected, atol=1e-6)


def test_missing_5s_target_is_ignored_not_invented(mock_trajectory_df):
    """Samples without a real 5s future (NaN) are skipped for the 5s model and the 5s metrics."""
    df = mock_trajectory_df.copy()
    df.loc[df.index[::4], ["future_dx_5s", "future_dy_5s"]] = np.nan

    predictor = MLTrajectoryPredictor(model_type="random_forest", n_estimators=20, max_depth=5).fit(df.iloc[:70])
    metrics, preds = evaluate_trajectory_predictor(predictor, df.iloc[70:])

    assert not np.isnan(preds["5s"]).any()
    assert np.isfinite(metrics.fde_5s) and np.isfinite(metrics.ade_5s)


def test_ml_trajectory_predictor_dt(mock_trajectory_df):
    train_df = mock_trajectory_df.iloc[:70]
    test_df = mock_trajectory_df.iloc[70:]

    predictor = MLTrajectoryPredictor(model_type="decision_tree", max_depth=4)
    predictor.fit(train_df)
    metrics, _ = evaluate_trajectory_predictor(predictor, test_df)
    assert metrics.ade_1s > 0.0


def test_ml_trajectory_predictor_gb(mock_trajectory_df):
    train_df = mock_trajectory_df.iloc[:70]
    test_df = mock_trajectory_df.iloc[70:]

    predictor = MLTrajectoryPredictor(model_type="gradient_boosting", max_iter=20, max_depth=3)
    predictor.fit(train_df)
    metrics, preds = evaluate_trajectory_predictor(predictor, test_df)
    assert preds["3s"].shape == (len(test_df), 2)
    assert metrics.ade_1s > 0.0


def test_astar_planner_collision_avoidance():
    # Setup ego path: straight line from x=0 to x=50, y=0
    ego_path = np.column_stack([np.linspace(0, 50, 100), np.zeros(100)])
    planner = AStarTrajectoryPlanner(horizon_steps=20, dt=0.1, max_speed=15.0)

    # Obstacle crossing path at x=20, y moving from -5 to +5
    obs_gt = {101: [(20.0, -5.0 + 0.5 * step) for step in range(25)]}

    # Plan with predicted obstacle
    s_traj, v_traj, a_traj = planner.plan_trajectory(
        ego_init_v=10.0, ego_path_xy=ego_path, predicted_obstacles=obs_gt
    )

    assert len(s_traj) == 21
    assert len(v_traj) == 21
    assert len(a_traj) == 21

    # Evaluate plan
    res = planner.evaluate_plan_against_ground_truth(
        mode="test_eval",
        ego_path_xy=ego_path,
        s_traj=s_traj,
        v_traj=v_traj,
        a_traj=a_traj,
        gt_obstacles=obs_gt,
    )
    assert res.total_travel_distance > 0.0
    assert res.average_speed >= 0.0


def test_maneuver_classifier_rf(mock_trajectory_df):
    train_df = mock_trajectory_df.iloc[:70]
    test_df = mock_trajectory_df.iloc[70:]

    clf = ManeuverClassifier(model_type="random_forest", n_estimators=20, max_depth=5)
    clf.fit(train_df)

    res = evaluate_maneuver_classifier(clf, test_df)
    assert res["accuracy"] >= 0.0
    assert res["f1_macro"] >= 0.0
    assert "report" in res

    preds = clf.predict(test_df)
    assert len(preds) == len(test_df)
    assert set(preds).issubset({"STRAIGHT", "TURN_LEFT", "TURN_RIGHT", "DECELERATING", "ACCELERATING"})


def test_maneuver_classifier_gb(mock_trajectory_df):
    train_df = mock_trajectory_df.iloc[:70]
    test_df = mock_trajectory_df.iloc[70:]

    clf = ManeuverClassifier(model_type="gradient_boosting", max_iter=20, max_depth=3)
    clf.fit(train_df)

    res = evaluate_maneuver_classifier(clf, test_df)
    assert res["accuracy"] >= 0.0
    assert res["f1_macro"] >= 0.0


def test_pandas_feature_pipeline_split(mock_trajectory_df):
    X, y_reg, y_cls, groups, metadata = PandasFeaturePipeline.get_feature_target_split(mock_trajectory_df)

    assert X.shape[1] == len(PandasFeaturePipeline.FEATURE_COLS)
    assert y_reg.shape[1] == len(PandasFeaturePipeline.TARGET_REGRESSION_COLS)
    assert len(y_cls) == len(mock_trajectory_df)
    assert len(groups) == len(mock_trajectory_df)
    assert metadata.shape[1] == len(PandasFeaturePipeline.METADATA_COLS)

    # Check scenario-based split
    df_train, df_test = PandasFeaturePipeline.create_scenario_based_split(mock_trajectory_df, test_size=0.3)
    train_scenarios = set(df_train["scenario_id"].unique())
    test_scenarios = set(df_test["scenario_id"].unique())
    # Zero leakage between scenarios
    assert len(train_scenarios.intersection(test_scenarios)) == 0



def test_predictor_accepts_samples_without_lead_columns(mock_trajectory_df):
    """Tables extracted before the lead-vehicle features existed must still train and predict."""
    old_table = mock_trajectory_df.drop(columns=["lead_gap", "lead_speed", "lead_closing_speed"])
    with pytest.warns(UserWarning, match="Lead-vehicle columns are missing"):
        predictor = MLTrajectoryPredictor(model_type="decision_tree", max_depth=3).fit(old_table)
    with pytest.warns(UserWarning):
        displacements = predictor.predict_displacements(old_table)
    assert displacements["3s"].shape == (len(old_table), 2)
    assert np.isfinite(displacements["3s"]).all()


def test_check_obb_collision_sat():
    # 1. Parallel vehicles in adjacent lanes (3.5m lateral distance): should NOT collide
    assert not check_obb_collision(
        ax=0.0, ay=0.0, a_head=0.0, a_l=4.8, a_w=2.0,
        bx=0.0, by=3.5, b_head=0.0, b_l=4.8, b_w=2.0,
        safety_margin=0.1
    )

    # 2. Side-by-side vehicle with only 1.8m lateral gap: SHOULD collide
    assert check_obb_collision(
        ax=0.0, ay=0.0, a_head=0.0, a_l=4.8, a_w=2.0,
        bx=0.0, by=1.8, b_head=0.0, b_l=4.8, b_w=2.0,
        safety_margin=0.1
    )

    # 3. In-lane vehicle ahead by 3.0m (bumper overlap): SHOULD collide
    assert check_obb_collision(
        ax=0.0, ay=0.0, a_head=0.0, a_l=4.8, a_w=2.0,
        bx=3.0, by=0.0, b_head=0.0, b_l=4.8, b_w=2.0,
        safety_margin=0.1
    )

    # 4. In-lane vehicle ahead by 6.0m: should NOT collide
    assert not check_obb_collision(
        ax=0.0, ay=0.0, a_head=0.0, a_l=4.8, a_w=2.0,
        bx=6.0, by=0.0, b_head=0.0, b_l=4.8, b_w=2.0,
        safety_margin=0.1
    )


def test_compute_wilson_score_interval():
    # 0 out of 100
    rate, lower, upper = compute_wilson_score_interval(0, 100)
    assert rate == 0.0
    assert 0.0 <= lower <= upper <= 5.0

    # 5 out of 100
    rate, lower, upper = compute_wilson_score_interval(5, 100)
    assert rate == 5.0
    assert 1.0 <= lower < 5.0 < upper <= 12.0

    # 50 out of 100
    rate, lower, upper = compute_wilson_score_interval(50, 100)
    assert rate == 50.0
    assert 40.0 <= lower < 50.0 < upper <= 60.0


def test_regression_metrics_mae_rmse_r2(mock_trajectory_df):
    train_df = mock_trajectory_df.iloc[:70]
    test_df = mock_trajectory_df.iloc[70:]

    pred = MLTrajectoryPredictor(model_type="decision_tree", max_depth=4)
    pred.fit(train_df)
    metrics, preds = evaluate_trajectory_predictor(pred, test_df)

    assert metrics.mae >= 0.0
    assert metrics.rmse >= 0.0
    assert -10.0 <= metrics.r2 <= 1.0
    assert metrics.mae_3s >= 0.0
    assert metrics.rmse_3s >= 0.0


@pytest.mark.parametrize("model_type", ["gradient_boosting", "random_forest"])
def test_tune_trajectory_predictor(mock_trajectory_df, monkeypatch, model_type):
    train_df = mock_trajectory_df.iloc[:60].copy()
    train_df.loc[train_df.index[0], ["future_dx_3s", "future_dy_3s"]] = np.nan
    validation_df = mock_trajectory_df.iloc[60:80]
    test_df = mock_trajectory_df.iloc[80:]
    original_fit = RandomizedSearchCV.fit

    def check_search_groups(search, X, y, *, groups):
        assert isinstance(search.cv, GroupKFold)
        assert groups.tolist() == train_df["scenario_id"].iloc[1:].tolist()
        return original_fit(search, X, y, groups=groups)

    monkeypatch.setattr(RandomizedSearchCV, "fit", check_search_groups)

    tuned_model, best_params = tune_trajectory_predictor(
        train_df,
        model_type=model_type,
        n_iter=1,
        cv=2,
        random_state=17,
        df_refit=pd.concat([train_df, validation_df]),
    )
    assert best_params
    for model in tuned_model.models.values():
        estimator = model.estimator if model_type == "gradient_boosting" else model
        actual_params = estimator.get_params()
        assert {key: actual_params[key] for key in best_params} == best_params
        assert actual_params["random_state"] == 17

    metrics, _ = evaluate_trajectory_predictor(tuned_model, test_df)
    assert metrics.mae >= 0.0
    assert metrics.ade_3s >= 0.0


def test_load_benchmark_splits_preserves_held_out_scenarios(tmp_path):
    for name, ids in [("train", ["001", "001"]), ("val", ["002"]), ("test", ["003"])]:
        pd.DataFrame({"scenario_id": ids}).to_csv(tmp_path / f"{name}.csv", index=False)

    train, val, test = load_benchmark_splits(tmp_path)
    assert train["scenario_id"].tolist() == ["001", "001"]
    assert val["scenario_id"].tolist() == ["002"]
    assert test["scenario_id"].tolist() == ["003"]

    val.to_csv(tmp_path / "test.csv", index=False)
    with pytest.raises(ValueError, match=r"val\.csv and test\.csv share"):
        load_benchmark_splits(tmp_path)


def test_spatiotemporal_2d_frenet_astar_evasion():
    path_len = 60.0
    s_pts = np.linspace(0, path_len, 60)
    ego_path = np.column_stack([s_pts, np.zeros_like(s_pts)])

    # Stationary obstacle right in the center lane at s=25m
    obs = {1: [(25.0, 0.0)] * 31}
    planner = AStarTrajectoryPlanner(horizon_steps=30, dt=0.1, max_speed=15.0)

    # 1D A* along centerline cannot evade laterally, must slow down/stop
    s_1d, v_1d, a_1d = planner.plan_trajectory(8.0, ego_path, obs)
    res_1d = planner.evaluate_plan_against_ground_truth(
        mode="1D", ego_path_xy=ego_path, s_traj=s_1d, v_traj=v_1d, a_traj=a_1d, gt_obstacles=obs
    )

    # 2D Frenet A* can change lane (evade laterally)
    s_2d, v_2d, a_2d, d_2d = planner.plan_trajectory_2d(
        ego_init_v=8.0, ego_path_xy=ego_path, predicted_obstacles=obs
    )
    res_2d = planner.evaluate_plan_against_ground_truth(
        mode="2D_Frenet", ego_path_xy=ego_path, s_traj=s_2d, v_traj=v_2d, a_traj=a_2d, gt_obstacles=obs, d_traj=d_2d
    )

    assert len(s_2d) == 31
    assert len(d_2d) == 31
    # 2D planner executed a lateral maneuver
    assert res_2d.max_lateral_displacement > 0.5
    # 2D planner maintained higher speed / progress than 1D
    assert res_2d.total_travel_distance >= res_1d.total_travel_distance


def test_planning_baselines_dijkstra_and_greedy():
    ego_path = np.column_stack([np.linspace(0, 50, 50), np.zeros(50)])
    obs = {1: [(20.0, 0.0)] * 31}

    dijkstra = DijkstraTrajectoryPlanner(horizon_steps=20, dt=0.1)
    greedy = GreedyTrajectoryPlanner(horizon_steps=20, dt=0.1)

    s_d, v_d, a_d = dijkstra.plan_trajectory(8.0, ego_path, obs)
    s_g, v_g, a_g = greedy.plan_trajectory(8.0, ego_path, obs)

    assert len(s_d) == 21
    assert len(s_g) == 21
    assert dijkstra.last_expansions > 0
    assert greedy.last_expansions > 0


def test_traffic_light_and_pedestrian_features(mock_trajectory_df):
    """Verifies that traffic light and pedestrian interaction features are properly handled in the ML pipeline."""
    # 1. Feature columns inclusion
    new_cols = [
        "traffic_light_dist",
        "is_red_light_ahead",
        "nearest_pedestrian_dist",
        "pedestrian_ahead_dist",
        "pedestrian_crossing",
        "dist_to_crosswalk",
    ]
    for col in new_cols:
        assert col in PandasFeaturePipeline.FEATURE_COLS
        assert col in PandasFeaturePipeline.AGENT_FRAME_FEATURE_COLS

    # 2. Model training and prediction with these features
    train_df = mock_trajectory_df.iloc[:70]
    test_df = mock_trajectory_df.iloc[70:]

    predictor = MLTrajectoryPredictor(model_type="random_forest", n_estimators=10, max_depth=4)
    predictor.fit(train_df)
    preds = predictor.predict_displacements(test_df)
    assert preds["3s"].shape == (len(test_df), 2)

    # 3. Backward compatibility when context columns are omitted
    legacy_df = mock_trajectory_df.drop(columns=new_cols)
    legacy_features = PandasFeaturePipeline.add_agent_frame_features(legacy_df)
    for col in new_cols:
        assert col in legacy_features.columns
        if "dist" in col:
            assert (legacy_features[col] == 100.0).all()
        elif "is_red" in col or "crossing" in col:
            assert (legacy_features[col] == 0.0).all()






# --- Per-scene planning (src/planning/benchmark_planning.py) -----------------------------

from src.planning.benchmark_planning import (  # noqa: E402
    PLAN_MODES,
    PREDICTION_SOURCES,
    UI_PLAN_MODES,
    build_ego_path,
    build_obstacle_predictions,
    make_planners,
    plan_scene,
    select_critical_scenes,
)


@pytest.fixture
def one_scene(mock_trajectory_df):
    """All obstacles of one (scenario_id, current_time_step) group, ego in front of them."""
    scene = mock_trajectory_df[mock_trajectory_df["scenario_id"] == "scen_0"].copy()
    scene["ego_x"], scene["ego_y"], scene["ego_heading"], scene["ego_speed"] = 0.0, 0.0, 0.0, 8.0
    return scene


def test_build_ego_path_is_a_straight_line_along_the_heading():
    row = pd.Series({"ego_x": 10.0, "ego_y": -5.0, "ego_heading": np.pi / 2})
    path = build_ego_path(row, length=60.0, n=61)
    assert path.shape == (61, 2)
    np.testing.assert_allclose(path[0], [10.0, -5.0])
    np.testing.assert_allclose(path[-1], [10.0, 55.0], atol=1e-9)


def test_build_obstacle_predictions_sources(one_scene):
    predictions, headings = build_obstacle_predictions(one_scene)
    assert set(predictions) == set(PREDICTION_SOURCES)
    assert set(headings) == set(one_scene["track_id"].astype(int))

    for _, row in one_scene.iterrows():
        tid = int(row["track_id"])
        x0, y0 = row["agent_x"], row["agent_y"]
        for source in PREDICTION_SOURCES:
            assert len(predictions[source][tid]) == 31

        # reactive: the obstacle does not move
        assert all(p == (x0, y0) for p in predictions["reactive"][tid])
        # cv: straight line at the current velocity
        cv = np.array(predictions["cv"][tid])
        k = np.arange(31)
        np.testing.assert_allclose(cv[:, 0], x0 + row["agent_vx"] * 0.1 * k)
        np.testing.assert_allclose(cv[:, 1], y0 + row["agent_vy"] * 0.1 * k)
        # oracle: passes through the recorded positions at +1 s and +3 s
        oracle = predictions["oracle"][tid]
        np.testing.assert_allclose(oracle[10], (x0 + row["future_dx_1s"], y0 + row["future_dy_1s"]))
        np.testing.assert_allclose(oracle[30], (x0 + row["future_dx_3s"], y0 + row["future_dy_3s"]))
        # without a model, ml falls back to constant velocity
        assert predictions["ml"][tid] == predictions["cv"][tid]


def test_ml_prediction_of_a_scene_matches_one_row_at_a_time(mock_trajectory_df, one_scene):
    model = MLTrajectoryPredictor(model_type="gradient_boosting", max_iter=20, max_depth=3)
    model.fit(mock_trajectory_df)
    predictions, _ = build_obstacle_predictions(one_scene, model)
    for _, row in one_scene.iterrows():
        single = model.predict_displacements(pd.DataFrame([row]))
        ml = predictions["ml"][int(row["track_id"])]
        np.testing.assert_allclose(ml[10], (row["agent_x"] + single["1s"][0, 0], row["agent_y"] + single["1s"][0, 1]))
        np.testing.assert_allclose(ml[30], (row["agent_x"] + single["3s"][0, 0], row["agent_y"] + single["3s"][0, 1]))


def test_select_critical_scenes_keeps_scenes_with_an_obstacle_ahead(mock_trajectory_df):
    df = mock_trajectory_df.copy()
    df["distance_to_ego"], df["rel_y"], df["rel_x"] = 40.0, 0.0, 10.0  # nothing close
    df.loc[df["scenario_id"] == "scen_3", "distance_to_ego"] = 10.0  # one scene with an obstacle ahead
    scenes = select_critical_scenes(df)
    assert [s["scenario_id"].iloc[0] for s in scenes] == ["scen_3"]


def test_plan_scene_runs_every_mode(one_scene):
    results = plan_scene(make_planners(), one_scene)
    assert list(results) == [m.name for m in PLAN_MODES]
    for mode in PLAN_MODES:
        res = results[mode.name]
        assert len(res.trajectory_s) == 31
        if mode.mode_id == "ml_2d":
            assert len(res.trajectory_d) == len(res.trajectory_s)  # one lateral offset per step
        else:
            assert all(d == 0.0 for d in res.trajectory_d)  # 1D modes never leave the path
            assert res.max_lateral_displacement == 0.0


def test_plan_scene_with_a_subset_of_modes(one_scene):
    results = plan_scene(make_planners(), one_scene, modes=UI_PLAN_MODES)
    assert [m.mode_id for m in UI_PLAN_MODES] == ["reactive", "cv", "ml", "ml_2d", "oracle"]
    assert list(results) == [m.name for m in UI_PLAN_MODES]


# --- Uncertainty cone (QuantileTrajectoryPredictor) -------------------------------------

from src.models.trajectory_predictor import QuantileTrajectoryPredictor, interval_coverage  # noqa: E402


def _noisy_samples(n, seed):
    """Synthetic obstacles whose future is constant velocity plus Gaussian noise (sd 0.6 m at 1 s, 1.5 m at 3 s)."""
    rng = np.random.default_rng(seed)
    heading = rng.uniform(-np.pi, np.pi, n)
    speed = rng.uniform(2, 15, n)
    vx, vy = speed * np.cos(heading), speed * np.sin(heading)
    df = pd.DataFrame({
        "scenario_id": [f"s{i // 20}" for i in range(n)],
        "agent_heading": heading, "agent_vx": vx, "agent_vy": vy, "agent_speed": speed,
        "agent_accel_est": rng.normal(0, 1, n), "yaw_rate_1s": rng.normal(0, 0.05, n),
        "past_dx_1s": vx + rng.normal(0, 0.2, n), "past_dy_1s": vy + rng.normal(0, 0.2, n),
        "past_speed_mean": speed, "lead_gap": rng.uniform(5, 100, n), "lead_speed": rng.uniform(0, 15, n),
        "lead_closing_speed": rng.normal(0, 2, n), "rel_x": rng.uniform(-30, 30, n), "rel_y": rng.uniform(-10, 10, n),
        "rel_vx": rng.normal(0, 2, n), "rel_vy": rng.normal(0, 1, n), "rel_heading": rng.normal(0, 0.3, n),
        "distance_to_ego": rng.uniform(2, 50, n), "closing_speed": rng.normal(0, 2, n), "ttc": rng.uniform(1, 50, n),
        "azimuth_angle": rng.uniform(-np.pi, np.pi, n), "ego_speed": rng.uniform(0, 15, n),
    })
    for horizon, sd in ((1, 0.6), (3, 1.5), (5, 2.5)):
        df[f"future_dx_{horizon}s"] = vx * horizon + rng.normal(0, sd, n)
        df[f"future_dy_{horizon}s"] = vy * horizon + rng.normal(0, sd, n)
    return df


def test_quantile_predictor_bounds_are_ordered():
    train = _noisy_samples(600, seed=1)
    model = QuantileTrajectoryPredictor(max_iter=30, max_depth=3).fit(train)
    intervals = model.predict_intervals(_noisy_samples(200, seed=2))
    assert set(intervals) == {"1s", "3s"}
    for horizon in intervals.values():
        for lo, hi in horizon.values():
            assert lo.shape == (200,)
            assert np.all(lo <= hi)


def test_quantile_predictor_covers_about_80_percent():
    model = QuantileTrajectoryPredictor(max_iter=60, max_depth=3, learning_rate=0.1).fit(_noisy_samples(3000, seed=3))
    coverage = interval_coverage(model, _noisy_samples(1500, seed=4))
    assert list(coverage["horizon_s"]) == [1, 3]
    for col in ("coverage_fwd", "coverage_lat"):
        assert coverage[col].between(0.72, 0.88).all(), coverage
    # both axes at once: about 0.8 * 0.8 when the two errors are independent
    assert coverage["coverage_both"].between(0.55, 0.75).all(), coverage
    # the 3 s interval is wider than the 1 s one
    iv = model.predict_intervals(_noisy_samples(100, seed=5))
    width_1 = np.mean(iv["1s"]["fwd"][1] - iv["1s"]["fwd"][0])
    width_3 = np.mean(iv["3s"]["fwd"][1] - iv["3s"]["fwd"][0])
    assert width_3 > width_1


def test_quantile_predictor_rejects_bad_quantiles():
    with pytest.raises(ValueError):
        QuantileTrajectoryPredictor(quantiles=(0.9, 0.1))


def test_conformal_calibration_restores_coverage_of_an_overfitted_model():
    # Deep trees with small leaves on few samples: the raw intervals are too narrow.
    model = QuantileTrajectoryPredictor(max_iter=150, max_depth=8, min_samples_leaf=3, learning_rate=0.2)
    model.fit(_noisy_samples(600, seed=6))
    test = _noisy_samples(2000, seed=8)
    raw = interval_coverage(model, test, calibrated=False)
    model.calibrate(_noisy_samples(1500, seed=7))
    calibrated = interval_coverage(model, test)
    assert (raw["coverage_fwd"] < 0.75).all(), raw
    for col in ("coverage_fwd", "coverage_lat"):
        assert calibrated[col].between(0.76, 0.86).all(), calibrated
    assert set(model.margins) == {(1, 0), (1, 1), (3, 0), (3, 1)}
    # predict_intervals(calibrated=False) ignores the margins
    raw_again = interval_coverage(model, test, calibrated=False)
    pd.testing.assert_frame_equal(raw, raw_again)


def test_coarse_state_grid_hides_braking_and_a_finer_one_stops_in_time():
    """The benchmark's 0.5 m/s grid cannot accumulate braking; 0.1 m/s can (sandbox setting)."""
    path = np.column_stack([np.arange(61, dtype=float), np.zeros(61)])
    stop = {1: [(30.0, 0.0)] * 31}  # stopped obstacle 30 m ahead, ego at 10 m/s
    coarse = AStarTrajectoryPlanner(horizon_steps=30, dt=0.1, max_speed=12.5)
    s, v, _ = coarse.plan_trajectory(10.0, path, stop)
    assert min(v) >= 9.7 - 1e-9  # it never slows below 9.7 m/s, and runs into the obstacle
    fine = AStarTrajectoryPlanner(horizon_steps=30, dt=0.1, max_speed=12.5, max_expansions=20000, state_resolution=(0.5, 0.1))
    s, v, _ = fine.plan_trajectory(10.0, path, stop)
    assert max(s) < 30 - 3.5  # keeps the 3.5 m clearance
    assert v[-1] < 8.0


def test_benchmark_planner_keeps_the_initial_speed_and_the_sandbox_settings_drive():
    """Without a speed term the cheapest plan never accelerates; w_speed + terminal_braking drive and stop."""
    path = np.column_stack([np.arange(61, dtype=float), np.zeros(61)])
    bench = AStarTrajectoryPlanner(horizon_steps=30, dt=0.1, max_speed=12.0)
    assert bench.plan_trajectory(0.0, path, {})[1][-1] == 0.0  # a stopped ego never starts
    sandbox = dict(horizon_steps=30, dt=0.1, max_speed=12.0, max_expansions=20000, state_resolution=(0.5, 0.1), w_speed=0.3, terminal_braking=True)
    s, v, _ = AStarTrajectoryPlanner(**sandbox).plan_trajectory(0.0, path, {})
    assert v[-1] > 4.0  # starts from rest
    s, v, _ = AStarTrajectoryPlanner(**sandbox).plan_trajectory(10.0, path, {1: [(30.0, 0.0)] * 31})
    assert s[-1] + v[-1] ** 2 / (2 * 3.0) <= 30 - 3.5 + 1e-6  # can still stop before the red light
