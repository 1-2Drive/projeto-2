"""
The trained models of the Predict-to-Plan benchmark, built exactly as scripts/run_predict_to_plan.py
builds them: the same scenario split, the same HistGradientBoosting tuning, and the 80% interval
fitted on 80% of the training scenes and calibrated on the other 20%.

Used by scripts/export_web_scenarios.py (3D UI replay) and scripts/serve_sandbox.py (closed loop).
"""

from dataclasses import dataclass
from typing import Any, Dict, Set

import pandas as pd

from src.features.pandas_feature_pipeline import PandasFeaturePipeline
from src.models.trajectory_predictor import (
    MLTrajectoryPredictor,
    QuantileTrajectoryPredictor,
    tune_trajectory_predictor,
)


@dataclass
class BenchmarkModels:
    ml: MLTrajectoryPredictor  # the tuned HistGB the planner uses
    quantile: QuantileTrajectoryPredictor  # calibrated 80% interval (uncertainty cone)
    best_params: Dict[str, Any]
    train_ids: Set[str]  # scenarios of the training split
    df_test: pd.DataFrame  # test split, for the coverage check


def for_single_requests(models: BenchmarkModels) -> BenchmarkModels:
    """
    Predicts in one thread: with a handful of rows per call (live decisions), the thread pool of
    MultiOutputRegressor(n_jobs=-1) costs more than it saves. The predictions are the same.
    """
    for horizon_model in models.ml.models.values():
        if hasattr(horizon_model, "n_jobs"):
            horizon_model.n_jobs = 1
    return models


def train_benchmark_models(df_samples: pd.DataFrame, verbose: bool = True) -> BenchmarkModels:
    df_train, df_test = PandasFeaturePipeline.create_scenario_based_split(df_samples, test_size=0.25, random_state=42)
    if verbose:
        print(f"  Train: {len(df_train)} samples from {df_train['scenario_id'].nunique()} scenarios; "
              f"test: {len(df_test)} samples from {df_test['scenario_id'].nunique()} scenarios")
        print("  Tuning HistGradientBoosting (RandomizedSearchCV, as in run_predict_to_plan.py)...")
    ml, best_params = tune_trajectory_predictor(df_train, model_type="gradient_boosting", n_iter=10, cv=3, random_state=42)
    if verbose:
        print(f"  Best hyperparameters: {best_params}")
    df_fit, df_cal = PandasFeaturePipeline.create_scenario_based_split(df_train, test_size=0.2, random_state=42)
    quantile = QuantileTrajectoryPredictor(**best_params).fit(df_fit).calibrate(df_cal)
    return BenchmarkModels(ml, quantile, best_params, set(df_train["scenario_id"]), df_test)
