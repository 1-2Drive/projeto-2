#!/usr/bin/env python3
"""
Does the vehicle model predict better with the traffic-signal features?

Trains the tuned HistGB twice with the procedure of the sandbox server (src/models/benchmark_models.py:
the same scenario split, its own hyperparameter search each time), once without the signal columns
(they read as "no signal ahead") and once with them, and compares the errors on the same test
samples, overall and by situation (red / green light near, no signal). Constant velocity is the
reference. Prints only; writes nothing.

Usage: python scripts/evaluate_signal_features.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.features.pandas_feature_pipeline import SIGNAL_COLS, PandasFeaturePipeline
from src.models.trajectory_predictor import ConstantVelocityPredictor, tune_trajectory_predictor

SAMPLES = ROOT / "data" / "processed" / "predict_to_plan_samples.csv"


def situation(df: pd.DataFrame) -> pd.Series:
    near = df["signal_dist"] < 30
    return pd.Series(
        np.select(
            [df["signal_dist"] >= 100, (df["signal_stop"] == 1) & near, df["signal_stop"] == 1, (df["signal_go"] == 1) & near, df["signal_go"] == 1],
            ["no signal", "red < 30 m", "red 30-80 m", "green < 30 m", "green 30-80 m"],
            "yellow / unknown",
        ),
        index=df.index,
    )


def errors(predictor, df: pd.DataFrame) -> pd.DataFrame:
    preds = predictor.predict_displacements(df)
    out = pd.DataFrame(index=df.index)
    for h in ("1s", "3s"):
        out[f"fde_{h}"] = np.linalg.norm(preds[h] - df[[f"future_dx_{h}", f"future_dy_{h}"]].to_numpy(), axis=1)
    out["ade_3s"] = (out["fde_1s"] + out["fde_3s"]) / 2
    return out


def main():
    df = pd.read_csv(SAMPLES, dtype={"scenario_id": str})
    missing = [c for c in SIGNAL_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"{SAMPLES.name} has no {missing}: run scripts/add_signal_features.py first")
    df_train, df_test = PandasFeaturePipeline.create_scenario_based_split(df, test_size=0.25, random_state=42)
    print(f"Train: {len(df_train)} samples ({df_train['scenario_id'].nunique()} scenarios); "
          f"test: {len(df_test)} samples ({df_test['scenario_id'].nunique()} scenarios)")

    results = {"Constant velocity": errors(ConstantVelocityPredictor(), df_test)}
    for name, drop in (("HistGB without signals", SIGNAL_COLS), ("HistGB with signals", [])):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the "signal columns are missing" warning, on purpose here
            model, params = tune_trajectory_predictor(df_train.drop(columns=drop), model_type="gradient_boosting", n_iter=10, cv=3, random_state=42)
            results[name] = errors(model, df_test.drop(columns=drop))
        print(f"{name}: {params}")

    groups = situation(df_test)
    rows = []
    for name, err in results.items():
        row = {"model": name, "ADE 3s": err["ade_3s"].mean(), "FDE 1s": err["fde_1s"].mean(), "FDE 3s": err["fde_3s"].mean()}
        for g in ["red < 30 m", "red 30-80 m", "green < 30 m", "green 30-80 m", "no signal"]:
            row[f"FDE 3s | {g}"] = err.loc[groups == g, "fde_3s"].mean()
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model").round(3)
    print("\nTest samples by situation:", groups.value_counts().to_dict())
    print(table.T.to_string())
    base, new = results["HistGB without signals"], results["HistGB with signals"]
    print("\nChange of FDE 3s with the signals (negative = better):")
    for g in ["all", "red < 30 m", "red 30-80 m", "green < 30 m", "green 30-80 m", "no signal"]:
        mask = np.ones(len(groups), bool) if g == "all" else (groups == g).to_numpy()
        b, n = base["fde_3s"].to_numpy()[mask].mean(), new["fde_3s"].to_numpy()[mask].mean()
        print(f"  {g:14s} {b:6.3f} -> {n:6.3f} m  ({(n - b) / b:+.1%}, {mask.sum()} samples)")


if __name__ == "__main__":
    main()
