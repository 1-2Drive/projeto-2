"""ML speed forecaster for the trip mode, trained on the Waymo vehicle samples.

Target: the mean speed of a vehicle over the next 5 s (displacement / 5). Features describe the
vehicle and the gap to its leader. Evaluation uses a grouped CV by scenario against the
persistence baseline (the speed stays the same).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

FEATURES = ["agent_speed", "past_speed_mean", "agent_accel_est", "lead_gap", "lead_speed", "lead_closing_speed"]
SAMPLES = Path("data/processed/predict_to_plan_samples.csv")


def _prepare(df: pd.DataFrame):
    v = df[df["object_type"] == 1].dropna(subset=FEATURES + ["future_agent_dx_5s", "future_agent_dy_5s"])
    y = np.hypot(v["future_agent_dx_5s"], v["future_agent_dy_5s"]) / 5.0
    return v[FEATURES].to_numpy(float), y.to_numpy(float), v["scenario_id"].to_numpy()


def _new_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=4, l2_regularization=1.0, random_state=0)


@dataclass
class TrafficModel:
    model: HistGradientBoostingRegressor
    metrics: Dict[str, float]

    def predict(self, speed, past_mean, accel, gap, lead_speed, closing) -> np.ndarray:
        x = np.column_stack([speed, past_mean, accel, gap, lead_speed, closing]).astype(float)
        return np.clip(self.model.predict(x), 0.0, None)


def train_traffic_model(samples: Path = SAMPLES, folds: int = 5) -> TrafficModel:
    x, y, g = _prepare(pd.read_csv(samples))
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(n_splits=folds).split(x, y, g):
        pred[te] = _new_model().fit(x[tr], y[tr]).predict(x[te])
    base = x[:, 0]
    mae, base_mae = mean_absolute_error(y, pred), mean_absolute_error(y, base)
    metrics = {
        "model": "HistGradientBoosting (CV por cenário)",
        "samples": int(len(y)),
        "mae_kmh": float(mae * 3.6),
        "baseline_mae_kmh": float(base_mae * 3.6),
        "r2": float(r2_score(y, pred)),
        "improvement_pct": float(100.0 * (base_mae - mae) / base_mae),
    }
    return TrafficModel(_new_model().fit(x, y), metrics)
