"""Will a vehicle approaching a stop sign stop at it? (data/processed/stop_sign_samples.csv)

A gradient-boosted classifier on the kinematics of the approach; the decision threshold is the one
with the best F1 on out-of-fold predictions (scenario-grouped). When it says "stops", the
vehicle's predicted trajectory brakes uniformly to a standstill at the sign.
"""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from src.preprocessing.stop_sign_extractor import FEATURES


def _features(df: pd.DataFrame) -> np.ndarray:
    """Features from the same observation window used in training and in City."""
    return np.column_stack([
        df[FEATURES].to_numpy(),
        df["sign_fwd"] / df["speed"].clip(lower=0.5),
        df["accel_1s"] / df["speed_1s_ago"].clip(lower=0.5),
        df["sign_fwd"] - df["speed"] ** 2 / 6,
        df["sign_lat"].abs(),
        df["heading_change"].abs(),
    ])


class StopSignModel:
    def __init__(self, threshold: float = 0.5):
        self.model = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.08, min_samples_leaf=20, l2_regularization=1.0, random_state=42)
        self.threshold = threshold

    def fit(self, df: pd.DataFrame) -> "StopSignModel":
        self.model.fit(_features(df), df["stops_5s"].to_numpy())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(_features(df))[:, 1]


def cross_validate_stop_signs(df: pd.DataFrame, n_splits: int = 5) -> Tuple[np.ndarray, dict]:
    oof = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=n_splits).split(df, groups=df["scenario_id"].to_numpy()):
        oof[te] = StopSignModel().fit(df.iloc[tr]).predict_proba(df.iloc[te])
    y = df["stops_5s"].to_numpy()
    grid = np.linspace(0.05, 0.95, 19)
    f1s = [f1_score(y, oof > t) for t in grid]
    best = float(grid[int(np.argmax(f1s))])
    # baseline without learning: "stops if it is slow and close"
    rule = (df["speed"] < 3.0).to_numpy()
    return oof, {"auc": float(roc_auc_score(y, oof)), "f1": float(max(f1s)), "threshold": best, "f1_rule_slow": float(f1_score(y, rule)), "positives": float(y.mean())}


def train_stop_sign_model(df: pd.DataFrame) -> StopSignModel:
    _, info = cross_validate_stop_signs(df)
    return StopSignModel(info["threshold"]).fit(df)
