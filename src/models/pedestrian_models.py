"""Pedestrian models: will the pedestrian be on a crosswalk within 3 s, and where will they be.

Both are trained on data/processed/pedestrian_samples.csv (see scripts/preprocess_pedestrians.py).
The features are computed the same way offline and in the live sandbox, see ``features_from``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

FEATURES = [
    "agent_speed", "past_dx_1s", "past_dy_1s", "past_speed_mean", "past_heading_change",
    "crosswalk_dist", "in_crosswalk", "crosswalk_closing_speed", "crosswalk_alignment", "lane_dist",
    "rel_x", "rel_y", "distance_to_ego", "ego_speed",
]
HORIZONS = {"1s": 1.0, "3s": 3.0, "5s": 5.0}
TARGETS = [f"future_agent_d{a}_{h}" for h in HORIZONS for a in "xy"]


def cv_displacement(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Constant velocity in the pedestrian's frame (x along the velocity): the baseline."""
    speed = df["agent_speed"].to_numpy()
    return {h: np.column_stack([speed * t, np.zeros(len(df))]) for h, t in HORIZONS.items()}


class PedestrianCrossingModel:
    """Probability that the pedestrian is on a crosswalk at some moment in the next 3 s."""

    def __init__(self, **kwargs):
        self.model = HistGradientBoostingClassifier(
            max_iter=kwargs.get("max_iter", 150), max_depth=kwargs.get("max_depth", 5),
            learning_rate=kwargs.get("learning_rate", 0.08), min_samples_leaf=kwargs.get("min_samples_leaf", 20),
            random_state=42,
        )

    def fit(self, df: pd.DataFrame):
        self.model.fit(df[FEATURES].to_numpy(), df["cross_3s"].to_numpy())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[FEATURES].to_numpy())[:, 1]


class PedestrianTrajectoryModel:
    """Displacement at 1, 3 and 5 s in the pedestrian's frame, learned as a correction to constant velocity."""

    def __init__(self, **kwargs):
        self.params = dict(
            max_iter=kwargs.get("max_iter", 120), max_depth=kwargs.get("max_depth", 5),
            learning_rate=kwargs.get("learning_rate", 0.08), min_samples_leaf=kwargs.get("min_samples_leaf", 20),
            random_state=42,
        )
        self.models: Dict[str, HistGradientBoostingRegressor] = {}

    @staticmethod
    def _residuals(df: pd.DataFrame) -> pd.DataFrame:
        cv = cv_displacement(df)
        out = {}
        for h in HORIZONS:
            out[f"future_agent_dx_{h}"] = df[f"future_agent_dx_{h}"].to_numpy() - cv[h][:, 0]
            out[f"future_agent_dy_{h}"] = df[f"future_agent_dy_{h}"].to_numpy() - cv[h][:, 1]
        return pd.DataFrame(out)

    def fit(self, df: pd.DataFrame):
        res = self._residuals(df)
        for name in TARGETS:
            ok = res[name].notna().to_numpy()
            self.models[name] = HistGradientBoostingRegressor(**self.params).fit(df.loc[ok, FEATURES].to_numpy(), res.loc[ok, name].to_numpy())
        return self

    def predict_displacements(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        cv = cv_displacement(df)
        x = df[FEATURES].to_numpy()
        return {
            h: cv[h] + np.column_stack([self.models[f"future_agent_dx_{h}"].predict(x), self.models[f"future_agent_dy_{h}"].predict(x)])
            for h in HORIZONS
        }


def trajectory_errors(pred: Dict[str, np.ndarray], df: pd.DataFrame) -> Dict[str, float]:
    out = {}
    for h in HORIZONS:
        true = df[[f"future_agent_dx_{h}", f"future_agent_dy_{h}"]].to_numpy()
        ok = ~np.isnan(true).any(axis=1)
        out[f"fde_{h}"] = float(np.linalg.norm(pred[h][ok] - true[ok], axis=1).mean())
    return out


def baseline_crossing_rule(df: pd.DataFrame) -> np.ndarray:
    """What a fixed rule would do: on the crosswalk, or heading to it and close. Only used as a reference."""
    return ((df["in_crosswalk"] == 1) | ((df["crosswalk_dist"] < 4.0) & (df["crosswalk_closing_speed"] > 0.3))).to_numpy().astype(int)


def cross_validate_pedestrians(df: pd.DataFrame, n_splits: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Scenario-grouped K-fold.

    The classifier is scored only on pedestrians that are not on a crosswalk yet: for the others
    the answer is already visible in the features. Trajectories use every pedestrian.
    """
    groups = df["scenario_id"].to_numpy()
    cls = {"Modelo (HistGB)": [], "Regra fixa": []}
    traj = {"Velocidade constante": [], "Modelo (HistGB)": []}
    for tr, te in GroupKFold(n_splits=n_splits).split(df, groups=groups):
        a, b = df.iloc[tr], df.iloc[te]
        approaching = b[b["in_crosswalk"] == 0]
        y = approaching["cross_3s"].to_numpy()
        p = PedestrianCrossingModel().fit(a).predict_proba(approaching)
        cls["Modelo (HistGB)"].append([roc_auc_score(y, p), average_precision_score(y, p), f1_score(y, p > 0.3)])
        r = baseline_crossing_rule(approaching)
        cls["Regra fixa"].append([np.nan, np.nan, f1_score(y, r)])
        traj["Velocidade constante"].append(list(trajectory_errors(cv_displacement(b), b).values()))
        traj["Modelo (HistGB)"].append(list(trajectory_errors(PedestrianTrajectoryModel().fit(a).predict_displacements(b), b).values()))
    c = pd.DataFrame([{"modelo": k, **dict(zip(["AUC", "AP", "F1 (limiar 0.3)"], np.mean(v, axis=0).round(3)))} for k, v in cls.items()])
    t = pd.DataFrame([{"modelo": k, **dict(zip(["FDE 1 s", "FDE 3 s", "FDE 5 s"], np.mean(v, axis=0).round(2)))} for k, v in traj.items()])
    return c, t


class PedestrianModels:
    """Both models plus what is learned from the data to use them: the decision threshold and the walking speed."""

    def __init__(self, crossing: PedestrianCrossingModel, trajectory: PedestrianTrajectoryModel, threshold: float, walk_speed: float):
        self.crossing = crossing
        self.trajectory = trajectory
        self.threshold = threshold
        self.walk_speed = walk_speed


def train_pedestrian_models(df: pd.DataFrame, n_splits: int = 5) -> PedestrianModels:
    """
    Trains on every sample. The threshold on the probability is the one with the best F1 among the
    out-of-fold predictions of pedestrians not yet on a crosswalk (scenario-grouped), so it is not
    chosen on data the model has seen. The walking speed is the median speed of those who cross.
    """
    oof = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=n_splits).split(df, groups=df["scenario_id"].to_numpy()):
        oof[te] = PedestrianCrossingModel().fit(df.iloc[tr]).predict_proba(df.iloc[te])
    approaching = (df["in_crosswalk"] == 0).to_numpy()
    y = df["cross_3s"].to_numpy()[approaching]
    grid = np.linspace(0.05, 0.95, 19)
    f1s = [f1_score(y, oof[approaching] > t) for t in grid]
    walking = df[(df["cross_3s"] == 1) & (df["agent_speed"] > 0.3)]["agent_speed"]
    return PedestrianModels(
        PedestrianCrossingModel().fit(df), PedestrianTrajectoryModel().fit(df), float(grid[int(np.argmax(f1s))]), float(walking.median()),
    )
