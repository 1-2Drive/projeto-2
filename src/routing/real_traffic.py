"""METR-LA (real loop-detector speeds, Los Angeles) preprocessing and ML speed forecasters of the trip mode.

Preprocessing (nothing is invented): mph -> km/h; a reading of 0 means "missing" and becomes NaN;
gaps up to one hour are interpolated; residual gaps take the sensor's historical average for that
time of day (train period only). Splits are chronological (70 % train / 10 % validation / 20 % test)
and the live trips replay the TEST period, which the models never saw.

Models: one HistGradientBoosting regressor per horizon (+15 and +30 min), global across sensors,
features = last 12 observations (1 h), their mean, the 15-min trend, time of day (sin/cos), day of week,
the historical average at the target time and the sensor's mean speed.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import h5py
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/traffic"
CACHE = ROOT / "data/processed/metrla_models.joblib"
MPH_TO_KMH = 1.609344
N_LAGS = 12
STEP_S = 300.0  # one sample every 5 minutes
HORIZONS = {15: 3, 30: 6}  # minutes -> steps
TRAIN_STRIDE = 3
MAX_FILL = 12


class MetrLA:
    def __init__(self, data: Path = DATA):
        g = h5py.File(data / "metr-la.h5", "r")["df"]
        self.index = pd.to_datetime(g["axis1"][:])
        self.raw = g["block0_values"][:] * MPH_TO_KMH
        self.T, self.S = self.raw.shape
        self.valid = self.raw > 0
        loc = pd.read_csv(data / "sensor_locations.csv")
        ids, _, adj = pickle.load(open(data / "adj_mx.pkl", "rb"), encoding="latin1")
        assert [str(i) for i in loc.sensor_id] == list(ids)
        self.sensor_ids = [str(i) for i in ids]
        self.lat, self.lon, self.adjacency = loc.latitude.to_numpy(), loc.longitude.to_numpy(), np.asarray(adj)

        df = pd.DataFrame(np.where(self.valid, self.raw, np.nan), index=self.index)
        filled = df.interpolate(limit=MAX_FILL, limit_area="inside").ffill(limit=MAX_FILL).bfill(limit=MAX_FILL)
        self.t_train, self.t_val = int(self.T * 0.7), int(self.T * 0.8)

        ext = self.index.append(pd.date_range(self.index[-1] + pd.Timedelta(minutes=5), periods=N_LAGS, freq="5min"))
        self.tod = (ext.hour * 12 + ext.minute // 5).to_numpy()
        self.dow = np.asarray(ext.day_of_week)
        self.dtype = (self.dow >= 5).astype(int)
        tr = df.iloc[: self.t_train]
        hist = tr.groupby([self.dtype[: self.t_train], self.tod[: self.t_train]]).mean()
        tab = hist.reindex(pd.MultiIndex.from_product([[0, 1], range(288)])).groupby(level=0).ffill().bfill()
        self.hist_tab = tab.to_numpy().reshape(2, 288, self.S)
        self.sensor_mean = np.nanmean(tr.to_numpy(), axis=0)
        # Gaps that stay open after interpolation take the historical average of that moment.
        X = filled.to_numpy()
        hist_now = self.hist_tab[self.dtype[: self.T], self.tod[: self.T]]
        self.X = np.where(np.isnan(X), hist_now, X)
        # Free-flow speed of each sensor: 90th percentile of the training readings.
        self.free_flow = np.nanpercentile(tr.to_numpy(), 90, axis=0)

    def features(self, t_idx: np.ndarray, h: int) -> np.ndarray:
        """Feature rows (len(t_idx) * S, f) for forecasting h steps after each instant t_idx (only data up to t_idx is read)."""
        lags = np.stack([self.X[t_idx - k] for k in range(N_LAGS)], axis=-1)
        n, S = len(t_idx), self.S
        tgt = t_idx + h
        ang = 2 * np.pi * self.tod[t_idx] / 288
        bc = lambda a: np.broadcast_to(a[:, None, None], (n, S, 1))
        cols = [lags, lags.mean(-1, keepdims=True), lags[..., :1] - lags[..., 3:4], bc(np.sin(ang)), bc(np.cos(ang)),
                bc(self.dow[t_idx]), self.hist_tab[self.dtype[tgt], self.tod[tgt]][..., None],
                np.broadcast_to(self.sensor_mean[None, :, None], (n, S, 1))]
        return np.concatenate(cols, axis=-1).reshape(n * S, -1)

    def target(self, t_idx: np.ndarray, h: int):
        """Real speed h steps later and the mask of rows where both that value and the last observation are real readings."""
        tgt = t_idx + h
        ok = self.valid[tgt].reshape(-1) & self.valid[t_idx].reshape(-1)
        return self.raw[tgt].reshape(-1), ok


def _metrics(y, p) -> Dict[str, float]:
    return {"mae_kmh": float(mean_absolute_error(y, p)), "rmse_kmh": float(np.sqrt(mean_squared_error(y, p))), "r2": float(r2_score(y, p))}


@dataclass
class Forecaster:
    models: Dict[int, HistGradientBoostingRegressor]
    metrics: Dict[str, object]

    def predict(self, ds: MetrLA, t_idx: int) -> Dict[int, np.ndarray]:
        f = {h: ds.features(np.array([t_idx]), steps) for h, steps in HORIZONS.items()}
        return {h: np.clip(self.models[h].predict(f[h]), 2.0, 130.0) for h in HORIZONS}


def train_forecaster(ds: MetrLA) -> Forecaster:
    models, rep = {}, {}
    for minutes, h in HORIZONS.items():
        tr_t = np.arange(N_LAGS - 1, ds.t_train - h, TRAIN_STRIDE)
        y, ok = ds.target(tr_t, h)
        model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, early_stopping=False, random_state=0)
        model.fit(ds.features(tr_t, h)[ok], y[ok])
        te_t = np.arange(ds.t_val, ds.T - h)
        yte, okte = ds.target(te_t, h)
        persistence = ds.X[te_t].reshape(-1)
        pred = model.predict(ds.features(te_t, h)[okte])
        rep[f"{minutes}min"] = {"histgb": _metrics(yte[okte], pred), "persistence": _metrics(yte[okte], persistence[okte]),
                                "n_test_points": int(okte.sum())}
        models[minutes] = model
    return Forecaster(models, rep)


@dataclass
class RealTraffic:
    ds: MetrLA
    forecaster: Forecaster

    @property
    def metrics(self) -> dict:
        r = self.forecaster.metrics["15min"]
        gb, base = r["histgb"], r["persistence"]
        return {
            "model": "HistGradientBoosting +15 min",
            "dataset": f"METR-LA · {self.ds.S} sensors · {self.ds.index[0]:%b %Y}–{self.ds.index[-1]:%b %Y}",
            "samples": r["n_test_points"],
            "mae_kmh": gb["mae_kmh"],
            "baseline_mae_kmh": base["mae_kmh"],
            "r2": gb["r2"],
            "improvement_pct": 100.0 * (1 - gb["mae_kmh"] / base["mae_kmh"]),
        }


def load_real_traffic(retrain: bool = False) -> RealTraffic:
    ds = MetrLA()
    if CACHE.exists() and not retrain:
        forecaster = joblib.load(CACHE)
    else:
        t0 = time.perf_counter()
        forecaster = train_forecaster(ds)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(forecaster, CACHE)
        print(f"  METR-LA forecasters trained in {time.perf_counter() - t0:.0f} s")
    return RealTraffic(ds, forecaster)
