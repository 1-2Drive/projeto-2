"""Does the +15/+30 min speed model trained on METR-LA (2012) still work on Los Angeles today?

Downloads the public Caltrans PeMS District 7 ``station_5min`` files of Nov 1 - Dec 9 2026 (no account), keeps the
207 METR-LA stations (same detector IDs), preprocesses them exactly like METR-LA (only rows with raw samples are
real readings; gaps <= 1 h interpolated, the rest from the historical average) and scores, on real readings only:

* the 2012 HistGB models as they are (2012 historical table and sensor means as features),
* persistence and the 2012 historical average,
* the same models retrained on the first 3.5 weeks of 2026 (scored on the last 2 weeks).

Writes data/processed/pems2026_validation.json and the retrained models with their 2026 tables to
data/processed/pems2026_models.joblib (used by the live trip mode; raw files cached in data/raw/traffic/pems_d7_2026/, git-ignored).
Usage: PYTHONPATH=. .venv/bin/python scripts/validate_pems_2026.py
"""

from __future__ import annotations

import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.routing import pems
from src.routing.real_traffic import HORIZONS, MAX_FILL, N_LAGS, MetrLA, load_real_traffic

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/raw/traffic/pems_d7_2026"
OUT = ROOT / "data/processed/pems2026_validation.json"
FIRST, LAST = date(2026, 11, 1), date(2026, 12, 9)
SPLIT = date(2026, 11, 25)  # retrain on days before, score everything on days from here on
WELL_MEASURED = 0.8


def cached_day(d: date, keep: set) -> Path:
    path = CACHE / f"{d:%Y-%m-%d}.txt.gz"
    if not path.exists():
        lines = [ln for ln in pems.gunzip_lines(pems.day_file(d.year, d.month, d.day)) if ln.split(",", 2)[1] in keep]
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as fh:
            fh.writelines(lines)
        tmp.rename(path)
        print(f"  {d}: {len(lines)} rows", flush=True)
    return path


def load_2026(ids):
    CACHE.mkdir(parents=True, exist_ok=True)
    keep = set(ids)
    days = [FIRST + timedelta(k) for k in range((LAST - FIRST).days + 1)]
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(lambda d: cached_day(d, keep), days))
    index = pd.date_range(f"{FIRST}", f"{LAST} 23:55", freq="5min")

    def rows():
        for p in paths:
            with gzip.open(p, "rt") as fh:
                yield from pems.parse_station_5min(fh, keep)

    return index, *pems.station_matrix(rows(), ids, index)


def prepared(index, X, M, hist_tab, sensor_mean):
    """METR-LA preprocessing on the 2026 data: same interpolation limit, residual gaps from ``hist_tab``."""
    df = pd.DataFrame(np.where(M, X, np.nan), index=index)
    filled = df.interpolate(limit=MAX_FILL, limit_area="inside").ffill(limit=MAX_FILL).bfill(limit=MAX_FILL).to_numpy()
    tod = (index.hour * 12 + index.minute // 5).to_numpy()
    dow = np.asarray(index.day_of_week)
    dtype = (dow >= 5).astype(int)
    filled = np.where(np.isnan(filled), hist_tab[dtype, tod], filled)
    return SimpleNamespace(X=filled, tod=tod, dow=dow, dtype=dtype, hist_tab=hist_tab, sensor_mean=sensor_mean, S=X.shape[1])


def hist_from(index, X, M, upto: int):
    df = pd.DataFrame(np.where(M, X, np.nan)[:upto], index=index[:upto])
    tod = (index.hour * 12 + index.minute // 5).to_numpy()[:upto]
    dtype = (np.asarray(index.day_of_week)[:upto] >= 5).astype(int)
    tab = df.groupby([dtype, tod]).mean().reindex(pd.MultiIndex.from_product([[0, 1], range(288)]))
    tab = tab.groupby(level=0).ffill().bfill().to_numpy().reshape(2, 288, X.shape[1])
    return tab, np.nanmean(df.to_numpy(), axis=0)


def scores(y, p) -> dict:
    return {"mae_kmh": round(float(mean_absolute_error(y, p)), 3), "rmse_kmh": round(float(np.sqrt(mean_squared_error(y, p))), 3),
            "r2": round(float(r2_score(y, p)), 3)}


def main() -> int:
    rt = load_real_traffic()
    ds: MetrLA = rt.ds
    print("PeMS D7 station_5min 2026 ...", flush=True)
    index, X, M = load_2026(ds.sensor_ids)
    T, S = X.shape
    present = np.isfinite(X).any(axis=0)
    cover = M.mean(axis=0)
    well = cover >= WELL_MEASURED
    split = int(np.searchsorted(index, pd.Timestamp(SPLIT)))
    print(f"  {T} samples x {S} sensors · present {present.sum()} · well measured {well.sum()} · measured rows {M.mean():.1%}")

    view12 = prepared(index, X, M, ds.hist_tab, ds.sensor_mean)
    tab26, mean26 = hist_from(index, X, M, split)
    view26 = prepared(index, X, M, tab26, mean26)
    feat = lambda v, t, h: MetrLA.features(v, t, h)  # noqa: E731 - the exact METR-LA feature rows
    ff = ds.free_flow

    report = {"source": "Caltrans PeMS D7 station_5min (public clearinghouse)", "period": f"{FIRST} .. {LAST}",
              "test_period": f"{SPLIT} .. {LAST}", "sensors_metrla": S, "sensors_present": int(present.sum()),
              "sensors_well_measured": int(well.sum()), "well_measured_ids": [ds.sensor_ids[j] for j in np.flatnonzero(well)],
              "measured_rows_pct": round(100 * float(M.mean()), 1),
              "metrla_2012_test": {k: v for k, v in rt.forecaster.metrics.items()}, "horizons": {}}
    retrained = {}
    for minutes, h in HORIZONS.items():
        model12 = rt.forecaster.models[minutes]
        tr_t = np.arange(N_LAGS - 1, split - h, 3)
        ytr = X[tr_t + h].reshape(-1)
        oktr = (M[tr_t + h] & M[tr_t]).reshape(-1)
        model26 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, early_stopping=False, random_state=0)
        model26.fit(feat(view26, tr_t, h)[oktr], ytr[oktr])
        retrained[minutes] = model26

        te_t = np.arange(max(split, N_LAGS - 1), T - h)
        y = X[te_t + h].reshape(-1)
        ok = (M[te_t + h] & M[te_t]).reshape(-1)
        cong = ok & (y < 0.6 * np.tile(ff, len(te_t)))
        tgt = te_t + h
        preds = {
            "histgb_2012": np.clip(model12.predict(feat(view12, te_t, h)[ok]), 2, 130),
            "histgb_retrained_2026": np.clip(model26.predict(feat(view26, te_t, h)[ok]), 2, 130),
            "persistence": view12.X[te_t].reshape(-1)[ok],
            "historical_avg_2012": ds.hist_tab[view12.dtype[tgt], view12.tod[tgt]].reshape(-1)[ok],
            "historical_avg_2026": tab26[view26.dtype[tgt], view26.tod[tgt]].reshape(-1)[ok],
        }
        yy, cc = y[ok], cong[ok]
        res = {"n_points": int(ok.sum()), "n_congested": int(cc.sum()),
               "all": {k: scores(yy, p) for k, p in preds.items()},
               "congested": {k: scores(yy[cc], p[cc]) for k, p in preds.items()} if cc.sum() > 50 else {}}
        # The 2012 model over the whole 2026 period too (it never saw any of it).
        all_t = np.arange(N_LAGS - 1, T - h)
        yall = X[all_t + h].reshape(-1)
        okall = (M[all_t + h] & M[all_t]).reshape(-1)
        pall = np.clip(model12.predict(feat(view12, all_t, h)[okall]), 2, 130)
        res["histgb_2012_full_period"] = {**scores(yall[okall], pall), "n_points": int(okall.sum()),
                                          "persistence": scores(yall[okall], view12.X[all_t].reshape(-1)[okall])}
        sens = np.tile(np.arange(S), len(te_t))[ok]
        err = np.abs(preds["histgb_2012"] - yy)
        res["per_sensor_mae_2012"] = {ds.sensor_ids[j]: round(float(err[sens == j].mean()), 2)
                                      for j in np.unique(sens) if (sens == j).sum() >= 200}
        report["horizons"][f"{minutes}min"] = res
        a = res["all"]
        print(f"  +{minutes} min ({res['n_points']} pts): 2012 {a['histgb_2012']['mae_kmh']:.2f} · retrained "
              f"{a['histgb_retrained_2026']['mae_kmh']:.2f} · persistence {a['persistence']['mae_kmh']:.2f} · "
              f"hist2012 {a['historical_avg_2012']['mae_kmh']:.2f} · hist2026 {a['historical_avg_2026']['mae_kmh']:.2f} km/h")
    OUT.write_text(json.dumps(report, indent=1))
    # Stations that never measured before the split keep the 2012 tables (the retrained model never trained on them).
    keep12 = np.isnan(tab26)
    joblib.dump({"models": retrained, "hist_tab": np.where(keep12, ds.hist_tab, tab26),
                 "sensor_mean": np.where(np.isnan(mean26), ds.sensor_mean, mean26),
                 "trained_on": f"{FIRST} .. {SPLIT - timedelta(1)}", "test_period": report["test_period"],
                 "mae_kmh": report["horizons"]["15min"]["all"]["histgb_retrained_2026"]["mae_kmh"]}, pems.MODEL_2026)
    print(f"wrote {pems.MODEL_2026.relative_to(ROOT)}")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
