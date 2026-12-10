"""Previsão de velocidade a +15/+30 min em METR-LA (dados reais): HistGB vs persistência vs média histórica.

Uso: OMP_NUM_THREADS=2 .venv/bin/python scripts/real_traffic_baseline.py
Dados: data/raw/traffic/metr-la.h5 (ver docs/real_traffic_dataset.md).
"""
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
H5 = ROOT / "data/raw/traffic/metr-la.h5"
OUT = ROOT / "docs/real_traffic_results.json"
MPH_TO_KMH = 1.609344
N_LAGS = 12
HORIZONS = {"15min": 3, "30min": 6}  # passos de 5 min
TRAIN_STRIDE = 3  # subamostragem temporal do treino (runtime)
MAX_FILL = 12  # preenche lacunas até 1 h


def load():
    g = h5py.File(H5, "r")["df"]
    idx = pd.to_datetime(g["axis1"][:])
    raw = g["block0_values"][:] * MPH_TO_KMH
    return idx, raw


def main():
    t0 = time.time()
    idx, raw = load()
    T, S = raw.shape
    valid = raw > 0  # 0 = leitura em falta
    df = pd.DataFrame(np.where(valid, raw, np.nan), index=idx)
    filled = df.interpolate(limit=MAX_FILL, limit_area="inside").ffill(limit=MAX_FILL).bfill(limit=MAX_FILL)
    X = filled.to_numpy()
    Xv = np.nan_to_num(X, nan=np.nanmean(X))  # lacunas longas residuais
    t_train, t_val = int(T * 0.7), int(T * 0.8)

    tod = (idx.hour * 12 + idx.minute // 5).to_numpy()  # 0..287
    dow = np.asarray(idx.day_of_week)
    dtype = (dow >= 5).astype(int)
    # média histórica (sensor, fim-de-semana, hora do dia) só com treino
    tr = df.iloc[:t_train]
    hist = tr.groupby([dtype[:t_train], tod[:t_train]]).mean()
    hist_tab = hist.reindex(pd.MultiIndex.from_product([[0, 1], range(288)])).groupby(level=0).ffill().bfill().to_numpy()
    hist_tab = hist_tab.reshape(2, 288, S)
    sensor_mean = np.nanmean(tr.to_numpy(), axis=0)

    def build(t_idx, h):
        """t_idx: instantes de previsão (índices do último passo observado)."""
        feats = [Xv[t_idx - k] for k in range(N_LAGS)]  # (n,S) cada
        lags = np.stack(feats, axis=-1)  # n,S,12
        tt = tod[t_idx]
        tgt = t_idx + h
        n = len(t_idx)
        ang = 2 * np.pi * tt / 288
        cols = [
            lags,
            lags.mean(-1, keepdims=True),
            lags[..., :1] - lags[..., 3:4],  # tendência 15 min
            np.broadcast_to(np.sin(ang)[:, None, None], (n, S, 1)),
            np.broadcast_to(np.cos(ang)[:, None, None], (n, S, 1)),
            np.broadcast_to(dow[t_idx][:, None, None], (n, S, 1)),
            hist_tab[dtype[tgt], tod[tgt]][..., None],  # média histórica no instante alvo
            np.broadcast_to(sensor_mean[None, :, None], (n, S, 1)),
        ]
        F = np.concatenate(cols, axis=-1).reshape(n * S, -1)
        y = raw[tgt].reshape(-1)
        ok = valid[tgt].reshape(-1) & valid[t_idx].reshape(-1)  # alvo e último valor reais
        pers = lags[..., 0].reshape(-1)
        hh = hist_tab[dtype[tgt], tod[tgt]].reshape(-1)
        return F, y, ok, pers, hh

    def metrics(y, p):
        return {
            "mae_kmh": float(mean_absolute_error(y, p)),
            "rmse_kmh": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p)),
        }

    results = {"dataset": "METR-LA", "n_sensors": S, "n_steps": T,
               "period": [str(idx[0]), str(idx[-1])], "units": "km/h (convertido de mph)",
               "split": {"train": [0, t_train], "val": [t_train, t_val], "test": [t_val, T]},
               "horizons": {}}
    for name, h in HORIZONS.items():
        tr_t = np.arange(N_LAGS - 1, t_train - h, TRAIN_STRIDE)
        va_t = np.arange(t_train, t_val - h, 3)
        te_t = np.arange(t_val, T - h)
        Ftr, ytr, oktr, _, _ = build(tr_t, h)
        Fva, yva, okva, _, _ = build(va_t, h)
        Fte, yte, okte, pte, hte = build(te_t, h)
        model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                              early_stopping=False, random_state=0)
        # val só para seleção de nº de iterações (simples: reporta val MAE)
        model.fit(Ftr[oktr], ytr[oktr])
        pva = model.predict(Fva[okva])
        pml = model.predict(Fte[okte])
        y = yte[okte]
        r = {"persistence": metrics(y, pte[okte]), "historical_average": metrics(y, hte[okte]),
             "histgb": metrics(y, pml), "val_mae_histgb_kmh": float(mean_absolute_error(yva[okva], pva)),
             "n_test_points": int(okte.sum())}
        r["histgb_improvement_over_persistence_pct"] = {
            m: 100 * (1 - r["histgb"][m] / r["persistence"][m]) for m in ("mae_kmh", "rmse_kmh")}
        results["horizons"][name] = r
        print(f"\n== +{name} (n_test={r['n_test_points']}) ==")
        for k in ("persistence", "historical_average", "histgb"):
            m = r[k]
            print(f"{k:20s} MAE {m['mae_kmh']:.2f}  RMSE {m['rmse_kmh']:.2f}  R2 {m['r2']:.3f}")
        print("melhoria HistGB vs persistência: MAE %.1f%%  RMSE %.1f%%" % tuple(
            r["histgb_improvement_over_persistence_pct"].values()))
    results["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nGuardado em {OUT} ({results['runtime_s']}s)")


if __name__ == "__main__":
    main()
