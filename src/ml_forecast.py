"""Direct multi-horizon feature builder and forecaster (same design as notebooks/04_ml_models.ipynb).

forecast_from(df, origin, model_fn, feats, horizons) trains one model per horizon on all rows whose
target month is <= origin, then forecasts origin + h.
"""
import numpy as np
import pandas as pd

BASE = ["d1", "d2", "seas_gap", "yoy_o", "roll3_gap", "m_sin", "m_cos", "covid_o"]
EXTRA = ["gt_level_o", "gt_yoy_o", "gt_seas_gap", "fx_yoy_o", "fx_d3_o"]
M = lambda t, k: t - pd.DateOffset(months=k)


def _series(df):
    ly = np.log(df["air_arrivals"].astype(float).clip(lower=1))
    closed = df["airport_closed"].astype(bool)
    return ly, ly.where(~closed), closed, np.log(df["google_trends_uganda_travel"].astype(float)), \
        np.log(df["ugx_per_usd"].astype(float)), df["covid_period"].astype(int)


def row(df, T, h, need_target=True):
    ly, L, closed, gt, fx, cov = _series(df)
    o = M(T, h)
    r = {"T": T, "h": h, "origin": o,
         "d1": L[o] - L[M(o, 1)], "d2": L[o] - L[M(o, 2)], "seas_gap": L[M(T, 12)] - L[o],
         "yoy_o": L[o] - L[M(o, 12)], "roll3_gap": np.nanmean(L[[o, M(o, 1), M(o, 2)]]) - L[o],
         "m_sin": np.sin(2 * np.pi * T.month / 12), "m_cos": np.cos(2 * np.pi * T.month / 12), "covid_o": cov[o],
         "gt_level_o": gt[o], "gt_yoy_o": gt[o] - gt[M(o, 12)], "gt_seas_gap": gt[M(T, 12)] - gt[o],
         "fx_yoy_o": fx[o] - fx[M(o, 12)], "fx_d3_o": fx[o] - fx[M(o, 3)]}
    if need_target:
        r["target"] = ly[T] - ly[o]
    return r


def table(df, h):
    _, _, closed, *_ = _series(df)
    out = []
    for T in df.index:
        o = M(T, h)
        if M(o, 13) < df.index[0] or closed[T] or closed[o]:
            continue
        out.append(row(df, T, h))
    return pd.DataFrame(out)


def forecast_from(df, origin, model_fn, feats, horizons=range(1, 13)):
    origin = pd.Timestamp(origin)
    ly = np.log(df["air_arrivals"].astype(float).clip(lower=1))
    res = {}
    for h in horizons:
        t = table(df, h)
        tr = t[t["T"] <= origin].dropna(subset=["target"])   # months not yet published are skipped
        m = model_fn().fit(tr[feats].values, tr["target"].values)
        T = origin + pd.DateOffset(months=h)
        x = pd.DataFrame([row(df, T, h, need_target=False)])[feats].values
        res[T] = float(np.exp(ly[origin] + m.predict(x)[0]))
    return res
