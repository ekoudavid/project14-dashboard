import nbformat as nbf

nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Project 14 — Forecasting 2026 and checking it against published months
The deployment model, **SVR (history only)** with the settings frozen in Activity 5, is refitted on all published data up to **December 2025** and forecasts January–December 2026. The forecasts are then checked against the 2026 months UCAA has published (January–April and July–September).

Two checks:
1. **Year-ahead forecast** made from December 2025 (horizons 1–12), as a planner would have had it on 1 January 2026.
2. **Month-ahead updates**: each month forecast from the month before it, wherever that earlier month is published.

New data: `data_raw/ucaa_press_monthly_arrivals_2024_2026.csv` (each month with its source). Months UCAA has not published are treated as missing. Benchmark: seasonal naive (the same month of 2025).""")

code("""import warnings, os, sys
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.svm import SVR; from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler; from sklearn.impute import SimpleImputer
ROOT = ".." if os.path.basename(os.getcwd()) == "notebooks" else "."
FIG, RES, PROC, RAW = f"{ROOT}/figures", f"{ROOT}/results", f"{ROOT}/data_processed", f"{ROOT}/data_raw"
sys.path.insert(0, f"{ROOT}/src"); from ml_forecast import forecast_from, BASE
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})

base = pd.read_csv(f"{PROC}/tourism_monthly_merged.csv", parse_dates=["date"]).set_index("date")
hist = base.loc["2014-01":"2023-12", ["air_arrivals", "airport_closed", "covid_period", "google_trends_uganda_travel", "ugx_per_usd"]].copy()
new = pd.read_csv(f"{RAW}/ucaa_press_monthly_arrivals_2024_2026.csv")
new["date"] = pd.to_datetime(new.month); new = new.set_index("date")
idx = pd.date_range("2014-01-01", "2026-12-01", freq="MS")
df = hist.reindex(idx)
df.loc[new.index, "air_arrivals"] = new.air_arrivals.astype(float)
df[["airport_closed", "covid_period"]] = df[["airport_closed", "covid_period"]].fillna(0).astype(int)
avail = df.loc["2024":"2026", "air_arrivals"].notna()
print("Published months 2024-2026:", int(avail.sum()), "of 36 | missing:", [d.strftime('%Y-%m') for d in avail.index[~avail]])""")

md("## 1. Model: SVR (history only), settings frozen in Activity 5")
code("""mlt = pd.read_csv(f"{RES}/ml_predictions_test_2023_UNSCORED.csv")
bp = eval(mlt[mlt.model == "SVR (history only)"].params.iloc[0]); print("Frozen settings:", bp)
svr = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVR(C=bp["C"], epsilon=bp["eps"], gamma="scale"))
test = pd.read_csv(f"{RES}/ml_predictions_test_2023_UNSCORED.csv")
q = test[test.model == "SVR (history only)"].assign(ape=lambda g: np.abs(g.forecast - g.actual) / g.actual).groupby("horizon").ape.quantile(0.8)
band = lambda h: float(np.interp(h, q.index, q.values))      # 80% range from 2023 test errors""")

md("## 2. Year-ahead forecast for 2026 (made from December 2025)")
code("""fc = forecast_from(df.loc[:"2025-12"], pd.Timestamp("2025-12-01"), svr, BASE)
out = pd.DataFrame({"forecast": pd.Series(fc)}); out["horizon"] = range(1, 13)
out["lower_80"] = out.forecast * (1 - out.horizon.map(band)); out["upper_80"] = out.forecast * (1 + out.horizon.map(band))
out["seasonal_naive"] = [df.air_arrivals.get(d - pd.DateOffset(years=1), np.nan) for d in out.index]
out["actual"] = df.loc["2026", "air_arrivals"].values
out["pct_error"] = (out.forecast - out.actual) / out.actual * 100
out["snaive_pct_error"] = (out.seasonal_naive - out.actual) / out.actual * 100
out["inside_80"] = np.where(out.actual.isna(), np.nan, (out.actual >= out.lower_80) & (out.actual <= out.upper_80))
out.index.name = "month"
out.round(1).to_csv(f"{RES}/forecast_2026_year_ahead.csv")
show = out.copy(); show.index = show.index.strftime("%b %Y")
show[["horizon", "forecast", "lower_80", "upper_80", "actual", "pct_error", "seasonal_naive", "snaive_pct_error"]].round(0)""")

code("""chk = out.dropna(subset=["actual"])
summ = pd.DataFrame({
    "model": ["SVR (history only), from Dec 2025", "Seasonal naive (same month 2025)"],
    "months checked": [len(chk), int(chk.seasonal_naive.notna().sum())],
    "MAPE %": [np.mean(np.abs(chk.pct_error)), np.nanmean(np.abs(chk.snaive_pct_error))],
    "mean bias %": [chk.pct_error.mean(), np.nanmean(chk.snaive_pct_error)],
    "inside 80% range": [f"{int(chk.inside_80.sum())} of {len(chk)}", "—"]}).round(1)
summ.to_csv(f"{RES}/forecast_2026_validation_summary.csv", index=False); summ""")

md("## 3. Month-ahead updates during 2026\nEach month forecast from the month before it, wherever that month is published (the situation of a planner updating monthly).")
code("""rows = []
for d in df.loc["2026"].index:
    o = d - pd.DateOffset(months=1)
    if pd.isna(df.air_arrivals.get(o)) or pd.isna(df.air_arrivals.get(d)): continue
    f1 = forecast_from(df.loc[:o], o, svr, BASE, horizons=[1])[d]
    rows.append({"month": d.strftime("%b %Y"), "origin": o.strftime("%b %Y"), "forecast": round(f1), "actual": int(df.air_arrivals[d]),
                 "pct_error": round((f1 - df.air_arrivals[d]) / df.air_arrivals[d] * 100, 1),
                 "inside_80": bool(abs(f1 - df.air_arrivals[d]) <= band(1) * f1)})
upd = pd.DataFrame(rows); upd.to_csv(f"{RES}/forecast_2026_month_ahead.csv", index=False)
print("Month-ahead MAPE:", round(upd.pct_error.abs().mean(), 1), "% over", len(upd), "months")
upd""")

md("## 4. Chart")
code("""fig, ax = plt.subplots(figsize=(12, 4.5))
h = df.loc["2023-01":"2025-12", "air_arrivals"]
ax.plot(h.index, h / 1000, color="#14302A", lw=2.2, marker="o", ms=3, label="Actual 2023–2025 (gaps = not published)")
ax.fill_between(out.index, out.lower_80 / 1000, out.upper_80 / 1000, color="#2a6fdb", alpha=0.15, label="SVR 80% range")
ax.plot(out.index, out.forecast / 1000, color="#2a6fdb", lw=2.2, label="SVR forecast made Dec 2025")
ax.plot(out.index, out.seasonal_naive / 1000, color="#9aa5a1", lw=1.5, ls="--", label="Same month 2025")
a26 = out.actual.dropna(); ax.scatter(a26.index, a26 / 1000, color="#c0392b", s=55, zorder=5, label="Actual 2026 (published)")
ax.axvspan(pd.Timestamp("2026-03-01"), pd.Timestamp("2026-09-30"), color="#E0A526", alpha=0.08)
ax.text(pd.Timestamp("2026-03-10"), 128, "Middle East airspace disruption", fontsize=8, color="#855A05")
ax.set_ylabel("International arrivals ('000)"); ax.set_ylim(40, 140); ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
ax.set_title("2026: forecast made in December 2025 against published months")
fig.tight_layout(); fig.savefig(f"{FIG}/forecast_2026_check.png"); plt.show()""")

md("""## 5. Reading the results
Numbers come from the tables above.
- The year-ahead forecast assumed 2026 would continue 2025's growth. It did not: UCAA reported that international traffic fell in the first quarter of 2026 because of Middle East airspace closures, and later months stayed below 2025. A model trained only on past arrivals cannot foresee such an external shock, so the forecast error in 2026 is mostly the shock, not the model.
- The month-ahead updates show how quickly the model adjusts once a shock is visible in the data.
- The 80% range was built from 2023 errors, a normal year. In a shock year it is too narrow.
- **Tourists vs air arrivals:** the model forecasts international air arrivals at Entebbe, the validated proxy (r = 0.82 with official tourist arrivals). Official tourist arrivals also include overland visitors, about 70% of the total, which this model does not cover.""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "/home/claude/p14_pkg/notebooks/07_forecast_2026.ipynb"); print("written")
