"""Uganda Tourism Demand Forecast Dashboard (Project 14, Activity 7).

Run from the project root:
    streamlit run app/dashboard.py

Reads only files produced by the notebooks in /results and /data_processed.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RES, PROC = ROOT / "results", ROOT / "data_processed"
HORIZONS = [1, 3, 6, 12]
DARK, BLUE, GOLD, GREY = "#14302A", "#2a6fdb", "#E0A526", "#9aa5a1"

st.set_page_config(page_title="Uganda Tourism Demand Forecasts", layout="wide")


@st.cache_data
def load():
    data = pd.read_csv(PROC / "tourism_monthly_merged.csv", parse_dates=["date"])
    rd = lambda f: pd.read_csv(RES / f, parse_dates=["target_month"])
    test = pd.concat([rd("base_predictions_test_2023_UNSCORED.csv"), rd("ml_predictions_test_2023_UNSCORED.csv"),
                      rd("dl_predictions_test_2023_UNSCORED.csv"), rd("ensemble_predictions_test_2023_UNSCORED.csv")])
    val = pd.concat([rd("base_predictions_validation_2022.csv"), rd("ml_predictions_validation_2022.csv"),
                     rd("dl_predictions_validation_2022.csv"), rd("ensemble_predictions_validation_2022.csv")])
    val["model"] = val["model"].str.replace(", in-sample", "", regex=False)
    pred = pd.concat([val.assign(period="2022 (validation)"), test.assign(period="2023 (test)")])
    pred = pred[["model", "period", "target_month", "horizon", "actual", "forecast"]]
    table = pd.read_csv(RES / "final_primary_results_table.csv", index_col=0)
    dm = pd.read_csv(RES / "final_dm_tests_2023.csv")
    fwd = pd.read_csv(RES / "final_forecast_2024_2025.csv", index_col=0, parse_dates=True)
    return data, pred, table, dm, fwd


data, pred, table, dm, fwd = load()
models = table.index.tolist()

# ---------------- Sidebar ----------------
st.sidebar.title("Settings")
period = st.sidebar.radio("Evaluation period", ["2023 (test)", "2022 (validation)"])
horizon = st.sidebar.select_slider("Forecast horizon (months ahead)", options=HORIZONS, value=1)
default = [m for m in [models[0], "SARIMA", "Naive"] if m in models]
chosen = st.sidebar.multiselect("Models to show", models, default=list(dict.fromkeys(default)))
st.sidebar.caption("Every forecast was made using only data available at the time: "
                   "a 3-month-ahead forecast for June uses data up to March.")

# ---------------- Header ----------------
st.title("Uganda tourism demand forecasts")
st.markdown("Monthly international arrivals at Entebbe International Airport, 2014–2023. "
            "Source: Uganda Civil Aviation Authority. Project 14, UTAMU.")

best = table.index[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Best 2023 error (mean MAPE)", f"{table.loc[best, 'Test mean MAPE']:.1f}%", help="Mean absolute percentage error over horizons 1, 3, 6 and 12")
c1.caption(best)
c2.metric("SARIMA baseline, 2023 error", f"{table.loc['SARIMA', 'Test mean MAPE']:.1f}%")
c3.metric("Arrivals in 2023", f"{int(data.loc[data.year == 2023, 'air_arrivals'].sum()):,}")
c4.metric("2023 vs 2019", f"{data.loc[data.year == 2023, 'air_arrivals'].sum() / data.loc[data.year == 2019, 'air_arrivals'].sum() * 100:.0f}%")

tab1, tab2, tab3, tab5, tab4 = st.tabs(["Forecast vs actual", "Model comparison", "Next 12 months", "Tourist arrivals 2026–27", "Data"])

# ---------------- Tab 1 ----------------
with tab1:
    sub = pred[(pred.period == period) & (pred.horizon == horizon) & (pred.model.isin(chosen))]
    hist = data[(data.date >= "2019-01-01") & (data.date <= "2023-12-01")]
    fig = go.Figure()
    fig.add_vrect(x0="2020-03-01", x1="2021-12-31", fillcolor="#d9d3c2", opacity=0.4, line_width=0,
                  annotation_text="COVID-19", annotation_position="top left")
    fig.add_trace(go.Scatter(x=hist.date, y=hist.air_arrivals, name="Actual", line=dict(color=DARK, width=3)))
    for m, c in zip(chosen, [BLUE, GOLD, "#2F6B5A", GREY, "#b05a7a", "#6a5acd"]):
        s = sub[sub.model == m].sort_values("target_month")
        fig.add_trace(go.Scatter(x=s.target_month, y=s.forecast, name=m, line=dict(color=c, width=2, dash="dot"), mode="lines+markers"))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Arrivals per month",
                      legend=dict(orientation="h", y=-0.15), title=f"{period}: forecasts made {horizon} month(s) ahead")
    st.plotly_chart(fig, use_container_width=True)
    if not sub.empty:
        err = sub.groupby("model").apply(lambda g: pd.Series({
            "MAPE (%)": np.mean(np.abs(g.actual - g.forecast) / g.actual) * 100,
            "MAE (arrivals)": np.mean(np.abs(g.actual - g.forecast)),
            "Bias (%)": np.mean((g.forecast - g.actual) / g.actual) * 100})).round(1).sort_values("MAPE (%)")
        st.dataframe(err, use_container_width=True)

# ---------------- Tab 2 ----------------
with tab2:
    st.subheader("Mean absolute percentage error by model and horizon")
    st.dataframe(table.style.background_gradient(cmap="RdYlGn_r", subset=[c for c in table.columns if "MAPE" in c]).format("{:.1f}"),
                 use_container_width=True)
    st.subheader("Diebold–Mariano tests on 2023 (negative statistic: model A more accurate)")
    st.dataframe(dm.round(3), use_container_width=True, hide_index=True)
    st.caption("12 test months per horizon: tests have low power; non-significant means no evidence of a difference.")

# ---------------- Tab 3 ----------------
with tab3:
    st.markdown("Models refitted on all data to December 2023. **SVR (history only)** is the deployment model: it tied for "
                "best on the 2023 test year and stayed close to the published 2024 figures. LSTM and SARIMA are shown for comparison. "
                "Shaded bands: 80% ranges from each model's 2023 test errors. Black dots: months published in UCAA press releases.")
    show_models = st.multiselect("Models", fwd.model.unique().tolist(), default=["SVR (history only)"])
    fig2 = go.Figure()
    h2 = data[(data.date >= "2021-01-01") & (data.date <= "2023-12-01")]
    fig2.add_trace(go.Scatter(x=h2.date, y=h2.air_arrivals, name="Actual (UCAA Table D.2)", line=dict(color=DARK, width=3)))
    pal = {"SVR (history only)": ("rgba(42,111,219,0.15)", BLUE), "LSTM (history only)": ("rgba(176,90,122,0.15)", "#b05a7a"),
           "SARIMA": ("rgba(224,165,38,0.15)", GOLD)}
    for m in show_models:
        f = fwd[fwd.model == m]; fill, col = pal.get(m, ("rgba(150,150,150,0.15)", GREY))
        fig2.add_trace(go.Scatter(x=list(f.index) + list(f.index[::-1]), y=list(f.upper_80) + list(f.lower_80[::-1]),
                                  fill="toself", fillcolor=fill, line=dict(width=0), name=f"{m}: 80% range"))
        fig2.add_trace(go.Scatter(x=f.index, y=f.forecast, name=m, line=dict(color=col, width=2)))
    pts = fwd.dropna(subset=["actual_press"]).drop_duplicates("actual_press")
    fig2.add_trace(go.Scatter(x=pts.index, y=pts.actual_press, mode="markers", name="Actual (press releases)",
                              marker=dict(color=DARK, size=10)))
    fig2.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Arrivals per month", legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig2, use_container_width=True)
    tbl = fwd[fwd.model.isin(show_models)].copy(); tbl["month"] = tbl.index.strftime("%b %Y")
    st.dataframe(tbl[["month", "model", "horizon", "forecast", "lower_80", "upper_80", "actual_press"]].round(0),
                 use_container_width=True, hide_index=True)

# ---------------- Tab 4 ----------------
with tab4:
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button("Download the merged dataset (CSV)", data.to_csv(index=False), "tourism_monthly_merged.csv", "text/csv")

# ---------------- Tab 5: official tourist arrivals, 2026-2027 ----------------
with tab5:
    ta = pd.read_csv(PROC / "mtwa_tourist_arrivals_monthly_2021_2025.csv")
    ta["date"] = pd.to_datetime(ta.month)
    tf = pd.read_csv(RES / "tourists_forecast_2026_2027.csv", parse_dates=["month"])
    bs = pd.read_csv(RES / "tourists_backtest_2025_summary.csv", index_col=0)
    st.markdown("**Extension.** Official monthly tourist arrivals at all entry points (Ministry of Tourism, Statistical Abstract 2025, "
                "Table 27; UBOS and MIA), January 2021 to December 2025. The SVR model from the main study, trained only on data to "
                "December 2025, forecasts 2026 (tested horizon) and 2027 (indicative: 13-24 months ahead, wider range).")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("2025 actual", f"{ta.loc[ta.month.str.startswith('2025'), 'tourist_arrivals'].sum():,}")
    k2.metric("2026 forecast", f"{tf.loc[tf.month.dt.year == 2026, 'forecast'].sum():,.0f}")
    k3.metric("2027 forecast (indicative)", f"{tf.loc[tf.month.dt.year == 2027, 'forecast'].sum():,.0f}")
    k4.metric("2025 backtest error (MAPE)", f"{bs.loc['SVR (past arrivals)', 'MAPE %']:.1f}%",
              help=f"Seasonal naive: {bs.loc['Seasonal naive (same month 2024)', 'MAPE %']:.1f}%")
    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(x=ta.date, y=ta.tourist_arrivals, name="Actual (MTWA)", line=dict(color=DARK, width=3)))
    for status, fill, col, dash in [("tested horizon", "rgba(42,111,219,0.18)", BLUE, "solid"), ("indicative", "rgba(224,165,38,0.18)", GOLD, "dash")]:
        f = tf[tf.status == status]
        fig5.add_trace(go.Scatter(x=list(f.month) + list(f.month[::-1]), y=list(f.upper_80) + list(f.lower_80[::-1]),
                                  fill="toself", fillcolor=fill, line=dict(width=0), name=f"Range ({status})"))
        fig5.add_trace(go.Scatter(x=f.month, y=f.forecast, name=f"SVR forecast ({status})", line=dict(color=col, width=2, dash=dash)))
    fig5.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Tourist arrivals per month", legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig5, use_container_width=True)
    st.caption("Check: the forecast for January-June 2026 is about 12% above the published first-half total (739,815), "
               "because 2026's shocks (election period, Gulf airspace closures, Ebola and the US travel advisory) pulled arrivals below trend.")
    show = tf.copy(); show["month"] = show.month.dt.strftime("%b %Y")
    st.dataframe(show[["month", "forecast", "lower_80", "upper_80", "status"]].round(0), use_container_width=True, hide_index=True)
