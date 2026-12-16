# Project 14: AI-Based Tourism Demand Forecasting for Uganda Using Digital and Socioeconomic Data

**Student:** Ekou David, SEP26/AI&DS/0871U
**Course:** S26.CAI 7100 Foundations of Artificial Intelligence, Postgraduate Diploma in AI and Data Science, UTAMU
**Supervisor:** Prof. Fred Jjunju
**Live dashboard:** https://uganda-tourism-forecast-p14.streamlit.app
**Code repository:** https://github.com/ekoudavid/project14-dashboard
**Final report:** [`manuscript/Project14_Final_Report.pdf`](manuscript/Project14_Final_Report.pdf) (Word version alongside)
**Slides:** [`presentation/Project14_Presentation.pptx`](presentation/Project14_Presentation.pptx)

## Summary

The study tests whether AI models can forecast Uganda's monthly tourism demand better than traditional statistical methods. The target is international air arrivals at Entebbe, 2014–2023 (UCAA). These track official tourist arrivals closely (r = 0.82 across years). Google Trends search interest and the UGX/USD exchange rate are candidate predictors.

Sixteen models in four families (statistical, machine learning, deep learning, ensembles) were tuned on 2022 and scored once on 2023, at 1, 3, 6 and 12 months ahead.

| Model (2023 test year) | Mean MAPE |
|---|---|
| LSTM, past arrivals only | 12.4% |
| SVR, past arrivals only | 12.5% |
| GRU, past arrivals only | 12.5% |
| SARIMA (best on 2022 validation) | 27.4% |

**Hypotheses (Diebold–Mariano test, 5% level)**
- **H01 rejected:** LSTM was more accurate than SARIMA at 1, 3 and 6 months ahead (p ≤ 0.01).
- **H02 not rejected:** Google Trends and the exchange rate did not improve accuracy in any of 15 comparisons, and made it worse in 2.
- **H03 mixed:** the ensemble beat SARIMA but not its LSTM and GRU members.

**Extensions**
- The SVR forecast for 2026 was checked against the published 2026 months. It over-forecast most months because of shocks the model could not see (notebook 07).
- The same SVR model was applied to official monthly tourist arrivals, 2021–2025. Its 2025 backtest error was 14.9%. It forecasts 1,674,869 tourists in 2026 and 1,930,588 in 2027; the 2027 figure is indicative only (notebook 08).

## Folder structure

```
data_raw/                 original data files, never edited by hand
data_processed/           merged monthly dataset and model features
notebooks/                01–08, run in order (all already run, with outputs)
src/                      reusable forecasting functions used by the notebooks
scripts/                  build the merged dataset and check the raw data
results/                  every table produced by the notebooks
figures/                  every chart produced by the notebooks
app/                      Streamlit dashboard, user guide and screenshots
manuscript/               final report (Word and PDF)
presentation/             presentation slides
data_manifest.csv         provenance: source, URL, access date, licence and checks for every raw file
data_dictionary.csv       every variable in every data file
requirements.txt          packages for the dashboard
requirements-notebooks.txt  packages for rerunning all notebooks (Python 3.13)
```

## Notebooks and handbook activities

| Notebook | Handbook activity | What it does |
|---|---|---|
| `01_eda.ipynb` | 3. Preprocessing and EDA | Seasonality, stationarity, COVID-19 break, proxy validation |
| `02_features.ipynb` | 3. Preprocessing and EDA | Lagged features and a leakage test; writes `data_processed/features.csv` |
| `03_baselines.ipynb` | 4. Baseline models | Seasonal naive, naive, SARIMA, Prophet |
| `04_ml_models.ipynb` | 5. Main models | Random Forest, XGBoost, SVR, each with and without Trends and FX |
| `05_deep_learning_ensemble.ipynb` | 5. Main models and ensemble | LSTM and GRU (3 seeds each), two ensembles (about 15 minutes on CPU) |
| `06_final_evaluation.ipynb` | 6. Evaluation and robustness | All 16 models scored on 2023, Diebold–Mariano tests, errors by season, SHAP, check against 2024–2025 |
| `07_forecast_2026.ipynb` | 6. Evaluation (extension) | SVR forecast for 2026 checked against the published 2026 months |
| `08_tourist_arrivals_2026_2027.ipynb` | 6–7. Forecast (extension) | SVR on official monthly tourist arrivals: 2025 backtest, first-half 2026 check, 2026–2027 forecast |
| `app/dashboard.py` | 7. Forecast dashboard | Interactive dashboard (see `app/USER_GUIDE.md`) |

## How to reproduce

1. Install the packages: `pip install -r requirements-notebooks.txt`
2. Build and check the dataset: `python scripts/build_merged_dataset.py`, then `python scripts/check_data.py`
3. Run notebooks 01 to 08 in order. Each one reads only the outputs of the earlier ones.
4. Start the dashboard: `streamlit run app/dashboard.py`

## Data sources

All data are public secondary data; no primary data were collected. Full details, URLs and checks are in `data_manifest.csv`.

| File | Source |
|---|---|
| `ucaa_entebbe_intl_passengers_monthly_2014_2023.csv` | Uganda Civil Aviation Authority, Statistics Publication 2023, Table D.2 |
| `ucaa_press_monthly_arrivals_2024_2026.csv` | UCAA press releases and news reports (one source per row) |
| `mtwa_tourist_arrivals_monthly_2021_2025.csv` | MTWA Statistical Abstract 2025, Table 27 |
| `tourist_arrivals_annual_2006_2025.csv` | MTWA / UBOS; World Bank |
| `mtwa_tourist_arrivals_monthly_2016.csv` | MTWA 2016 Statistical Abstract |
| `ubos_total_arrivals_all_entry_points_monthly_2020_2021.csv` | UBOS Migration Reports 2020 and 2021 |
| `google_trends_uganda_travel_monthly_2014_2025.csv` | Google Trends: topic "Uganda", Travel category, worldwide |
| `exchange_rate_ugx_usd_monthly_2014_2025.csv` | World Bank Global Economic Monitor |
| `tourism_receipts_usd_annual_2010_2019.csv` | World Bank WDI |

## Limitations

1. Entebbe air arrivals are a proxy for tourist arrivals. They include returning residents and miss overland visitors.
2. There is only one test year (2023), so the statistical tests have low power.
3. All models under-forecast 2023, a record year. Read the forecasts as a floor during strong growth.
4. Models trained on past arrivals cannot anticipate shocks. The 2026 check shows the need for risk indicators such as travel advisories, airline capacity and events.
5. Full monthly UCAA data for 2024–2026 were not published. The 2024–2026 checks use only the months reported in press releases.
