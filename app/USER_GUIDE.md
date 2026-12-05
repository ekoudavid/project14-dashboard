# User guide — Uganda Tourism Demand Forecast Dashboard

The dashboard shows how well each forecasting model predicted monthly international arrivals at Entebbe International Airport, and what the best model expects for the next 12 months. It is the decision-support artefact for Project 14 (handbook Activity 7).

## 1. Start the dashboard

1. Install Python 3.11 or later.
2. In a terminal, go to the project folder and install the packages:
   `pip install -r requirements.txt`
3. Start the app:
   `streamlit run app/dashboard.py`
4. Your browser opens at `http://localhost:8501`. If it does not, open that address yourself.

The dashboard reads only the files in `results/` and `data_processed/`. To refresh it with new data, rerun the notebooks in order (see the project README), then reload the page.

## 2. The four headline figures

| Figure | Meaning |
|---|---|
| Best 2023 error | The lowest mean absolute percentage error (MAPE) of any model on the 2023 test year, with the model's name below |
| SARIMA baseline, 2023 error | The error of the statistical benchmark, for comparison |
| Arrivals in 2023 | Total international arrivals at Entebbe in 2023 |
| 2023 vs 2019 | 2023 arrivals as a percentage of the pre-COVID-19 year 2019 |

## 3. Settings (left panel)

- **Evaluation period:** 2023 is the independent test year (models never saw it while being built). 2022 is the validation year used to choose model settings.
- **Forecast horizon:** how far ahead each forecast was made: 1, 3, 6 or 12 months. A 3-month-ahead forecast for June was made with data up to March.
- **Models to show:** pick any models to compare on the chart.

## 4. Tabs

**Forecast vs actual.** The black line is actual arrivals; dotted lines are the selected models' forecasts for the chosen period and horizon. The table below the chart gives each model's error (MAPE), average error in arrivals (MAE) and bias (negative = forecasts too low).

**Model comparison.** All 16 models ranked by 2023 error at each horizon, with their 2022 validation error alongside. Green is better. The second table gives the Diebold–Mariano tests of the study's three hypotheses; at 12 months ahead the test cannot be computed with 12 test months, so it is shown as blank.

**Next 12 months.** Forecasts for January–December 2024 made from data up to December 2023. **SVR (history only)** is the recommended model: it tied for best on 2023, and its forecasts for the two published 2024 months were 8.1% too low (January) and 3.8% too high (August). The shaded band is an 80% range based on the model's 2023 errors: in 8 out of 10 months, actual arrivals should fall inside it. LSTM and SARIMA can be added for comparison; both are shown because they failed here (the LSTM forecast a collapse after the record December 2023, and SARIMA has no growth trend).

**Data.** The full monthly dataset, with a button to download it as CSV.

## 5. How to read the results responsibly

- Forecasts are of **air arrivals at Entebbe**, which include returning residents and exclude overland visitors. They track official tourist arrivals closely (correlation 0.82 across years) but are not the same figure.
- All models under-forecast 2023, a record year. Treat forecasts as a **floor** in strong growth periods.
- Peak months (July, August, December) carry larger errors than other months.
- Accuracy figures come from a single test year (12 months per horizon). Retest the models as new UCAA monthly data are published.
