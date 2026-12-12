"""Merge all data_raw files into one monthly modelling dataset.
Output: data_processed/tourism_monthly_merged.csv (one row per month).
Run from the project root: python scripts/build_merged_dataset.py
"""
import pandas as pd

R = "data_raw/"

# 1. Spine: one row per month, Jan 2014 - Jul 2025
spine = pd.DataFrame({"date": pd.date_range("2014-01-01", "2025-07-01", freq="MS")})
spine["year"] = spine.date.dt.year
spine["month_num"] = spine.date.dt.month

# 2. Main monthly series (UCAA Table D.2, 2014-2023)
ucaa = pd.read_csv(R + "ucaa_entebbe_intl_passengers_monthly_2014_2023.csv")
ucaa = ucaa.rename(columns={"arrivals_deplaned": "air_arrivals", "departures_enplaned": "air_departures",
                            "total_passengers": "air_total_passengers"}).drop(columns="month")
ucaa["air_source"] = "UCAA Table D.2"

# 3. Later months from press releases (2024-2025, partial)
press = pd.read_csv(R + "ucaa_press_monthly_2024_2025_partial.csv")
press["month_num"] = pd.to_datetime(press.month, format="%b").dt.month
press = press.rename(columns={"arrivals": "air_arrivals", "departures": "air_departures",
                              "total_passengers": "air_total_passengers"})[["year", "month_num", "air_arrivals", "air_departures", "air_total_passengers"]]
press["air_source"] = "UCAA press release"

air = pd.concat([ucaa, press], ignore_index=True)
df = spine.merge(air, on=["year", "month_num"], how="left")

# 4. Annual series, repeated on each month of the year (yearly totals, NOT monthly values)
ann = pd.read_csv(R + "tourist_arrivals_annual_2006_2025.csv").rename(
    columns={"tourist_arrivals": "tourist_arrivals_year_total", "precision": "tourist_arrivals_year_precision"})
df = df.merge(ann[["year", "tourist_arrivals_year_total", "tourist_arrivals_year_precision"]], on="year", how="left")
rec = pd.read_csv(R + "tourism_receipts_usd_annual_2010_2019.csv").rename(columns={"receipts_usd": "receipts_usd_year_total"})
df = df.merge(rec[["year", "receipts_usd_year_total"]], on="year", how="left")

# 5. Short validation series (only filled where they exist)
mt = pd.read_csv(R + "mtwa_tourist_arrivals_monthly_2016.csv").rename(
    columns={"africa": "mtwa_tourists_africa", "overseas": "mtwa_tourists_overseas", "all_tourists": "mtwa_tourists_all"})
df = df.merge(mt.drop(columns="month"), on=["year", "month_num"], how="left")
ub = pd.read_csv(R + "ubos_total_arrivals_all_entry_points_monthly_2020_2021.csv").rename(columns={"total_arrivals": "ubos_all_arrivals"})
df = df.merge(ub.drop(columns="month"), on=["year", "month_num"], how="left")

# 5b. Monthly predictors: Google Trends and exchange rate (same month; lag them in the features step)
gt = pd.read_csv(R + "google_trends_uganda_travel_monthly_2014_2025.csv")
fx = pd.read_csv(R + "exchange_rate_ugx_usd_monthly_2014_2025.csv")
for t in (gt, fx):
    d = pd.to_datetime(t.pop("date"))
    t["year"], t["month_num"] = d.dt.year, d.dt.month
df = df.merge(gt, on=["year", "month_num"], how="left").merge(fx, on=["year", "month_num"], how="left")

# 6. Calendar and event features (no information from the future)
df["month_name"] = df.date.dt.strftime("%b")
df["quarter"] = df.date.dt.quarter
df["peak_month"] = df.month_num.isin([7, 8, 12]).astype(int)          # July/August and December peaks seen in 2014-2019
df["covid_period"] = ((df.date >= "2020-03-01") & (df.date <= "2021-12-01")).astype(int)
df["airport_closed"] = ((df.date >= "2020-04-01") & (df.date <= "2020-09-01")).astype(int)  # arrivals < 7,000

# 7. Role of each row in the modelling plan (handbook: train / validation / independent test)
def split(r):
    if pd.isna(r.air_arrivals):
        return "missing - request from UCAA"
    if r.air_source == "UCAA press release":
        return "extra check (press)"
    return "train" if r.year <= 2021 else ("validation" if r.year == 2022 else "test")
df["split"] = df.apply(split, axis=1)

cols = ["date", "year", "month_num", "month_name", "quarter",
        "air_arrivals", "air_departures", "air_total_passengers", "air_source", "split",
        "covid_period", "airport_closed", "peak_month",
        "tourist_arrivals_year_total", "tourist_arrivals_year_precision", "receipts_usd_year_total",
        "mtwa_tourists_all", "mtwa_tourists_africa", "mtwa_tourists_overseas", "ubos_all_arrivals",
        "google_trends_uganda_travel", "ugx_per_usd"]
df = df[cols]
for c in ["air_arrivals","air_departures","air_total_passengers","receipts_usd_year_total","mtwa_tourists_all","mtwa_tourists_africa","mtwa_tourists_overseas","ubos_all_arrivals"]:
    df[c] = df[c].astype("Int64")
df["date"] = df.date.dt.strftime("%Y-%m")
df.to_csv("data_processed/tourism_monthly_merged.csv", index=False)

# Checks
assert df.date.is_unique
assert df.google_trends_uganda_travel.notna().all() and df.ugx_per_usd.notna().all()
assert df[df.split.isin(["train", "validation", "test"])].shape[0] == 120
print(df.shape, "\n", df.split.value_counts().to_string())
