"""Integrity checks for data_raw (handbook activity 2-3). Run from the project root."""
import pandas as pd
m = pd.read_csv("data_raw/ucaa_entebbe_intl_passengers_monthly_2014_2023.csv")
printed = {2014:(666546,665953),2015:(690992,684152),2016:(703649,697930),2017:(757360,753877),2018:(849034,821198),
           2019:(924265,877842),2020:(285597,279944),2021:(506805,434883),2022:(827605,746800),2023:(978535,953559)}
assert len(m) == 120 and m.groupby("year").size().eq(12).all()
for y, (dep, arr) in printed.items():
    g = m[m.year == y]
    assert (g.departures_enplaned.sum(), g.arrivals_deplaned.sum()) == (dep, arr), y
t = pd.read_csv("data_raw/mtwa_tourist_arrivals_monthly_2016.csv")
assert (t.africa + t.overseas == t.all_tourists).all() and t.all_tourists.sum() == 1322522
print("All checks passed.")
