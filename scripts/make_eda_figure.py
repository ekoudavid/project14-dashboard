"""Reproduces figures/eda_entebbe_monthly_arrivals.png from data_raw. Run from the project root."""
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
m = pd.read_csv("data_raw/ucaa_entebbe_intl_passengers_monthly_2014_2023.csv")
m["date"] = pd.to_datetime(dict(year=m.year, month=m.month_num, day=1))
fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-31"), color="#f0efec", lw=0)
ax.text(pd.Timestamp("2020-04-15"), 101, "COVID-19 disruption", fontsize=8.5, color="#6b6b6b")
ax.plot(m.date, m.arrivals_deplaned / 1000, color="#2a6fdb", lw=2)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
for s in ["left", "bottom"]: ax.spines[s].set_color("#bbbbbb")
ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
ax.set_ylabel("Arrivals (thousands)", color="#444"); ax.tick_params(colors="#444", labelsize=9)
ax.set_title("International arrivals at Entebbe International Airport, monthly, 2014–2023", loc="left", fontsize=11.5, color="#222")
fig.text(0.01, 0.01, "Source: Uganda Civil Aviation Authority, Statistics Publication 2023, Table D.2", fontsize=8, color="#777")
ax.set_ylim(0, 110)
fig.subplots_adjust(bottom=0.14, top=0.9, left=0.08, right=0.98)
plt.savefig("figures/eda_entebbe_monthly_arrivals.png")
