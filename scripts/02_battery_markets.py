"""Day-ahead revenue of a 1 MW / 4 MWh battery in Italian zones and Germany, 2023-2025, with three wear models.

modes: none (no wear cost), linear (10 EUR/MWh discharged, the value used in the German study), layers (cycle-depth cost, see battery.py).
Perfect foresight of the day-ahead price within the day: an upper bound, not an achievable revenue.
"""
from __future__ import annotations
import sys, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from itbess import battery as bt, data

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
CASES = [("NORD", "Europe/Rome"), ("SUD", "Europe/Rome"), ("SICI", "Europe/Rome"), ("DE", "Europe/Berlin")]


def day_job(args):
    warnings.filterwarnings("ignore")
    zone, day, p, mode, n100 = args
    b = bt.Battery(n100=n100)
    r = bt.solve_day(b, p, mode=mode)
    dmg = bt.damage_of_path(b, r["soc"])
    return dict(zone=zone, day=day, mode=mode, n100=n100, revenue=r["revenue"], wear=r["wear_cost"], net=r["net"],
                discharged=r["discharged_mwh"], damage=dmg)


def main() -> None:
    jobs = []
    for zone, tz in CASES:
        s = data.de_prices() if zone == "DE" else data.prices(zone)
        s = s[(s.index >= "2023-01-01") & (s.index < "2026-01-01")]
        for day, p in data.local_days(s, tz):
            for mode in ("none", "linear", "layers"):
                jobs.append((zone, day, p, mode, 5000.0))
            if zone in ("NORD", "SUD"):
                for n in (2500.0, 10000.0):
                    jobs.append((zone, day, p, "layers", n))
    with Pool(6) as pool:
        rows = pool.map(day_job, jobs, chunksize=20)
    df = pd.DataFrame(rows)
    df["year"] = pd.to_datetime(df["day"]).dt.year
    df.to_csv(RES / "battery_days.csv", index=False)
    g = df.groupby(["zone", "year", "mode", "n100"]).agg(days=("net", "size"), revenue=("revenue", "sum"), wear=("wear", "sum"),
                                                      net=("net", "sum"), discharged=("discharged", "sum"), damage=("damage", "sum")).reset_index()
    sc = 365.0 / g["days"]
    g["revenue_k_eur_per_mw_yr"] = g["revenue"] * sc / 1e3
    g["net_k_eur_per_mw_yr"] = g["net"] * sc / 1e3
    g["cycles_per_year"] = g["discharged"] * sc / 4.0          # equivalent full cycles of a 4 MWh battery
    g["cycle_damage_per_year"] = g["damage"] * sc
    b = bt.Battery()
    g["soh_10y"] = [bt.soh_after(b, d, 10.0) for d in g["cycle_damage_per_year"]]
    g.to_csv(RES / "battery_summary.csv", index=False)
    print(g.round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())
