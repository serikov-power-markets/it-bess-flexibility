"""Flexibility envelope of the site: how much can the net grid exchange of an hour be shifted from a committed plan, with what reliability.

For a typical weekday of every season the committed plan is the deterministic schedule from the mean of 30 analog days (the previous 30
weekdays of the season). For every hour h and direction (reduce import / increase import) the largest shift delta that the site can deliver
without violating its own limits is computed separately for each analog scenario (PV realisation); the reliable offer at 90% is the
10% quantile over the scenarios and the 100% offer is the minimum. The PV deviation from the mean can be scaled (k) to show how the offer depends on
the size of the uncertainty. Prices do not enter (no cost objective): this is the physical envelope.
"""
from __future__ import annotations
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from itbess import site as st
import importlib.util, sys

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
spec = importlib.util.spec_from_file_location("coord", ROOT / "scripts" / "04_site_coordination.py")
coord = importlib.util.module_from_spec(spec); spec.loader.exec_module(coord)
SITE = st.Site()
SEASONS = {"winter": (2025, 1, 15), "spring": (2025, 4, 15), "summer": (2025, 7, 15), "autumn": (2025, 10, 15)}


def one(args):
    h, direction, pv_s, base_n = args
    r = st.solve(SITE, np.zeros((1, 24)), pv_s[None, :], extra={"hour": h, "direction": direction, "base_n": base_n})
    return r["delta"] if str(r["status"]) == "ok" else 0.0


def main() -> None:
    days = coord.load_days()
    keys = sorted(days)
    rows = []
    t0 = time.time()
    with Pool(5) as pool:
        for season, (y, m, d) in SEASONS.items():
            day = pd.Timestamp(y, m, d)
            if day not in days:
                day = [k for k in keys if k >= day][0]
            hist = [j for j in keys if j < day and j.dayofweek < 5][-30:]
            pv = np.stack([days[j][0 + 1] for j in hist])
            pm = pv.mean(0)
            plan = st.solve(SITE, np.stack([days[j][0] for j in hist]).mean(0, keepdims=True), pm[None, :])
            base_n = plan["n"][0]
            for k in ([0.5, 1.0, 2.0] if season == "summer" else [1.0]):
                pvk = np.clip(pm[None, :] + k * (pv - pm[None, :]), 0, 1)
                jobs = [(h, dr, pvk[s], base_n) for h in range(24) for dr in (1, -1) for s in range(len(pvk))]
                res = np.array(pool.map(one, jobs, chunksize=8)).reshape(24, 2, len(pvk))
                for h in range(24):
                    for i, dr in enumerate((1, -1)):
                        v = res[h, i]
                        rows.append(dict(season=season, day=str(day.date()), k=k, hour=h, direction="reduce import" if dr == 1 else "increase import",
                                         planned_n_mw=float(base_n[h]), offer_100=float(v.min()), offer_90=float(np.quantile(v, 0.1)),
                                         offer_mean=float(v.mean()), n_scen=len(pvk)))
                print(season, k, round(time.time() - t0), "s", flush=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RES / "flex_envelope.csv", index=False)
    s = df[df.k == 1.0].groupby(["season", "direction"]).agg(offer_100=("offer_100", "mean"), offer_90=("offer_90", "mean"), offer_mean=("offer_mean", "mean")).round(3)
    s.to_csv(RES / "flex_envelope_summary.csv")
    u = df[df.season == "summer"].groupby(["k", "direction"]).agg(offer_100=("offer_100", "mean"), offer_90=("offer_90", "mean"), offer_mean=("offer_mean", "mean")).round(3)
    u.to_csv(RES / "flex_envelope_uncertainty.csv")
    print(s); print(u)


if __name__ == "__main__":
    main()
