"""Out-of-sample test of the site coordination strategies on 2025 days (Northern Italy prices and PV shape).

Scenarios for a day: the realised (price, PV) pairs of the 30 previous days of the same type (weekday or weekend), a joint empirical
distribution. The PV forecast for MPC is the mean scenario. Strategies:
  rule        no commitment; EV charging on arrival, batch load flat, battery idle, PV self-use
  det         first-stage position from the mean scenario (S=1), operation re-optimised on the realised day
  stoch       first-stage position from the 30 scenarios
  cvar        as stoch with a CVaR weight 0.5 (alpha 0.9)
  mpc         hourly receding horizon, day-ahead price known (single price), PV forecast corrected by observed ratio
  perfect     realised day known before the commitment (lower bound)
EVPI = stoch - perfect (both realised, out of sample); VSS = det - stoch.
"""
from __future__ import annotations
import sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from itbess import data, site as st, mpc

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
S_WIN = 30
SITE = st.Site()


def load_days(zone="NORD"):
    p = data.prices(zone).tz_convert("Europe/Rome")
    g = pd.read_csv(data.RAW / f"gen_{zone}.csv", parse_dates=["time"])
    sol = g[g.key == "B16"].groupby("time").value.mean()
    sol.index = pd.DatetimeIndex(sol.index).tz_convert("Europe/Rome")
    cf = (sol / sol.quantile(0.995)).clip(0, 1)
    days = {}
    for day, gp in p.groupby(p.index.date):
        if len(gp) == 24 and day.year >= 2024:
            c = cf.reindex(gp.index)
            if c.notna().all():
                days[pd.Timestamp(day)] = (gp.to_numpy(), c.to_numpy())
    return days


def rule_cost(p, c):
    """Uncontrolled operation: EV on arrival, batch load flat, no battery, PV self-use."""
    s = SITE
    ev = np.zeros(24)
    for a, dep, e, pw in s.ev:
        k, left = int(a), e
        while left > 1e-9 and k < 24:
            x = min(pw, left); ev[k] += x; left -= x; k += 1
    dc = np.full(24, s.dc_it_mw * s.dc_flex_share * s.pue)
    load = st.baseline_inflexible(s) + dc + ev
    n = np.clip(load - c * s.pv_mwp, -s.export_limit, s.import_limit)
    return float((p * n).sum())


def one_day(args):
    day, hp, hc, p, c = args
    pm, cm = hp.mean(0, keepdims=True), hc.mean(0, keepdims=True)
    r = {"day": day, "rule": rule_cost(p, c)}
    q_det = st.first_stage(SITE, pm, cm)
    q_sto = st.first_stage(SITE, hp, hc)
    q_cvar = st.first_stage(SITE, hp, hc, cvar_weight=0.5, alpha=0.9)
    for name, q in (("det", q_det), ("stoch", q_sto), ("cvar", q_cvar)):
        r[name] = st.solve(SITE, p, c, q=q)["expected"]
    r["perfect"] = st.solve(SITE, p, c)["expected"]
    r["mpc"] = mpc.run_day(SITE, p, c, cm[0])
    return r


def main(n_days: int = 60) -> None:
    days = load_days()
    keys = sorted(days)
    test = [k for k in keys if k.year == 2025][:: max(1, len([k for k in keys if k.year == 2025]) // n_days)][:n_days]
    jobs = []
    for k in test:
        wk = k.dayofweek >= 5
        hist = [j for j in keys if j < k and (j.dayofweek >= 5) == wk][-S_WIN:]
        jobs.append((k, np.stack([days[j][0] for j in hist]), np.stack([days[j][1] for j in hist]), *days[k]))
    t0 = time.time()
    with Pool(5) as pool:
        rows = pool.map(one_day, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "site_coordination_days.csv", index=False)
    m = df.drop(columns="day").agg(["mean", "std"]).T
    m["se"] = m["std"] / np.sqrt(len(df))
    out = m.round(2)
    out.to_csv(RES / "site_coordination_summary.csv")
    paired = pd.DataFrame({
        "EVPI_stoch_minus_perfect": df["stoch"] - df["perfect"], "VSS_det_minus_stoch": df["det"] - df["stoch"],
        "mpc_minus_stoch": df["mpc"] - df["stoch"], "stoch_minus_rule": df["stoch"] - df["rule"]})
    ps = paired.agg(["mean", "std"]).T
    ps["se"] = ps["std"] / np.sqrt(len(df))
    ps.round(2).to_csv(RES / "site_coordination_paired.csv")
    cv = pd.DataFrame({k: [df[k].quantile(0.9)] for k in ("rule", "det", "stoch", "cvar", "mpc", "perfect")}, index=["p90_cost"]).T
    cv.round(1).to_csv(RES / "site_coordination_tail.csv")
    print(out); print(ps.round(2)); print(cv, len(df), "days", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
