"""Hourly receding-horizon control of the site (no day-ahead commitment): the day-ahead price of the day is known, the PV forecast is
updated each hour with the ratio of observed to forecast PV (persistence of the forecast error), the remaining horizon is re-optimised
and only the first hour is applied. Single-price settlement at the day-ahead price, so no imbalance term."""
from __future__ import annotations
import numpy as np
import linopy
from .site import Site, T, baseline_inflexible


def solve_from(site: Site, t0: int, price: np.ndarray, pv_cf: np.ndarray, soc: float, dc_left: float, ev_left: np.ndarray) -> dict:
    H = T - t0
    ti = np.arange(H)
    m = linopy.Model()
    n = m.add_variables(lower=-site.export_limit, upper=site.import_limit, coords=[ti], dims=["t"], name="n")
    c = m.add_variables(lower=0, upper=site.batt_mw, coords=[ti], dims=["t"], name="c")
    d = m.add_variables(lower=0, upper=site.batt_mw, coords=[ti], dims=["t"], name="d")
    s = m.add_variables(lower=0, upper=site.batt_mwh, coords=[ti], dims=["t"], name="soc")
    pvu = m.add_variables(lower=0, coords=[ti], dims=["t"], name="pvu")
    dcf = m.add_variables(lower=0, upper=site.dc_cap_mw - site.dc_it_mw * (1 - site.dc_flex_share), coords=[ti], dims=["t"], name="dcf")
    G = len(site.ev)
    ub = np.zeros((G, H))
    for g, (a, dep, e, p) in enumerate(site.ev):
        for k in range(H):
            if a <= t0 + k < dep:
                ub[g, k] = p
    ev = m.add_variables(lower=0, upper=ub, coords=[np.arange(G), ti], dims=["g", "t"], name="ev")
    m.add_constraints(pvu <= pv_cf[t0:] * site.pv_mwp)
    init = np.zeros(H); init[0] = soc
    m.add_constraints(s - s.shift(t=1) - site.eta * c + d / site.eta == init)
    m.add_constraints(s.isel(t=H - 1) >= 0.5 * site.batt_mwh)
    m.add_constraints(dcf.sum("t") == dc_left)
    m.add_constraints(ev.sum("t") == ev_left)
    base = baseline_inflexible(site)[t0:]
    m.add_constraints(n + pvu + d - c - (dcf * site.pue + ev.sum("g")) == base)
    m.add_objective((price[t0:] * n).sum() + site.batt_wear * d.sum())
    m.solve("highs", output_flag=False)
    return {k: float(getattr(v, "solution").values[0]) if k != "ev" else v.solution.values[:, 0].copy()
            for k, v in (("n", n), ("c", c), ("d", d), ("soc", s), ("pvu", pvu), ("dcf", dcf), ("ev", ev))}


def run_day(site: Site, price: np.ndarray, pv_true: np.ndarray, pv_fc: np.ndarray) -> float:
    """Realised cost (EUR) of one day under hourly MPC."""
    soc, dc_left, ev_left, cost = 0.5 * site.batt_mwh, site.dc_it_mw * site.dc_flex_share * T, site.ev[:, 2].copy(), 0.0
    ratio = 1.0
    for t in range(T):
        fc = pv_fc.copy(); fc[t:] = np.clip(fc[t:] * ratio, 0, 1)
        a = solve_from(site, t, price, fc, soc, dc_left, ev_left)
        # apply the first hour against the true PV: PV use is limited by the true availability, the grid exchange absorbs the difference
        pv_av = pv_true[t] * site.pv_mwp
        pvu = min(a["pvu"], pv_av)
        base = baseline_inflexible(site)[t]
        n = base + a["dcf"] * site.pue + a["ev"].sum() + a["c"] - a["d"] - pvu
        n = float(np.clip(n, -site.export_limit, site.import_limit))
        cost += price[t] * n + site.batt_wear * a["d"]
        soc = soc + site.eta * a["c"] - a["d"] / site.eta
        dc_left -= a["dcf"]; ev_left = np.maximum(ev_left - a["ev"], 0)
        if pv_fc[t] > 0.02:
            ratio = float(np.clip(pv_true[t] / pv_fc[t], 0.3, 1.5))
    return cost
