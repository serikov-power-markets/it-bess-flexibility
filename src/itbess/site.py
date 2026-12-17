"""Coordinated operation of an industrial hub: PV, battery, EV charging and a flexible data-centre load behind one grid connection.

One day (24 hourly steps, local time) is optimised as a linear programme over S price and PV scenarios.
First stage: the day-ahead position q[t] (MW of net import bought, negative = sold), common to all scenarios.
Second stage, per scenario: physical operation (battery, EV charging, deferrable data-centre load, PV curtailment) with the
realised price p_s and PV pv_s. The settlement is cost = p_s * n + lam * |n - q|: the energy actually exchanged n is paid at the
price, a deviation from the committed position q costs the imbalance spread lam (EUR/MWh, ASSUMED single-price spread).

With one scenario and q free the problem is the deterministic or perfect-foresight schedule.
All site parameters are assumptions (synthetic EV sessions, assumed data-centre profile); see README.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import linopy

T = 24


@dataclass
class Site:
    pv_mwp: float = 5.0
    batt_mw: float = 2.0
    batt_mwh: float = 4.0
    batt_rte: float = 0.88
    batt_wear: float = 12.0           # EUR per MWh discharged, linearised from the cycle-depth cost (see battery.py)
    import_limit: float = 6.0         # MW
    export_limit: float = 4.0
    dc_it_mw: float = 2.0             # data-centre IT load, constant (assumed)
    dc_flex_share: float = 0.30       # share of the IT load that is deferrable batch work within the day (assumed)
    dc_cap_mw: float = 3.0            # maximum IT power of the deferrable part plus base
    pue: float = 1.3
    lam: float = 15.0                 # imbalance spread, EUR/MWh (assumed)
    ev: np.ndarray = field(default_factory=lambda: default_ev())   # rows: arrival hour, departure hour, energy MWh, power MW

    @property
    def eta(self) -> float:
        return float(np.sqrt(self.batt_rte))


def default_ev(n_groups: int = 10, seed: int = 0) -> np.ndarray:
    """Synthetic fleet: session groups with arrival and departure inside the day. NOT measured data."""
    rng = np.random.default_rng(seed)
    arr = rng.choice(np.arange(6, 15), n_groups)
    dur = rng.integers(3, 10, n_groups)
    dep = np.minimum(arr + dur, 23)
    energy = rng.uniform(0.04, 0.12, n_groups) * 10      # MWh per group (a group is a set of vehicles)
    power = energy / np.maximum(dep - arr, 1) * 2.5      # connection limit leaves room to shift
    return np.column_stack([arr, dep, energy, power])


def ev_bounds(site: Site, S: int) -> np.ndarray:
    """Upper bound of the charging power of every group in every hour (zero outside the connection window), shape (S, G, T)."""
    G = len(site.ev)
    ub = np.zeros((G, T))
    for g, (a, dep, e, p) in enumerate(site.ev):
        ub[g, int(a):int(dep)] = p
    return np.broadcast_to(ub, (S, G, T)).copy()


def baseline_inflexible(site: Site) -> np.ndarray:
    """Data-centre load that cannot be moved, MW (with cooling)."""
    return np.full(T, site.dc_it_mw * (1 - site.dc_flex_share) * site.pue)


def solve(site: Site, price: np.ndarray, pv_cf: np.ndarray, q: np.ndarray | None = None, prob: np.ndarray | None = None,
          cvar_weight: float = 0.0, alpha: float = 0.9, soc0: float = 0.5, fix_n: np.ndarray | None = None,
          extra: dict | None = None) -> dict:
    """price, pv_cf: arrays (S, T) of prices (EUR/MWh) and PV capacity factors. q: first-stage position (T,), or None.

    If q is None the problem has no commitment (cost = p * n). Returns expected cost, per-scenario cost, q and schedules.
    `extra` may hold {'hour': h, 'direction': +1/-1} for the flexibility envelope (maximise a common change delta of n at hour h).
    """
    price, pv_cf = np.atleast_2d(price), np.atleast_2d(pv_cf)
    S = price.shape[0]
    prob = np.full(S, 1.0 / S) if prob is None else np.asarray(prob)
    m = linopy.Model()
    s_i, t_i = np.arange(S), np.arange(T)
    co = [s_i, t_i]; dm = ["s", "t"]
    n = m.add_variables(lower=-site.export_limit, upper=site.import_limit, coords=co, dims=dm, name="n")
    c = m.add_variables(lower=0, upper=site.batt_mw, coords=co, dims=dm, name="c")
    d = m.add_variables(lower=0, upper=site.batt_mw, coords=co, dims=dm, name="d")
    soc = m.add_variables(lower=0, upper=site.batt_mwh, coords=co, dims=dm, name="soc")
    pvu = m.add_variables(lower=0, coords=co, dims=dm, name="pvu")
    dcf = m.add_variables(lower=0, upper=site.dc_cap_mw - site.dc_it_mw * (1 - site.dc_flex_share), coords=co, dims=dm, name="dcf")
    G = len(site.ev)
    ev = m.add_variables(lower=0, upper=ev_bounds(site, S), coords=[s_i, np.arange(G), t_i], dims=["s", "g", "t"], name="ev")
    # PV
    pv_av = (pv_cf * site.pv_mwp)
    m.add_constraints(pvu <= pv_av, name="pv_av")
    # battery
    prev = soc.shift(t=1)
    init = np.zeros((S, T)); init[:, 0] = soc0 * site.batt_mwh
    m.add_constraints(soc - prev - site.eta * c + d / site.eta == init, name="soc")
    m.add_constraints(soc.isel(t=T - 1) >= soc0 * site.batt_mwh, name="soc_end")
    # data centre: deferrable energy delivered within the day
    flex_e = site.dc_it_mw * site.dc_flex_share * T
    m.add_constraints(dcf.sum("t") == flex_e, name="dc_energy")
    # EV groups: each group receives its energy inside its connection window
    m.add_constraints(ev.sum("t") == np.broadcast_to(site.ev[:, 2], (S, G)).copy(), name="ev_energy")
    # balance: n + pv + discharge = load + charge
    base = baseline_inflexible(site)
    load = dcf * site.pue + ev.sum("g")
    m.add_constraints(n + pvu + d - c - load == np.broadcast_to(base, (S, T)).copy(), name="balance")
    # objective
    cost_s = (price * n).sum("t") + site.batt_wear * d.sum("t")
    if q is not None:
        dev = m.add_variables(lower=0, coords=co, dims=dm, name="dev")
        qq = np.broadcast_to(np.asarray(q, float), (S, T)).copy()
        m.add_constraints(dev >= n - qq, name="dev_up")
        m.add_constraints(dev >= qq - n, name="dev_dn")
        cost_s = cost_s + site.lam * dev.sum("t")
    if extra is not None:                                           # flexibility envelope: no cost, maximise a common shift
        delta = m.add_variables(lower=0, upper=site.import_limit + site.export_limit, name="delta")
        h, dirn = extra["hour"], extra["direction"]
        base_n = extra["base_n"]                                    # planned net import (T,)
        m.add_constraints(n.loc[:, h] + dirn * delta == base_n[h], name="flex_hour")   # dirn=+1: reduce import by delta
        m.add_objective(-1.0 * delta)
        status, cond = m.solve("highs", output_flag=False)
        if status != "ok":                                          # the plan cannot be held in this scenario: no offer
            return {"delta": 0.0, "status": "infeasible"}
        return {"delta": float(delta.solution.values), "status": m.status}
    if q is None and cvar_weight == 0:
        m.add_objective((cost_s * prob).sum())
    elif cvar_weight == 0:
        m.add_objective((cost_s * prob).sum())
    else:
        eta_v = m.add_variables(name="var")
        xi = m.add_variables(lower=0, coords=[s_i], dims=["s"], name="xi")
        m.add_constraints(xi >= cost_s - eta_v, name="cvar")
        cvar = eta_v + (xi * prob).sum() / (1 - alpha)
        m.add_objective((1 - cvar_weight) * (cost_s * prob).sum() + cvar_weight * cvar)
    m.solve("highs", output_flag=False)
    sol = {k: getattr(m.variables[k], "solution").values for k in ("n", "c", "d", "soc", "pvu", "dcf", "ev")}
    costs = (price * sol["n"]).sum(1) + site.batt_wear * sol["d"].sum(1)
    if q is not None:
        costs = costs + site.lam * np.abs(sol["n"] - np.asarray(q)[None, :]).sum(1)
    return {"cost_s": costs, "expected": float((costs * prob).sum()), "n": sol["n"], "sol": sol}


def first_stage(site: Site, price_s: np.ndarray, pv_s: np.ndarray, prob=None, cvar_weight: float = 0.0, alpha: float = 0.9) -> np.ndarray:
    """Two-stage problem: choose q before the scenario is known. Implemented by solving once with q as a free first-stage variable."""
    price_s, pv_s = np.atleast_2d(price_s), np.atleast_2d(pv_s)
    S = price_s.shape[0]
    prob = np.full(S, 1.0 / S) if prob is None else np.asarray(prob)
    m = linopy.Model()
    s_i, t_i = np.arange(S), np.arange(T)
    co = [s_i, t_i]; dm = ["s", "t"]
    q = m.add_variables(lower=-site.export_limit, upper=site.import_limit, coords=[t_i], dims=["t"], name="q")
    n = m.add_variables(lower=-site.export_limit, upper=site.import_limit, coords=co, dims=dm, name="n")
    c = m.add_variables(lower=0, upper=site.batt_mw, coords=co, dims=dm, name="c")
    d = m.add_variables(lower=0, upper=site.batt_mw, coords=co, dims=dm, name="d")
    soc = m.add_variables(lower=0, upper=site.batt_mwh, coords=co, dims=dm, name="soc")
    pvu = m.add_variables(lower=0, coords=co, dims=dm, name="pvu")
    dcf = m.add_variables(lower=0, upper=site.dc_cap_mw - site.dc_it_mw * (1 - site.dc_flex_share), coords=co, dims=dm, name="dcf")
    G = len(site.ev)
    ev = m.add_variables(lower=0, upper=ev_bounds(site, S), coords=[s_i, np.arange(G), t_i], dims=["s", "g", "t"], name="ev")
    dev = m.add_variables(lower=0, coords=co, dims=dm, name="dev")
    m.add_constraints(pvu <= pv_s * site.pv_mwp)
    init = np.zeros((S, T)); init[:, 0] = 0.5 * site.batt_mwh
    m.add_constraints(soc - soc.shift(t=1) - site.eta * c + d / site.eta == init)
    m.add_constraints(soc.isel(t=T - 1) >= 0.5 * site.batt_mwh)
    m.add_constraints(dcf.sum("t") == site.dc_it_mw * site.dc_flex_share * T)
    m.add_constraints(ev.sum("t") == np.broadcast_to(site.ev[:, 2], (S, G)).copy())
    base = baseline_inflexible(site)
    m.add_constraints(n + pvu + d - c - (dcf * site.pue + ev.sum("g")) == np.broadcast_to(base, (S, T)).copy())
    m.add_constraints(dev >= n - q)
    m.add_constraints(dev >= q - n)
    cost_s = (price_s * n).sum("t") + site.batt_wear * d.sum("t") + site.lam * dev.sum("t")
    if cvar_weight == 0:
        m.add_objective((cost_s * prob).sum())
    else:
        v = m.add_variables(name="var")
        xi = m.add_variables(lower=0, coords=[s_i], dims=["s"], name="xi")
        m.add_constraints(xi >= cost_s - v)
        m.add_objective((1 - cvar_weight) * (cost_s * prob).sum() + cvar_weight * (v + (xi * prob).sum() / (1 - alpha)))
    m.solve("highs", output_flag=False)
    return q.solution.values.copy()
