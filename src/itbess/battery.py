"""Day-ahead scheduling of a battery with a cycle-depth degradation cost (piecewise linear) and calendar ageing.

Wear model. A cycle of depth x (fraction of the nominal energy E) uses the fraction  phi(x) = x**K / N100  of the cycle life,
where N100 is the number of full-depth cycles to the end of life (80% of the initial capacity) and K > 1 makes shallow
cycles cheaper per unit of energy. The replacement value of the energy part is R EUR/MWh, so one cycle costs
C(x) = R * E * phi(x). The convex cost is made linear by splitting the energy range into J layers; discharging from layer j
costs the slope of C between the layer boundaries (the method of Xu et al., IEEE Trans. Power Syst. 2018, 'Factoring the cycle
aging cost of batteries participating in electricity markets').

N100 and K are ASSUMED (no open cycle-life curve could be downloaded; see README). Results are shown for N100 x0.5 and x2.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class Battery:
    power: float = 1.0           # MW
    energy: float = 4.0          # MWh
    rte: float = 0.88            # round-trip efficiency (assumed)
    n100: float = 5000.0         # full-depth cycles to end of life (assumed)
    k: float = 1.5               # depth exponent (assumed)
    replacement: float = 189_900.0   # EUR/MWh of energy capacity: technology-data v0.16.0, battery storage, EUR/kWh x 1000
    layers: int = 8
    calendar_fade: float = 0.01  # share of initial capacity lost per year by calendar ageing (assumed)
    soc0: float = 0.5

    @property
    def eta(self) -> float:
        return float(np.sqrt(self.rte))

    def cycle_cost(self, x):
        """EUR for one cycle of depth x (fraction of E)."""
        return self.replacement * self.energy * np.asarray(x) ** self.k / self.n100

    def slopes(self) -> np.ndarray:
        """EUR per MWh discharged from layer j (j = 1 is the shallowest)."""
        j = np.arange(self.layers + 1) / self.layers
        c = self.cycle_cost(j)
        return np.diff(c) / (self.energy / self.layers)


def solve_day(bat: Battery, price: np.ndarray, mode: str = "layers", linear_cost: float = 10.0, binary: bool = True,
              soc_start: float | None = None, soc_end: float | None = None) -> dict:
    """Maximise revenue over one day with perfect foresight of the hourly price (EUR/MWh).

    mode: 'none' (no wear cost), 'linear' (linear_cost EUR/MWh discharged) or 'layers' (cycle-depth cost).
    Variables per hour t and layer j: charge c, discharge d (MW, battery side before efficiency) and layer energy e (MWh),
    plus one binary per hour that forbids charging and discharging in the same hour.
    """
    price = np.asarray(price, float)
    T = len(price)
    P, E, eta = bat.power, bat.energy, bat.eta
    J = bat.layers if mode == "layers" else 1
    s0 = (bat.soc0 if soc_start is None else soc_start) * E
    s_end = (bat.soc0 if soc_end is None else soc_end) * E
    nC = T * J
    iC, iD, iE = 0, nC, 2 * nC
    iU = 3 * nC
    nv = 3 * nC + T
    idx = lambda base, t, j: base + t * J + j
    lb, ub = np.zeros(nv), np.full(nv, np.inf)
    ub[iC:iD] = P; ub[iD:iE] = P; ub[iE:iU] = E / J; ub[iU:] = 1
    integrality = np.zeros(nv); integrality[iU:] = 1 if binary else 0
    cost = np.zeros(nv)
    slopes = bat.slopes() if mode == "layers" else np.array([linear_cost if mode == "linear" else 0.0])
    for t in range(T):
        for j in range(J):
            cost[idx(iC, t, j)] = price[t]                    # minimise: charging pays, discharging earns, wear costs
            cost[idx(iD, t, j)] = -price[t] + slopes[j]
    rows, cols, vals, rhs_lo, rhs_hi = [], [], [], [], []
    r = 0
    init = np.zeros(J)
    rem = s0
    for j in range(J - 1, -1, -1):                            # initial energy sits in the deepest layers first
        init[j] = min(E / J, max(rem, 0.0)); rem -= init[j]
    for t in range(T):
        for j in range(J):
            rows += [r, r, r]; cols += [idx(iE, t, j), idx(iC, t, j), idx(iD, t, j)]; vals += [1.0, -eta, 1.0 / eta]
            if t > 0:
                rows.append(r); cols.append(idx(iE, t - 1, j)); vals.append(-1.0)
                rhs_lo.append(0.0); rhs_hi.append(0.0)
            else:
                rhs_lo.append(init[j]); rhs_hi.append(init[j])
            r += 1
    for j in range(J):                                         # final energy
        rows.append(r); cols.append(idx(iE, T - 1, j)); vals.append(1.0)
    rhs_lo.append(s_end); rhs_hi.append(np.inf); r += 1
    for t in range(T):                                         # c <= P u ; d <= P (1 - u)
        for j in range(J):
            rows.append(r); cols.append(idx(iC, t, j)); vals.append(1.0)
        rows.append(r); cols.append(iU + t); vals.append(-P); rhs_lo.append(-np.inf); rhs_hi.append(0.0); r += 1
        for j in range(J):
            rows.append(r); cols.append(idx(iD, t, j)); vals.append(1.0)
        rows.append(r); cols.append(iU + t); vals.append(P); rhs_lo.append(-np.inf); rhs_hi.append(P); r += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    res = milp(cost, constraints=LinearConstraint(A, rhs_lo, rhs_hi), integrality=integrality, bounds=Bounds(lb, ub),
               options={"disp": False, "mip_rel_gap": 1e-6})
    if res.x is None:
        raise RuntimeError(res.message)
    x = res.x
    c_t = x[iC:iD].reshape(T, J).sum(1); d_t = x[iD:iE].reshape(T, J).sum(1)
    soc = x[iE:iU].reshape(T, J).sum(1)
    revenue = float((d_t * price).sum() - (c_t * price).sum())
    disch = float(d_t.sum())
    wear = float((x[iD:iE].reshape(T, J) * slopes[None, :]).sum())
    return {"revenue": revenue, "wear_cost": wear, "net": revenue - wear, "charge": c_t, "discharge": d_t, "soc": soc,
            "discharged_mwh": disch}


def damage_of_path(bat: Battery, soc: np.ndarray, start: float | None = None) -> float:
    """Share of cycle life used by a soc path (MWh), counted with the rainflow algorithm on the soc series."""
    import rainflow
    s = np.concatenate([[bat.soc0 * bat.energy if start is None else start], soc])
    d = 0.0
    for rng, _mean, count, _i0, _i1 in rainflow.extract_cycles(s):
        d += count * (rng / bat.energy) ** bat.k / bat.n100
    return float(d)


def soh_after(bat: Battery, cycle_damage_per_year: float, years: float = 10.0) -> float:
    """State of health (share of initial capacity): end of life is 80%, so full cycle damage 1.0 costs 20 points."""
    return 1.0 - 0.2 * cycle_damage_per_year * years - bat.calendar_fade * years
