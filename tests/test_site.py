import numpy as np
from itbess import site as st

PRICE = np.array([60, 55, 50, 48, 50, 60, 80, 100, 90, 70, 50, 40, 35, 30, 35, 50, 80, 120, 130, 110, 90, 80, 70, 65.0])
PV = np.clip(np.sin((np.arange(24) - 6) / 12 * np.pi), 0, None) * 0.7


def test_energy_balance_and_constraints_hold():
    s = st.Site()
    r = st.solve(s, PRICE, PV)
    sol = {k: v[0] for k, v in r["sol"].items() if k != "ev"}
    ev = r["sol"]["ev"][0]
    load = sol["dcf"] * s.pue + ev.sum(0)
    resid = sol["n"] + sol["pvu"] + sol["d"] - sol["c"] - load - st.baseline_inflexible(s)
    assert np.abs(resid).max() < 1e-6
    for g, (a, dep, e, p) in enumerate(s.ev):
        assert abs(ev[g].sum() - e) < 1e-6 and ev[g, : int(a)].sum() < 1e-9 and ev[g, int(dep):].sum() < 1e-9
    assert abs(sol["dcf"].sum() - s.dc_it_mw * s.dc_flex_share * 24) < 1e-6
    assert sol["soc"][-1] >= 0.5 * s.batt_mwh - 1e-6


def test_coordination_beats_no_flexibility():
    flat = st.Site(batt_mw=0.0, dc_flex_share=0.0)
    flat.ev = np.column_stack([flat.ev[:, 0], flat.ev[:, 1], flat.ev[:, 2], flat.ev[:, 2] / np.maximum(flat.ev[:, 1] - flat.ev[:, 0], 1)])
    base = st.solve(flat, PRICE, PV)["expected"]
    full = st.solve(st.Site(), PRICE, PV)["expected"]
    assert full < base


def test_two_stage_vs_wait_and_see_order():
    rng = np.random.default_rng(0)
    S = 12
    price = PRICE[None, :] * (1 + 0.3 * rng.standard_normal((S, 1))) + 10 * rng.standard_normal((S, 24))
    pv = np.clip(PV[None, :] * (1 + 0.3 * rng.standard_normal((S, 1))), 0, 1)
    s = st.Site()
    ws = st.solve(s, price, pv)["expected"]                    # wait and see: no commitment
    q = st.first_stage(s, price, pv)
    rp = st.solve(s, price, pv, q=q)["expected"]
    assert rp >= ws - 1e-6                                     # information has non-negative value
    q_ev = st.first_stage(s, price.mean(0, keepdims=True), pv.mean(0, keepdims=True))
    ev_cost = st.solve(s, price, pv, q=q_ev)["expected"]
    assert ev_cost >= rp - 1e-6                                # stochastic plan is no worse than the expected-value plan


def test_envelope_is_nonnegative_and_limited_by_connection():
    s = st.Site()
    r = st.solve(s, PRICE, PV)
    base_n = r["n"][0]
    up = st.solve(s, PRICE[None, :], PV[None, :], extra={"hour": 18, "direction": +1, "base_n": base_n})
    assert 0 <= up["delta"] <= s.import_limit + s.export_limit + 1e-6
