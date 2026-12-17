import numpy as np
from itbess import site as st, mpc


def _day():
    h = np.arange(24)
    price = 60 + 30 * np.sin((h - 6) / 24 * 2 * np.pi) + 10 * (h == 19)
    pv = np.clip(np.sin((h - 6) / 12 * np.pi), 0, None) * 0.7
    return price, pv


def test_mpc_with_perfect_pv_forecast_matches_full_day_optimum():
    price, pv = _day()
    site = st.Site()
    opt = st.solve(site, price[None, :], pv[None, :])["expected"]
    got = mpc.run_day(site, price, pv, pv)
    assert abs(got - opt) < 1e-3 * max(abs(opt), 1.0) + 0.5


def test_mpc_cost_rises_with_a_bad_forecast_but_stays_feasible():
    price, pv = _day()
    site = st.Site()
    good = mpc.run_day(site, price, pv, pv)
    bad = mpc.run_day(site, price, pv, np.clip(pv * 0.5, 0, 1))
    assert np.isfinite(bad) and bad >= good - 1.0
