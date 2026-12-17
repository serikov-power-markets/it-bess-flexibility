import numpy as np
from itbess import battery as bt


def test_slopes_integrate_to_cycle_cost():
    b = bt.Battery()
    s = b.slopes()
    assert np.all(np.diff(s) > 0)                                     # convex
    assert np.isclose(s.sum() * b.energy / b.layers, b.cycle_cost(1.0))


def test_arbitrage_two_price_levels():
    b = bt.Battery(power=1.0, energy=2.0, rte=1.0)
    price = np.array([10.0] * 6 + [100.0] * 6 + [10.0] * 6 + [100.0] * 6)
    r = bt.solve_day(b, price, mode="none")
    assert r["net"] > 0 and r["soc"].max() <= 2.0 + 1e-6 and r["soc"].min() >= -1e-9


def test_no_simultaneous_charge_discharge_at_negative_prices():
    b = bt.Battery(power=1.0, energy=1.0, rte=0.8)
    r = bt.solve_day(b, np.full(24, -50.0), mode="none")
    assert np.all(r["charge"] * r["discharge"] < 1e-6)


def test_wear_cost_matches_rainflow_on_repeated_cycles():
    # price pattern forces repeated cycles of depth x: low price for charging, high for discharging
    for depth in (0.25, 0.5, 1.0):
        b = bt.Battery(power=4.0 * depth / 1.0, energy=4.0, rte=1.0, layers=8, soc0=1.0)
        hours_down = 1
        price = np.concatenate([np.r_[np.full(hours_down, 200.0), np.full(hours_down, 1.0)] for _ in range(12)])
        price = np.pad(price, (0, 24 - len(price)), constant_values=100.0)
        r = bt.solve_day(b, price[:24], mode="layers", soc_start=1.0, soc_end=1.0)
        lp_cost = r["wear_cost"]
        cycles = r["discharged_mwh"] / (depth * b.energy)
        expected = cycles * b.cycle_cost(depth)
        assert lp_cost > 0
        # the layered cost is exact at layer boundaries for cycles that start from full
        assert abs(lp_cost - expected) / expected < 0.05, (depth, lp_cost, expected)
        rf = bt.damage_of_path(b, r["soc"], start=4.0)                  # share of life
        rf_cost = rf * b.replacement * b.energy
        assert abs(rf_cost - lp_cost) / lp_cost < 0.2, (depth, rf_cost, lp_cost)


def test_layered_cost_makes_shallow_cycles_relatively_cheaper():
    b = bt.Battery()
    assert b.cycle_cost(0.5) / 0.5 < b.cycle_cost(1.0) / 1.0
