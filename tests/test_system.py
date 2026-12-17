from pathlib import Path
import numpy as np, pandas as pd, pytest
from itbess import system as sy, data

pytestmark = [pytest.mark.filterwarnings("ignore"),
              pytest.mark.skipif(not (data.RAW / "gen_NORD.csv").exists(), reason="ENTSO-E data not downloaded (scripts/01_download_entsoe.py needs a token)")]


@pytest.fixture(scope="module")
def inputs():
    return sy.zonal_series(2023), sy.net_imports(2023)


def test_imports_match_dds_balance(inputs):
    _, imp = inputs
    assert 45e6 < imp.sum().sum() < 56e6          # DDS 2024 Table 18 gives 51 TWh for 2023


def test_transfer_limits_are_read_for_all_years():
    for y in (2023, 2030, 2040):
        t = sy.transfer(y)
        assert len(t) >= 7 and (t.cap_mw > 0).all()


def test_calibration_network_solves_without_shedding(inputs):
    s, imp = inputs
    n = sy.build_network(2023, {}, s, imp, step=24, extendable=False, calibration=True, gas_price=42.1, co2=83.0, gas_eff=0.5)
    status, cond = sy.solve(n)
    assert cond == "optimal"
    assert n.generators_t.p.filter(like="shed").sum().sum() < 1e-3


def test_more_storage_does_not_raise_cost(inputs):
    s, imp = inputs
    base = sy.build_network(2030, {}, s, imp, step=24, extendable=False, gas_price=35, co2=80, gas_eff=0.5)
    free = sy.build_network(2030, {}, s, imp, step=24, extendable=True, gas_price=35, co2=80, gas_eff=0.5)
    sy.solve(base); sy.solve(free)
    assert free.objective <= base.objective + 1e-3 * abs(base.objective)
