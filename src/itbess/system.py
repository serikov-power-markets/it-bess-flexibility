"""Zonal PyPSA model of the Italian power system: calibration year 2023 (dispatch only) and planning years 2030 and 2040.

Seven market zones as nodes, interzonal limits from the Terna and Snam scenario document (DDS 2024, Figure 12), generation and
demand scaled to the scenario energy balance (Table 18), hourly shapes from ENTSO-E 2023. Batteries are extendable per zone in three
durations. Everything not read from the DDS or ENTSO-E is an assumption and listed in the README.
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np, pandas as pd
from . import data

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
ZONES = data.ZONES
GAS_EF = 0.202                 # t CO2 per MWh_th
CCGT_EFF, OCGT_EFF = 0.58, 0.41
DISCOUNT = 0.07


def annuity(r, n):
    return r / (1 - (1 + r) ** -n)


def costs() -> dict:
    c = pd.read_csv(PROC / "technology_data_v0.16.0_costs_2030.csv")
    v = lambda t, p: float(c[(c.technology == t) & (c.parameter == p)].value.iloc[0])   # noqa: E731
    inv = v("battery inverter", "investment") * 1e3
    e = v("battery storage", "investment") * 1e3
    return {"inverter": inv * (annuity(DISCOUNT, v("battery inverter", "lifetime")) + v("battery inverter", "FOM") / 100),
            "energy": e * annuity(DISCOUNT, v("battery storage", "lifetime")),
            "ocgt": v("OCGT", "investment") * 1e3 * (annuity(DISCOUNT, 25) + v("OCGT", "FOM") / 100),
            "ocgt_vom": v("OCGT", "VOM")}


def zonal_series(year: int = 2023) -> dict:
    """Hourly ENTSO-E series (UTC, one year) per zone and quantity; missing hours are filled by interpolation."""
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h", tz="UTC")
    out = {}
    for z in ZONES:
        g = pd.read_csv(data.RAW / f"gen_{z}.csv", parse_dates=["time"])
        g["time"] = pd.DatetimeIndex(g["time"]).tz_convert("UTC")
        ser = lambda k: g[g.key == k].groupby("time").value.mean().reindex(idx)       # noqa: E731
        d = pd.DataFrame(index=idx)
        d["load"] = data.series("load", z).reindex(idx)
        d["solar"] = ser("B16")
        d["wind"] = ser("B19").fillna(0) + ser("B18").fillna(0)
        d["ror"] = ser("B11"); d["res"] = ser("B12"); d["phs"] = ser("B10")
        d["gas"] = ser("B04")
        d["other_res"] = ser("B01").fillna(0) + ser("B09").fillna(0) + ser("B17").fillna(0)
        d["other_fossil"] = ser("B03").fillna(0) + ser("B05").fillna(0) + ser("B06").fillna(0) + ser("B20").fillna(0)
        d["price"] = data.prices(z).reindex(idx)
        out[z] = d.interpolate(limit=6).bfill().ffill().fillna(0.0)
    return out


def net_imports(year: int = 2023) -> pd.DataFrame:
    """Net physical import per zone from the border flows (MW, hourly): flows from foreign zones into the zone minus flows out."""
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h", tz="UTC")
    foreign = {"NORD": ["CH", "FR", "AT", "SI"], "SUD": ["GR"], "CSUD": ["ME"], "SICI": ["MT"]}
    out = pd.DataFrame(0.0, index=idx, columns=ZONES)
    for z, fs in foreign.items():
        for f in fs:
            fin, fout = data.RAW / f"flow_{f}-{z}.csv", data.RAW / f"flow_{z}-{f}.csv"
            if fin.exists():
                out[z] += pd.read_csv(fin, parse_dates=["time"]).assign(time=lambda x: pd.DatetimeIndex(x.time).tz_convert("UTC")).groupby("time").value.mean().reindex(idx).fillna(0)
            if fout.exists():
                out[z] -= pd.read_csv(fout, parse_dates=["time"]).assign(time=lambda x: pd.DatetimeIndex(x.time).tz_convert("UTC")).groupby("time").value.mean().reindex(idx).fillna(0)
    return out


def transfer(year: int) -> pd.DataFrame:
    t = pd.read_csv(PROC / "dds2024_transfer.csv")
    t = t[t.year == year].copy()
    t["cap_mw"] = (t.gw_a_to_b + t.gw_b_to_a) / 2 * 1e3      # direction read from arrows is ambiguous: the mean is used both ways
    return t


def build_network(year: int, scenario: dict, series: dict, imports: pd.DataFrame | None, step: int = 3, gas_price: float = 35.0,
                  co2: float = 80.0, extendable: bool = True, flex: dict | None = None, calibration: bool = False,
                  gas_eff: float = CCGT_EFF, dds_storage: bool = False):
    import pypsa
    n = pypsa.Network()
    idx = series[ZONES[0]].index
    snaps = idx[::step].tz_localize(None)
    n.set_snapshots(snaps)
    n.snapshot_weightings.loc[:, :] = float(step)
    c = costs()
    nat = pd.read_csv(PROC / "dds2024_national.csv").set_index("quantity")
    zon = pd.read_csv(PROC / "dds2024_zonal.csv")
    col = {2023: "2023", 2030: "2030_PNIEC_Policy", 2040: "2040_DE_IT"}[year]
    zq = lambda q, z: float(zon[(zon.quantity == q) & (zon.zone == z)][col].iloc[0])     # noqa: E731
    tw = lambda s: s.rolling(step, min_periods=1).mean().iloc[::step].to_numpy()        # noqa: E731
    load23 = {z: series[z]["load"] for z in ZONES}
    tot23 = sum(v.sum() for v in load23.values())
    target_load = float(nat.loc["electricity_demand_pure", col]) * 1e6 if not calibration else tot23
    # solar and wind energy per zone proportional to capacity times a zone factor (ENTSO-E capacity factor against the capacity-weighted mean)
    def energy_split(kind, cap_key, total_twh):
        cap23 = {z: float(zon[(zon.quantity == cap_key) & (zon.zone == z)]["2023"].iloc[0]) for z in ZONES}
        cf = {z: series[z][kind].sum() / (cap23[z] * 1e3) for z in ZONES}               # MWh per MW of 2023 capacity
        wavg = sum(cf[z] * cap23[z] for z in ZONES) / sum(cap23.values())
        kap = {z: cf[z] / wavg for z in ZONES}
        w = {z: zq(cap_key, z) * kap[z] for z in ZONES}
        s = sum(w.values())
        return {z: total_twh * 1e6 * w[z] / s for z in ZONES}
    e_solar = energy_split("solar", "solar_capacity", float(nat.loc["solar_generation", col]))
    e_wind = energy_split("wind", "wind_capacity", float(nat.loc["wind_generation", col]))
    hyd23 = {z: (series[z]["ror"] + series[z]["res"]).sum() for z in ZONES}
    e_hydro = {z: float(nat.loc["hydro_generation", col]) * 1e6 * hyd23[z] / sum(hyd23.values()) for z in ZONES}
    oth23 = {z: series[z]["other_res"].sum() for z in ZONES}
    e_othres = {z: float(nat.loc["other_res_generation", col]) * 1e6 * oth23[z] / max(sum(oth23.values()), 1) for z in ZONES}
    nf23 = {z: series[z]["other_fossil"].sum() for z in ZONES}
    e_nonres = {z: float(nat.loc["other_non_res_generation", col]) * 1e6 * nf23[z] / max(sum(nf23.values()), 1) for z in ZONES}
    imp_tot = float(nat.loc["net_imports", col]) * 1e6
    imp_z = None
    if imports is not None:
        imp_z = imports
    gp = gas_price / gas_eff + GAS_EF / gas_eff * co2 + 5.6
    gp_o = gas_price / OCGT_EFF + GAS_EF / OCGT_EFF * co2 + c["ocgt_vom"]
    for z in ZONES:
        n.add("Bus", z)
    for z in ZONES:
        s = series[z]
        load = s["load"] * (target_load / tot23)
        n.add("Load", f"load_{z}", bus=z, p_set=tw(load))
        for name, e in (("solar", e_solar[z]), ("wind", e_wind[z])):
            cap = zq(f"{name}_capacity", z) * 1e3
            if cap <= 0:
                continue
            shape = s[name] / max(s[name].mean(), 1e-9)
            pmax = shape * (e / 8760.0) / cap
            n.add("Generator", f"{name}_{z}", bus=z, p_nom=cap, p_max_pu=np.clip(tw(pmax), 0, 1), marginal_cost=0.01)
        hshape = (s["ror"] + s["res"]) / max((s["ror"] + s["res"]).mean(), 1e-9)
        n.add("Load", f"hydro_{z}", bus=z, p_set=-tw(hshape * e_hydro[z] / 8760.0))      # hydro as a fixed injection (profile of 2023)
        n.add("Load", f"othres_{z}", bus=z, p_set=-np.full(len(snaps), e_othres[z] / 8760.0))
        n.add("Load", f"nonres_{z}", bus=z, p_set=-np.full(len(snaps), e_nonres[z] / 8760.0))
        gas_cap = float(series[z]["gas"].max()) * 1.1
        n.add("Generator", f"gas_{z}", bus=z, p_nom=gas_cap, marginal_cost=gp)
        n.add("Generator", f"ocgt_new_{z}", bus=z, p_nom_extendable=True, capital_cost=c["ocgt"], marginal_cost=gp_o)
        n.add("Generator", f"shed_{z}", bus=z, p_nom=1e6, marginal_cost=3000.0)
    if imp_z is not None:
        shape = imp_z.sum(1)
        f = imp_tot / max(float(shape.sum()), 1.0) if not calibration else 1.0
        for z in ZONES:
            if imp_z[z].abs().sum() > 0:
                n.add("Load", f"import_{z}", bus=z, p_set=-tw(imp_z[z] * f))
    else:
        for z in ZONES:
            n.add("Load", f"import_{z}", bus=z, p_set=-np.full(len(snaps), imp_tot / 8760.0 / len(ZONES)))
    tr = transfer(year if year in (2030, 2040) else 2023)
    for _, r in tr.iterrows():
        n.add("Link", f"{r['from']}-{r['to']}", bus0=r["from"], bus1=r["to"], p_nom=r.cap_mw, p_min_pu=-1.0, efficiency=1.0)
    # existing storage: pumped hydro (50 GWh, 8 hours, power split by 2023 pumping generation) and small-scale plus capacity-market batteries (3 hours assumed)
    phs = {z: float(series[z]["phs"].sum()) for z in ZONES}
    ps = sum(phs.values())
    for z in ZONES:
        pw = float(nat.loc["existing_pumped_storage", col]) * 1e3 / 8.0 * phs[z] / ps
        if pw > 0:
            n.add("StorageUnit", f"phs_{z}", bus=z, p_nom=pw, max_hours=8.0, efficiency_store=0.85 ** 0.5, efficiency_dispatch=0.85 ** 0.5,
                  cyclic_state_of_charge=True)
        e_small = (zq("storage_small_scale", z) + zq("storage_capacity_market", z)) * 1e3
        if e_small > 0:
            n.add("StorageUnit", f"bat_existing_{z}", bus=z, p_nom=e_small / 3.0, max_hours=3.0, efficiency_store=0.92, efficiency_dispatch=0.92,
                  cyclic_state_of_charge=True)
        e_dds = zq("storage_utility_scale_dds", z) * 1e3 if dds_storage else 0.0
        if e_dds > 0:
            n.add("StorageUnit", f"bat_dds_{z}", bus=z, p_nom=e_dds / 4.0, max_hours=4.0, efficiency_store=0.92, efficiency_dispatch=0.92,
                  cyclic_state_of_charge=True)
        if extendable:
            for h in (2, 4, 8):
                n.add("StorageUnit", f"bat{h}_{z}", bus=z, p_nom_extendable=True, max_hours=float(h), efficiency_store=0.92,
                      efficiency_dispatch=0.92, capital_cost=c["inverter"] + h * c["energy"], cyclic_state_of_charge=True)
    return n


def solve(n, output=False):
    logging.getLogger("pypsa").setLevel(logging.ERROR); logging.getLogger("linopy").setLevel(logging.ERROR)
    status, cond = n.optimize(solver_name="highs", solver_options={"threads": 4, "log_to_console": False})
    return status, cond
