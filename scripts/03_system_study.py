"""Zonal Italian system: calibration on 2023 (dispatch only), then 2030 and 2040 with batteries from the DDS 2024 or chosen by the model.

Outputs: results/calibration.csv, results/system_scenarios.csv, results/system_storage.csv, results/zonal_prices_scenarios.csv.
"""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np, pandas as pd
from itbess import system as sy

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TTF23, EUA23 = 42.1, 83.0          # TTF: mean of weekly front-month closes 2023 (see README); EUA: ASSUMED round figure
STEP = 3


def zonal_obs(series):
    return pd.DataFrame({z: series[z].price.iloc[::STEP].values for z in sy.ZONES})


def calibration(series, imp):
    f = RES / "calibration.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []            # resume after an interruption
    done = {round(r["gas_eff"], 2) for r in rows}
    for eff in (0.58, 0.52, 0.48, 0.45):
        if eff in done:
            continue
        n = sy.build_network(2023, {}, series, imp, step=STEP, extendable=False, calibration=True, gas_price=TTF23, co2=EUA23, gas_eff=eff)
        t = time.time(); sy.solve(n)
        mp = n.buses_t.marginal_price.reset_index(drop=True); obs = zonal_obs(series)
        row = dict(gas_eff=eff, solve_s=round(time.time() - t), shed_MWh=float(n.generators_t.p.filter(like="shed").sum().sum() * STEP))
        for z in sy.ZONES:
            row[f"model_{z}"] = mp[z].mean(); row[f"obs_{z}"] = obs[z].mean()
        row["model_mean"] = mp.mean().mean(); row["obs_mean"] = obs.mean().mean()
        row["model_spread_NORD_SICI"] = (mp["NORD"] - mp["SICI"]).mean(); row["obs_spread_NORD_SICI"] = (obs["NORD"] - obs["SICI"]).mean()
        row["corr_3h_NORD"] = float(np.corrcoef(mp["NORD"], obs["NORD"])[0, 1])
        row["corr_daily_NORD"] = float(np.corrcoef(mp["NORD"].groupby(np.arange(len(mp)) // 8).mean(), obs["NORD"].groupby(np.arange(len(obs)) // 8).mean())[0, 1])
        row["mae_3h_NORD"] = float((mp["NORD"] - obs["NORD"]).abs().mean())
        rows.append(row); print(row, flush=True)
        pd.DataFrame(rows).round(3).to_csv(f, index=False)
    df = pd.DataFrame(rows)
    return float(df.loc[(df.model_mean - df.obs_mean).abs().idxmin(), "gas_eff"])


def scenarios(series, imp, eff):
    fo, fs, fz = RES / "system_scenarios.csv", RES / "system_storage.csv", RES / "zonal_prices_scenarios.csv"
    out = pd.read_csv(fo).to_dict("records") if fo.exists() else []
    stor = pd.read_csv(fs).to_dict("records") if fs.exists() else []
    zp = pd.read_csv(fz, index_col=0).to_dict("series") if fz.exists() else {}
    for year in (2030, 2040):
        for label, dds, ext in (("DDS storage only", True, False), ("storage chosen by the model", False, True)):
            if any(r["year"] == year and r["case"] == label for r in out):
                continue
            n = sy.build_network(year, {}, series, imp, step=STEP, extendable=ext, dds_storage=dds, gas_price=35.0, co2=80.0, gas_eff=eff)
            t = time.time(); status = sy.solve(n)
            mp = n.buses_t.marginal_price
            gen = n.generators_t.p
            ocgt = n.generators.p_nom_opt.filter(like="ocgt_new")
            new = n.storage_units[n.storage_units.index.str.startswith("bat") & n.storage_units.p_nom_extendable] if ext else n.storage_units.iloc[0:0]
            sto = n.storage_units
            r = dict(year=year, case=label, solve_s=round(time.time() - t), status=str(status[1]),
                     mean_price=float(mp.mean().mean()), spread_NORD_SICI=float((mp["NORD"] - mp["SICI"]).mean()),
                     price_p95=float(mp.mean(axis=1).quantile(0.95)), price_p05=float(mp.mean(axis=1).quantile(0.05)),
                     shed_GWh=float(gen.filter(like="shed").sum().sum() * STEP / 1e3), new_ocgt_GW=float(ocgt.sum() / 1e3),
                     gas_TWh=float(gen.filter(regex="^gas_").sum().sum() * STEP / 1e6), objective_bn=float(n.objective / 1e9),
                     new_storage_GW=float(new.p_nom_opt.sum() / 1e3), new_storage_GWh=float((new.p_nom_opt * new.max_hours).sum() / 1e3),
                     dds_storage_GWh=float((sto[sto.index.str.startswith("bat_dds")].p_nom * 4).sum() / 1e3))
            out.append(r); print(r, flush=True)
            zp[f"{year}_{label}"] = mp.mean()
            if ext:
                for u in new.index:
                    h = float(new.loc[u, "max_hours"]); z = u.split("_")[-1]
                    p = float(new.loc[u, "p_nom_opt"])
                    if p > 1e-3:
                        rev = float((n.storage_units_t.p[u] * mp[z]).sum() * STEP) / p
                        stor.append(dict(year=year, zone=z, hours=h, power_MW=p, energy_MWh=p * h, revenue_EUR_per_MW_yr=rev))
            pd.DataFrame(out).round(3).to_csv(fo, index=False)
            pd.DataFrame(stor).round(2).to_csv(fs, index=False)
            pd.DataFrame(zp).round(2).to_csv(fz)


def main():
    series = sy.zonal_series(2023); imp = sy.net_imports(2023)
    eff = calibration(series, imp)
    print("calibrated gas efficiency", eff, flush=True)
    scenarios(series, imp, eff)


if __name__ == "__main__":
    main()
