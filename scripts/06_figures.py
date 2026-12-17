"""Figures from the result files."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
C = {"none": "#9ecae1", "linear": "#4C78A8", "layers": "#1b3a5c"}


def main() -> None:
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7))
    # a: calibration
    cal = pd.read_csv(RES / "calibration.csv")
    zones = ["NORD", "CNOR", "CSUD", "SUD", "CALA", "SICI", "SARD"]
    best = cal.iloc[(cal.model_mean - cal.obs_mean).abs().argmin()]
    ax[0, 0].bar(np.arange(7) - 0.2, [best[f"obs_{z}"] for z in zones], 0.4, color="#E45756", label="observed 2023")
    ax[0, 0].bar(np.arange(7) + 0.2, [best[f"model_{z}"] for z in zones], 0.4, color="#4C78A8", label=f"model (gas efficiency {best.gas_eff:.2f})")
    ax[0, 0].set_xticks(range(7)); ax[0, 0].set_xticklabels(zones); ax[0, 0].set_ylabel("mean day-ahead price (EUR/MWh)"); ax[0, 0].set_ylim(0, 175); ax[0, 0].legend(frameon=False, ncol=2, loc="upper center")
    ax[0, 0].set_title("Calibration year: zonal mean prices")
    # b: battery revenue
    g = pd.read_csv(RES / "battery_summary.csv"); g = g[g.n100 == 5000]
    zs = ["NORD", "SUD", "SICI", "DE"]
    for k, mode in enumerate(["none", "linear", "layers"]):
        v = [g[(g.zone == z) & (g["mode"] == mode)].net_k_eur_per_mw_yr.mean() for z in zs]
        ax[0, 1].bar(np.arange(4) + (k - 1) * 0.27, v, 0.27, color=C[mode], label={"none": "no wear cost", "linear": "10 EUR/MWh", "layers": "cycle-depth cost (assumed curve)"}[mode])
    ax[0, 1].set_xticks(range(4)); ax[0, 1].set_xticklabels(["North IT", "South IT", "Sicily", "Germany"]); ax[0, 1].set_ylabel("net revenue, perfect foresight (kEUR/MW/yr)")
    ax[0, 1].legend(frameon=False, fontsize=8); ax[0, 1].set_title("Battery 1 MW / 4 MWh, day-ahead, 2023-2025 mean")
    # c: site strategies
    p = pd.read_csv(RES / "site_coordination_summary.csv", index_col=0)
    order = ["rule", "det", "stoch", "cvar", "mpc", "perfect"]
    ax[1, 0].bar(range(len(order)), [p.loc[o, "mean"] for o in order], yerr=[p.loc[o, "se"] for o in order], color="#4C78A8")
    ax[1, 0].set_xticks(range(len(order))); ax[1, 0].set_xticklabels(order); ax[1, 0].set_ylim(4800, 6200); ax[1, 0].set_ylabel("net energy cost (EUR/day)")
    ax[1, 0].set_title("Site coordination, 60 days of 2025 (bars: s.e. of the level;\ndifferences between strategies are paired, see README)")
    # d: envelope
    f = pd.read_csv(RES / "flex_envelope.csv"); f = f[f.k == 1.0]
    for season, col in zip(["winter", "spring", "summer", "autumn"], ["#4C78A8", "#72B7B2", "#F58518", "#B279A2"]):
        s = f[(f.season == season) & (f.direction == "reduce import")].sort_values("hour")
        ax[1, 1].plot(s.hour, s.offer_90, color=col, label=season)
    ax[1, 1].set_xlabel("hour"); ax[1, 1].set_ylabel("offer reliable at 90% (MW)"); ax[1, 1].legend(frameon=False, fontsize=8)
    ax[1, 1].set_title("Flexibility envelope: reduce import")
    fig.tight_layout(); fig.savefig(FIG / "results.png", dpi=140)


if __name__ == "__main__":
    main()
