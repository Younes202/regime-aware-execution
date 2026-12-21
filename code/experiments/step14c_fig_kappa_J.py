"""Revision 2: Figure 1 on the criterion J (data: results/rev2_J_kappa_grid.csv from step14b)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ka = pd.read_csv(ROOT / "results" / "rev2_J_kappa_grid.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for pol, mk in (("RAC-filtered", "o-"), ("RAC-oracle", "s--")):
    for a, sub in zip(ax, ("crisis", "all")):
        a.errorbar(ka.kappa_ratio, ka[f"{sub}_{pol}"],
                   yerr=[ka[f"{sub}_{pol}"] - ka[f"{sub}_{pol}_lo"], ka[f"{sub}_{pol}_hi"] - ka[f"{sub}_{pol}"]],
                   fmt=mk, capsize=3, label=pol)
for a, t in zip(ax, ("Crisis starts", "All paths")):
    a.axhline(0, color="grey", lw=0.8); a.set_xlabel(r"urgency ratio $\max\kappa/\min\kappa$")
    a.set_ylabel("saving over AC-uncond on $J$ (%)"); a.set_title(t); a.legend()
for x, b, y in zip(ka.kappa_ratio, ka.beta, ka["crisis_RAC-filtered"]):
    if b <= 1.0 or b == 2.0:
        ax[0].annotate(r"$\beta=%g$" % b, (x, y), fontsize=7, textcoords="offset points", xytext=(4, 6) if b < 2 else (2, 10))
fig.tight_layout()
fig.savefig(ROOT / "figures" / "rev2_kappa_dispersion_J.png", dpi=150)
print("saved")
