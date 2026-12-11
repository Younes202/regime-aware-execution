"""Figure for the revision: regret against the true beta (reads results/rev_breakeven.csv, seed 202)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "results" / "rev_breakeven.csv")
df = df[df.seed == 202]
series = [("AC", "hat1.0", "classic (ignores regimes)", "#257de0", "-", "o"),
          ("RAC", "hat1.0", r"regime-aware, designed at $\hat\beta=1$", "#f47230", "-", "s"),
          ("RAC", "hat0.7", r"regime-aware, designed at $\hat\beta=0.7$", "#00b894", "--", "^"),
          ("RAC", "true", r"regime-aware, knows true $\beta$", "#f2a600", ":", "D")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
for ax, met, title in ((axes[0], "regret_J", "Time-consistent criterion $J$, all paths"),
                       (axes[1], "regret_mv_crisis", "MV objective, crisis starts")):
    for pol, des, lab, c, ls, mk in series:
        s = df[(df.policy == pol) & (df.design == des)].set_index("beta_true")[met].sort_index()
        ax.plot(s.index, s.values, ls, color=c, lw=2, marker=mk, ms=4, markevery=5, label=lab)
    ax.axvspan(0.25, 0.9, color="#000000", alpha=0.06, lw=0)
    ax.text(0.575, 0.97, "empirical\nrange", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=7.5, color="#555555")
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel(r"true elasticity of impact to volatility, $\beta$")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_xlim(0, 2.5)
axes[0].set_ylabel("regret vs true-market oracle (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(ROOT / "figures" / "rev_beta_breakeven.png", dpi=200)
