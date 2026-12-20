"""RQ1 robustness grid with paired-bootstrap 95% CIs.

Grid (SPY, K=4): days {5,10,20} x beta {0,1,2} x drift {off,on}; plus K {3,5} and QQQ
for the base case at each horizon. Saving = % reduction of the mean-variance objective of
each policy vs. classic Almgren-Chriss with unconditional parameters (AC-uncond).
Output: results/rq1_robust.csv, figures/rq1_robust_heatmap.png, figures/rq1_horizon.png
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from rae.rq1 import BETA_BASE, run  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
configs = []
for days in (5, 10, 20):
    for beta in (0.0, BETA_BASE, 2.0):
        for drift in (False, True):
            configs.append(dict(asset="SPY", K=4, days=days, beta=beta, drift=drift))
    configs.append(dict(asset="SPY", K=3, days=days, beta=BETA_BASE, drift=False))
    configs.append(dict(asset="SPY", K=5, days=days, beta=BETA_BASE, drift=False))
    configs.append(dict(asset="QQQ", K=4, days=days, beta=BETA_BASE, drift=False))

rows = []
t0 = time.time()
for i, c in enumerate(configs):
    row, *_ = run(**c, n_paths=30_000, seed=11, n_boot=300)
    rows.append(row)
    print(f"[{i+1}/{len(configs)} {time.time()-t0:5.0f}s] {c} -> all {row['all_RAC-filtered_saving_pct']:.2f}% "
          f"[{row['all_RAC-filtered_ci_lo']:.2f},{row['all_RAC-filtered_ci_hi']:.2f}] | crisis "
          f"{row['crisis_RAC-filtered_saving_pct']:.2f}% [{row['crisis_RAC-filtered_ci_lo']:.2f},"
          f"{row['crisis_RAC-filtered_ci_hi']:.2f}] (n={row['n_crisis']})", flush=True)
    pd.DataFrame(rows).to_csv(RES / "rq1_robust.csv", index=False)

df = pd.DataFrame(rows)
base = df[(df.asset == "SPY") & (df.K == 4)]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, drift in zip(axes, (False, True)):
    sub = base[base.drift == drift].pivot(index="beta", columns="days", values="crisis_RAC-filtered_saving_pct")
    im = ax.imshow(sub.values, cmap="Greens", aspect="auto", origin="lower")
    ax.set_xticks(range(sub.shape[1]), sub.columns); ax.set_yticks(range(sub.shape[0]), sub.index)
    ax.set_xlabel("program length (days)"); ax.set_ylabel("liquidity exponent beta")
    for (i, j), v in np.ndenumerate(sub.values):
        ax.text(j, i, f"{v:.1f}%", ha="center", va="center")
    ax.set_title(f"Crisis-start saving, RAC-filtered vs AC (drift {'on' if drift else 'off'})")
fig.tight_layout(); fig.savefig(FIG / "rq1_robust_heatmap.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4))
b = base[(base.beta == BETA_BASE) & (~base.drift)].sort_values("days")
for pol, mk in (("RAC-filtered", "o-"), ("RAC-oracle", "s--"), ("AC-start", "^:")):
    ax.errorbar(b.days, b[f"all_{pol}_saving_pct"],
                yerr=[b[f"all_{pol}_saving_pct"] - b[f"all_{pol}_ci_lo"], b[f"all_{pol}_ci_hi"] - b[f"all_{pol}_saving_pct"]],
                fmt=mk, capsize=3, label=pol)
ax.axhline(0, color="grey", lw=0.8)
ax.set_xlabel("program length (days)"); ax.set_ylabel("MV objective saving vs AC (%)")
ax.set_title("Value of regime information by horizon (all paths, beta=0.7)"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "rq1_horizon.png", dpi=150)
print("done", f"{time.time()-t0:.0f}s")
