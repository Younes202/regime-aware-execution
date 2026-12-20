"""RQ1: value of regime information in optimal execution (SPY-calibrated regimes).

Policies compared on the same simulated paths (common random numbers):
  TWAP            equal slices
  AC-uncond       classic Almgren-Chriss with unconditional (stationary-average) parameters
  AC-start        classic AC tuned to the regime at the start, kept fixed (knows z_0)
  RAC-filtered    regime-aware AC using the real-time HMM filter (realistic)
  RAC-oracle      regime-aware AC knowing the true regime every day (upper bound)

Outputs: results/rq1_summary.csv, results/rq1_by_start_regime.csv, results/rq1_calibration.json,
figures/rq1_inventory.png, figures/rq1_shortfall_hist.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from rae.execution import simulate, summarize  # noqa: E402
from rae.rq1 import BETA_BASE, BURN_IN, build, policies_for  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
N_PATHS = 50_000
NAMES = ["Calm", "Normal", "Stressed", "Crisis"]

# ---------------------------------------------------------------- regimes and calibration (rae.rq1)
hmm, pi, prog, mkt, em = build("SPY", 4, 5, BETA_BASE, False)
K, M = hmm.k, prog.M
sig_d = hmm.daily_vol
sig_bar = np.sqrt(np.sum(pi * sig_d ** 2))
q_part, cost_frac = 0.10, sig_bar * np.sqrt(0.10)
s, eta = mkt.s, mkt.eta
lam_bps = prog.lam * prog.X * prog.S0 / 1e4
calib = {"days": prog.days, "steps_per_day": prog.spd, "participation": q_part,
         "twap_cost_avg_bps": 1e4 * cost_frac, "eta_by_regime": eta.tolist(),
         "step_vol_price_by_regime": s.tolist(), "lambda": prog.lam, "beta": BETA_BASE, "eta0": cost_frac * prog.S0 * M, "eta_bar": float(pi @ eta), "lambda_bps": lam_bps,
         "stationary": pi.tolist(), "annual_vol_pct": (100 * sig_d * np.sqrt(252)).tolist()}
(RES / "rq1_calibration.json").write_text(json.dumps(calib, indent=2))

# ---------------------------------------------------------------- policies
policies = policies_for(mkt, prog, pi, em)
f_rac = policies["RAC-oracle"]["f"]
sim = simulate(mkt, prog, policies, n_paths=N_PATHS, emission=em, burn_in=BURN_IN, seed=7)

# ---------------------------------------------------------------- results
rows = []
for name in policies:
    r = summarize(sim.shortfall[name], lam_bps); r["policy"] = name; rows.append(r)
summary = pd.DataFrame(rows).set_index("policy")
base = summary.loc["AC-uncond", "mv_objective"]
summary["mv_saving_vs_AC_pct"] = 100 * (base - summary["mv_objective"]) / base
summary.to_csv(RES / "rq1_summary.csv")
print("All paths (shortfall in bps of notional):")
print(summary.round(2))

by = []
for z in range(K):
    m = sim.start_regime == z
    for name in policies:
        r = summarize(sim.shortfall[name][m], lam_bps); r.update(policy=name, start_regime=NAMES[z], n=int(m.sum()))
        by.append(r)
by = pd.DataFrame(by)
by.to_csv(RES / "rq1_by_start_regime.csv", index=False)
print("\nMean-variance objective by starting regime:")
print(by.pivot(index="start_regime", columns="policy", values="mv_objective").loc[NAMES].round(2))

# paired difference test filtered vs uncond (per-path objective contribution proxy: shortfall)
d = sim.shortfall["AC-uncond"] - sim.shortfall["RAC-filtered"]
print(f"\nPaired mean shortfall diff (AC-uncond - RAC-filtered): {d.mean():.3f} bps "
      f"(t = {d.mean() / (d.std(ddof=1) / np.sqrt(len(d))):.1f})")

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(8, 4.5))
t = np.arange(M + 1) / prog.spd
for z in range(K):
    x, path = prog.X, [prog.X]
    for k in range(M):
        x -= x * f_rac[k, z]; path.append(x)
    ax.plot(t, path, label=f"RAC, regime fixed at {NAMES[z]}")
ax.plot(t, sim.inventory["TWAP"], "k--", label="TWAP")
ax.plot(t, sim.inventory["AC-uncond"], "k:", label="AC unconditional")
ax.set_xlabel("days"); ax.set_ylabel("inventory left (fraction)"); ax.legend(fontsize=8)
ax.set_title("Optimal liquidation trajectories by regime (SPY-calibrated)")
fig.tight_layout(); fig.savefig(FIG / "rq1_inventory.png", dpi=150)

fig, ax = plt.subplots(figsize=(8, 4.5))
bins = np.linspace(np.quantile(sim.shortfall["TWAP"], 0.001), np.quantile(sim.shortfall["TWAP"], 0.999), 120)
for name in ["TWAP", "AC-uncond", "RAC-filtered"]:
    ax.hist(sim.shortfall[name], bins=bins, histtype="step", density=True, label=name)
ax.set_xlabel("implementation shortfall (bps)"); ax.set_ylabel("density"); ax.legend()
ax.set_title("Shortfall distribution, all paths")
fig.tight_layout(); fig.savefig(FIG / "rq1_shortfall_hist.png", dpi=150)
print("saved figures")
