"""RQ3 evaluation: all policies built for the ASSUMED market, tested in 11 TRUE markets.

Policies
  TWAP, AC-uncond, RAC-filtered     analytical, from the assumed model
  PPO-base-s{0,1,2}                 RQ2 agents (trained on the assumed market only)
  PPO-robust-s{0,1}                 domain-randomised agents (step5)
  Oracle-true                       DP on the TRUE market with the TRUE regime (best achievable)

Metric: mean-variance objective (assumed risk aversion) in bps; saving vs AC-uncond; regret vs
Oracle-true; paired bootstrap CIs for PPO-robust vs RAC-filtered.
Outputs: results/rq3_eval.csv, results/rq3_pairwise.csv, figures/rq3_regret_heatmap.png
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from rae.env import policy_fn_from_sb3  # noqa: E402
from rae.execution import _stationary, sell_fractions, simulate  # noqa: E402
from rae.misspec import SCENARIOS, true_market  # noqa: E402
from rae.rq1 import BETA_BASE, BURN_IN, boot_saving, build, mv, policies_for  # noqa: E402

N_PATHS = 20_000
RES, FIG, MOD = ROOT / "results", ROOT / "figures", ROOT / "models"

hmm, pi, prog, mkt, em = build("SPY", K=4, days=5, beta=BETA_BASE, drift=False)
lam_bps = prog.lam * prog.X * prog.S0 / 1e4
sig_d = hmm.daily_vol
sig_bar = float(np.sqrt(np.sum(_stationary(hmm.transmat) * sig_d ** 2)))

base_pols = policies_for(mkt, prog, pi, em)
pols = {k: base_pols[k] for k in ("TWAP", "AC-uncond", "AC-EWMA", "RAC-filtered")}
for name, pattern in (("PPO-base", "ppo_seed{}"), ("PPO-robust", "ppo_robust_seed{}")):
    for s in range(5):
        path = MOD / (pattern.format(s) + ".zip")
        if path.exists():
            pols[f"{name}-s{s}"] = {"kind": "rl", "fn": policy_fn_from_sb3(PPO.load(path, device="cpu"), prog.M),
                                    "model": mkt, "emission": em}
print("policies:", list(pols))

rows, pair = [], []
t0 = time.time()
for sc in SCENARIOS:
    mkt_t, em_t = true_market(sc, mkt, em, sig_d, sig_bar)
    P = dict(pols)
    P["Oracle-true"] = {"kind": "oracle", "f": sell_fractions(mkt_t, prog)}
    sim = simulate(mkt_t, prog, P, n_paths=N_PATHS, emission=em_t, burn_in=BURN_IN, seed=21)
    crisis = sim.start_regime == mkt_t.K - 1
    ref_all = mv(sim.shortfall["AC-uncond"], lam_bps)
    orc_all = mv(sim.shortfall["Oracle-true"], lam_bps)
    orc_J = sim.J["Oracle-true"].mean()
    for name in P:
        sf = sim.shortfall[name]
        rows.append({"scenario": sc, "policy": name, "mv_bps": mv(sf, lam_bps),
                     "EJ_bps": sim.J[name].mean(),
                     "J_regret_vs_oracle_pct": 100 * (sim.J[name].mean() - orc_J) / orc_J,
                     "saving_vs_AC_pct": 100 * (ref_all - mv(sf, lam_bps)) / ref_all,
                     "regret_vs_oracle_pct": 100 * (mv(sf, lam_bps) - orc_all) / orc_all,
                     "crisis_mv_bps": mv(sf[crisis], lam_bps) if crisis.sum() > 50 else np.nan})
    for name in [p for p in P if p.startswith("PPO")]:
        est, lo, hi = boot_saving(sim.shortfall["RAC-filtered"], sim.shortfall[name], lam_bps, n_boot=200)
        pair.append({"scenario": sc, "policy": name, "vs_RAC_saving_pct": est, "ci_lo": lo, "ci_hi": hi})
    r = pd.DataFrame(rows)
    r = r[r.scenario == sc].set_index("policy")["regret_vs_oracle_pct"]
    print(f"[{time.time()-t0:4.0f}s] {sc:14s} regret vs oracle: " +
          ", ".join(f"{k} {v:.1f}%" for k, v in r.items() if k != "Oracle-true"), flush=True)

df = pd.DataFrame(rows); df.to_csv(RES / "rq3_eval.csv", index=False)
pf = pd.DataFrame(pair); pf.to_csv(RES / "rq3_pairwise.csv", index=False)

# group summary: average PPO seeds
df["group"] = df.policy.str.replace(r"-s\d$", "", regex=True)
g = df[df.policy != "Oracle-true"].groupby(["scenario", "group"])["regret_vs_oracle_pct"].mean().unstack()
g = g.loc[SCENARIOS]
print("\nRegret vs oracle (%), PPO averaged over seeds:\n", g.round(2))
g.to_csv(RES / "rq3_regret_table.csv")

fig, ax = plt.subplots(figsize=(8, 6))
show = [c for c in ["TWAP", "AC-uncond", "AC-EWMA", "RAC-filtered", "PPO-base", "PPO-robust"] if c in g.columns]
vals = g[show].values
im = ax.imshow(np.minimum(vals, 40), cmap="RdYlGn_r", aspect="auto")
ax.set_xticks(range(len(show)), show, rotation=20); ax.set_yticks(range(len(g.index)), g.index)
for (i, j), v in np.ndenumerate(vals):
    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8)
ax.set_title("Regret vs. true-market oracle (% of MV objective), lower is better")
fig.colorbar(im, ax=ax, shrink=0.7); fig.tight_layout(); fig.savefig(FIG / "rq3_regret_heatmap.png", dpi=150)
print("done")
