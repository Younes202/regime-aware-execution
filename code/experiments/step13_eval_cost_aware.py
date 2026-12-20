"""Revision (point 5c): evaluate the cost-aware PPO agents (step10) next to the analytical
policies and the original domain-randomised agents (step5), on the same eleven RQ3 markets and the
same common random paths as step6 (seed 21), plus a grid of true beta.

Outputs: results/rev_cost_eval.csv (regret vs oracle), results/rev_cost_pairwise.csv
         (paired bootstrap saving vs RAC-filtered), results/rev_cost_beta_grid.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from rae.env import policy_fn_from_sb3  # noqa: E402
from rae.env_cost import policy_fn_from_sb3_cost  # noqa: E402
from rae.execution import Market, _stationary, sell_fractions, simulate  # noqa: E402
from rae.misspec import SCENARIOS, true_market  # noqa: E402
from rae.rq1 import BETA_BASE, BURN_IN, boot_saving, build, mv, policies_for  # noqa: E402

RES, MOD = ROOT / "results", ROOT / "models"
N_PATHS = 20_000
NOISE_SD = 0.5

hmm, pi, prog, mkt, em = build("SPY", K=4, days=5, beta=BETA_BASE, drift=False)
lam_bps = prog.lam * prog.X * prog.S0 / 1e4
sig_d = hmm.daily_vol
sig_bar = float(np.sqrt(np.sum(_stationary(hmm.transmat) * sig_d ** 2)))
eta0 = mkt.eta / (sig_d / sig_bar) ** BETA_BASE

base = policies_for(mkt, prog, pi, em)
pols = {k: base[k] for k in ("AC-uncond", "AC-EWMA", "RAC-filtered")}
for s in range(5):
    pols[f"PPO-robust-s{s}"] = {"kind": "rl", "model": mkt, "emission": em,
                                "fn": policy_fn_from_sb3(PPO.load(MOD / f"ppo_robust_seed{s}.zip", device="cpu"), prog.M)}
    pols[f"PPO-cost-s{s}"] = {"kind": "rl_cost", "model": mkt, "emission": em, "eta_assumed": mkt.eta,
                              "noise_sd": NOISE_SD,
                              "fn": policy_fn_from_sb3_cost(PPO.load(MOD / f"ppo_cost_seed{s}.zip", device="cpu"), prog.M)}


def run(mkt_t, em_t, seed, tag, pair_rows, rows):
    P = dict(pols); P["Oracle-true"] = {"kind": "oracle", "f": sell_fractions(mkt_t, prog)}
    sim = simulate(mkt_t, prog, P, n_paths=N_PATHS, emission=em_t, burn_in=BURN_IN, seed=seed)
    orc = mv(sim.shortfall["Oracle-true"], lam_bps)
    for name in P:
        rows.append({"market": tag, "policy": name, "mv_bps": mv(sim.shortfall[name], lam_bps),
                     "regret_pct": 100 * (mv(sim.shortfall[name], lam_bps) - orc) / orc})
    if pair_rows is not None:
        for name in [p for p in P if p.startswith("PPO")]:
            est, lo, hi = boot_saving(sim.shortfall["RAC-filtered"], sim.shortfall[name], lam_bps, n_boot=200)
            pair_rows.append({"market": tag, "policy": name, "vs_RAC_saving_pct": est, "ci_lo": lo, "ci_hi": hi})


t0 = time.time()
rows, pair = [], []
for sc in SCENARIOS:
    mkt_t, em_t = true_market(sc, mkt, em, sig_d, sig_bar)
    run(mkt_t, em_t, 21, sc, pair, rows)
    print(f"[{time.time()-t0:4.0f}s] {sc}", flush=True)
pd.DataFrame(rows).to_csv(RES / "rev_cost_eval.csv", index=False)
pd.DataFrame(pair).to_csv(RES / "rev_cost_pairwise.csv", index=False)

grows = []
for b in (0.0, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5):
    run(Market(s=mkt.s, eta=eta0 * (sig_d / sig_bar) ** b, P=mkt.P), em, 202, f"beta_true={b:g}", None, grows)
    print(f"[{time.time()-t0:4.0f}s] beta {b}", flush=True)
pd.DataFrame(grows).to_csv(RES / "rev_cost_beta_grid.csv", index=False)

# summary
df = pd.DataFrame(rows); df["group"] = df.policy.str.replace(r"-s\d$", "", regex=True)
tab = df.groupby(["market", "group"]).regret_pct.agg(["mean", "median", "min", "max"]).unstack()
pd.set_option("display.width", 250)
print("\nregret vs oracle (%), eleven markets:\n", df.pivot_table(index="market", columns="group", values="regret_pct",
      aggfunc="median").reindex(SCENARIOS).round(2))
pf = pd.DataFrame(pair); pf["group"] = pf.policy.str.replace(r"-s\d$", "", regex=True)
pf["better"] = pf.ci_lo > 0; pf["worse"] = pf.ci_hi < 0
print("\nvs RAC-filtered, counts of significantly better/worse agents:\n",
      pf.groupby(["market", "group"])[["better", "worse"]].sum().unstack().reindex(SCENARIOS))
print("totals:\n", pf.groupby("group")[["better", "worse"]].sum())
g = pd.DataFrame(grows); g["group"] = g.policy.str.replace(r"-s\d$", "", regex=True)
print("\nbeta grid regret (median over seeds):\n", g.pivot_table(index="market", columns="group", values="regret_pct",
      aggfunc="median").round(2))
