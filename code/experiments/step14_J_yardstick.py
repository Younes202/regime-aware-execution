"""Revision 2 (Blanco, 14 Dec, point 2): the time-consistent criterion J as the main yardstick.

Re-evaluates, on the same markets and seeds as steps 6, 11 and 13, every policy of the stress test
(TWAP, AC, RAC-filtered, the three PPO designs and the shrinkage policies) and records the regret
against the true-market oracle on J (all paths and crisis starts) next to the MV regret.
The shrinkage weight is re-selected on J on the tuning set (seed 101) and evaluated on fresh paths
(seed 202). Significance against RAC-filtered: paired t-test on the per-path differences in J.

Outputs: results/rev2_J_eval.csv, rev2_J_pairwise.csv, rev2_J_shrink_tune.csv, rev2_J_shrink_eval.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
torch.set_num_threads(4)
from rae.env import policy_fn_from_sb3  # noqa: E402
from rae.env_cost import policy_fn_from_sb3_cost  # noqa: E402
from rae.execution import Market, _stationary, collapse, sell_fractions, simulate  # noqa: E402
from rae.misspec import SCENARIOS, true_market  # noqa: E402
from rae.rq1 import BETA_BASE, BURN_IN, build, mv, policies_for  # noqa: E402

RES, MOD = ROOT / "results", ROOT / "models"
N_PATHS, TUNE_SEED, EVAL_SEED = 20_000, 101, 202
NOISE_SD = 0.5
W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)

hmm, pi, prog, mkt, em = build("SPY", K=4, days=5, beta=BETA_BASE, drift=False)
lam_bps = prog.lam * prog.X * prog.S0 / 1e4
sig_d = hmm.daily_vol
sig_bar = float(np.sqrt(np.sum(_stationary(hmm.transmat) * sig_d ** 2)))
eta0 = mkt.eta / (sig_d / sig_bar) ** BETA_BASE
f_rac = sell_fractions(mkt, prog)
f_ac = np.repeat(sell_fractions(collapse(mkt, pi), prog)[:, :1], mkt.K, axis=1)

base = policies_for(mkt, prog, pi, em)
POLS = {k: base[k] for k in ("TWAP", "AC-uncond", "AC-EWMA", "RAC-filtered")}
for s in range(5):
    for name, pattern, kind in (("PPO-base", "ppo_seed{}", "rl"), ("PPO-robust", "ppo_robust_seed{}", "rl"),
                                ("PPO-cost", "ppo_cost_seed{}", "rl_cost")):
        path = MOD / (pattern.format(s) + ".zip")
        if not path.exists():
            continue
        if kind == "rl":
            POLS[f"{name}-s{s}"] = {"kind": "rl", "model": mkt, "emission": em,
                                    "fn": policy_fn_from_sb3(PPO.load(path, device="cpu"), prog.M)}
        else:
            POLS[f"{name}-s{s}"] = {"kind": "rl_cost", "model": mkt, "emission": em, "eta_assumed": mkt.eta,
                                    "noise_sd": NOISE_SD,
                                    "fn": policy_fn_from_sb3_cost(PPO.load(path, device="cpu"), prog.M)}
print("policies:", list(POLS), flush=True)


def shrink_pols(ws):
    return {f"w={w:g}": {"kind": "filtered", "f": w * f_rac + (1 - w) * f_ac, "model": mkt, "emission": em}
            for w in ws}


def market_beta(b):
    return Market(s=mkt.s, eta=eta0 * (sig_d / sig_bar) ** b, P=mkt.P, gamma=mkt.gamma)


def evaluate(mkt_t, em_t, seed, tag, P, rows, pair=None):
    P = dict(P); P["Oracle-true"] = {"kind": "oracle", "f": sell_fractions(mkt_t, prog)}
    sim = simulate(mkt_t, prog, P, n_paths=N_PATHS, emission=em_t, burn_in=BURN_IN, seed=seed)
    crisis = sim.start_regime == mkt_t.K - 1
    oJ, oJc = sim.J["Oracle-true"].mean(), sim.J["Oracle-true"][crisis].mean()
    omv = mv(sim.shortfall["Oracle-true"], lam_bps)
    for name in P:
        J = sim.J[name]
        rows.append({"market": tag, "policy": name,
                     "J_bps": J.mean(), "regret_J": 100 * (J.mean() - oJ) / oJ,
                     "regret_J_crisis": 100 * (J[crisis].mean() - oJc) / oJc,
                     "regret_mv": 100 * (mv(sim.shortfall[name], lam_bps) - omv) / omv})
    if pair is not None:
        ref = sim.J["RAC-filtered"]
        for name in P:
            if name in ("RAC-filtered", "Oracle-true"):
                continue
            d = ref - sim.J[name]                       # > 0: policy cheaper than RAC-filtered on J
            t, p = stats.ttest_1samp(d, 0.0)
            pair.append({"market": tag, "policy": name, "vs_RAC_saving_pct": 100 * d.mean() / ref.mean(),
                         "t": t, "p": p})


t0 = time.time()
# (A) stress test: eleven markets and the beta grid, all policies, J and MV
rows, pair = [], []
P_all = dict(POLS); P_all.update(shrink_pols((0.2, 0.3, 0.65)))
for sc in SCENARIOS:
    mkt_t, em_t = true_market(sc, mkt, em, sig_d, sig_bar)
    evaluate(mkt_t, em_t, 21, sc, P_all, rows, pair)
    print(f"[{time.time()-t0:5.0f}s] {sc}", flush=True)
for b in (0.0, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5):
    evaluate(market_beta(b), em, 202, f"beta_true={b:g}", P_all, rows, pair)
    print(f"[{time.time()-t0:5.0f}s] beta {b}", flush=True)
pd.DataFrame(rows).to_csv(RES / "rev2_J_eval.csv", index=False)
pd.DataFrame(pair).to_csv(RES / "rev2_J_pairwise.csv", index=False)

# (B) shrinkage weight re-selected on J: tuning grid on seed 101, evaluation on seed 202
tune = []
for b in np.round(np.arange(0, 2.0001, 0.2), 2):
    evaluate(market_beta(b), em, TUNE_SEED, f"beta_true={b:g}", shrink_pols(W_GRID), tune)
T = pd.DataFrame(tune).query("policy != 'Oracle-true'").pivot(index="market", columns="policy", values="regret_J")
T.to_csv(RES / "rev2_J_shrink_tune.csv")
worst = T.max()
w_mm = float(worst.idxmin().split("=")[1])
for nm, pr in (("uniform [0,2]", np.ones(len(T))), ("N(0.7,0.3)", stats.norm.pdf([float(i.split("=")[1]) for i in T.index], BETA_BASE, 0.3))):
    print("w on J,", nm, (T.mul(pr / pr.sum(), axis=0)).sum().idxmin(), flush=True)
print("minimax w on J:", w_mm, "worst tuning regret", worst.min().round(3), flush=True)
ev = []
for b in np.round(np.arange(0.1, 2.5001, 0.2), 2):
    evaluate(market_beta(b), em, EVAL_SEED, f"beta_true={b:g}", shrink_pols((0.0, w_mm, 1.0)), ev)
for sc in SCENARIOS:
    mkt_t, em_t = true_market(sc, mkt, em, sig_d, sig_bar)
    evaluate(mkt_t, em_t, EVAL_SEED, sc, shrink_pols((0.0, w_mm, 1.0)), ev)
E = pd.DataFrame(ev); E["w_minimax_J"] = w_mm
E.to_csv(RES / "rev2_J_shrink_eval.csv", index=False)
print(f"done in {time.time()-t0:.0f}s", flush=True)

df = pd.DataFrame(rows); df["group"] = df.policy.str.replace(r"-s\d$", "", regex=True)
pd.set_option("display.width", 250)
print(df[df.market.isin(SCENARIOS)].pivot_table(index="market", columns="group", values="regret_J",
                                                aggfunc="median").reindex(SCENARIOS).round(2))
