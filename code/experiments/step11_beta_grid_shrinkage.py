"""Revision (points 4 and 5b): break-even beta and an out-of-sample choice of the shrinkage weight.

All policies are designed for the ASSUMED market (SPY, K=4, beta=0.7). The TRUE market differs only
in the liquidity exponent beta_true (impact eta0 * (sigma(z)/sigma_bar)^beta_true).

(A) Break-even beta: regret vs the true-market oracle of AC-uncond (w=0), RAC-filtered (w=1) and the
    shrinkage rule  f = w f_RAC + (1-w) f_AC, on a fine grid of beta_true.
(B) Shrinkage weight chosen WITHOUT using the evaluation scenarios:
      tuning set     : beta_true in {0, 0.2, ..., 2.0}, paths seed TUNE_SEED
      criteria       : minimax regret over the tuning grid; Bayes (expected regret) under
                       prior N(0.7, 0.3^2) truncated to [0, 2.5] (centred on the base
                       case) and under Uniform[0, 2]
      evaluation set : fresh paths (seed EVAL_SEED), held-out beta_true in {0.1, 0.3, ..., 2.5}
                       and the eleven RQ3 markets
Outputs: results/rev_beta_grid.csv, results/rev_shrink_choice.csv, results/rev_shrink_eval.csv,
         figures/rev_beta_breakeven.png
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from rae.execution import Market, _stationary, collapse, sell_fractions, simulate  # noqa: E402
from rae.misspec import SCENARIOS, true_market  # noqa: E402
from rae.rq1 import BETA_BASE, BURN_IN, build, mv  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
N_PATHS, TUNE_SEED, EVAL_SEED = 20_000, 101, 202
W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)

hmm, pi, prog, mkt, em = build("SPY", 4, 5, BETA_BASE, False)
lam_bps = prog.lam * prog.X * prog.S0 / 1e4
sig_d = hmm.daily_vol
sig_bar = float(np.sqrt(np.sum(_stationary(hmm.transmat) * sig_d ** 2)))
eta0 = mkt.eta / (sig_d / sig_bar) ** BETA_BASE
f_rac = sell_fractions(mkt, prog)
f_ac = np.repeat(sell_fractions(collapse(mkt, pi), prog)[:, :1], mkt.K, axis=1)


def market_beta(b):
    return Market(s=mkt.s, eta=eta0 * (sig_d / sig_bar) ** b, P=mkt.P, gamma=mkt.gamma)


def regrets(mkt_t, em_t, seed):
    P = {f"w={w:g}": {"kind": "filtered", "f": w * f_rac + (1 - w) * f_ac, "model": mkt, "emission": em}
         for w in W_GRID}
    P["Oracle-true"] = {"kind": "oracle", "f": sell_fractions(mkt_t, prog)}
    sim = simulate(mkt_t, prog, P, n_paths=N_PATHS, emission=em_t, burn_in=BURN_IN, seed=seed)
    orc = mv(sim.shortfall["Oracle-true"], lam_bps)
    crisis = sim.start_regime == mkt_t.K - 1
    out = {}
    for w in W_GRID:
        sf = sim.shortfall[f"w={w:g}"]
        out[w] = (100 * (mv(sf, lam_bps) - orc) / orc,
                  mv(sf[crisis], lam_bps), mv(sim.shortfall["Oracle-true"][crisis], lam_bps))
    return out


t0 = time.time()
rows = []
tune_b = np.round(np.arange(0, 2.0001, 0.2), 2)
eval_b = np.round(np.arange(0.1, 2.5001, 0.2), 2)
for split, seed, grid in (("tune", TUNE_SEED, tune_b), ("eval", EVAL_SEED, eval_b)):
    for b in grid:
        r = regrets(market_beta(b), em, seed)
        for w, (reg, mvc, orc_c) in r.items():
            rows.append({"split": split, "beta_true": b, "w": w, "regret_pct": reg,
                         "crisis_mv_bps": mvc, "crisis_oracle_mv_bps": orc_c})
        print(f"[{time.time()-t0:4.0f}s] {split} beta={b:.1f}: AC {r[0.0][0]:.2f}%  RAC {r[1.0][0]:.2f}%", flush=True)
g = pd.DataFrame(rows); g.to_csv(RES / "rev_beta_grid.csv", index=False)

# ---- (A) break-even beta on the full (tune + eval) grid, w=0 vs w=1
both = g[g.w.isin([0.0, 1.0])].pivot_table(index="beta_true", columns="w", values="regret_pct").sort_index()
d = both[1.0] - both[0.0]
cross = [(b0 + (b1 - b0) * (-d0) / (d1 - d0)) for (b0, d0), (b1, d1) in zip(d.items(), list(d.items())[1:])
         if d0 < 0 <= d1]
print("\nregret AC (w=0) vs RAC (w=1) by beta_true:\n", both.round(2))
print("break-even beta_true (RAC regret = AC regret):", np.round(cross, 3))

# ---- (B) choose w on the tuning set only
T = g[g.split == "tune"].pivot(index="beta_true", columns="w", values="regret_pct")
w_minimax = float(T.max(0).idxmin())
pri_n = norm.pdf(T.index, BETA_BASE, 0.3); pri_n /= pri_n.sum()
pri_u = np.where(T.index <= 2.0, 1.0, 0.0); pri_u /= pri_u.sum()
w_bayes_n = float((T.mul(pri_n, axis=0)).sum(0).idxmin())
w_bayes_u = float((T.mul(pri_u, axis=0)).sum(0).idxmin())
choice = pd.DataFrame([
    {"criterion": "minimax over beta in [0,2]", "w": w_minimax, "tune_worst_regret": T[w_minimax].max()},
    {"criterion": "Bayes, prior N(0.7,0.3^2)", "w": w_bayes_n, "tune_expected_regret": (T[w_bayes_n] * pri_n).sum()},
    {"criterion": "Bayes, prior U[0,2]", "w": w_bayes_u, "tune_expected_regret": (T[w_bayes_u] * pri_u).sum()},
])
choice.to_csv(RES / "rev_shrink_choice.csv", index=False)
print("\nchosen weights (tuning set only):\n", choice)

# ---- evaluation on fresh paths: held-out beta grid + the eleven RQ3 markets
E = g[g.split == "eval"].pivot(index="beta_true", columns="w", values="regret_pct")
ws = sorted({0.0, 1.0, w_minimax, w_bayes_n, w_bayes_u})
ev = []
for b in E.index:
    for w in ws:
        ev.append({"market": f"beta_true={b:.1f}", "w": w, "regret_pct": E.loc[b, w]})
for sc in SCENARIOS:
    mkt_t, em_t = true_market(sc, mkt, em, sig_d, sig_bar)
    r = regrets(mkt_t, em_t, EVAL_SEED)
    for w in ws:
        ev.append({"market": sc, "w": w, "regret_pct": r[w][0]})
    print(f"[{time.time()-t0:4.0f}s] eval {sc}", flush=True)
ev = pd.DataFrame(ev); ev.to_csv(RES / "rev_shrink_eval.csv", index=False)
tab = ev.pivot(index="market", columns="w", values="regret_pct")
print("\nout-of-sample regret (%), fresh paths:\n", tab.round(2))
print("worst case, held-out beta grid:\n", tab.loc[[i for i in tab.index if i.startswith("beta")]].max().round(2))
print("worst case, eleven RQ3 markets:\n", tab.loc[SCENARIOS].max().round(2))

# ---- figure
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for w, ls in ((0.0, "-"), (1.0, "-"), (w_minimax, "--"), (w_bayes_n, ":")):
    s = g[g.w == w].groupby("beta_true").regret_pct.mean()
    lab = {0.0: "AC-uncond (w=0)", 1.0: "RAC-filtered (w=1)"}.get(w, f"shrinkage w={w:g}")
    ax.plot(s.index, s.values, ls, marker="o", ms=3, label=lab)
for c in cross:
    ax.axvline(c, color="grey", lw=0.8)
ax.axvline(BETA_BASE, color="k", lw=0.6, ls=":")
ax.set_xlabel(r"true elasticity of impact to volatility $\beta$ (policies designed at $\hat\beta=0.7$)")
ax.set_ylabel("regret vs true-market oracle (%)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "rev_beta_breakeven.png", dpi=200)
