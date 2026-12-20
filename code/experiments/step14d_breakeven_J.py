"""Revision 2 (Blanco, 14 Dec): step 11b with J on crisis starts added (regret_J_crisis).

Original docstring: break-even beta on three metrics and two design values.

For each true beta on a 0.1 grid and two independent path sets (seeds 101 and 202):
  * misspecified: policies designed at beta_hat in {1.0, 0.7}; RAC-filtered vs AC-uncond
  * well specified: policies designed at the true beta (value of regime information)
Metrics: regret vs the true-market oracle on (i) the MV objective over all paths, (ii) the
time-consistent criterion J (the objective every policy minimises; the oracle is a lower bound),
(iii) the MV objective on crisis starts.
Output: results/rev_breakeven.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from rae.execution import Market, _stationary, collapse, sell_fractions, simulate  # noqa: E402
from rae.rq1 import BETA_BASE, BURN_IN, build, mv  # noqa: E402

hmm, pi, prog, mkt, em = build("SPY", 4, 5, BETA_BASE, False)
lam_bps = prog.lam * prog.X * prog.S0 / 1e4
sig_d = hmm.daily_vol
sig_bar = float(np.sqrt(np.sum(_stationary(hmm.transmat) * sig_d ** 2)))
eta0 = mkt.eta / (sig_d / sig_bar) ** BETA_BASE


def mk(b):
    return Market(s=mkt.s, eta=eta0 * (sig_d / sig_bar) ** b, P=mkt.P)


def pols_for(design):
    return {"AC": {"kind": "static", "f": sell_fractions(collapse(design, pi), prog)[:, 0]},
            "RAC": {"kind": "filtered", "f": sell_fractions(design, prog), "model": design, "emission": em}}


rows = []
for seed in (101, 202):
    for b in np.round(np.arange(0, 2.5001, 0.1), 2):
        mt = mk(b)
        P = {}
        for tag, design in (("hat1.0", mk(1.0)), ("hat0.7", mk(0.7)), ("true", mt)):
            for k, v in pols_for(design).items():
                P[f"{k}|{tag}"] = v
        P["Oracle"] = {"kind": "oracle", "f": sell_fractions(mt, prog)}
        sim = simulate(mt, prog, P, n_paths=20_000, emission=em, burn_in=BURN_IN, seed=seed)
        cr = sim.start_regime == mt.K - 1
        o_mv, o_J, o_c = mv(sim.shortfall["Oracle"], lam_bps), sim.J["Oracle"].mean(), mv(sim.shortfall["Oracle"][cr], lam_bps)
        o_Jc = sim.J["Oracle"][cr].mean()
        for name in P:
            if name == "Oracle":
                continue
            pol, design = name.split("|")
            rows.append({"seed": seed, "beta_true": b, "design": design, "policy": pol,
                         "regret_mv_all": 100 * (mv(sim.shortfall[name], lam_bps) - o_mv) / o_mv,
                         "regret_J": 100 * (sim.J[name].mean() - o_J) / o_J,
                         "regret_mv_crisis": 100 * (mv(sim.shortfall[name][cr], lam_bps) - o_c) / o_c,
                         "regret_J_crisis": 100 * (sim.J[name][cr].mean() - o_Jc) / o_Jc})
    print("seed", seed, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv(ROOT / "results" / "rev2_breakeven.csv", index=False)


def crossing(s):           # first beta where RAC regret - AC regret turns positive (linear interp.)
    s = s.sort_index()
    for (b0, d0), (b1, d1) in zip(s.items(), list(s.items())[1:]):
        if d0 < 0 <= d1:
            return round(b0 + (b1 - b0) * (-d0) / (d1 - d0), 2)
    return np.nan


out = []
for seed in (101, 202):
    for design in ("hat1.0", "hat0.7", "true"):
        d = df[(df.seed == seed) & (df.design == design)]
        for met in ("regret_mv_all", "regret_J", "regret_mv_crisis", "regret_J_crisis"):
            p = d.pivot(index="beta_true", columns="policy", values=met)
            out.append({"seed": seed, "design": design, "metric": met, "break_even_beta": crossing(p.RAC - p.AC)})
o = pd.DataFrame(out).pivot_table(index=["design", "metric"], columns="seed", values="break_even_beta")
print(o); o.to_csv(ROOT / "results" / "rev2_breakeven_summary.csv")
pd.set_option("display.width", 220)
d = df[df.seed == 202].pivot_table(index="beta_true", columns=["design", "policy"], values=["regret_J", "regret_J_crisis"])
print(d.round(2).to_string())
