"""Robustness to non-linear temporary impact: cost eta_p(z) n^p per step, p = 3/2 (square-root law).

The paper's model has linear temporary impact, cost eta(z) n^2 per step, and then the value
function is quadratic and solved in closed form (rae.execution.sell_fractions). With cost
eta_p(z) n^p and p < 2 it is not, and the problem is solved here by dynamic programming on a fine
inventory grid, with the same timing as the paper: the regime is known at each step, it can switch
only at day boundaries, the risk term is lam s(z)^2 y^2 with y the inventory after the step, and the
last step sells the rest.

Calibration (same market and trader as the paper)
  * s(z) and eta(z) as in value_map.make_market (SPY regimes on CRSP, eta proportional to
    sigma^beta, eta0 from the square-root law at the reference order of half a day's volume).
  * eta_p(z) = eta(z) * n_ref^(2-p), n_ref = X_ref / M: a TWAP of the reference order costs the same
    as in the linear model, step by step. Risk aversion lam is the paper's (kappa M = 2 in the
    average market of the linear model at the true beta).
  * With p < 2 the problem is no longer scale-free: impact grows like X^p and risk like X^2, so a
    smaller order is less urgent. Results are given for the reference order (X = 1, half a day's
    volume) and for a smaller one (X = 0.1, 5% of a day's volume).
  * Urgency is still the same in every regime when eta is proportional to sigma^2 (scaling eta_p
    and lam s^2 by a common factor leaves the policy unchanged), so beta = 2 remains the point
    where regime information is worth nothing with persistent regimes.

Policies, both solved by the same DP
  * RAC: regime-aware, designed in the regime market.
  * AC: one-regime policy for the average market (stationary averages of s^2 and eta_p), the same
    benchmark as the paper's AC-uncond.
  * lin-RAC and lin-AC: the paper's linear-impact policies (closed form), evaluated in the market
    with p = 3/2, to ask whether the paper's policy still pays if true impact is a square root.

Evaluation is exact on the grid: a policy is a map from (step, inventory, regime) to the next
inventory, and its expected criterion follows from the backward recursion, with no simulation.
check_linear() solves the p = 2 case by the same DP and compares with the closed form.

Run from the root of noax-research:  python -m academic.papers.regime_execution.nonlinear_impact
or from code/ in regime-aware-execution:  python -m blanco.nonlinear_impact
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .value_map import (I4, K, M, P, PI, SPD, expected_J, lam_for,
                        make_market, policies)

OUT = Path(__file__).resolve().parent / "results"
R = json.loads((OUT / "regime_params.json").read_text())
SIG_D = np.array(R["daily_vol"])
N_GRID = 1601


class Grid:
    def __init__(self, X: float, n: int = N_GRID):
        self.X = X
        self.x = np.linspace(0.0, X, n)
        d = self.x[:, None] - self.x[None, :]                  # x_i - y_j
        self.d = np.where(d >= 0, d, np.nan)


def pi_k(k: int) -> np.ndarray:
    """Transition applied between step k and k+1 (regime can change only at a day boundary)."""
    return P if (k + 1) % SPD == 0 else I4


def solve(eta_p: np.ndarray, s: np.ndarray, lam: float, p: float, g: Grid) -> np.ndarray:
    """Optimal next-inventory index pol[k, z, i] for a market with K_d regimes (K_d = 1 or K)."""
    Kd = len(eta_p)
    Dp = np.nan_to_num(g.d ** p, nan=np.inf)                   # impact of selling x_i - y_j
    risk = lam * s[:, None] ** 2 * g.x[None, :] ** 2           # (Kd, N), on the next inventory
    V = eta_p[:, None] * g.x[None, :] ** p                     # step M-1: sell the rest
    pol = np.zeros((M, Kd, len(g.x)), dtype=np.int32)
    for k in range(M - 2, -1, -1):
        C = (pi_k(k) @ V) if Kd == K else V
        Vn = np.empty_like(V)
        for z in range(Kd):
            tot = eta_p[z] * Dp + (risk[z] + C[z])[None, :]
            j = np.argmin(tot, axis=1)
            pol[k, z] = j
            Vn[z] = tot[np.arange(len(g.x)), j]
        V = Vn
    return pol


def evaluate(pol_next, eta_p: np.ndarray, s: np.ndarray, lam: float, p: float,
             g: Grid) -> np.ndarray:
    """Exact E[J | Z_0 = z] at x = X in the true market. pol_next(k, z) -> next inventory (N,)."""
    V = eta_p[:, None] * g.x[None, :] ** p
    for k in range(M - 2, -1, -1):
        C = pi_k(k) @ V
        Vn = np.empty_like(V)
        for z in range(K):
            y = pol_next(k, z)
            Vn[z] = (eta_p[z] * np.maximum(g.x - y, 0.0) ** p + lam * s[z] ** 2 * y ** 2
                     + np.interp(y, g.x, C[z]))
        V = Vn
    return V[:, -1]


def grid_policy(pol: np.ndarray, g: Grid):
    if pol.shape[1] == 1:
        return lambda k, z: g.x[pol[k, 0]]
    return lambda k, z: g.x[pol[k, z]]


def frac_policy(f: np.ndarray, g: Grid):
    return lambda k, z: g.x * (1.0 - f[k, z])


def markets(beta_true: float, beta_hat: float, p: float, X: float):
    """True market, design market, the average-market design, and lam."""
    mt, _ = make_market(SIG_D, beta_true, P)
    md, _ = make_market(SIG_D, beta_hat, P)
    lam = lam_for(mt)
    nref = 1.0 / M
    ep_t = mt.eta * nref ** (2 - p)
    ep_d = md.eta * nref ** (2 - p)
    avg = np.array([np.sum(PI * ep_d)]), np.array([np.sqrt(np.sum(PI * md.s ** 2))])
    return mt, md, lam, ep_t, ep_d, avg


def saving(Jr: np.ndarray, Ja: np.ndarray) -> dict:
    return {f"save_{nm}_pct": 100 * (w @ Ja - w @ Jr) / (w @ Ja)
            for nm, w in (("all", PI), ("crisis", I4[3]))}


def compare(mt, md, lam: float, p: float, g: Grid) -> tuple[np.ndarray, np.ndarray]:
    """E[J | Z_0] of RAC and AC, both designed in market md with cost exponent p, evaluated in
    the true market mt. Any market of the paper (index, a size decile, a basket) can be passed."""
    nref = 1.0 / M
    ep_t, ep_d = mt.eta * nref ** (2 - p), md.eta * nref ** (2 - p)
    ep_a, s_a = np.array([np.sum(PI * ep_d)]), np.array([np.sqrt(np.sum(PI * md.s ** 2))])
    pr = solve(ep_d, md.s, lam, p, g)
    pa = solve(ep_a, s_a, lam, p, g)
    return (evaluate(grid_policy(pr, g), ep_t, mt.s, lam, p, g),
            evaluate(grid_policy(pa, g), ep_t, mt.s, lam, p, g))


def run(beta_true: float, beta_hat: float, p: float, X: float, g: Grid,
        with_linear: bool = False) -> dict:
    mt, md, lam, ep_t, ep_d, (ep_a, s_a) = markets(beta_true, beta_hat, p, X)
    pr = solve(ep_d, md.s, lam, p, g)
    pa = solve(ep_a, s_a, lam, p, g)
    Jr = evaluate(grid_policy(pr, g), ep_t, mt.s, lam, p, g)
    Ja = evaluate(grid_policy(pa, g), ep_t, mt.s, lam, p, g)
    out = {"p": p, "X": X, "beta_true": beta_true, "beta_hat": beta_hat, **saving(Jr, Ja),
           "J_ac_all": PI @ Ja, "J_ac_crisis": Ja[3]}
    if with_linear:                                           # the paper's linear policies
        f_rac, f_ac = policies(md, lam)
        Jlr = evaluate(frac_policy(f_rac, g), ep_t, mt.s, lam, p, g)
        Jla = evaluate(frac_policy(f_ac, g), ep_t, mt.s, lam, p, g)
        out.update({f"lin_{k}": v for k, v in saving(Jlr, Jla).items()})
        out.update({f"linRAC_vs_AC_{k}": v for k, v in saving(Jlr, Ja).items()})
    return out


def check_linear(g: Grid) -> pd.DataFrame:
    """p = 2 by the DP against the closed form (value_map.value with the same lam)."""
    rows = []
    for b in (0.7, 1.0, 2.0):
        mt, _ = make_market(SIG_D, b, P)
        lam = lam_for(mt)
        f_rac, f_ac = policies(mt, lam)
        ex = saving(expected_J(mt, f_rac, lam), expected_J(mt, f_ac, lam))
        dp = run(b, b, 2.0, 1.0, g)
        rows.append({"beta": b, "exact_all": ex["save_all_pct"], "dp_all": dp["save_all_pct"],
                     "exact_crisis": ex["save_crisis_pct"], "dp_crisis": dp["save_crisis_pct"]})
    return pd.DataFrame(rows)


def breakeven(rows: pd.DataFrame, col: str) -> float:
    r = rows.sort_values("beta_true")
    b, v = r.beta_true.to_numpy(), r[col].to_numpy()
    for i in range(1, len(b)):
        if v[i - 1] > 0 >= v[i]:
            return float(b[i - 1] + (b[i] - b[i - 1]) * v[i - 1] / (v[i - 1] - v[i]))
    return np.nan


def main() -> None:
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    g1 = Grid(1.0)
    chk = check_linear(g1)
    chk.to_csv(OUT / "nonlinear_check.csv", index=False)
    print("p = 2 by DP against the closed form\n", chk.round(3).to_string(index=False), "\n")

    # value with correctly specified policies, by beta, p and order size
    rows = []
    for X in (1.0, 0.1):
        g = g1 if X == 1.0 else Grid(X)
        for p in (2.0, 1.5):
            for b in (0.0, 0.5, 0.7, 1.0, 1.5, 2.0):
                rows.append(run(b, b, p, X, g, with_linear=(p == 1.5 and b in (0.7, 1.0))))
                print(rows[-1], flush=True)
    val = pd.DataFrame(rows)
    val.to_csv(OUT / "nonlinear_value.csv", index=False)

    # break-even beta for a policy designed at 0.7
    brows, be = [], []
    for X in (1.0, 0.1):
        g = g1 if X == 1.0 else Grid(X)
        for p in (2.0, 1.5):
            rr = pd.DataFrame([run(bt, 0.7, p, X, g) for bt in
                               (0.7, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 2.0)])
            brows.append(rr)
            be.append({"p": p, "X": X, "breakeven_all": breakeven(rr, "save_all_pct"),
                       "breakeven_crisis": breakeven(rr, "save_crisis_pct")})
            print(be[-1], flush=True)
    pd.concat(brows).to_csv(OUT / "nonlinear_breakeven_grid.csv", index=False)
    pd.DataFrame(be).to_csv(OUT / "nonlinear_breakeven.csv", index=False)
    print()
    print(val.round(2).to_string(index=False))
    print(pd.DataFrame(be).round(3).to_string(index=False))


def p175(beta: float, X: float) -> None:
    """One cell of p = 1.75 that nonlinear_powers.csv does not have, or beta = 0.7 as a check against it."""
    r = run(beta, beta, 1.75, X, Grid(X))
    if beta == 0.7:
        old = pd.read_csv(OUT / "nonlinear_powers.csv").set_index(["p", "X"]).loc[(1.75, X)]
        assert abs(r["save_all_pct"] - old["save_all_pct_b0.7"]) < 1e-6
        assert abs(r["save_crisis_pct"] - old["save_crisis_pct_b0.7"]) < 1e-6
    pd.DataFrame([r]).to_csv(OUT / f"nonlinear_p175_b{beta:g}_X{X:g}.csv", index=False)
    print(r, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--p175":
        p175(float(sys.argv[2]), float(sys.argv[3]))
    else:
        main()
