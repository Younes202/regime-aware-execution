"""Analytical approximation to the value of regime information and the break-even beta.

Checks the closed forms of Section 3 of the paper (Lemma 1, Propositions 2 and 3) against the
exact model, using the recursion of the rae package (`rae.execution.sell_fractions`) and the
calibration re-estimated on CRSP (results/regime_params.json). No simulation is needed: the expected
criterion J of any linear Markov policy n_k = f_k(z) x_k has an exact backward recursion.

Run from the root of noax-research:  python -m academic.papers.regime_execution.theory_check
or from code/ in regime-aware-execution:  python -m blanco.theory_check
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
from ._paths import RAE as SIB  # noqa: E402  (Younes's repository, see _paths.py)
sys.path.insert(0, str(SIB / "code"))
from rae.execution import Market, Program, _stationary, collapse, sell_fractions  # noqa: E402

R = json.loads((HERE / "results" / "regime_params.json").read_text())   # CRSP regimes (regimes_crsp.py)
SIG_D = np.array(R["daily_vol"]); P = np.array(R["transmat"]); PI = _stationary(P)
SPD, DAYS = 13, 5; M = SPD * DAYS
PROG = Program(X=1.0, S0=100.0, days=DAYS, spd=SPD)
SIG_BAR = np.sqrt(np.sum(PI * SIG_D ** 2))
S = PROG.S0 * SIG_D / np.sqrt(SPD)
ETA0 = SIG_BAR * np.sqrt(0.10) * PROG.S0 * M
ELL = np.log(SIG_D / SIG_BAR)
I4 = np.eye(4)


def market(beta: float, PP: np.ndarray = P) -> Market:
    return Market(s=S, eta=ETA0 * (SIG_D / SIG_BAR) ** beta, P=PP)


PROG.lam = 2 * (np.cosh(2 / M) - 1) * np.sum(PI * market(1.0).eta) / np.sum(PI * S ** 2)
LAM = PROG.lam


def scale_persistence(PP: np.ndarray, m: float) -> np.ndarray:
    """Same as rae.misspec.scale_persistence (copied to avoid the hmmlearn import)."""
    K = len(PP); off = PP * (1 - np.eye(K)) * m; o = off.sum(1)
    if np.any(o >= 1):
        off = off / (o.max() + 1e-6) * 0.99; o = off.sum(1)
    return off + np.diag(1 - o)


def expected_J(mt: Market, f: np.ndarray) -> np.ndarray:
    """Exact E[J | Z_0 = z] of the policy n_k = f[k, Z_k] x_k in the true market mt."""
    B = mt.eta.copy()
    for k in range(M - 2, -1, -1):
        Pi = mt.P if (k + 1) % SPD == 0 else np.eye(mt.K)
        fk = f[k]
        B = mt.eta * fk ** 2 + LAM * mt.s ** 2 * (1 - fk) ** 2 + (1 - fk) ** 2 * (Pi @ B)
    return B


def regrets(beta: float, beta_hat: float, PP: np.ndarray = P, start: int | None = None):
    """% regret on J of RAC and AC designed at beta_hat, against the oracle, in a beta market."""
    mt, des = market(beta, PP), market(beta_hat, PP)
    f_or = sell_fractions(mt, PROG)
    f_rac = sell_fractions(des, PROG)
    f_ac = np.repeat(sell_fractions(collapse(des, PI), PROG), 4, axis=1)
    w = PI if start is None else I4[start]
    Jo, Jr, Ja = (w @ expected_J(mt, f) for f in (f_or, f_rac, f_ac))
    return 100 * (Jr - Jo) / Jo, 100 * (Ja - Jo) / Jo


def exact_breakeven(beta_hat: float, PP: np.ndarray = P, start: int | None = None) -> float:
    return brentq(lambda b: np.subtract(*regrets(b, beta_hat, PP, start)), beta_hat + 1e-3, 2.5)


# ------------------------------------------------------------------ closed forms (persistent)
def curvature(theta: np.ndarray) -> np.ndarray:
    """C(theta): J(kappa_hat)/J* - 1 = C/2 * log(kappa_hat/kappa)^2 + O(3), theta = kappa T."""
    return 1 + 2 * theta / np.sinh(2 * theta) - 2 * theta ** 2 / np.sinh(theta) ** 2


def regime_terms(beta: float):
    eta = ETA0 * (SIG_D / SIG_BAR) ** beta
    kappa = np.arccosh(1 + LAM * S ** 2 / (2 * eta))     # discrete AC urgency per step
    theta = kappa * M
    Jstar = eta * kappa / np.tanh(theta)                  # optimal cost, continuous-time form
    return theta, Jstar


def approx_value(beta: float, start: int | None = None) -> float:
    """% saving of the regime-aware policy over AC, second order, persistent regimes."""
    theta, Jstar = regime_terms(beta)
    L = np.log(np.sum(PI * (SIG_D / SIG_BAR) ** beta))
    d = 0.5 * (beta - 2) * ELL - 0.5 * L                  # log(kappa_AC / kappa_z)
    w = PI if start is None else I4[start]
    return 100 * np.sum(w * Jstar * 0.5 * curvature(theta) * d ** 2) / np.sum(w * Jstar)


def approx_breakeven(beta_hat: float, start: int | None = None) -> float:
    theta, Jstar = regime_terms(beta_hat)
    w = PI if start is None else I4[start]
    W = w * Jstar * curvature(theta)
    a, b, c = np.sum(W * ELL ** 2), np.sum(W * ELL), np.sum(W)
    L = np.log(np.sum(PI * (SIG_D / SIG_BAR) ** beta_hat))
    return (a * (2 - beta_hat) * (2 + beta_hat) + 4 * L * b + L ** 2 * c) / \
        (2 * a * (2 - beta_hat) + 2 * L * b)


def main() -> None:
    out = HERE / "results"; out.mkdir(exist_ok=True)
    rows = []
    for b in (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2):
        rows.append({"beta": b,
                     "exact_all_persistent": regrets(b, b, I4)[1],
                     "approx_all": approx_value(b),
                     "exact_all_switching": regrets(b, b, P)[1],
                     "exact_crisis_persistent": regrets(b, b, I4, 3)[1],
                     "approx_crisis": approx_value(b, 3),
                     "exact_crisis_switching": regrets(b, b, P, 3)[1]})
    val = pd.DataFrame(rows); val.to_csv(out / "theory_value.csv", index=False)
    rows = []
    for bh in (0.5, 0.7, 1.0):
        for st, nm in ((None, "all"), (3, "crisis")):
            rows.append({"beta_hat": bh, "starts": nm, "midpoint_1+bh/2": 1 + bh / 2,
                         "closed_form": approx_breakeven(bh, st),
                         "exact_persistent": exact_breakeven(bh, I4, st),
                         "exact_switching": exact_breakeven(bh, P, st)})
    be = pd.DataFrame(rows); be.to_csv(out / "theory_breakeven.csv", index=False)
    rows = []
    for m in (0, 0.25, 0.5, 1, 1.5, 2):
        PP = I4 if m == 0 else scale_persistence(P, m)
        rows.append({"switch_rate_x": m, "breakeven_bh1": exact_breakeven(1.0, PP),
                     "breakeven_bh07": exact_breakeven(0.7, PP),
                     "value_at_beta2_all": regrets(2, 2, PP)[1],
                     "value_at_beta2_crisis": regrets(2, 2, PP, 3)[1]})
    sw = pd.DataFrame(rows); sw.to_csv(out / "theory_switching.csv", index=False)
    theta, _ = regime_terms(1.0)
    print("theta (beta=1):", theta.round(2), " C:", curvature(theta).round(3))
    for t in (val, be, sw):
        print(t.round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
