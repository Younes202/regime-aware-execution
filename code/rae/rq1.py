"""RQ1 experiment as a function, so robustness checks reuse exactly the same pipeline.

Calibration (fixed market properties, independent of the horizon):
* regimes: K-state HMM on the asset's daily [return, log range-vol]
* per-step price vol s(z) = S0 * sigma_d(z) / sqrt(spd)
* temporary impact eta(z) = eta0 * (sigma_d(z) / sigma_bar)^beta
      beta = 0: liquidity does not depend on the regime
      beta = 1: impact proportional to volatility (square-root law; base case)
      beta = 2: liquidity dries up faster than volatility rises (stress case)
  eta0 is set once so that a 5-day TWAP of the reference order (50% of ADV, i.e. 10%
  participation) costs sigma_bar * sqrt(0.10) (square-root law, Y = 1) in the average market.
* risk aversion lam set once so that kappa*T = 2 for the 5-day program in the average market.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .data import features, load_daily
from .execution import (Emission, Market, Program, _stationary, collapse, sell_fractions,
                        simulate)
from .regimes import fit_hmm

REF_DAYS, SPD = 5, 13


@lru_cache(maxsize=None)
def regime_fit(asset: str, K: int):
    F = features(load_daily(asset))
    return fit_hmm(F[["r", "lgk"]].to_numpy(), k=K, seeds=10)


def build(asset="SPY", K=4, days=5, beta=1.0, drift=False):
    hmm = regime_fit(asset, K)
    pi = _stationary(hmm.transmat)
    prog = Program(X=1.0, S0=100.0, days=days, spd=SPD)
    sig_d = hmm.daily_vol
    sig_bar = np.sqrt(np.sum(pi * sig_d ** 2))
    s = prog.S0 * sig_d / np.sqrt(SPD)
    M_ref = REF_DAYS * SPD
    cost_frac = sig_bar * np.sqrt(0.10)
    eta0 = cost_frac * prog.S0 * M_ref / prog.X
    eta = eta0 * (sig_d / sig_bar) ** beta
    s_bar = np.sqrt(np.sum(pi * s ** 2)); eta_bar = float(np.sum(pi * eta))
    kappa = 2.0 / M_ref
    prog.lam = 2 * (np.cosh(kappa) - 1) * eta_bar / s_bar ** 2
    dr = prog.S0 * hmm.means[:, 0] / SPD if drift else None
    mkt = Market(s=s, eta=eta, P=hmm.transmat, drift=dr)
    em = Emission(means=hmm.means, covars=hmm.covars)
    return hmm, pi, prog, mkt, em


def policies_for(mkt, prog, pi, em):
    K = mkt.K
    f_rac = sell_fractions(mkt, prog)
    return {
        "TWAP": {"kind": "twap"},
        "AC-uncond": {"kind": "static", "f": sell_fractions(collapse(mkt, pi), prog)[:, 0]},
        "AC-start": {"kind": "start", "f_by_regime": np.stack(
            [sell_fractions(collapse(mkt, np.eye(K)[z]), prog)[:, 0] for z in range(K)])},
        "RAC-filtered": {"kind": "filtered", "f": f_rac, "model": mkt, "emission": em},
        "RAC-oracle": {"kind": "oracle", "f": f_rac},
    }


def mv(sf: np.ndarray, lam_bps: float) -> float:
    return float(sf.mean() + lam_bps * sf.var(ddof=1))


def boot_saving(a: np.ndarray, b: np.ndarray, lam_bps: float, n_boot=300, seed=0):
    """% saving of b vs a in the MV objective, with a paired bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    n = len(a)
    est = 100 * (mv(a, lam_bps) - mv(b, lam_bps)) / mv(a, lam_bps)
    bs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        ma, mb = mv(a[idx], lam_bps), mv(b[idx], lam_bps)
        bs[i] = 100 * (ma - mb) / ma
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return est, lo, hi


def run(asset="SPY", K=4, days=5, beta=1.0, drift=False, n_paths=30_000, seed=7, n_boot=300):
    hmm, pi, prog, mkt, em = build(asset, K, days, beta, drift)
    pols = policies_for(mkt, prog, pi, em)
    sim = simulate(mkt, prog, pols, n_paths=n_paths, emission=em, burn_in=20, seed=seed)
    lam_bps = prog.lam * prog.X * prog.S0 / 1e4
    crisis = sim.start_regime == K - 1
    row = {"asset": asset, "K": K, "days": days, "beta": beta, "drift": drift,
           "n_paths": n_paths, "n_crisis": int(crisis.sum())}
    for subset, m in (("all", np.ones(n_paths, bool)), ("crisis", crisis)):
        a = sim.shortfall["AC-uncond"][m]
        for pol in ("RAC-filtered", "RAC-oracle", "AC-start", "TWAP"):
            est, lo, hi = boot_saving(a, sim.shortfall[pol][m], lam_bps, n_boot=n_boot)
            key = f"{subset}_{pol}"
            row[f"{key}_saving_pct"] = est
            row[f"{key}_ci_lo"] = lo
            row[f"{key}_ci_hi"] = hi
        row[f"{subset}_AC_mv_bps"] = mv(a, lam_bps)
    return row, sim, prog, lam_bps
