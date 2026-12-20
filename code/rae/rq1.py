"""RQ1 experiment as a function, so robustness checks reuse exactly the same pipeline.

Calibration (fixed market properties, independent of the horizon):
* regimes: K-state HMM on the asset's daily [return, log range-vol]
* per-step price vol s(z) = S0 * sigma_d(z) / sqrt(spd)
* temporary impact eta(z) = eta0 * (sigma_d(z) / sigma_bar)^beta
      beta = 0: liquidity does not depend on the regime
      beta = 0.7: base case (BETA_BASE), the CRSP estimate for the index and large stocks
      beta = 1: impact proportional to volatility (square-root law at fixed participation)
      beta = 2: liquidity dries up faster than volatility rises (stress case)
  eta0 is set once so that a 5-day TWAP of the reference order (50% of ADV, i.e. 10%
  participation) costs sigma_bar * sqrt(0.10) (square-root law, Y = 1) in the average market.
* risk aversion lam set once so that kappa*T = 2 for the 5-day program in the average market.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from blanco.crsp_index import load_daily

from .data import features
from .execution import (Emission, Market, Program, _stationary, collapse, sell_fractions,
                        simulate)
from .regimes import RegimeModel, fit_hmm

REF_DAYS, SPD = 5, 13
BETA_BASE = 0.7        # base-case design elasticity (the CRSP estimate for the index and large caps)
BURN_IN = 60           # days before each program that warm up the filter and the EWMA
EWMA_DECAY = 0.94      # RiskMetrics
# Frozen K = 4 fit on CRSP SPY 2005-2025 (written by blanco.replay). hmmlearn's EM stops at the first
# fall of the likelihood, so a refit can end at a slightly different point on another machine; every
# table of the paper uses this one fit.
SPY4_FIT = Path(__file__).resolve().parents[1] / "blanco" / "results" / "replay_hmm_2005_25.json"


@lru_cache(maxsize=None)
def regime_fit(asset: str, K: int):
    if asset == "SPY" and K == 4:
        d = json.loads(SPY4_FIT.read_text())
        return RegimeModel(**{k: (np.array(v) if isinstance(v, list) else v) for k, v in d.items()})
    F = features(load_daily(asset))
    return fit_hmm(F[["r", "lgk"]].to_numpy(), k=K, seeds=10)


def build(asset="SPY", K=4, days=5, beta=BETA_BASE, drift=False):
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


def ewma_policy(mkt, prog, pi, em, beta):
    """Classic AC re-solved at each close for the remaining horizon at an EWMA volatility forecast
    (RiskMetrics decay, on Garman-Klass variance), with impact eta0 (sigma_e / sigma_bar)^beta: the
    benchmark of blanco.replay, inside the simulator. `scale` matches the mean Garman-Klass variance
    to the mean return variance, so the forecast is unbiased on average."""
    sig_d = mkt.s * np.sqrt(prog.spd) / prog.S0
    sbar2 = float(pi @ sig_d ** 2)
    gk2 = float(pi @ np.exp(2 * em.means[:, 1] + 2 * em.covars[:, 1, 1]))
    eta0 = float(np.mean(mkt.eta / (sig_d / np.sqrt(sbar2)) ** beta))
    return {"kind": "ewma", "decay": EWMA_DECAY, "scale": sbar2 / gk2, "sbar2": sbar2,
            "eta0": eta0, "beta": beta}


def policies_for(mkt, prog, pi, em, beta=BETA_BASE):
    K = mkt.K
    f_rac = sell_fractions(mkt, prog)
    return {
        "TWAP": {"kind": "twap"},
        "AC-uncond": {"kind": "static", "f": sell_fractions(collapse(mkt, pi), prog)[:, 0]},
        "AC-start": {"kind": "start", "f_by_regime": np.stack(
            [sell_fractions(collapse(mkt, np.eye(K)[z]), prog)[:, 0] for z in range(K)])},
        "AC-EWMA": ewma_policy(mkt, prog, pi, em, beta),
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


def run(asset="SPY", K=4, days=5, beta=BETA_BASE, drift=False, n_paths=30_000, seed=7, n_boot=300):
    hmm, pi, prog, mkt, em = build(asset, K, days, beta, drift)
    pols = policies_for(mkt, prog, pi, em, beta)
    sim = simulate(mkt, prog, pols, n_paths=n_paths, emission=em, burn_in=BURN_IN, seed=seed)
    lam_bps = prog.lam * prog.X * prog.S0 / 1e4
    crisis = sim.start_regime == K - 1
    row = {"asset": asset, "K": K, "days": days, "beta": beta, "drift": drift,
           "n_paths": n_paths, "n_crisis": int(crisis.sum())}
    for subset, m in (("all", np.ones(n_paths, bool)), ("crisis", crisis)):
        a = sim.shortfall["AC-uncond"][m]
        for pol in ("RAC-filtered", "RAC-oracle", "AC-start", "AC-EWMA", "TWAP"):
            est, lo, hi = boot_saving(a, sim.shortfall[pol][m], lam_bps, n_boot=n_boot)
            key = f"{subset}_{pol}"
            row[f"{key}_saving_pct"] = est
            row[f"{key}_ci_lo"] = lo
            row[f"{key}_ci_hi"] = hi
        row[f"{subset}_AC_mv_bps"] = mv(a, lam_bps)
    return row, sim, prog, lam_bps
