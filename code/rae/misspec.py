"""RQ3: misspecified markets.

Every policy is built from the ASSUMED market (SPY, K=4, beta=0.7, 5 days). It is then run in a
TRUE market that differs in one way at a time:

  impact x0.5 / x2       temporary impact level wrong in all regimes
  beta 0 / beta 2        wrong link between volatility and liquidity
  persist short / long   regimes last half / twice as long as estimated
  vol x0.8 / x1.2        volatility wrong in all regimes (observations change too)
  K3 / K5 true           the true market has 3 or 5 regimes (from the SPY fits), the policies
                         still use the 4-regime model and filter

The risk aversion lam is a preference of the trader, so it is kept from the assumed model.
`randomized_market(rng)` draws a market from the same family for domain-randomised RL training.
"""
from __future__ import annotations

import numpy as np

from .execution import Emission, Market
from .rq1 import BETA_BASE, build

SCENARIOS = ["base", "impact_x0.5", "impact_x2", "beta0", "beta2", "persist_short", "persist_long",
             "vol_x0.8", "vol_x1.2", "K3_true", "K5_true"]


def scale_persistence(P: np.ndarray, m: float) -> np.ndarray:
    """Multiply the off-diagonal (switching) probabilities by m, keep rows stochastic."""
    K = len(P)
    off = P * (1 - np.eye(K)) * m
    off_sum = off.sum(1)
    if np.any(off_sum >= 1):
        off = off / (off_sum.max() + 1e-6) * 0.99
        off_sum = off.sum(1)
    return off + np.diag(1 - off_sum)


def true_market(scenario: str, assumed: Market, em: Emission, sig_d: np.ndarray, sig_bar: float):
    """Return (true Market, true Emission) for a scenario."""
    s, eta, P = assumed.s.copy(), assumed.eta.copy(), assumed.P.copy()
    em_t = Emission(means=em.means.copy(), covars=em.covars.copy())
    eta0 = eta / (sig_d / sig_bar) ** BETA_BASE          # assumed model: beta = BETA_BASE
    if scenario == "base":
        pass
    elif scenario.startswith("impact_x"):
        eta = eta * float(scenario.split("x")[1])
    elif scenario == "beta0":
        eta = eta0
    elif scenario == "beta2":
        eta = eta0 * (sig_d / sig_bar) ** 2
    elif scenario == "persist_short":
        P = scale_persistence(P, 2.0)
    elif scenario == "persist_long":
        P = scale_persistence(P, 0.5)
    elif scenario.startswith("vol_x"):
        m = float(scenario.split("x")[1])
        s = s * m
        em_t.means[:, 1] += np.log(m)                     # log range-vol shifts
        C = em_t.covars.copy()
        C[:, 0, 0] *= m ** 2; C[:, 0, 1] *= m; C[:, 1, 0] *= m
        em_t.covars = C
    elif scenario in ("K3_true", "K5_true"):
        K = 3 if scenario == "K3_true" else 5
        hmm_t, pi_t, prog_t, mkt_t, em_k = build("SPY", K=K, days=5, beta=BETA_BASE, drift=False)
        return mkt_t, em_k
    else:
        raise ValueError(scenario)
    return Market(s=s, eta=eta, P=P, gamma=assumed.gamma), em_t


def randomized_market(assumed: Market, sig_d: np.ndarray, sig_bar: float):
    """Sampler for domain-randomised training (one market per episode)."""
    eta0 = assumed.eta / (sig_d / sig_bar) ** BETA_BASE

    def sample(rng: np.random.Generator) -> Market:
        imp = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        beta = float(rng.uniform(0.0, 2.0))
        pers = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        vol = float(rng.uniform(0.8, 1.2))
        eta = imp * eta0 * (sig_d / sig_bar) ** beta
        return Market(s=assumed.s * vol, eta=eta, P=scale_persistence(assumed.P, pers), gamma=assumed.gamma)

    return sample
