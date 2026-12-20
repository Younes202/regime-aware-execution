"""Hidden Markov Model regimes (Hamilton 1989; Rabiner 1989).

A K-state Gaussian HMM is fitted on [daily return, log range-volatility]. States are
sorted by volatility so that state 0 = calmest, K-1 = most stressed. The forward filter
gives P(Z_t = k | data up to t), i.e. what a trader can know in real time (no look-ahead).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal


@dataclass
class RegimeModel:
    k: int
    startprob: np.ndarray       # (K,)
    transmat: np.ndarray        # (K, K) daily transition matrix
    means: np.ndarray           # (K, d)
    covars: np.ndarray          # (K, d, d)
    daily_vol: np.ndarray       # (K,) std of daily returns in each state
    loglik: float
    bic: float
    n_obs: int

    def stationary(self) -> np.ndarray:
        w, v = np.linalg.eig(self.transmat.T)
        p = np.real(v[:, np.argmin(np.abs(w - 1))])
        return p / p.sum()

    def expected_duration(self) -> np.ndarray:
        """Expected number of days spent in each regime once entered."""
        return 1.0 / (1.0 - np.diag(self.transmat))


def _n_params(k: int, d: int) -> int:
    # start probs (k-1) + transitions k(k-1) + means k*d + full covariances k*d(d+1)/2
    return (k - 1) + k * (k - 1) + k * d + k * d * (d + 1) // 2


def fit_hmm(X: np.ndarray, k: int, seeds: int = 10, random_state: int = 0) -> RegimeModel:
    """Fit a K-state Gaussian HMM (best of several random starts), states sorted by vol."""
    best, best_ll = None, -np.inf
    rng = np.random.RandomState(random_state)
    for s in range(seeds):
        m = GaussianHMM(n_components=k, covariance_type="full", n_iter=500, tol=1e-5,
                        random_state=int(rng.randint(1e9)),
                        covars_prior=0.0)   # maximum likelihood; the default 0.01 is a MAP prior
        try:
            m.fit(X)
            ll = m.score(X)
        except Exception:  # pragma: no cover - degenerate starts
            continue
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = m, ll
    if best is None:
        raise RuntimeError("HMM did not converge")
    covars = best.covars_
    vol = np.sqrt(covars[:, 0, 0])
    order = np.argsort(vol)
    T = best.transmat_[np.ix_(order, order)]
    n, d = X.shape
    bic = -2 * best_ll + _n_params(k, d) * np.log(n)
    return RegimeModel(k=k, startprob=best.startprob_[order], transmat=T,
                       means=best.means_[order], covars=covars[order], daily_vol=vol[order],
                       loglik=float(best_ll), bic=float(bic), n_obs=n)


def select_k(X: np.ndarray, ks=(1, 2, 3, 4), **kw) -> tuple[RegimeModel, pd.DataFrame]:
    rows, models = [], {}
    for k in ks:
        if k == 1:
            mu = X.mean(0)
            cov = np.cov(X.T)
            ll = multivariate_normal(mu, cov).logpdf(X).sum()
            d = X.shape[1]
            bic = -2 * ll + (d + d * (d + 1) // 2) * np.log(len(X))
            rows.append({"K": 1, "loglik": ll, "BIC": bic})
            continue
        m = fit_hmm(X, k, **kw)
        models[k] = m
        rows.append({"K": k, "loglik": m.loglik, "BIC": m.bic})
    table = pd.DataFrame(rows).set_index("K")
    k_best = int(table["BIC"].idxmin())
    return models.get(k_best, models[min(models)]), table


def forward_filter(model: RegimeModel, X: np.ndarray) -> np.ndarray:
    """Filtered probabilities P(Z_t | X_1..t), shape (n, K). Real-time, no look-ahead."""
    n, K = len(X), model.k
    logB = np.column_stack([multivariate_normal(model.means[j], model.covars[j]).logpdf(X)
                            for j in range(K)])
    logT = np.log(model.transmat + 1e-300)
    alpha = np.empty((n, K))
    a = np.log(model.startprob + 1e-300) + logB[0]
    alpha[0] = a - logsumexp(a)
    for t in range(1, n):
        a = logsumexp(alpha[t - 1][:, None] + logT, axis=0) + logB[t]
        alpha[t] = a - logsumexp(a)
    return np.exp(alpha)
