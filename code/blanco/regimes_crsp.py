"""Market regimes on SPY from CRSP: the paper's step 1, with CRSP in place of Yahoo.

Same code as code/experiments/step1_regimes.py in regime-aware-execution (four-state Gaussian HMM
on the daily log return and the log Garman-Klass volatility, K chosen by BIC among 1-4, 10 seeds),
on CRSP SPY 2005-2025 (crsp_index.py). Writes, in results/, the same three files step 1 writes in
the paper's results/ (regime_params.json, regime_probs.csv, regimes_bic.csv); value_map,
regime_beta, basket_map and theory_check read them from here.

Needs hmmlearn (through rae.regimes). The fit is maximum likelihood: hmmlearn's GaussianHMM adds
covars_prior = 0.01 to the scatter matrix of every state by default (a MAP estimate), which is not
small next to daily return variances of about 1e-4. maximum_likelihood() sets it to zero without
changing rae.regimes (found by Younes, 20-Dec; until then the saved fits had the prior).
Run from the root of noax-research:  python -m academic.papers.regime_execution.regimes_crsp
or from code/ in regime-aware-execution:  python -m blanco.regimes_crsp
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ._paths import RAE, HERE
from .crsp_index import load_daily

sys.path.insert(0, str(RAE / "code"))
from rae.data import features  # noqa: E402
from rae.regimes import forward_filter, select_k  # noqa: E402


def maximum_likelihood() -> None:
    """Make rae.regimes fit the HMM by maximum likelihood (no prior on the covariances)."""
    import functools
    import rae.regimes as rr
    from hmmlearn.hmm import GaussianHMM
    rr.GaussianHMM = functools.partial(GaussianHMM, covars_prior=0.0)

OUT = HERE / "results"


def main() -> None:
    F = features(load_daily("SPY", report=True))
    X = F[["r", "lgk"]].to_numpy()
    print(f"SPY daily obs: {len(F)} from {F.index[0].date()} to {F.index[-1].date()}")
    maximum_likelihood()
    best, table = select_k(X, ks=(1, 2, 3, 4), seeds=10)
    table.to_csv(OUT / "regimes_bic.csv")
    print(table.round(1)); print(f"BIC picks K = {best.k}")
    ann = np.sqrt(252)
    params = {
        "K": best.k,
        "daily_vol": best.daily_vol.tolist(),
        "annual_vol_pct": (100 * best.daily_vol * ann).tolist(),
        "mean_daily_return_bp": (1e4 * best.means[:, 0]).tolist(),
        "transmat": best.transmat.tolist(),
        "stationary": best.stationary().tolist(),
        "expected_duration_days": best.expected_duration().tolist(),
        "source": "CRSP daily, SPY (permno 84398), 2005-2025",
    }
    (OUT / "regime_params.json").write_text(json.dumps(params, indent=2))
    for k in range(best.k):
        print(f"state {k}: vol {params['annual_vol_pct'][k]:.1f}%/yr, "
              f"share {100*params['stationary'][k]:.0f}%, "
              f"duration {params['expected_duration_days'][k]:.1f} d")
    P = forward_filter(best, X)
    pd.DataFrame(P, index=F.index, columns=[f"p{k}" for k in range(best.k)]).to_csv(
        OUT / "regime_probs.csv")


if __name__ == "__main__":
    main()
