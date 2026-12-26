"""Elasticity of impact to volatility implied by Collin-Dufresne, Daniel and Saglam (2020, JFE 136, 379-406).

They estimate a quadratic cost coefficient, cost = lambda_s q^2 with q in dollars, in each of four market
regimes. The elasticity between regime 1 (the calmest) and regime s is ln(lambda_s/lambda_1) / ln(sigma_s/sigma_1),
per dollar traded. Inputs, from the tables of the paper:
  * lambda and its standard error, x 10^10, all stocks and the 10% largest (Table 5);
  * average daily volatility of the stocks traded in each regime, % (Table 6);
  * daily volatility of the market in each regime, % (Table 3).
Regime 3 is the one that they describe as distressed. Regime 4 is the most volatile and has 2,398 orders.
Standard errors use the delta method, ignore the covariance of the two estimates and take volatility as known.

Run from the root of noax-research:  python -m academic.papers.regime_execution.implied_elasticity
or from code/ in regime-aware-execution:  python -m blanco.implied_elasticity
Writes results/implied_elasticity.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
LAM = {"all": [1.688, 1.725, 3.037, 2.274], "largest 10%": [0.501, 0.793, 1.506, 0.935]}
SE = {"all": [0.459, 0.195, 0.418, 1.927], "largest 10%": [0.217, 0.189, 0.352, 1.329]}
VOL = {"all": [1.11, 1.23, 1.92, 2.84], "largest 10%": [1.01, 1.13, 1.77, 2.59]}
MARKET = [0.5512, 0.9372, 1.6032, 3.9178]


def main() -> None:
    rows = []
    for g in LAM:
        lam, se = np.array(LAM[g]), np.array(SE[g])
        for name, vol in (("stocks", VOL[g]), ("market", MARKET)):
            for s in (2, 3):
                d = np.log(vol[s] / vol[0])
                rows.append({"stocks": g, "volatility": name, "regimes": f"1 to {s + 1}",
                             "elasticity": np.log(lam[s] / lam[0]) / d,
                             "se": np.hypot(se[0] / lam[0], se[s] / lam[s]) / d})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "implied_elasticity.csv", index=False)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
