"""Revision 3: regime parameters for the Online Appendix (CRSP, K = 3, 4, 5) and the emissions of the
K = 4 model. Outputs: results/rev3_regimes_K.csv, results/rev3_emission.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from rae.rq1 import regime_fit  # noqa: E402

rows = []
for K in (3, 4, 5):
    h = regime_fit("SPY", K); pi = h.stationary(); dur = h.expected_duration()
    for z in range(K):
        rows.append({"K": K, "state": z + 1, "ann_vol_pct": 100 * h.daily_vol[z] * np.sqrt(252),
                     "mean_bp": 1e4 * h.means[z, 0], "share_pct": 100 * pi[z], "duration": dur[z], "loglik": h.loglik})
t = pd.DataFrame(rows); t.to_csv(ROOT / "results" / "rev3_regimes_K.csv", index=False); print(t.round(2).to_string())
h = regime_fit("SPY", 4)
e = pd.DataFrame({"mean_lgk": h.means[:, 1], "sd_lgk": np.sqrt(h.covars[:, 1, 1]),
                  "corr": h.covars[:, 0, 1] / np.sqrt(h.covars[:, 0, 0] * h.covars[:, 1, 1])})
e.to_csv(ROOT / "results" / "rev3_emission.csv", index=False); print(e.round(3).to_string())
