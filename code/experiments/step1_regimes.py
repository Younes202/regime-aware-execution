"""Step 1: estimate market regimes on SPY daily data (CRSP, 2005-2025) and select K by BIC.

Outputs: results/regimes_bic.csv, results/regime_params.json, results/regime_probs.csv,
figures/regimes_spy.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from blanco.crsp_index import load_daily  # noqa: E402
from rae.data import features  # noqa: E402
from rae.regimes import forward_filter, select_k  # noqa: E402
from rae.rq1 import regime_fit  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

df = load_daily("SPY")
F = features(df)
X = F[["r", "lgk"]].to_numpy()
print(f"SPY daily obs: {len(F)} from {F.index[0].date()} to {F.index[-1].date()}")

_, table = select_k(X, ks=(1, 2, 3, 4), seeds=10)
best = regime_fit("SPY", 4)                 # the frozen fit (see rae.rq1.SPY4_FIT)
table.loc[4] = [best.loglik, best.bic]
table.to_csv(RES / "regimes_bic.csv")
print(table.round(1))
print(f"BIC picks K = {best.k}")

ann = np.sqrt(252)
params = {
    "K": best.k,
    "daily_vol": best.daily_vol.tolist(),
    "annual_vol_pct": (100 * best.daily_vol * ann).tolist(),
    "mean_daily_return_bp": (1e4 * best.means[:, 0]).tolist(),
    "transmat": best.transmat.tolist(),
    "stationary": best.stationary().tolist(),
    "expected_duration_days": best.expected_duration().tolist(),
}
(RES / "regime_params.json").write_text(json.dumps(params, indent=2))
for k in range(best.k):
    print(f"state {k}: vol {params['annual_vol_pct'][k]:.1f}%/yr, "
          f"mean {params['mean_daily_return_bp'][k]:.1f} bp/day, "
          f"share {100*params['stationary'][k]:.0f}%, duration {params['expected_duration_days'][k]:.0f} d")

P = forward_filter(best, X)
probs = pd.DataFrame(P, index=F.index, columns=[f"p{k}" for k in range(best.k)])
probs.to_csv(RES / "regime_probs.csv")

fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(df.index, df["Close"], color="black", lw=0.8)
ax[0].set_yscale("log"); ax[0].set_ylabel("SPY (log)")
stress = probs.iloc[:, -1]
ax[0].fill_between(probs.index, df["Close"].min(), df["Close"].max(), where=stress > 0.5,
                   color="tab:red", alpha=0.15, label="filtered P(stress) > 0.5")
ax[0].legend(loc="upper left")
ax[1].plot(probs.index, stress, color="tab:red", lw=0.7)
ax[1].set_ylabel("P(most volatile regime)"); ax[1].set_ylim(0, 1)
fig.suptitle(f"SPY regimes, {best.k}-state Gaussian HMM (real-time forward filter)")
fig.tight_layout(); fig.savefig(FIG / "regimes_spy.png", dpi=150)
print("saved figures/regimes_spy.png")
