"""Descriptive statistics by regime and a stacked figure of the four filtered regime probabilities.

Outputs: results/extra_descriptives.csv, figures/extra_regime_probs_stacked.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from blanco.crsp_index import load_daily  # noqa: E402
from rae.data import features  # noqa: E402
from rae.regimes import forward_filter  # noqa: E402
from rae.rq1 import regime_fit  # noqa: E402

NAMES = ["Calm", "Normal", "Stressed", "Crisis"]
df = load_daily("SPY"); F = features(df)
hm = regime_fit("SPY", 4)
P = forward_filter(hm, F[["r", "lgk"]].to_numpy())
z = P.argmax(1)
vol = df["Volume"].reindex(F.index)
adv = vol.rolling(60).median()
rows = []
for k in range(4):
    m = z == k
    r = F["r"].to_numpy()[m]
    gk = np.exp(F["lgk"].to_numpy()[m]) * np.sqrt(252)
    rv = (vol[m] / adv[m]).dropna()
    rows.append({"regime": NAMES[k], "days": int(m.sum()), "mean_ret_bp": 1e4 * r.mean(), "std_ret_pct": 100 * r.std(ddof=1),
                 "skew": skew(r), "excess_kurt": kurtosis(r), "min_ret_pct": 100 * r.min(), "max_ret_pct": 100 * r.max(),
                 "median_gk_ann_pct": 100 * np.median(gk), "rel_volume": float(rv.median())})
d = pd.DataFrame(rows)
r_all = F["r"].to_numpy()
d.loc[len(d)] = {"regime": "All", "days": len(r_all), "mean_ret_bp": 1e4 * r_all.mean(), "std_ret_pct": 100 * r_all.std(ddof=1),
                 "skew": skew(r_all), "excess_kurt": kurtosis(r_all), "min_ret_pct": 100 * r_all.min(), "max_ret_pct": 100 * r_all.max(),
                 "median_gk_ann_pct": 100 * np.median(np.exp(F["lgk"]) * np.sqrt(252)), "rel_volume": float((vol / adv).dropna().median())}
d.to_csv(ROOT / "results" / "extra_descriptives.csv", index=False)
print(d.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(11, 3.8))
cols = ["#9cc9e8", "#4f8fc0", "#e3a44d", "#c0392b"]
ax.stackplot(F.index, P.T, labels=NAMES, colors=cols, linewidth=0)
ax.set_ylim(0, 1); ax.set_ylabel("filtered probability"); ax.margins(x=0)
ax.legend(loc="upper center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.12))
fig.tight_layout(); fig.savefig(ROOT / "figures" / "extra_regime_probs_stacked.png", dpi=150)
print("saved")
