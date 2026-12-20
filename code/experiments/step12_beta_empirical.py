"""Revision (point 4): rough direct estimates of the elasticity of impact to volatility (beta)
from daily SPY/QQQ data. No order-level or intraday data are used, so these are ETF-level
estimates of how liquidity co-moves with volatility, not estimates of metaorder impact.

Under an impact model  I ~ sigma * (Q/V)^delta  for a fixed order size Q, the elasticity of impact
to volatility is  beta = 1 - delta * e,  where e = dlnV/dln sigma is the elasticity of volume to
volatility. delta = 1/2 is the square-root law, delta = 1 the linear (Kyle / Amihud) case.

(1) e from regressions of log relative volume on log relative range volatility (both divided by
    their trailing 60-day medians, which removes the secular trend in volume), daily and on
    non-overlapping 5-day blocks (the program length), Newey-West standard errors.
(2) Amihud illiquidity |r_t| / (dollar volume_t): its elasticity to range volatility is a direct
    estimate of beta under linear impact.
Output: results/rev_beta_empirical.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from blanco.crsp_index import load_daily  # noqa: E402
from rae.data import features  # noqa: E402


def nw(y, x, lags):
    m = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m.params.iloc[1], m.bse.iloc[1], m.nobs


rows = []
for tic in ("SPY", "QQQ"):
    df = load_daily(tic); F = features(df)
    d = pd.DataFrame({"lgk": F["lgk"], "r": F["r"]}).join(df[["Close", "Volume"]]).dropna()
    d = d[d.Volume > 0]
    gk = np.exp(d.lgk)
    d["lrv"] = np.log(d.Volume / d.Volume.rolling(60).median().shift(1))
    d["lrs"] = np.log(gk / gk.rolling(60).median().shift(1))
    d["lam"] = np.log(np.abs(d.r) / (d.Close * d.Volume)).replace(-np.inf, np.nan)
    d["year"] = d.index.year
    dd = d.dropna(subset=["lrv", "lrs"])
    e, se, n = nw(dd.lrv, dd.lrs, 10)
    rows.append({"asset": tic, "spec": "daily, relative to 60d median", "e_vol_on_vol": e, "se": se, "n": n,
                 "beta_sqrt": 1 - e / 2, "beta_sqrt_se": se / 2, "beta_linear": 1 - e, "beta_linear_se": se})
    blk = dd.groupby(np.arange(len(dd)) // 5).agg(lrv=("lrv", "mean"), lrs=("lrs", "mean"))
    e, se, n = nw(blk.lrv, blk.lrs, 4)
    rows.append({"asset": tic, "spec": "5-day blocks, relative to 60d median", "e_vol_on_vol": e, "se": se, "n": n,
                 "beta_sqrt": 1 - e / 2, "beta_sqrt_se": se / 2, "beta_linear": 1 - e, "beta_linear_se": se})
    # levels with year fixed effects
    X = pd.get_dummies(dd.year, prefix="y", drop_first=True, dtype=float)
    X.insert(0, "lgk", dd.lgk)
    m = sm.OLS(np.log(dd.Volume), sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    e, se = m.params["lgk"], m.bse["lgk"]
    rows.append({"asset": tic, "spec": "daily levels, year fixed effects", "e_vol_on_vol": e, "se": se, "n": m.nobs,
                 "beta_sqrt": 1 - e / 2, "beta_sqrt_se": se / 2, "beta_linear": 1 - e, "beta_linear_se": se})
    # Amihud: direct elasticity under linear impact (year FE)
    da = dd.dropna(subset=["lam"])
    X = pd.get_dummies(da.year, prefix="y", drop_first=True, dtype=float); X.insert(0, "lgk", da.lgk)
    m = sm.OLS(da.lam, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    rows.append({"asset": tic, "spec": "Amihud |r|/$vol on range vol, year FE", "n": m.nobs,
                 "beta_linear": m.params["lgk"], "beta_linear_se": m.bse["lgk"]})
# (3) regime medians (most likely filtered regime, SPY K=4), crisis vs calm, as in the original
#     calibration, with volume relative to its trailing 60-day median (original) or demeaned by year
pr = pd.read_csv(ROOT / "results" / "regime_probs.csv", index_col=0, parse_dates=True)
df = load_daily("SPY"); F = features(df)
d = F.join(df["Volume"]).join(pr[["p0", "p1", "p2", "p3"]].idxmax(axis=1).rename("z")).dropna()
lv = np.log(d.Volume)
g = pd.DataFrame({"z": d.z, "gk": np.exp(d.lgk),
                  "rel60": d.Volume / d.Volume.rolling(60).median().shift(1),
                  "lv_y": lv - lv.groupby(d.index.year).transform("mean")}).dropna().groupby("z").median()
sr = g.gk["p3"] / g.gk["p0"]
for spec, vr in (("regime medians crisis/calm, volume / 60d median (original)", g.rel60["p3"] / g.rel60["p0"]),
                 ("regime medians crisis/calm, volume demeaned by year", np.exp(g.lv_y["p3"] - g.lv_y["p0"]))):
    e = np.log(vr) / np.log(sr)
    rows.append({"asset": "SPY", "spec": spec, "e_vol_on_vol": e, "beta_sqrt": 1 - e / 2, "beta_linear": 1 - e})
out = pd.DataFrame(rows); out.to_csv(ROOT / "results" / "rev_beta_empirical.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string())
