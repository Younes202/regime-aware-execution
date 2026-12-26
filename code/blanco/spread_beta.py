"""Elasticity of the bid-ask spread to volatility across market regimes (Abdi and Ranaldo 2017).

A third measure for the beta of Section 4.3, next to turnover and the Amihud ratio. Turnover gives
beta only through delta (beta = 1 - delta e) and the Amihud ratio is |r| over volume, so both are
tied to volume. The spread estimator of Abdi and Ranaldo (2017, RFS 30(12), Theorem 1) uses only
close, high and low prices:

    s^2 = 4 E[(c_t - eta_t)(c_t - eta_{t+1})],   eta_t = (ln H_t + ln L_t) / 2,

with c_t the log close. The spread is a cost per share as a fraction of the price, the same units
as the Amihud ratio for an order fixed in shares, so its elasticity to volatility is read directly
as a beta (the zero-size end of the impact function).

Two versions, because the choice matters here.
  * "moment" (main): the moment above averaged within each cell, in levels. It is unbiased for s^2
    under the paper's assumptions even when volatility changes from day t to day t+1, since the
    next day's mid-range move has mean zero. A cell average can be negative, so no logs are taken
    cell by cell: the within-stock-year regime effects are estimated in levels, as in a linear
    probability model, and the log ratio is taken at the end, regime against regime.
  * "two-day" (the version Abdi and Ranaldo use in their empirical work, eq. 11): the square root
    of max(4(c_t - eta_t)(c_t - eta_{t+1}), 0), averaged within the cell, in logs as in
    regime_beta.py. Flooring at zero biases it upwards, and the bias grows with volatility relative
    to the spread, so it has a positive elasticity to volatility by construction. null_check()
    measures that mechanical elasticity by simulation with a constant spread.

Design (as in regime_beta.py)
  * Two-day windows (t, t+1) on consecutive market days, both days with a traded close (CRSP prc
    > 0), positive volume, a positive range, the close inside the range, price of at least $2,
    and the SAME filtered regime on both days. Prices are adjusted by cfacpr, so splits do not
    enter the window. Windows are assigned to the year of day t.
  * Cells: stock x year x regime with at least MIN_CELL windows. Volatility is the mean Parkinson
    variance of the two days.
  * Stock-year fixed effects, regime dummies as instruments: the elasticity between two regimes is
    d ln s / d ln sigma = d ln s^2 / d ln sigma^2, the ratio of the jumps.
  * Inference: stacked scores clustered two ways, by stock and by year-regime, delta method.

Caveats (to state in the paper): the estimator assumes a constant spread within the window, trade
directions independent of the efficient price and no drift. A daily drift mu biases the moment by
about -mu^2 (crisis mean return -41 bp a day, so about -2e-5), which is negligible against s^2 in
small caps (1e-4 or more) but not in large caps (s^2 around 1e-6). Abdi and Ranaldo also find the
estimator weakest in large and liquid stocks. The informative deciles are the small ones, which is
where the paper needs a third measure: decile 1 sits at the break-even of a policy designed at 0.7.

Data: CRSP daily (CUNEF licence) (see _paths.py). Stock-level intermediates go to the work folder
of _paths.py and are never committed; only aggregates go to results/.

Run from the root of noax-research:  python -m academic.papers.regime_execution.spread_beta [--rebuild]
or from code/ in regime-aware-execution:  python -m blanco.spread_beta [--rebuild]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .crsp_beta_panel import LN2x4, MIN_PRICE, RAW, WORK, YEARS
from .regime_beta import GROUPS, SEGMENTS, two_way_meat, year_deciles
from .value_map import K, NAMES, regimes

OUT = Path(__file__).resolve().parent / "results"
MIN_CELL = 5


# ----------------------------------------------------------------------------- data
def _load_year(y: int) -> pd.DataFrame:
    d = pd.read_parquet(RAW / "crsp_daily" / f"dsf_{y}.parquet",
                        columns=["permno", "date", "prc", "vol", "shrcd", "exchcd"])
    d = d[d.shrcd.isin([10, 11]) & d.exchcd.isin([1, 2, 3])]
    hl = pd.read_parquet(RAW / "crsp_daily_highlow" / f"hl_{y}.parquet",
                         columns=["permno", "date", "askhi", "bidlo", "cfacpr"])
    d = d.merge(hl, on=["permno", "date"], how="left")
    ok = ((d.prc >= MIN_PRICE) & (d.vol > 0) & (d.bidlo > 0) & (d.askhi > d.bidlo)
          & (d.prc >= d.bidlo) & (d.prc <= d.askhi) & (d.cfacpr > 0))
    d = d[ok]
    f = np.log(d.cfacpr)
    return pd.DataFrame({"permno": d.permno.to_numpy(), "date": d.date.to_numpy(),
                         "c": (np.log(d.prc) - f).to_numpy(),
                         "eta": (0.5 * (np.log(d.askhi) + np.log(d.bidlo)) - f).to_numpy(),
                         "pk2": (np.log(d.askhi / d.bidlo) ** 2 / LN2x4).to_numpy()})


def build(rebuild: bool = False) -> pd.DataFrame:
    f = WORK / "spread_cells.parquet"
    if f.exists() and not rebuild:
        return pd.read_parquet(f)
    z = regimes()
    cal = pd.Series(np.arange(len(z)), index=z.index)          # market-day number
    parts, nxt = [], None
    for y in YEARS:
        cur = _load_year(y) if nxt is None else nxt
        nxt = _load_year(y + 1) if (y + 1) in YEARS else None
        head = (nxt[nxt.date < pd.Timestamp(y + 1, 1, 15)] if nxt is not None
                else cur.iloc[:0])
        d = pd.concat([cur, head], ignore_index=True).sort_values(["permno", "date"])
        d = d.join(z, on="date", how="inner")
        d["k"] = cal.reindex(d.date).to_numpy()
        g = d.groupby("permno")
        same = (g.k.shift(-1) == d.k + 1) & (g.z.shift(-1) == d.z)
        d = d.assign(eta1=g.eta.shift(-1), pk2_1=g.pk2.shift(-1))[same]
        d = d[d.date.dt.year == y]
        m = 4.0 * (d.c - d.eta) * (d.c - d.eta1)
        d = d.assign(m=m, s2d=np.sqrt(np.maximum(m, 0.0)), v=0.5 * (d.pk2 + d.pk2_1), year=y)
        gg = d.groupby(["permno", "year", "z"])
        parts.append(pd.DataFrame({"n": gg.m.count(), "m": gg.m.mean(), "s2d": gg.s2d.mean(),
                                   "v": gg.v.mean()}).reset_index())
        print(y, len(d), flush=True)
    c = pd.concat(parts, ignore_index=True)
    c.to_parquet(f)
    return c


# ----------------------------------------------------------------------------- estimation
def estimate(c: pd.DataFrame) -> dict:
    """Within-stock-year regime effects in levels (moment, variance) and in logs (two-day)."""
    c = c[(c.n >= MIN_CELL) & (c.v > 0)].copy()
    c["sy"] = pd.factorize(c.permno.astype(str) + "_" + c.year.astype(str))[0]
    c = c[c.groupby("sy").z.transform("nunique") >= 2]
    calm = (c.z == 0).to_numpy()
    lev = pd.DataFrame({"v": c.v, "m": c.m})                   # levels
    lg = pd.DataFrame({"lv": np.log(c.v), "ls2d": np.log(c.s2d.clip(lower=1e-8))})
    Y = pd.concat([lev, lg], axis=1)
    D = pd.get_dummies(c.z).reindex(columns=range(K), fill_value=0).astype(float).iloc[:, 1:]
    W = pd.concat([Y, D.set_axis(["d1", "d2", "d3"], axis=1)], axis=1)
    W = W - W.groupby(c.sy.to_numpy()).transform("mean")
    X = W[["d1", "d2", "d3"]].to_numpy()
    XtX_inv = np.linalg.inv(X.T @ X)
    names = list(Y.columns)
    B, S = {}, []
    for y in names:
        b = XtX_inv @ X.T @ W[y].to_numpy()
        B[y] = b
        S.append((X * (W[y].to_numpy() - X @ b)[:, None]) @ XtX_inv)   # influence, regression
    # calm-regime means of the level variables (the base the effects are added to)
    Lm = {y: float(lev[y][calm].mean()) for y in ("v", "m")}
    for y in ("v", "m"):
        u = np.where(calm, lev[y].to_numpy() - Lm[y], 0.0) / calm.sum()
        S.append(u[:, None])
    S = np.hstack(S)
    theta = np.concatenate([B[y] for y in names] + [[Lm["v"]], [Lm["m"]]])
    g1 = c.permno.to_numpy(); g2 = (c.year.astype(str) + "_" + c.z.astype(str)).to_numpy()
    V = two_way_meat(S, g1, g2)                                # influence functions already scaled
    idx = {y: slice(3 * i, 3 * i + 3) for i, y in enumerate(names)}
    iLv, iLm = 3 * len(names), 3 * len(names) + 1

    def profiles(th):
        lv_lev = np.log(th[iLv] + np.concatenate([[0.0], th[idx["v"]]]))
        with np.errstate(invalid="ignore"):
            lm_lev = np.log(th[iLm] + np.concatenate([[0.0], th[idx["m"]]]))
        lv_log = np.concatenate([[0.0], th[idx["lv"]]])
        ls_log = np.concatenate([[0.0], th[idx["ls2d"]]])
        return lv_lev, lm_lev, lv_log, ls_log

    def betas(th):
        lv_lev, lm_lev, lv_log, ls_log = profiles(th)
        out = []
        for a, b in SEGMENTS + [(0, 3)]:
            out.append((lm_lev[b] - lm_lev[a]) / (lv_lev[b] - lv_lev[a]))     # moment
        for a, b in SEGMENTS + [(0, 3)]:
            out.append(2 * (ls_log[b] - ls_log[a]) / (lv_log[b] - lv_log[a]))  # two-day
        return np.array(out)

    f0 = betas(theta)
    G = np.zeros((len(f0), len(theta)))
    for j in range(len(theta)):
        h = 1e-6 * max(1.0, abs(theta[j]))
        t = theta.copy(); t[j] += h
        G[:, j] = (betas(t) - f0) / h
    Vb = G @ V @ G.T
    se = np.sqrt(np.diag(Vb))
    res = {"cells": len(c), "stocks": c.permno.nunique(), "stock_years": c.sy.nunique(),
           "crisis_cells": int((c.z == 3).sum()), "windows": int(c.n.sum()),
           "spread_calm_pct": 100 * np.sqrt(max(Lm["m"], 0.0)),
           "spread2d_calm_pct": 100 * float(c.s2d[calm].mean()),
           "neg_cell_share": float((c.m <= 0).mean())}
    lv_lev, lm_lev, _, _ = profiles(theta)
    for z in range(K):
        res[f"spread_{NAMES[z]}_pct"] = 100 * float(np.exp(0.5 * lm_lev[z])) \
            if np.isfinite(lm_lev[z]) else np.nan
    for k, nm in enumerate(("moment", "twoday")):
        sl = slice(4 * k, 4 * k + 4)
        res[f"beta_{nm}"], res[f"beta_{nm}_se"] = f0[sl], se[sl]
        R = np.array([[1, -1, 0, 0], [0, 1, -1, 0]], dtype=float)
        d = R @ f0[sl]; Vd = R @ Vb[sl, sl] @ R.T
        res[f"wald_{nm}"] = float(d @ np.linalg.solve(Vd, d))
        r1 = np.array([-0.5, -0.5, 1, 0])
        res[f"crisis_minus_rest_{nm}"] = float(r1 @ f0[sl])
        res[f"crisis_minus_rest_{nm}_se"] = float(np.sqrt(r1 @ Vb[sl, sl] @ r1))
    return res


# ----------------------------------------------------------------------------- null check
def null_check(spread: float, sig_calm: float, sig_crisis: float, days: int = 20000,
               steps: int = 390, seed: int = 7) -> dict:
    """Constant spread, volatility moving between two levels: the elasticity each version reports
    when the true one is zero. Trades every step with random direction (Abdi and Ranaldo's
    simulation design, panel A), so the high and the low are not always a buy and a sell."""
    rng = np.random.default_rng(seed)
    out = {}
    for nm, sig in (("calm", sig_calm), ("crisis", sig_crisis)):
        inc = rng.standard_normal((days, steps)) * sig / np.sqrt(steps)
        p = np.cumsum(inc, axis=1)
        p += np.concatenate([[0.0], p[:-1, -1].cumsum()])[:, None]   # continuous across days
        obs = p + rng.choice([-1.0, 1.0], size=p.shape) * spread / 2
        c, h, l = obs[:, -1], obs.max(1), obs.min(1)
        eta = 0.5 * (h + l)
        m = 4 * (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
        out[nm] = {"moment": m.mean(), "twoday": np.sqrt(np.maximum(m, 0)).mean(),
                   "v": (np.log(np.exp(h) / np.exp(l)) ** 2 / LN2x4).mean()}
    dlv = np.log(out["crisis"]["v"] / out["calm"]["v"])
    return {"spread_pct": 100 * spread, "sig_calm_pct": 100 * sig_calm,
            "sig_crisis_pct": 100 * sig_crisis,
            "moment_calm_pct": 100 * np.sqrt(max(out["calm"]["moment"], 0)),
            "twoday_calm_pct": 100 * out["calm"]["twoday"],
            "beta_moment": np.log(out["crisis"]["moment"] / out["calm"]["moment"]) / dlv,
            "beta_twoday": 2 * np.log(out["crisis"]["twoday"] / out["calm"]["twoday"]) / dlv}


def main(rebuild: bool = False) -> None:
    c = build(rebuild).merge(year_deciles(), on=["permno", "year"], how="inner")
    rows = []
    for gname, decs in GROUPS.items():
        r = estimate(c[c.dec.isin(decs)])
        base = {k: r[k] for k in ("cells", "stocks", "stock_years", "crisis_cells", "windows",
                                  "spread_calm_pct", "spread2d_calm_pct", "neg_cell_share")}
        base.update({f"spread_{n}_pct": r[f"spread_{n}_pct"] for n in NAMES})
        for nm in ("moment", "twoday"):
            row = dict(group=gname, measure=nm, **base)
            for i, (a, b) in enumerate(SEGMENTS + [(0, 3)]):
                key = f"{NAMES[a]}_{NAMES[b]}"
                row[f"beta_{key}"] = r[f"beta_{nm}"][i]
                row[f"beta_{key}_se"] = r[f"beta_{nm}_se"][i]
            row.update({"wald_equal_2df": r[f"wald_{nm}"],
                        "crisis_minus_rest": r[f"crisis_minus_rest_{nm}"],
                        "crisis_minus_rest_se": r[f"crisis_minus_rest_{nm}_se"]})
            rows.append(row)
    est = pd.DataFrame(rows)
    est.to_csv(OUT / "spread_beta.csv", index=False)
    # mechanical elasticity with a constant spread, at spreads and volatilities like the deciles'
    nul = pd.DataFrame([null_check(s, sc, sx) for s, sc, sx in
                        [(0.015, 0.041, 0.073),    # decile 1: spread and Parkinson vol, calm/crisis
                         (0.005, 0.025, 0.055), (0.002, 0.015, 0.045), (0.0005, 0.01, 0.04)]])
    nul.to_csv(OUT / "spread_beta_null.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    cols = ["group", "measure", "stocks", "crisis_cells", "neg_cell_share", "spread_calm_pct",
            "spread_crisis_pct"] + [f"beta_{NAMES[a]}_{NAMES[b]}" for a, b in SEGMENTS + [(0, 3)]] \
        + ["wald_equal_2df", "crisis_minus_rest", "crisis_minus_rest_se"]
    print(est[cols].round(3).to_string(index=False), "\n")
    print(est[["group", "measure"] + [c_ for c_ in est.columns if c_.startswith("beta_")
                                      and c_.endswith("_se")]].round(3).to_string(index=False))
    print()
    print(nul.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    main(ap.parse_args().rebuild)
