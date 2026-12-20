"""beta regime by regime: is the elasticity of impact to volatility constant across regimes?

Paper: "When Is Regime Information Worth Anything in Optimal Execution?" (Blanco and Sghyer).
The model sets eta(z) = eta0 (sigma(z)/sigma_bar)^beta with ONE beta. crsp_beta_panel.py measures
that beta from monthly market volatility. This script measures it across the paper's own daily
regimes, segment by segment, and asks whether it is constant, in particular whether liquidity
evaporates faster in a crisis (Nagel 2012), which would make the crisis beta larger.

Design
  * Cells: stock x calendar year x regime, regime = most likely FILTERED regime of the SPY HMM.
    In each cell (at least 5 trading days): mean daily Parkinson variance (log sigma = half its
    log), mean turnover, and mean Amihud ratio for an order fixed in shares, |r| / share volume.
  * Stock-by-year fixed effects. Each stock is compared with itself, in the same year, across
    regimes, so trends in liquidity over 2005-2024 do not enter.
  * Reduced form: each log variable on regime dummies (calm is the base) within stock-year. The
    regime dummies are the instruments of the paper's filter. The elasticity between two regimes
    is the ratio of the jumps, e.g. e(stressed->crisis) = d log turnover / d log sigma, which is a
    Wald (IV) estimator with that pair of regimes as the instrument.
  * beta from volume: beta = 1 - delta e with delta = 1/2. beta from Amihud (fixed shares) is the
    ratio directly, under linear impact.
  * Pooled beta: 2SLS of the log liquidity variable on log sigma with all three dummies as
    instruments. Constancy test: Wald test that the three segment betas are equal (delta method),
    which is the overidentification test of the pooled 2SLS.
  * Inference: the reduced forms are stacked and clustered two ways, by stock and by year-regime
    cell (Cameron, Gelbach and Miller 2011). Crisis days come mostly from 2008, 2009, 2011 and
    2020, so the crisis segment rests on few episodes.
  * Value: with the regime profile of log sigma and log eta measured directly (no beta at all),
    the paper's exact recursion gives the value of regime information, to compare with the value
    under a constant beta (the pooled 2SLS beta, same volatility profile).

Data: CRSP daily (CUNEF licence) (see _paths.py). Stock-level intermediates go to
the work folder of _paths.py and are never committed; only aggregates go to results/.

Run from the root of noax-research:  python -m academic.papers.regime_execution.regime_beta [--rebuild]
or from code/ in regime-aware-execution:  python -m blanco.regime_beta [--rebuild]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .crsp_beta_panel import (MIN_PRICE, RAW, WORK, YEARS,
                                                              LN2x4, load_panel)
from .value_map import (I4, K, NAMES, P, PI, S0, M, REF_PART,
                                                        expected_J, lam_for, policies, regimes)
from rae.execution import Market  # noqa: E402  (path set by value_map)

OUT = __import__("pathlib").Path(__file__).resolve().parent / "results"
MIN_CELL_DAYS = 5
DELTA = 0.5
SEGMENTS = [(0, 1), (1, 2), (2, 3)]
GROUPS = {"1": [1], "2-3": [2, 3], "4-7": [4, 5, 6, 7], "8-10": [8, 9, 10],
          "all": list(range(1, 11))}


# ----------------------------------------------------------------------------- data
def build(rebuild: bool = False) -> pd.DataFrame:
    f = WORK / "regime_cells.parquet"
    if f.exists() and not rebuild:
        return pd.read_parquet(f)
    z = regimes()
    parts = []
    for y in YEARS:
        d = pd.read_parquet(RAW / "crsp_daily" / f"dsf_{y}.parquet",
                            columns=["permno", "date", "ret", "prc", "vol", "shrout", "shrcd",
                                     "exchcd"])
        d = d[d.shrcd.isin([10, 11]) & d.exchcd.isin([1, 2, 3])]
        hl = pd.read_parquet(RAW / "crsp_daily_highlow" / f"hl_{y}.parquet",
                             columns=["permno", "date", "askhi", "bidlo"])
        d = d.merge(hl, on=["permno", "date"], how="left")
        d["prc"] = d.prc.abs()
        d = d[(d.prc >= MIN_PRICE) & (d.vol > 0) & d.ret.notna() & (d.shrout > 0)
              & (d.askhi > 0) & (d.bidlo > 0) & (d.askhi >= d.bidlo)]
        d = d.assign(pk2=np.log(d.askhi / d.bidlo) ** 2 / LN2x4,
                     to=d.vol / (d.shrout * 1e3),
                     amh=d.ret.abs() / d.vol * 1e6,          # |r| per million shares traded
                     year=y).join(z, on="date", how="inner")
        g = d.groupby(["permno", "year", "z"])
        parts.append(pd.DataFrame({"n": g.pk2.count(), "pk2": g.pk2.mean(), "to": g.to.mean(),
                                   "amh": g.amh.mean()}).reset_index())
        print(y, len(d), flush=True)
    c = pd.concat(parts, ignore_index=True)
    c.to_parquet(f)
    return c


def year_deciles() -> pd.DataFrame:
    m = load_panel()
    return (m.groupby(["permno", "year"]).dec.agg(lambda x: x.mode().iloc[0])
            .rename("dec").reset_index())


# ----------------------------------------------------------------------------- estimation
def two_way_meat(S: np.ndarray, g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    def meat(gid):
        s = pd.DataFrame(S).groupby(gid).sum().to_numpy()
        G = s.shape[0]
        return s.T @ s * G / (G - 1)
    inter = pd.factorize(pd.Series(g1).astype(str) + "_" + pd.Series(g2).astype(str))[0]
    return meat(g1) + meat(g2) - meat(inter)


def estimate(c: pd.DataFrame) -> dict:
    """Stacked within-stock-year reduced forms and the segment and pooled betas."""
    c = c[(c.n >= MIN_CELL_DAYS) & (c.pk2 > 0) & (c.to > 0) & (c.amh > 0)].copy()
    c["sy"] = pd.factorize(c.permno.astype(str) + "_" + c.year.astype(str))[0]
    c = c[c.groupby("sy").z.transform("nunique") >= 2]      # needs two regimes in the year
    Y = pd.DataFrame({"lsig": 0.5 * np.log(c.pk2), "lto": np.log(c.to), "lamh": np.log(c.amh)})
    D = pd.get_dummies(c.z).reindex(columns=range(K), fill_value=0).astype(float).iloc[:, 1:]
    W = pd.concat([Y, D.set_axis(["d1", "d2", "d3"], axis=1)], axis=1)
    W = W - W.groupby(c.sy.to_numpy()).transform("mean")
    X = W[["d1", "d2", "d3"]].to_numpy()
    XtX_inv = np.linalg.inv(X.T @ X)
    B, E = {}, {}
    for y in Y.columns:
        b = XtX_inv @ X.T @ W[y].to_numpy()
        B[y] = b; E[y] = W[y].to_numpy() - X @ b
    names = list(Y.columns)
    S = np.hstack([X * E[y][:, None] for y in names])           # stacked scores
    bread = np.kron(np.eye(len(names)), XtX_inv)
    g1 = c.permno.to_numpy(); g2 = (c.year.astype(str) + "_" + c.z.astype(str)).to_numpy()
    V = bread @ two_way_meat(S, g1, g2) @ bread
    theta = np.concatenate([B[y] for y in names])                # 9 coefficients
    idx = {y: slice(3 * i, 3 * i + 3) for i, y in enumerate(names)}

    def lvl(th, y):                                              # regime levels, calm = 0
        return np.concatenate([[0.0], th[idx[y]]])

    def seg_betas(th, liq):
        s, q = lvl(th, "lsig"), lvl(th, liq)
        out = []
        for a, b in SEGMENTS + [(0, 3)]:
            r = (q[b] - q[a]) / (s[b] - s[a])
            out.append(1 - DELTA * r if liq == "lto" else r)
        return np.array(out)

    def grad(fun, th, h=1e-6):
        f0 = fun(th); G = np.zeros((len(f0), len(th)))
        for j in range(len(th)):
            t = th.copy(); t[j] += h; G[:, j] = (fun(t) - f0) / h
        return f0, G

    res = {"cells": len(c), "stocks": c.permno.nunique(), "stock_years": c.sy.nunique(),
           "crisis_cells": int((c.z == 3).sum()),
           "sig_profile": lvl(theta, "lsig"), "to_profile": lvl(theta, "lto"),
           "amh_profile": lvl(theta, "lamh")}
    for liq, nm in (("lto", "vol"), ("lamh", "amihud")):
        f0, G = grad(lambda th: seg_betas(th, liq), theta)
        Vb = G @ V @ G.T
        res[f"beta_{nm}"] = f0; res[f"beta_{nm}_se"] = np.sqrt(np.diag(Vb))
        # equality of the three segment betas: two restrictions
        R = np.array([[1, -1, 0, 0], [0, 1, -1, 0]], dtype=float)
        d = R @ f0; Vd = R @ Vb @ R.T
        res[f"wald_{nm}"] = float(d @ np.linalg.solve(Vd, d))
        # crisis segment against the first two pooled: one restriction
        r1 = np.array([[-0.5, -0.5, 1, 0]])
        d1 = r1 @ f0; res[f"crisis_minus_rest_{nm}"] = float(d1[0])
        res[f"crisis_minus_rest_{nm}_se"] = float(np.sqrt(r1 @ Vb @ r1.T)[0, 0])
        # pooled 2SLS with the three regime dummies as instruments
        xhat = X @ B["lsig"]
        yv = W[liq].to_numpy()
        bp = (xhat @ yv) / (xhat @ W.lsig.to_numpy())
        u = yv - bp * W.lsig.to_numpy()
        s = (xhat * u)[:, None]
        se = np.sqrt(two_way_meat(s, g1, g2)[0, 0]) / abs(xhat @ W.lsig.to_numpy())
        res[f"pooled_{nm}"] = 1 - DELTA * bp if liq == "lto" else bp
        res[f"pooled_{nm}_se"] = DELTA * se if liq == "lto" else se
    return res


# ----------------------------------------------------------------------------- value
def value_profile(lsig: np.ndarray, leta: np.ndarray, sig_bar: float = 0.02) -> dict:
    """Saving of RAC over AC (both correctly specified) with a measured regime profile of
    log sigma and log eta (levels are irrelevant for the percentage saving)."""
    sig_d = sig_bar * np.exp(lsig - 0.5 * np.log(np.sum(PI * np.exp(2 * lsig))))
    s = S0 * sig_d / np.sqrt(13)
    eta0 = sig_bar * np.sqrt(REF_PART) * S0 * M
    eta = eta0 * np.exp(leta - np.log(np.sum(PI * np.exp(leta))))
    out = {}
    for pn, PP in (("switching", P), ("persistent", I4)):
        mt = Market(s=s, eta=eta, P=PP)
        lam = lam_for(mt)
        f_rac, f_ac = policies(mt, lam)
        Jr, Ja = expected_J(mt, f_rac, lam), expected_J(mt, f_ac, lam)
        for nm, w in (("all", PI), ("crisis", I4[3])):
            out[f"save_{nm}_{pn}_pct"] = 100 * (w @ Ja - w @ Jr) / (w @ Ja)
    return out


def main(rebuild: bool = False) -> None:
    c = build(rebuild).merge(year_deciles(), on=["permno", "year"], how="inner")
    rows, vrows = [], []
    for gname, decs in GROUPS.items():
        r = estimate(c[c.dec.isin(decs)])
        base = {"group": gname, "cells": r["cells"], "stocks": r["stocks"],
                "stock_years": r["stock_years"], "crisis_cells": r["crisis_cells"]}
        for z in range(K):
            base[f"lsig_{NAMES[z]}"] = r["sig_profile"][z]
            base[f"lto_{NAMES[z]}"] = r["to_profile"][z]
            base[f"lamh_{NAMES[z]}"] = r["amh_profile"][z]
        for nm in ("vol", "amihud"):
            row = dict(base, measure=nm)
            for i, (a, b) in enumerate(SEGMENTS + [(0, 3)]):
                key = f"{NAMES[a]}_{NAMES[b]}"
                row[f"beta_{key}"] = r[f"beta_{nm}"][i]
                row[f"beta_{key}_se"] = r[f"beta_{nm}_se"][i]
            row.update({"pooled": r[f"pooled_{nm}"], "pooled_se": r[f"pooled_{nm}_se"],
                        "wald_equal_2df": r[f"wald_{nm}"],
                        "crisis_minus_rest": r[f"crisis_minus_rest_{nm}"],
                        "crisis_minus_rest_se": r[f"crisis_minus_rest_{nm}_se"]})
            rows.append(row)
            # value: measured profile against a constant beta (pooled) on the same sigma profile
            ls = r["sig_profile"]
            leta_meas = (ls - DELTA * r["to_profile"]) if nm == "vol" else r["amh_profile"]
            leta_const = row["pooled"] * ls
            vm, vc = value_profile(ls, leta_meas), value_profile(ls, leta_const)
            vrows.append({"group": gname, "measure": nm, "pooled_beta": row["pooled"],
                          **{f"measured_{k}": v for k, v in vm.items()},
                          **{f"constbeta_{k}": v for k, v in vc.items()}})
    est = pd.DataFrame(rows); val = pd.DataFrame(vrows)
    est.to_csv(OUT / "regime_beta.csv", index=False)
    val.to_csv(OUT / "regime_beta_value.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    cols = ["group", "measure", "stocks", "crisis_cells"] + \
        [f"beta_{NAMES[a]}_{NAMES[b]}" for a, b in SEGMENTS + [(0, 3)]] + \
        ["pooled", "pooled_se", "wald_equal_2df", "crisis_minus_rest", "crisis_minus_rest_se"]
    print(est[cols].round(3).to_string(index=False), "\n")
    print(est[["group", "measure"] + [c_ for c_ in est.columns if c_.endswith("_se")
                                      and c_.startswith("beta_")]].round(3).to_string(index=False))
    print()
    print(est.loc[est.measure == "vol", ["group"] + [f"{v}_{n}" for v in ("lsig", "lto", "lamh")
                                                     for n in NAMES]].round(3).to_string(index=False))
    print()
    print(val.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    main(ap.parse_args().rebuild)
