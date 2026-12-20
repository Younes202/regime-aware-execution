"""Preliminary CRSP evidence on beta, the volatility elasticity of temporary impact.

Paper: "When Is Regime Information Worth Anything in Optimal Execution?" (Blanco and Sghyer).
The paper models impact as eta = eta0 * (sigma / sigma_bar)^beta at a FIXED order size, and its
only evidence on beta comes from SPY and QQQ daily volume. This script measures beta on the
cross-section of US common stocks, by NYSE size decile, from CRSP daily data, with three
measures (see notes/crsp_beta.md for the mapping to beta):

  1. volume elasticity e = dln(turnover)/dln(sigma)  ->  beta = 1 - delta * e  (delta = 1/2, 1)
  2. Amihud (2002) illiquidity, elasticity to sigma  ->  beta under linear impact (delta = 1),
     per dollar traded and, multiplied by the price, for an order fixed in shares
  3. Pastor and Stambaugh (2003) return reversal per unit of signed dollar volume: the elasticity
     of gamma to sigma at a fixed dollar order is beta directly, and it is not built from |r|

Three sources of volatility variation, all with stock and year fixed effects and standard errors
clustered by stock and by month (Cameron, Gelbach and Miller 2011; Petersen 2009):
  own        the stock's own monthly range volatility (Parkinson 1980), OLS
  market     the market's monthly volatility (std of daily CRSP VW returns), reduced form
  market_iv  own volatility instrumented by market volatility (2SLS). This keeps only the
             variation in the stock's volatility that comes from market regimes, which is the
             variation the paper is about, and the main specification.

Data: CRSP daily (CUNEF licence) (see _paths.py). Never commit data or stock-level output;
only the aggregate tables in results/ are versioned. Intermediates go to the work folder of _paths.py.

Run from the root of noax-research:  python -m academic.papers.regime_execution.crsp_beta_panel [--rebuild]
or from code/ in regime-aware-execution:  python -m blanco.crsp_beta_panel [--rebuild]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ._paths import RAW, WORK  # noqa: E402,F401  (CRSP files and intermediates, see _paths.py)
OUT = Path(__file__).resolve().parent / "results"
YEARS = range(2005, 2025)          # legacy dsf with vwretd; 2025 comes from another source
MIN_DAYS = 15
MIN_PRICE = 2.0
LN2x4 = 4.0 * np.log(2.0)


# ----------------------------------------------------------------------------- build
def build_year(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_parquet(RAW / "crsp_daily" / f"dsf_{year}.parquet",
                        columns=["permno", "date", "ret", "prc", "vol", "shrout", "shrcd",
                                 "exchcd", "vwretd"])
    d = d[d.shrcd.isin([10, 11]) & d.exchcd.isin([1, 2, 3])]
    hl = pd.read_parquet(RAW / "crsp_daily_highlow" / f"hl_{year}.parquet",
                         columns=["permno", "date", "askhi", "bidlo"])
    d = d.merge(hl, on=["permno", "date"], how="left")
    d["prc"] = d.prc.abs()
    d = d.sort_values(["permno", "date"])
    d["month"] = d.date.dt.to_period("M")
    d["dv"] = d.prc * d.vol                                    # dollar volume
    d["re"] = d.ret - d.vwretd                                 # excess return (PS 2003)
    ok_rng = (d.askhi > 0) & (d.bidlo > 0) & (d.askhi >= d.bidlo)
    d["pk2"] = np.where(ok_rng, np.log(d.askhi / d.bidlo) ** 2 / LN2x4, np.nan)
    trade = (d.prc >= MIN_PRICE) & (d.vol > 0) & d.ret.notna()
    d["amh"] = np.where(trade, d.ret.abs() / d.dv * 1e6, np.nan)
    d["to"] = np.where(trade, d.vol / (d.shrout * 1e3), np.nan)
    d["dv"] = d.dv.where(trade)

    g = d.groupby(["permno", "month"])
    m = pd.DataFrame({
        "n": g.ret.count(),
        "sig_pk": np.sqrt(g.pk2.mean()),
        "sig_cc": g.ret.std(),
        "amihud": g.amh.mean(),
        "turnover": g.to.mean(),
        "dvol": g.dv.mean(),
        "mcap": d.assign(mc=d.prc * d.shrout * 1e3).groupby(["permno", "month"]).mc.last(),
        "exchcd": g.exchcd.last(),
    }).reset_index()
    mk = d.groupby("month").vwretd.agg(sig_mkt="std").reset_index()

    # PS pairs: (re_d, signed dollar volume_d) -> re_{d+1}, both days in the same month
    nxt = d.groupby("permno")[["re", "month"]].shift(-1)
    same = nxt.month == d.month
    ps = pd.DataFrame({"permno": d.permno, "month": d.month, "r": d.ret, "re": d.re,
                       "q": np.sign(d.re) * d.dv / 1e6, "y": nxt.re})[same & trade]
    ps = ps.dropna()
    return m.merge(mk, on="month"), ps.astype({"r": "float32", "re": "float32",
                                                "q": "float32", "y": "float32"})


def build(rebuild: bool = False) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    for y in YEARS:
        fm, fp = WORK / f"month_{y}.parquet", WORK / f"ps_{y}.parquet"
        if fm.exists() and fp.exists() and not rebuild:
            continue
        m, ps = build_year(y)
        m["month"] = m.month.astype(str); ps["month"] = ps.month.astype(str)
        m.to_parquet(fm); ps.to_parquet(fp)
        print(y, len(m), len(ps), flush=True)


def load_panel() -> pd.DataFrame:
    m = pd.concat([pd.read_parquet(WORK / f"month_{y}.parquet") for y in YEARS], ignore_index=True)
    m = m[(m.n >= MIN_DAYS) & (m.sig_pk > 0) & (m.amihud > 0) & (m.turnover > 0)].copy()
    m["mdate"] = pd.PeriodIndex(m.month, freq="M")
    m = m.sort_values(["permno", "mdate"])
    # NYSE size deciles on the previous month's market cap
    m["mcap_l"] = m.groupby("permno").mcap.shift(1)
    m.loc[m.groupby("permno").mdate.shift(1) != m.mdate - 1, "mcap_l"] = np.nan
    bps = (m[m.exchcd == 1].groupby("month").mcap_l
           .quantile(np.arange(0.1, 1.0, 0.1)).unstack())
    m = m.dropna(subset=["mcap_l"]).reset_index(drop=True)
    B = bps.reindex(m.month).to_numpy()                   # (n, 9) breakpoints of each row's month
    m["dec"] = (m.mcap_l.to_numpy()[:, None] > B).sum(1) + 1
    m["year"] = m.mdate.dt.year
    return m


# ----------------------------------------------------------------------------- estimation
def demean(df: pd.DataFrame, cols: list[str], fes: list[str], iters: int = 30) -> pd.DataFrame:
    """Within transformation for several fixed effects by alternating projections."""
    out = df[cols].astype(float).copy()
    for _ in range(iters):
        prev = out.copy()
        for fe in fes:
            out -= out.groupby(df[fe]).transform("mean")
        if np.max(np.abs((out - prev).to_numpy())) < 1e-10:
            break
    return out


def ols_cluster(y: np.ndarray, X: np.ndarray, groups: list[np.ndarray], dof_k: int = 0):
    """OLS with one- or two-way clustered errors (Cameron, Gelbach and Miller 2011)."""
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    def meat(gid):
        s = pd.DataFrame(X * e[:, None]).groupby(gid).sum().to_numpy()
        G = s.shape[0]
        return s.T @ s * G / (G - 1)
    if len(groups) == 1:
        V = XtX_inv @ meat(groups[0]) @ XtX_inv
    else:
        g1, g2 = groups
        inter = pd.factorize(pd.Series(g1).astype(str) + "_" + pd.Series(g2).astype(str))[0]
        V = XtX_inv @ (meat(g1) + meat(g2) - meat(inter)) @ XtX_inv
    return b, np.sqrt(np.diag(V)), V


def panel_elasticities(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m["lsig"] = np.log(m.sig_pk); m["lmkt"] = np.log(m.sig_mkt)
    m["lto"] = np.log(m.turnover); m["lamh"] = np.log(m.amihud)
    # Amihud is impact per DOLLAR traded. For an order fixed in SHARES, as in the paper, multiply
    # by the price: log(dvol / turnover) = log(price * shares outstanding), and the stock fixed
    # effect absorbs shares outstanding up to slow changes. Prices fall in volatile months, so the
    # per-dollar version overstates beta for a fixed-share order by 0.2-0.4.
    m["lamh_sh"] = m.lamh + np.log(m.dvol) - np.log(m.turnover)
    rows = []
    for dec, g in [("all", m)] + [(int(k), v) for k, v in m.groupby("dec")]:
        W = demean(g, ["lto", "lamh", "lamh_sh", "lsig", "lmkt"], ["permno", "year"])
        cl = [g.permno.to_numpy(), g.month.to_numpy()]
        fs, fs_se, _ = ols_cluster(W.lsig.to_numpy(), W[["lmkt"]].to_numpy(), cl)
        for dep in ("lto", "lamh", "lamh_sh"):
            y = W[dep].to_numpy()
            for src, x in (("own", "lsig"), ("market", "lmkt")):
                b, se, _ = ols_cluster(y, W[[x]].to_numpy(), cl)
                rows.append({"decile": dec, "sigma": src, "dep": dep, "slope": b[0], "se": se[0],
                             "n": len(g), "stocks": g.permno.nunique()})
            b, se = iv_cluster(y, W.lsig.to_numpy(), W.lmkt.to_numpy(), cl)
            rows.append({"decile": dec, "sigma": "market_iv", "dep": dep, "slope": b, "se": se,
                         "n": len(g), "stocks": g.permno.nunique(),
                         "first_stage": fs[0], "first_stage_se": fs_se[0]})
    return pd.DataFrame(rows)


def iv_cluster(y: np.ndarray, x: np.ndarray, z: np.ndarray, groups: list[np.ndarray]):
    """Just-identified 2SLS of y on x with instrument z, two-way clustered standard error."""
    zx = z @ x
    b = (z @ y) / zx
    s = z * (y - b * x)
    def meat(gid):
        t = pd.Series(s).groupby(gid).sum().to_numpy()
        G = len(t)
        return (t @ t) * G / (G - 1)
    g1, g2 = groups
    inter = pd.factorize(pd.Series(g1).astype(str) + "_" + pd.Series(g2).astype(str))[0]
    return b, float(np.sqrt(max(meat(g1) + meat(g2) - meat(inter), 0.0)) / abs(zx))


def ps_elasticity(m: pd.DataFrame) -> pd.DataFrame:
    """Pooled daily Pastor-Stambaugh regression with a volatility interaction, by decile.

    re_{d+1} = a + phi r_d + g0 q_d + g1 q_d l + c l + e,   q_d = sign(re_d) dvol_d / med_i,
    l = log(sigma_im / median_i sigma). Dividing signed volume by the stock's full-sample median
    dollar volume (a constant per stock) keeps the order size fixed within a stock. At fixed
    order size -gamma is the price impact per unit of signed volume, so its elasticity to sigma
    is beta = g1 / g0.
    """
    key = m[["permno", "month", "dec", "sig_pk", "sig_mkt", "dvol"]].copy()
    key["l_own"] = np.log(key.sig_pk) - key.groupby("permno").sig_pk.transform(
        lambda s: np.log(s).median())
    key["l_mkt"] = np.log(key.sig_mkt) - np.log(key.sig_mkt.median())
    med_dv = key.groupby("permno").dvol.median().rename("med_dv") / 1e6
    rows = []
    parts = []
    for y in YEARS:
        ps = pd.read_parquet(WORK / f"ps_{y}.parquet")
        ps = ps.merge(key[["permno", "month", "dec", "l_own", "l_mkt"]], on=["permno", "month"])
        ps = ps.merge(med_dv, left_on="permno", right_index=True)
        ps["qn"] = ps.q / ps.med_dv
        parts.append(ps[["permno", "month", "dec", "r", "y", "qn", "l_own", "l_mkt"]])
    ps = pd.concat(parts, ignore_index=True)
    # winsorise the normalised signed volume at 0.1/99.9 within decile (PS-style trimming)
    lo, hi = ps.groupby("dec").qn.transform(lambda s: s.quantile(0.001)), \
        ps.groupby("dec").qn.transform(lambda s: s.quantile(0.999))
    ps["qn"] = ps.qn.clip(lo, hi)
    for dec, g in [("all", ps)] + [(int(k), v) for k, v in ps.groupby("dec")]:
        for src in ("own", "market"):
            l = g[f"l_{'own' if src == 'own' else 'mkt'}"].to_numpy(float)
            q = g.qn.to_numpy(float)
            X = np.column_stack([np.ones(len(g)), g.r.to_numpy(float), q, q * l, l])
            b, se, V = ols_cluster(g.y.to_numpy(float), X, [g.month.to_numpy()])
            g0, g1 = b[2], b[3]
            beta = g1 / g0
            grad = np.array([-g1 / g0 ** 2, 1 / g0])
            se_beta = float(np.sqrt(grad @ V[2:4, 2:4] @ grad))
            rows.append({"decile": dec, "sigma": src, "gamma0": g0, "gamma0_t": g0 / se[2],
                         "beta_ps": beta, "se": se_beta, "n": len(g)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--skip-ps", action="store_true", help="reuse results/crsp_ps_beta.csv")
    a = ap.parse_args()
    build(a.rebuild)
    m = load_panel()
    print("panel", len(m), "stock-months,", m.permno.nunique(), "stocks", flush=True)
    OUT.mkdir(exist_ok=True)
    el = panel_elasticities(m)
    el.to_csv(OUT / "crsp_panel_elasticities.csv", index=False)
    if a.skip_ps:
        ps = pd.read_csv(OUT / "crsp_ps_beta.csv")
        ps["decile"] = ps.decile.astype(str)
    else:
        ps = ps_elasticity(m)
        ps.to_csv(OUT / "crsp_ps_beta.csv", index=False)
    desc = m.groupby("dec").agg(stock_months=("n", "size"), med_mcap_musd=("mcap_l", "median"),
                                med_dvol_musd=("dvol", "median"),
                                med_sig_pk=("sig_pk", "median")).reset_index()
    desc["med_mcap_musd"] /= 1e6; desc["med_dvol_musd"] /= 1e6
    desc.to_csv(OUT / "crsp_deciles.csv", index=False)
    print(summary(el, ps).to_string())


def summary(el: pd.DataFrame, ps: pd.DataFrame) -> pd.DataFrame:
    """beta by decile and source: volume (delta 1/2 and 1), Amihud, Pastor-Stambaugh."""
    t = el.pivot_table(index=["sigma", "decile"], columns="dep", values="slope")
    s = el.pivot_table(index=["sigma", "decile"], columns="dep", values="se")
    out = pd.DataFrame({"e": t.lto, "e_se": s.lto,
                        "beta_vol_d05": 1 - 0.5 * t.lto, "beta_vol_d1": 1 - t.lto,
                        "beta_amihud_usd": t.lamh, "amihud_usd_se": s.lamh,
                        "beta_amihud_sh": t.lamh_sh, "amihud_sh_se": s.lamh_sh})
    p = ps.assign(decile=ps.decile.astype(str)).set_index(["sigma", "decile"])
    out.index = out.index.set_levels(out.index.levels[1].astype(str), level=1)
    out["beta_ps"] = p.beta_ps; out["ps_se"] = p.se
    return out.round(3)


if __name__ == "__main__":
    main()
