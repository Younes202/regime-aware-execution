"""Value of regime information across the size distribution of US stocks.

Paper: "When Is Regime Information Worth Anything in Optimal Execution?" (Blanco and Sghyer).
Proposition 2 of the paper says the value of regime information depends on two things: the
elasticity beta of impact to volatility and the cost-weighted dispersion of log volatility across
regimes. The paper measures both for SPY only. This script measures both for each NYSE size
decile of US common stocks and turns them into a value, exactly, with the paper's own recursion:

  1. Regime volatility by decile. Each CRSP stock-day 2005-2024 is labelled with the market
     regime of the paper (most likely FILTERED regime of the SPY four-state HMM, from the
     regimes estimated on CRSP SPY by regimes_crsp.py, results/regime_probs.csv). For each stock with enough days in every regime,
     sigma_i(z) is the root mean square of its daily Parkinson (1980) range volatility in regime
     z, and ell_i(z) = log(sigma_i(z) / sigma_bar_i), with sigma_bar_i the RMS across regimes
     under the stationary distribution. The decile profile is the median ell_i(z) across its
     stocks, so the dispersion is measured within stocks and changes in the composition of a
     decile across regimes do not enter it. Close-to-close returns give a robustness check.
  2. beta by decile from crsp_beta_panel.py (2SLS, market volatility as instrument): turnover
     elasticity with delta = 1/2 (beta = 1 - e/2) and the Amihud ratio for an order fixed in
     shares.
  3. Value. Each decile is a market of the paper with its own sigma(z), the SPY transition
     matrix, eta = eta0 (sigma / sigma_bar)^beta, eta0 set by the square-root law at the
     paper's reference order (half a day's volume over five days) and risk aversion set so that
     kappa * M = 2 in the decile's average market, the paper's convention. The expected criterion
     J of each policy is computed exactly by backward recursion (observed regime, no simulation).

Costs in bp are reported for orders of 1% and 5% of daily volume. Under the square-root law the
impact level at another order size q scales with sqrt(q), and with risk aversion recalibrated the
whole criterion scales the same way, so the percentage saving does not depend on q. The paper's
own convention (impact level fixed at the reference order, costs linear in q) is also reported.

Data: CRSP daily (CUNEF licence) (see _paths.py). Stock-level intermediates go to
the work folder of _paths.py and are never committed; only decile aggregates go to results/.

Run from the root of noax-research:  python -m academic.papers.regime_execution.value_map [--rebuild]
or from code/ in regime-aware-execution:  python -m blanco.value_map [--rebuild]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .crsp_beta_panel import (MIN_PRICE, RAW, WORK, YEARS,
                                                              LN2x4, load_panel)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
from ._paths import RAE as SIB  # noqa: E402  (Younes's repository, see _paths.py)
sys.path.insert(0, str(SIB / "code"))
from rae.execution import Market, Program, _stationary, collapse, sell_fractions  # noqa: E402

SPY = 84398
MIN_DAYS_REGIME = 10                 # days a stock needs in EVERY regime to enter the profile
R = json.loads((OUT / "regime_params.json").read_text())   # CRSP regimes, from regimes_crsp.py
P = np.array(R["transmat"]); PI = _stationary(P); K = len(PI)
I4 = np.eye(K)
DAYS, SPD = 5, 13; M = DAYS * SPD
S0 = 100.0
REF_PART = 0.10                      # reference order: half a day's volume over five days
BETA_HAT_INDEX = 0.7                 # design value a desk would take from index data
NAMES = ["calm", "normal", "stressed", "crisis"]


# ----------------------------------------------------------------------------- data
def regimes() -> pd.Series:
    pr = pd.read_csv(OUT / "regime_probs.csv", index_col=0, parse_dates=True)
    return pd.Series(pr.to_numpy().argmax(1), index=pr.index, name="z")


def build(rebuild: bool = False) -> pd.DataFrame:
    """Sums of squared daily range and close-to-close volatility by stock and regime."""
    f = WORK / "regime_vol_sums.parquet"
    if f.exists() and not rebuild:
        return pd.read_parquet(f)
    z = regimes()
    parts = []
    for y in YEARS:
        d = pd.read_parquet(RAW / "crsp_daily" / f"dsf_{y}.parquet",
                            columns=["permno", "date", "ret", "prc", "vol", "shrcd", "exchcd"])
        d = d[(d.shrcd.isin([10, 11]) & d.exchcd.isin([1, 2, 3])) | (d.permno == SPY)]
        hl = pd.read_parquet(RAW / "crsp_daily_highlow" / f"hl_{y}.parquet",
                             columns=["permno", "date", "askhi", "bidlo"])
        d = d.merge(hl, on=["permno", "date"], how="left")
        d["prc"] = d.prc.abs()
        trade = (d.prc >= MIN_PRICE) & (d.vol > 0)
        ok = trade & (d.askhi > 0) & (d.bidlo > 0) & (d.askhi >= d.bidlo)
        d["pk2"] = np.where(ok, np.log(d.askhi / d.bidlo) ** 2 / LN2x4, np.nan)
        d["r2"] = np.where(trade & d.ret.notna(), d.ret ** 2, np.nan)
        d = d.join(z, on="date", how="inner")
        g = d.groupby(["permno", "z"])
        parts.append(pd.DataFrame({"pk2": g.pk2.sum(), "n_pk": g.pk2.count(),
                                   "r2": g.r2.sum(), "n_r": g.r2.count()}).reset_index())
        print(y, len(d), flush=True)
    s = pd.concat(parts).groupby(["permno", "z"]).sum().reset_index()
    WORK.mkdir(parents=True, exist_ok=True)
    s.to_parquet(f)
    return s


def stock_profiles(s: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Per stock: sigma_i(z), sigma_bar_i and ell_i(z), for stocks with days in every regime."""
    tot, n = ("pk2", "n_pk") if kind == "range" else ("r2", "n_r")
    v = s[s[n] > 0].assign(var=lambda t: t[tot] / t[n])
    sig = np.sqrt(v.pivot(index="permno", columns="z", values="var"))
    cnt = v.pivot(index="permno", columns="z", values=n)
    keep = (cnt.reindex(columns=range(K)).fillna(0) >= MIN_DAYS_REGIME).all(1) & (sig > 0).all(1)
    sig = sig[keep].reindex(columns=range(K))
    sbar = np.sqrt((sig ** 2 * PI).sum(1))
    ell = np.log(sig.div(sbar, axis=0))
    out = ell.add_prefix("ell_")
    out["sig_bar"] = sbar
    return out


def decile_map() -> pd.Series:
    """Modal NYSE size decile of each stock over 2005-2024 (crsp_beta_panel conventions)."""
    m = load_panel()
    return m.groupby("permno").dec.agg(lambda x: x.mode().iloc[0]).rename("dec")


def betas() -> pd.DataFrame:
    e = pd.read_csv(OUT / "crsp_panel_elasticities.csv")
    e = e[e.sigma == "market_iv"]
    e = e[e.decile != "all"].assign(decile=lambda t: t.decile.astype(int))
    w = e.pivot(index="decile", columns="dep", values="slope")
    se = e.pivot(index="decile", columns="dep", values="se")
    return pd.DataFrame({"beta_vol": 1 - w.lto / 2, "beta_vol_se": se.lto / 2,
                         "beta_amihud": w.lamh_sh, "beta_amihud_se": se.lamh_sh})


# ----------------------------------------------------------------------------- model
def make_market(sig_d: np.ndarray, beta: float, PP: np.ndarray) -> tuple[Market, float]:
    """Market of the paper for daily regime volatilities sig_d, plus its risk aversion."""
    sbar = np.sqrt(np.sum(PI * sig_d ** 2))
    s = S0 * sig_d / np.sqrt(SPD)
    eta0 = sbar * np.sqrt(REF_PART) * S0 * M
    return Market(s=s, eta=eta0 * (sig_d / sbar) ** beta, P=PP), sbar


def lam_for(mt: Market) -> float:
    """Risk aversion with kappa * M = 2 in the average market (discrete urgency)."""
    return 2 * (np.cosh(2 / M) - 1) * np.sum(PI * mt.eta) / np.sum(PI * mt.s ** 2)


def expected_J(mt: Market, f: np.ndarray, lam: float) -> np.ndarray:
    """Exact E[J | Z_0 = z] of the policy n_k = f[k, Z_k] x_k in market mt."""
    B = mt.eta.copy()
    for k in range(M - 2, -1, -1):
        Pi = mt.P if (k + 1) % SPD == 0 else np.eye(mt.K)
        fk = f[k]
        B = mt.eta * fk ** 2 + lam * mt.s ** 2 * (1 - fk) ** 2 + (1 - fk) ** 2 * (Pi @ B)
    return B


def policies(des: Market, lam: float) -> tuple[np.ndarray, np.ndarray]:
    prog = Program(X=1.0, S0=S0, days=DAYS, spd=SPD, lam=lam)
    f_rac = sell_fractions(des, prog)
    f_ac = np.repeat(sell_fractions(collapse(des, PI), prog), K, axis=1)
    return f_rac, f_ac


def value(sig_d: np.ndarray, beta: float, beta_hat: float | None = None,
          PP: np.ndarray = P) -> dict:
    """Saving of the regime-aware policy over AC on J, both designed at beta_hat (default: the
    true beta), in a market with true beta. Risk aversion is a preference, set in the true market."""
    mt, sbar = make_market(sig_d, beta, PP)
    lam = lam_for(mt)
    des = mt if beta_hat is None else make_market(sig_d, beta_hat, PP)[0]
    f_rac, f_ac = policies(des, lam)
    Jr, Ja = expected_J(mt, f_rac, lam), expected_J(mt, f_ac, lam)
    to_bp = 1e4 / S0
    out = {}
    for nm, w in (("all", PI), ("crisis", I4[3])):
        jr, ja = w @ Jr, w @ Ja
        out[f"save_{nm}_pct"] = 100 * (ja - jr) / ja
        out[f"save_{nm}_bp_ref"] = (ja - jr) * to_bp           # reference order, 0.5 ADV
        out[f"J_ac_{nm}_bp_ref"] = ja * to_bp
    out["sig_bar_daily"] = sbar
    return out


def scale_bp(bp_ref: float, q: float, law: str) -> float:
    """Cost at an order of q x daily volume from the reference order (0.5 x daily volume)."""
    return bp_ref * (np.sqrt(q / 0.5) if law == "sqrt" else q / 0.5)


# ----------------------------------------------------------------------------- main
def main(rebuild: bool = False) -> None:
    s = build(rebuild)
    dec = decile_map()
    bt = betas()
    rows, vol_rows = [], []
    for kind in ("range", "close"):
        prof = stock_profiles(s[s.permno != SPY], kind).join(dec, how="inner")
        spy = stock_profiles(s[s.permno == SPY], kind)
        # CRSP's daily high/low for SPY is wrong in 2006 (range volatility 3.1% a day against 0.6%
        # close to close), so SPY is measured close to close only.
        groups = [(d, g) for d, g in prof.groupby("dec")] + \
            ([("SPY (CRSP)", spy)] if kind == "close" else [])
        for d, g in groups:
            ell = np.array([g[f"ell_{z}"].median() for z in range(K)])
            sbar = g.sig_bar.median()
            vol_rows.append({"measure": kind, "decile": d, "stocks": len(g), "sig_bar_daily": sbar,
                             **{f"ell_{NAMES[z]}": ell[z] for z in range(K)},
                             "crisis_to_calm": np.exp(ell[3] - ell[0])})
            sig_d = sbar * np.exp(ell)
            if d == "SPY (CRSP)":
                specs = [("beta=0.7", 0.7), ("beta=1", 1.0)]
            else:
                specs = [("beta_vol", bt.loc[d, "beta_vol"]), ("beta_amihud", bt.loc[d, "beta_amihud"])]
            for bname, b in specs:
                row = {"measure": kind, "decile": d, "beta_source": bname, "beta": b,
                       "kappa_ratio": np.exp((2 - b) / 2 * (ell[3] - ell[0]))}
                v = value(sig_d, b)
                row.update({k: v[k] for k in ("save_all_pct", "save_crisis_pct", "sig_bar_daily")})
                vp = value(sig_d, b, PP=I4)
                row["save_all_pct_persistent"] = vp["save_all_pct"]
                row["save_crisis_pct_persistent"] = vp["save_crisis_pct"]
                for q in (0.01, 0.05):
                    for law in ("sqrt", "linear"):
                        for nm in ("all", "crisis"):
                            row[f"save_{nm}_bp_{int(q*100)}pct_{law}"] = \
                                scale_bp(v[f"save_{nm}_bp_ref"], q, law)
                vi = value(sig_d, b, beta_hat=BETA_HAT_INDEX)
                row["index_design_save_all_pct"] = vi["save_all_pct"]
                row["index_design_save_crisis_pct"] = vi["save_crisis_pct"]
                rows.append(row)
    # the paper's own SPY calibration (HMM volatilities), as the anchor
    sig_hmm = np.array(R["daily_vol"])
    for b in (0.7, 1.0):
        v = value(sig_hmm, b)
        row = {"measure": "hmm", "decile": "SPY (paper)", "beta_source": f"beta={b}", "beta": b,
               "kappa_ratio": (sig_hmm[3] / sig_hmm[0]) ** ((2 - b) / 2),
               "save_all_pct": v["save_all_pct"], "save_crisis_pct": v["save_crisis_pct"],
               "sig_bar_daily": v["sig_bar_daily"]}
        for q in (0.01, 0.05):
            for law in ("sqrt", "linear"):
                for nm in ("all", "crisis"):
                    row[f"save_{nm}_bp_{int(q*100)}pct_{law}"] = scale_bp(v[f"save_{nm}_bp_ref"], q, law)
        rows.append(row)
    vols = pd.DataFrame(vol_rows); vals = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    vols.to_csv(OUT / "value_map_vols.csv", index=False)
    vals.to_csv(OUT / "value_map.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(vols.round(3).to_string(index=False), "\n")
    cols = ["measure", "decile", "beta_source", "beta", "kappa_ratio", "save_all_pct",
            "save_crisis_pct", "save_crisis_pct_persistent", "save_crisis_bp_1pct_sqrt",
            "save_crisis_bp_5pct_sqrt", "save_crisis_bp_5pct_linear",
            "index_design_save_all_pct", "index_design_save_crisis_pct"]
    print(vals[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    main(ap.parse_args().rebuild)
