"""Value of regime information when the order is a basket of N stocks.

Paper: "Impact Elasticity and the Value of Regime Information in Optimal Execution"
(Blanco and Sghyer). For a single asset, urgency is kappa^2 = lam sigma^2 / eta with
eta proportional to sigma^beta, so urgency dispersion is (sigma ratio)^((2 - beta)/2) and vanishes
at beta = 2. A basket separates the two volatilities:

  * risk depends on the BASKET's volatility, mostly systematic, which moves a lot across regimes;
  * impact is the sum of each stock's impact, which follows each STOCK's own volatility, which
    moves much less (idiosyncratic volatility does not follow market regimes).

The basket is sold as one unit with a common schedule (a program trade). With equal dollar
weights and linear impact, eta_b(z) is proportional to the cross-stock mean of eta_i(z) =
eta_i0 (sigma_i(z) / sigma_bar_i)^beta, and the basket's daily variance in regime z with N stocks is

    sigma_N(z)^2 = avgvar(z) / N + (1 - 1/N) avgcov(z),

where avgvar(z) is the mean variance of a stock and avgcov(z) the mean pairwise covariance in the
decile, both measured day by day from CRSP: on day t, with n_t stocks, cross-sectional mean of
squared returns m2_t and equal-weighted basket return b_t, cov_t = (b_t^2 - m2_t / n_t) /
(1 - 1/n_t). No random baskets are drawn.

Urgency dispersion of a basket is then sigma_N ratio / (stock sigma ratio)^(beta/2), which does not
vanish at beta = 2, so for a diversified basket regime information keeps a value at beta = 2.

Inputs reused from value_map.py: regime labels, modal deciles, the per-stock range-volatility
profiles (for eta), the decile betas, and the exact recursion.

Run from the root of noax-research:  python -m academic.papers.regime_execution.basket_map [--rebuild]
or from code/ in regime-aware-execution:  python -m blanco.basket_map [--rebuild]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .crsp_beta_panel import MIN_PRICE, RAW, WORK, YEARS
from .value_map import (I4, K, M, NAMES, OUT, P, PI, REF_PART,
                                                        S0, SPD, SPY, betas, build, decile_map,
                                                        expected_J, lam_for, policies, regimes,
                                                        stock_profiles)
from rae.execution import Market  # noqa: E402  (path set by value_map)

SIZES = [1, 5, 20, 100, 500]
BETA_HAT = 0.7                       # design beta a desk would take from index data


# ----------------------------------------------------------------------------- data
def build_baskets(dec: pd.Series, rebuild: bool = False) -> pd.DataFrame:
    """Day-by-decile: equal-weighted basket return, mean squared return, number of stocks."""
    f = WORK / "decile_baskets.parquet"
    if f.exists() and not rebuild:
        return pd.read_parquet(f)
    z = regimes()
    parts = []
    for y in YEARS:
        d = pd.read_parquet(RAW / "crsp_daily" / f"dsf_{y}.parquet",
                            columns=["permno", "date", "ret", "prc", "vol", "shrcd", "exchcd"])
        d = d[d.shrcd.isin([10, 11]) & d.exchcd.isin([1, 2, 3])]
        d = d[(d.prc.abs() >= MIN_PRICE) & (d.vol > 0) & d.ret.notna()]
        d = d.join(dec, on="permno", how="inner").assign(r2=lambda t: t.ret ** 2)
        g = d.groupby(["dec", "date"])
        parts.append(pd.DataFrame({"b": g.ret.mean(), "m2": g.r2.mean(), "n": g.ret.count()})
                     .reset_index())
        print(y, len(d), flush=True)
    b = pd.concat(parts, ignore_index=True).join(z, on="date", how="inner")
    b.to_parquet(f)
    return b


def regime_moments(b: pd.DataFrame) -> pd.DataFrame:
    """Per decile and regime: mean stock variance and mean pairwise covariance."""
    b = b[b.n >= 20].copy()
    b["cov"] = (b.b ** 2 - b.m2 / b.n) / (1 - 1 / b.n)
    return b.groupby(["dec", "z"]).agg(avgvar=("m2", "mean"), avgcov=("cov", "mean"),
                                       days=("b", "size"), stocks=("n", "mean")).reset_index()


# ----------------------------------------------------------------------------- value
def basket_value(sig_b: np.ndarray, eta_rel: np.ndarray, PP: np.ndarray = P) -> dict:
    """Saving of RAC over AC on J (both correctly specified) for a basket with daily volatility
    sig_b(z) and impact profile eta_rel(z). Levels do not matter for the percentage saving."""
    sbar = np.sqrt(np.sum(PI * sig_b ** 2))
    s = S0 * sig_b / np.sqrt(SPD)
    eta = sbar * np.sqrt(REF_PART) * S0 * M * eta_rel / np.sum(PI * eta_rel)
    mt = Market(s=s, eta=eta, P=PP)
    lam = lam_for(mt)
    f_rac, f_ac = policies(mt, lam)
    Jr, Ja = expected_J(mt, f_rac, lam), expected_J(mt, f_ac, lam)
    kappa = np.sqrt(s ** 2 / eta)
    return {"save_all_pct": 100 * (PI @ Ja - PI @ Jr) / (PI @ Ja),
            "save_crisis_pct": 100 * (Ja[3] - Jr[3]) / Ja[3],
            "kappa_crisis_calm": kappa[3] / kappa[0]}


def basket_breakeven(sig_b: np.ndarray, ell: np.ndarray, beta_hat: float,
                     start: int | None = None) -> float:
    """True beta beyond which RAC designed at beta_hat does worse than AC designed at beta_hat,
    exact recursion with the estimated switching matrix. Risk aversion is set in the true market."""
    from scipy.optimize import brentq
    sbar = np.sqrt(np.sum(PI * sig_b ** 2))
    s = S0 * sig_b / np.sqrt(SPD)
    eta0 = sbar * np.sqrt(REF_PART) * S0 * M

    def mk(b):
        e = np.exp(b * ell).mean(0)
        return Market(s=s, eta=eta0 * e / np.sum(PI * e), P=P)

    w = PI if start is None else I4[start]

    def diff(b):
        mt = mk(b); lam = lam_for(mt)
        f_rac, f_ac = policies(mk(beta_hat), lam)
        return w @ expected_J(mt, f_rac, lam) - w @ expected_J(mt, f_ac, lam)

    hi = 8.0
    return brentq(diff, beta_hat + 1e-3, hi) if diff(hi) > 0 else np.inf


def main(rebuild: bool = False) -> None:
    dec = decile_map()
    mom = regime_moments(build_baskets(dec, rebuild))
    prof = stock_profiles(build()[lambda t: t.permno != SPY], "range").join(dec, how="inner")
    bt = betas()
    rows, mrows, brows = [], [], []
    for d in range(1, 11):
        md = mom[mom.dec == d].set_index("z").reindex(range(K))
        ell = prof.loc[prof.dec == d, [f"ell_{z}" for z in range(K)]].to_numpy()
        for bname, b in (("decile beta (volume)", bt.loc[d, "beta_vol"]), ("beta=1", 1.0),
                         ("beta=2", 2.0)):
            eta_rel = np.exp(b * ell).mean(0)                     # cross-stock mean profile
            for N in SIZES + ["decile"]:
                n = md.stocks.to_numpy() if N == "decile" else float(N)
                var = md.avgvar.to_numpy() / n + (1 - 1 / n) * md.avgcov.to_numpy()
                sig_b = np.sqrt(var)
                v = basket_value(sig_b, eta_rel)
                rows.append({"decile": d, "beta_source": bname, "beta": b,
                             "N": N if N != "decile" else "decile EW",
                             "basket_vol_crisis_calm": sig_b[3] / sig_b[0], **v})
        for N in (1, 20, 100, "decile"):
            n = md.stocks.to_numpy() if N == "decile" else float(N)
            sig_b = np.sqrt(md.avgvar.to_numpy() / n + (1 - 1 / n) * md.avgcov.to_numpy())
            brows.append({"decile": d, "N": N if N != "decile" else "decile EW",
                          "breakeven_all": basket_breakeven(sig_b, ell, BETA_HAT),
                          "breakeven_crisis": basket_breakeven(sig_b, ell, BETA_HAT, 3)})
        sv = np.sqrt(md.avgvar.to_numpy()); sc = np.sqrt(np.maximum(md.avgcov.to_numpy(), 0))
        mrows.append({"decile": d, "stocks_per_day": md.stocks.mean(),
                      **{f"stock_vol_{NAMES[z]}": sv[z] for z in range(K)},
                      **{f"corr_{NAMES[z]}": md.avgcov.iloc[z] / md.avgvar.iloc[z] for z in range(K)},
                      "stock_vol_crisis_calm": sv[3] / sv[0],
                      "systematic_vol_crisis_calm": sc[3] / sc[0]})
    res = pd.DataFrame(rows); mm = pd.DataFrame(mrows); be = pd.DataFrame(brows)
    res.to_csv(OUT / "basket_map.csv", index=False)
    be.to_csv(OUT / "basket_breakeven.csv", index=False)
    mm.to_csv(OUT / "basket_moments.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(mm.round(3).to_string(index=False), "\n")
    for bname in res.beta_source.unique():
        t = res[res.beta_source == bname]
        print(bname)
        for col in ("save_crisis_pct", "save_all_pct", "kappa_crisis_calm"):
            print(col); print(t.pivot(index="decile", columns="N", values=col)
                              [[*SIZES, "decile EW"]].round(2).to_string())
        print()
    print("break-even true beta, design beta_hat =", BETA_HAT)
    print(be.pivot(index="decile", columns="N", values="breakeven_all").round(2).to_string())
    print(be.pivot(index="decile", columns="N", values="breakeven_crisis").round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    main(ap.parse_args().rebuild)
