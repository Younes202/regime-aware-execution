"""Non-linear impact (cost proportional to n^p) in the cross-section, in baskets, and for other p.

Extends nonlinear_impact.py (index only, p = 3/2) to the markets of value_map.py (one stock per
NYSE size decile) and basket_map.py (baskets of N stocks within a decile), with the same DP and
the same calibration: eta_p = eta n_ref^(2-p), so a TWAP of the reference order costs what it costs
in the linear model, and the paper's risk aversion. Two order sizes: the reference order (X = 1,
half a day's volume of each stock) and X = 0.1 (5% of a day's volume). For the index it adds
p = 1.6 and 1.75, between the square-root law and the paper's linear impact.

Outputs, all aggregate:
  results/nonlinear_deciles.csv     one stock per decile, beta of the decile (volume), p = 2 and 3/2
  results/nonlinear_baskets.csv     deciles 1, 5 and 10, N = 1, 20, 100: value and break-even beta
                                    for a policy designed at 0.7
  results/nonlinear_powers.csv      index, p = 2, 1.75, 1.6, 1.5: value at 0.7 and 1, break-even

Run from the root of noax-research:  python -m academic.papers.regime_execution.nonlinear_cross
or from code/ in regime-aware-execution:  python -m blanco.nonlinear_cross
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .basket_map import build_baskets, regime_moments
from .nonlinear_impact import SIG_D, Grid, compare, saving
from .value_map import (K, M, P, PI, REF_PART, S0, SPD, SPY, build, decile_map, lam_for,
                        make_market, stock_profiles)
from rae.execution import Market  # noqa: E402  (path set by value_map)

OUT = Path(__file__).resolve().parent / "results"
BETA_HAT = 0.7
SIZES_X = (1.0, 0.1)
POWERS = (2.0, 1.75, 1.6, 1.5)


def breakeven(mk, beta_hat: float, p: float, g: Grid, w: np.ndarray, hi: float = 3.0) -> float:
    """True beta at which RAC designed at beta_hat stops beating AC designed at beta_hat."""
    md = mk(beta_hat)

    def diff(b):
        mt = mk(b)
        Jr, Ja = compare(mt, md, lam_for(mt), p, g)
        return w @ Jr - w @ Ja
    if diff(hi) < 0:
        return np.inf
    return brentq(diff, beta_hat + 0.02, hi, xtol=5e-3)


def basket_maker(sig_b: np.ndarray, ell: np.ndarray):
    """Market of basket_map.basket_value: risk from the basket, impact from each stock."""
    sbar = np.sqrt(np.sum(PI * sig_b ** 2))
    s = S0 * sig_b / np.sqrt(SPD)
    eta0 = sbar * np.sqrt(REF_PART) * S0 * M

    def mk(b):
        e = np.exp(b * ell).mean(0)
        return Market(s=s, eta=eta0 * e / np.sum(PI * e), P=P)
    return mk


def deciles(grids: dict) -> pd.DataFrame:
    vm = pd.read_csv(OUT / "value_map.csv")
    bt = vm[(vm.measure == "range") & (vm.beta_source == "beta_vol")].copy()
    bt["decile"] = bt.decile.astype(int)
    vols = pd.read_csv(OUT / "value_map_vols.csv")
    vols = vols[vols.measure == "range"].assign(decile=lambda t: t.decile.astype(int))
    rows = []
    for _, v in vols.iterrows():
        d = int(v.decile)
        ell = np.array([v.ell_calm, v.ell_normal, v.ell_stressed, v.ell_crisis])
        sig_d = v.sig_bar_daily * np.exp(ell)
        b = float(bt.loc[bt.decile == d, "beta"].iloc[0])
        mt, _ = make_market(sig_d, b, P)
        lam = lam_for(mt)
        for p in (2.0, 1.5):
            for X in SIZES_X:
                if p == 2.0 and X != 1.0:
                    continue                                   # scale-free at p = 2
                Jr, Ja = compare(mt, mt, lam, p, grids[X])
                rows.append({"decile": d, "beta": b, "p": p, "X": X, **saving(Jr, Ja)})
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def baskets(grids: dict) -> pd.DataFrame:
    dec = decile_map()
    mom = regime_moments(build_baskets(dec))
    prof = stock_profiles(build()[lambda t: t.permno != SPY], "range").join(dec, how="inner")
    vm = pd.read_csv(OUT / "value_map.csv")
    bt = vm[(vm.measure == "range") & (vm.beta_source == "beta_vol")].copy()
    bt["decile"] = bt.decile.astype(int)
    rows = []
    for d in (1, 5, 10):
        md = mom[mom.dec == d].set_index("z").reindex(range(K))
        ell = prof.loc[prof.dec == d, [f"ell_{z}" for z in range(K)]].to_numpy()
        b_dec = float(bt.loc[bt.decile == d, "beta"].iloc[0])
        for N in (1, 20, 100):
            var = md.avgvar.to_numpy() / N + (1 - 1 / N) * md.avgcov.to_numpy()
            mk = basket_maker(np.sqrt(var), ell)
            for p in (2.0, 1.5):
                for X in SIZES_X:
                    if p == 2.0 and X != 1.0:
                        continue
                    g = grids[X]
                    mt = mk(b_dec)
                    Jr, Ja = compare(mt, mt, lam_for(mt), p, g)
                    row = {"decile": d, "N": N, "beta": b_dec, "p": p, "X": X, **saving(Jr, Ja),
                           "breakeven_all": breakeven(mk, BETA_HAT, p, g, PI),
                           "breakeven_crisis": breakeven(mk, BETA_HAT, p, g, np.eye(K)[3])}
                    rows.append(row)
                    print(row, flush=True)
    return pd.DataFrame(rows)


def powers(grids: dict) -> pd.DataFrame:
    def mk(b):
        return make_market(SIG_D, b, P)[0]
    rows = []
    for p in POWERS:
        for X in SIZES_X:
            if p == 2.0 and X != 1.0:
                continue
            g = grids[X]
            row = {"p": p, "X": X}
            for b in (0.7, 1.0):
                mt = mk(b)
                Jr, Ja = compare(mt, mt, lam_for(mt), p, g)
                row.update({f"{k}_b{b}": v for k, v in saving(Jr, Ja).items()})
            row["breakeven_all"] = breakeven(mk, BETA_HAT, p, g, PI)
            row["breakeven_crisis"] = breakeven(mk, BETA_HAT, p, g, np.eye(K)[3])
            rows.append(row)
            print(row, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    grids = {X: Grid(X) for X in SIZES_X}
    pw = powers(grids); pw.to_csv(OUT / "nonlinear_powers.csv", index=False)
    dc = deciles(grids); dc.to_csv(OUT / "nonlinear_deciles.csv", index=False)
    bk = baskets(grids); bk.to_csv(OUT / "nonlinear_baskets.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(pw.round(3).to_string(index=False), "\n")
    print(dc.pivot_table(index="decile", columns=["p", "X"],
                         values=["save_all_pct", "save_crisis_pct"]).round(2).to_string(), "\n")
    print(bk.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
