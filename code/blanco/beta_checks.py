"""Robustness of the estimates of beta (crsp_beta_panel.py, regime_beta.py).

  1. monthly panel with errors clustered by stock and YEAR, OLS next to 2SLS, and without the
     crisis years 2008-09 and 2020;
  2. elasticity of |r| to range volatility: why the Amihud slope is the turnover slope plus a constant;
  3. the daily-regime estimates without 2008-09, without 2020 and without both.

Run from the root of noax-research:  python -m academic.papers.regime_execution.beta_checks
or from code/ in regime-aware-execution:  python -m blanco.beta_checks
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .crsp_beta_panel import OUT, demean, iv_cluster, load_panel, ols_cluster
from .regime_beta import GROUPS, build, estimate, year_deciles

DROPS = {"full": [], "no 2008-09": [2008, 2009], "no 2020": [2020], "no 2008-09, 2020": [2008, 2009, 2020]}


def monthly():
    m = load_panel(); rows = []
    m["lsig"] = np.log(m.sig_pk); m["lmkt"] = np.log(m.sig_mkt); m["lto"] = np.log(m.turnover)
    m["lamh_sh"] = np.log(m.amihud) + np.log(m.dvol) - m.lto
    m["labs"] = m.lamh_sh + m.lto                       # Amihud (fixed shares) times turnover
    for dec, g0 in [("all", m)] + [(int(k), v) for k, v in m.groupby("dec")]:
        for nm, yrs in DROPS.items():
            if nm != "full" and dec not in ("all", 1, 5, 10):
                continue
            g = g0[~g0.year.isin(yrs)]
            W = demean(g, ["lto", "lamh_sh", "labs", "lsig", "lmkt"], ["permno", "year"])
            r = {"decile": dec, "sample": nm, "n": len(g)}
            for cl, c in (("month", g.month.to_numpy()), ("year", g.year.to_numpy())):
                b, se = iv_cluster(W.lto.to_numpy(), W.lsig.to_numpy(), W.lmkt.to_numpy(), [g.permno.to_numpy(), c])
                r["beta_iv"] = 1 - b / 2; r[f"se_{cl}"] = se / 2
            b, se, _ = ols_cluster(W.lto.to_numpy(), W[["lsig"]].to_numpy(), [g.permno.to_numpy(), g.month.to_numpy()])
            r["beta_ols"] = 1 - b[0] / 2; r["se_ols"] = se[0] / 2
            r["abs_ret_slope"] = iv_cluster(W.labs.to_numpy(), W.lsig.to_numpy(), W.lmkt.to_numpy(),
                                            [g.permno.to_numpy(), g.month.to_numpy()])[0]
            rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(OUT / "beta_checks_monthly.csv", index=False)
    print(t.round(3).to_string(index=False), flush=True)


def regimes_():
    c = build().merge(year_deciles(), on=["permno", "year"], how="inner"); rows = []
    ok = c[(c.n >= 5) & (c.z == 3)]
    print("crisis cells by year", ok.groupby("year").size().to_dict())
    for g, decs in GROUPS.items():
        for nm, yrs in DROPS.items():
            r = estimate(c[c.dec.isin(decs) & ~c.year.isin(yrs)])
            for k in ("vol", "amihud"):
                rows.append({"group": g, "sample": nm, "measure": k, "pooled": r[f"pooled_{k}"],
                             "se": r[f"pooled_{k}_se"], **dict(zip(("CN", "NS", "SC", "CC"), r[f"beta_{k}"])),
                             "SC_se": r[f"beta_{k}_se"][2], "wald": r[f"wald_{k}"]})
    t = pd.DataFrame(rows); t.to_csv(OUT / "beta_checks_regimes.csv", index=False)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    monthly(); regimes_()
