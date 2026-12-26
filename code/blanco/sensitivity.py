"""Sensitivity of the value of regime information to the conventions of the paper.

Everything is computed with the paper's recursion and calibration (value_map.py, basket_map.py):

  urgency   value and break-even by average urgency kappa M, and by program length with impact and
            risk aversion held at the values of the five-day program; same with overnight risk
  baskets   the basket result under three conventions for risk aversion, and with cross-impact
  filter    savings by decile and basket with the FILTERED regime and with an EWMA forecast, and the
            split of the criterion J into impact cost and price-risk penalty (Monte Carlo)
  mapping   beta and value under other readings of the volume elasticity e

Run from the root of noax-research:
  python -m academic.papers.regime_execution.sensitivity [urgency|baskets|filter|mapping]
or from code/ in regime-aware-execution:  python -m blanco.sensitivity [...]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .basket_map import build_baskets, regime_moments
from .value_map import (I4, K, OUT, P, PI, REF_PART, R, S0, SPD, SPY, betas, build, decile_map,
                        stock_profiles)

SIG = np.array(R["daily_vol"])
M5 = 5 * SPD
BH = 0.7


# ------------------------------------------------------------------ generic model (any length)
def risk_steps(sig_d, days, w_on=0.0):
    """(M, K) variance of the price between step k and k+1; w_on = share of it overnight."""
    M = days * SPD
    v = np.repeat((S0 * np.asarray(sig_d))[None] ** 2 * (1 - w_on) / SPD, M, axis=0)
    v[SPD - 1::SPD] += (S0 * np.asarray(sig_d)) ** 2 * w_on
    return v


def eta_of(sig_d, beta):
    """Impact coefficient per unit of the order: level of the five-day reference program."""
    sb = np.sqrt(PI @ np.asarray(sig_d) ** 2)
    return sb * np.sqrt(REF_PART) * S0 * M5 * (np.asarray(sig_d) / sb) ** beta


def lam_of(sig_d, eta, kM=2.0):
    return 2 * (np.cosh(kM / M5) - 1) * (PI @ eta) / (PI @ (S0 * np.asarray(sig_d)) ** 2 / SPD)


def kM_of(sig_d, eta, lam):
    return M5 * np.arccosh(1 + lam * (PI @ (S0 * np.asarray(sig_d)) ** 2 / SPD) / (2 * (PI @ eta)))


def solve(v, eta, lam, PP):
    """Optimal fractions (M, K) for a K-regime market, or (M, 1) when eta has one element."""
    M, k_ = v.shape
    A = eta.copy(); f = np.ones((M, k_))
    for k in range(M - 2, -1, -1):
        c = lam * v[k] + (PP @ A if (k + 1) % SPD == 0 and k_ > 1 else A)
        f[k] = c / (eta + c); A = eta * f[k]
    return f


def cost(v, eta, lam, f, split=False):
    """Exact E[J | Z_0] (K,), or its impact and risk parts."""
    M = len(v); B1 = eta.copy(); B2 = np.zeros(K)
    for k in range(M - 2, -1, -1):
        Pi = P if (k + 1) % SPD == 0 else I4
        g = 1 - f[k]
        B1, B2 = eta * f[k] ** 2 + g ** 2 * (Pi @ B1), lam * v[k] * g ** 2 + g ** 2 * (Pi @ B2)
    return (B1, B2) if split else B1 + B2


def pair(v_des, e_des, lam):
    """Regime-aware and regime-blind fractions designed in the market (v_des, e_des)."""
    fr = solve(v_des, e_des, lam, P)
    fa = solve((v_des @ PI)[:, None], np.array([PI @ e_des]), lam, None)
    return fr, np.repeat(fa, K, axis=1)


def save(v, eta, lam, fr, fa):
    r, a = cost(v, eta, lam, fr), cost(v, eta, lam, fa)
    return 100 * (PI @ (a - r)) / (PI @ a), 100 * (a[3] - r[3]) / a[3]


def breakeven(eta_fun, v, lam, start=None, hi=2.5):
    """True beta at which the policy designed at BH stops beating the blind one, lam fixed."""
    fr, fa = pair(v, eta_fun(BH), lam)
    w = PI if start is None else I4[start]
    d = lambda b: w @ (cost(v, eta_fun(b), lam, fr) - cost(v, eta_fun(b), lam, fa))
    lo = 0.0
    return brentq(d, lo, hi) if d(lo) < 0 < d(hi) else np.nan


def urgency():
    rows = []
    eta = eta_of(SIG, BH); lam2 = lam_of(SIG, eta)
    f = lambda b: eta_of(SIG, b)

    def add(kind, x, days, lam, w_on=0.0):
        v = risk_steps(SIG, days, w_on)
        s = save(v, eta, lam, *pair(v, eta, lam))
        rows.append(dict(kind=kind, x=x, days=days, save_all=s[0], save_crisis=s[1],
                         be_all=breakeven(f, v, lam), be_crisis=breakeven(f, v, lam, 3)))
    for km in (0.5, 1, 1.5, 2, 3, 4):
        add("kM", km, 5, lam_of(SIG, eta, km))
    for d in (1, 2, 3, 5, 10, 20):
        add("days, lam and eta fixed", d, d, lam2)
    for d in (1, 2, 10):                       # same kappa * M = 2 at every length
        lam = 2 * (np.cosh(2 / (d * SPD)) - 1) * (PI @ eta) / (PI @ (S0 * SIG) ** 2 / SPD)
        add("days, kM = 2", d, d, lam)
    for w in (0.2, 0.4):
        add("overnight share", w, 5, lam2, w)
    t = pd.DataFrame(rows); t.to_csv(OUT / "sens_urgency.csv", index=False)
    print(t.round(2).to_string(index=False))


# ------------------------------------------------------------------ baskets
def basket_data():
    dec = decile_map()
    mom = regime_moments(build_baskets(dec))
    prof = stock_profiles(build()[lambda t: t.permno != SPY], "range").join(dec, how="inner")
    return mom, prof, betas()


def basket(mom, prof, d, N):
    """Daily volatility of the basket and of its stocks by regime, and the stocks' log profiles."""
    md = mom[mom.dec == d].set_index("z").reindex(range(K))
    var, cov = md.avgvar.to_numpy(), md.avgcov.to_numpy()
    ell = prof.loc[prof.dec == d, [f"ell_{z}" for z in range(K)]].to_numpy()
    return np.sqrt(var / N + (1 - 1 / N) * cov), np.sqrt(var), ell


def baskets():
    mom, prof, bt = basket_data()
    rows, cr = [], []
    lam_spy = lam_of(SIG, eta_of(SIG, BH))
    for d in range(1, 11):
        b0 = bt.loc[d, "beta_vol"]
        for N in (1, 5, 20, 100):
            sb, s1, ell = basket(mom, prof, d, N)
            lev1 = np.sqrt(PI @ s1 ** 2) * np.sqrt(REF_PART) * S0 * M5     # cost of one stock's order

            def ef(b, w=0.0, N=N, sb=sb, ell=ell):
                """Impact per unit of notional; w = weight of the basket's volatility (cross-impact)"""
                lb = np.log(sb / np.sqrt(PI @ sb ** 2))
                e = np.exp(b * ((1 - w) * ell + w * lb)).mean(0)
                return lev1 * e / (PI @ e)
            eta = ef(b0); v = risk_steps(sb, 5); v1 = risk_steps(s1, 5)
            lam1 = lam_of(s1, eta)                                 # kappa M = 2 for one stock
            for conv, lam in (("same urgency", lam_of(sb, eta)), ("same lam per notional", lam1),
                              ("same lam, order added per stock", lam1 * N),
                              ("lam of SPY", lam_spy)):
                fr, fa = pair(v, eta, lam); s = save(v, eta, lam, fr, fa)
                ja = cost(v, eta, lam, fa); jr = cost(v, eta, lam, fr)
                rows.append(dict(decile=d, N=N, convention=conv, kM=kM_of(sb, eta, lam),
                                 save_all=s[0], save_crisis=s[1],
                                 save_crisis_bp=100 * (ja[3] - jr[3]),
                                 be_all=breakeven(ef, v, lam, hi=6), be_crisis=breakeven(ef, v, lam, 3, hi=6)))
            if N == 20 and d in (1, 5, 10):
                for w in (0, 0.25, 0.5, 1):
                    e = ef(b0, w); lam = lam_of(sb, e); s = save(v, e, lam, *pair(v, e, lam))
                    cr.append(dict(decile=d, w=w, save_all=s[0], save_crisis=s[1],
                                   be_all=breakeven(lambda b: ef(b, w), v, lam, hi=6)))
    t, c = pd.DataFrame(rows), pd.DataFrame(cr)
    t.to_csv(OUT / "sens_baskets.csv", index=False); c.to_csv(OUT / "sens_crossimpact.csv", index=False)
    print(t.round(2).to_string(index=False)); print(c.round(2).to_string(index=False))


# ------------------------------------------------------------------ filtered regime, by asset
class Paths:
    """Regime, belief and daily range-volatility paths of the SPY model: the simulator of the paper
    (rae.execution.simulate) without the price path, which J does not need."""

    def __init__(self, n=200_000, burn=60, seed=11, params=None):
        h = (vars(params) if params is not None else
             json.loads((OUT / "replay_hmm_2005_25.json").read_text()))
        mu, C, T = (np.array(h[k]) for k in ("means", "covars", "transmat"))
        self.sig = np.array(params.daily_vol if params is not None else h["daily_vol"])
        rng = np.random.default_rng(seed); cum = T.cumsum(1)
        Ci = np.linalg.inv(C); ld = np.log(np.linalg.det(C))
        z = rng.choice(K, n, p=PI); p = np.tile(PI, (n, 1))
        self.z0, self.p0, self.lgk = [], [], np.empty((n, burn + 5)); self.zz = np.empty((n, burn + 5), int)
        for t in range(burn + 5):
            if t:
                z = (rng.random(n)[:, None] > cum[z]).sum(1).clip(max=K - 1)
            if t >= burn:
                self.z0.append(z); self.p0.append(p)
            r = (mu[z, 0] + np.sqrt(C[z, 0, 0]) * rng.standard_normal(n) if t < burn
                 else self.sig[z] * rng.standard_normal(n))                 # no drift in the program
            m = mu[z, 1] + C[z, 0, 1] / C[z, 0, 0] * (r - mu[z, 0])
            g = m + np.sqrt(C[z, 1, 1] - C[z, 0, 1] ** 2 / C[z, 0, 0]) * rng.standard_normal(n)
            self.lgk[:, t] = g; self.zz[:, t] = z
            o = np.column_stack([r, g])
            ll = np.column_stack([-.5 * np.einsum("ni,ij,nj->n", o - mu[j], Ci[j], o - mu[j]) - .5 * ld[j]
                                  for j in range(K)])
            a = (p @ T) * np.exp(ll - ll.max(1, keepdims=True)); p = a / a.sum(1, keepdims=True)
        self.n, self.burn = n, burn

    def run(self, sig_d, eta, lam, beta, pol):
        """Impact and risk part of J (bp of notional), per path."""
        v = risk_steps(sig_d, 5); fr, fa = pair(v, eta, lam)
        if pol == "EWMA":           # the asset's own range variance, with the noise of the index
            g2 = np.exp(2 * self.lgk) * (np.asarray(sig_d) / self.sig)[self.zz] ** 2
            sb2 = PI @ np.asarray(sig_d) ** 2; sc = sb2 / g2.mean()
            var = np.full(self.n, sb2 / sc)
            for t in range(self.burn):
                var = .94 * var + .06 * g2[:, t]
            e0 = (PI @ eta) / (PI @ (np.asarray(sig_d) / np.sqrt(sb2)) ** beta)
        x = np.ones(self.n); imp = np.zeros(self.n); risk = np.zeros(self.n)
        for d in range(5):
            z = self.z0[d]
            if pol == "EWMA":
                q = lam * S0 ** 2 * sc * var / SPD / (e0 * (sc * var / sb2) ** (beta / 2))
                fe = np.ones((M5, self.n))
                for k in range(M5 - 2, d * SPD - 1, -1):
                    c = q + fe[k + 1]; fe[k] = c / (1 + c)
                var = .94 * var + .06 * g2[:, self.burn + d]
            for j in range(SPD):
                k = d * SPD + j
                f = (fa[k, 0] if pol == "AC" else fr[k, z] if pol == "oracle" else
                     fe[k] if pol == "EWMA" else self.p0[d] @ fr[k])
                n = x * f if k < M5 - 1 else x.copy()
                x = x - n
                imp += eta[z] * n ** 2; risk += lam * v[k, z] * x ** 2
        return 100 * imp, 100 * risk


def filtered():
    pt = Paths()
    mom, prof, bt = basket_data()
    vol = pd.read_csv(OUT / "value_map_vols.csv")
    vol = vol[vol.measure == "range"].assign(decile=lambda t: t.decile.astype(int)).set_index("decile")
    A = {"SPY": (SIG, eta_of(SIG, BH), BH)}
    for d in range(1, 11):
        x = vol.loc[d]; s = x.sig_bar_daily * np.exp(
            np.array([x.ell_calm, x.ell_normal, x.ell_stressed, x.ell_crisis]))
        b = bt.loc[d, "beta_vol"]; A[f"D{d}"] = (s, eta_of(s, b), b)
    for d in (1, 5, 10):
        for N in (20, 100):
            sb, s1, ell = basket(mom, prof, d, N); b = bt.loc[d, "beta_vol"]
            e = np.exp(b * ell).mean(0)
            A[f"D{d} x{N}"] = (sb, np.sqrt(PI @ sb ** 2) * np.sqrt(REF_PART) * S0 * M5 * e / (PI @ e), b)
    cr = pt.z0[0] == 3; rows = []
    for nm, (s, eta, b) in A.items():
        lam = lam_of(s, eta); res = {p: pt.run(s, eta, lam, b, p) for p in ("AC", "filter", "oracle", "EWMA")}
        r = {"asset": nm, "beta": b}
        for lab, m in (("all", slice(None)), ("crisis", cr)):
            J = {p: (i + k)[m].mean() for p, (i, k) in res.items()}
            for p in ("filter", "oracle", "EWMA"):
                r[f"{p}_{lab}"] = 100 * (1 - J[p] / J["AC"])
            for p in ("AC", "filter"):
                r[f"imp_{p}_{lab}"] = res[p][0][m].mean(); r[f"risk_{p}_{lab}"] = res[p][1][m].mean()
        d_ = (res["AC"][0] + res["AC"][1] - res["filter"][0] - res["filter"][1])[cr]
        r["se_crisis"] = 100 * d_.std() / np.sqrt(cr.sum()) / (res["AC"][0] + res["AC"][1])[cr].mean()
        rows.append(r); print(r["asset"], flush=True)
    t = pd.DataFrame(rows); t.to_csv(OUT / "sens_filter.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(t.round(2).to_string(index=False))


# ------------------------------------------------------------------ from volume to beta
def mapping():
    e = pd.read_csv(OUT / "crsp_panel_elasticities.csv")
    e = e[(e.sigma == "market_iv") & (e.dep == "lto") & (e.decile != "all")]
    vol = pd.read_csv(OUT / "value_map_vols.csv"); vol = vol[vol.measure == "range"]
    rows = []
    for _, x in e.iterrows():
        q = vol[vol.decile == x.decile].iloc[0]
        s = q.sig_bar_daily * np.exp(np.array([q.ell_calm, q.ell_normal, q.ell_stressed, q.ell_crisis]))
        v = risk_steps(s, 5); r = {"decile": int(x.decile), "e": x.slope, "e_se": x.se}
        for nm, a, c in (("sqrt", 1, .5), ("d06", 1, .6), ("linear", 1, 1), ("invariance_linear", 4 / 3, 2 / 3)):
            b = a - c * x.slope; eta = eta_of(s, b); lam = lam_of(s, eta)
            sv = save(v, eta, lam, *pair(v, eta, lam))
            et7 = eta_of(s, BH); be = breakeven(lambda u: eta_of(s, u), v, lam_of(s, et7))
            r.update({f"b_{nm}": b, f"se_{nm}": c * x.se, f"cr_{nm}": sv[1], f"all_{nm}": sv[0],
                      f"t_{nm}": (be - b) / (c * x.se), "be": be})
        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(OUT / "sens_mapping.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    todo = sys.argv[1:] or ["urgency", "baskets", "filter", "mapping"]
    for k_ in todo:
        print("==", k_); {"urgency": urgency, "baskets": baskets, "filter": filtered, "mapping": mapping}[k_]()
