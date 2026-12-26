"""Robustness of the historical replay (replay.py): benchmarks, episodes and intervals.

  1. other volatility forecasts: EWMA with faster decay and a HAR model on log range variance
     (Corsi 2009), re-estimated every January on past data only;
  2. the static schedule with its volatility level set on Garman-Klass data of 2005-2015;
  3. crisis starts grouped in episodes, with a bootstrap over episodes, and without COVID;
  4. the model's prediction with the filtered regime and with the realised frequency of starting
     regimes; 5. block-bootstrap intervals for the break-even beta;
  6. the split of J into impact cost and price-risk penalty.

Run from the root of noax-research:  python -m academic.papers.regime_execution.replay_checks
or from code/ in regime-aware-execution:  python -m blanco.replay_checks
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .replay import (BLOCK, DAYS, EWMA, M, OUT, S0, SPD, SPLIT, Calib, ac_one, collapse,
                     features, forward_filter, load_daily, models)
from rae.execution import Program, sell_fractions  # noqa: E402  (path set by value_map)

BH = 0.7
F = features(load_daily("SPY")); HM = models(F, False); CAL = Calib(HM["oos"])
GK = np.exp(2 * F["lgk"].to_numpy()); BEL = forward_filter(HM["oos"], F[["r", "lgk"]].to_numpy())
IDX = np.where(F.index >= SPLIT)[0]; ST = IDX[IDX + DAYS <= len(F)]; Z0 = BEL[ST - 1].argmax(1)
GRID = np.exp(np.linspace(np.log(0.002), np.log(0.12), 600))


def ewma(decay):
    return pd.Series(GK).ewm(alpha=1 - decay, adjust=False).mean().to_numpy()


def har():
    lg = pd.Series(np.log(GK)); y = lg.to_numpy()
    X = np.column_stack([np.ones(len(lg)), lg, lg.rolling(5).mean(), lg.rolling(22).mean()])
    out = np.full(len(lg), np.nan)
    for yr in range(2016, 2026):
        ii = np.where(F.index.year == yr)[0]; tr = np.arange(22, ii[0] - 1)
        b = np.linalg.lstsq(X[tr], y[tr + 1], rcond=None)[0]; e = y[tr + 1] - X[tr] @ b
        out[ii - 1] = np.exp(X[ii - 1] @ b + e.var() / 2)
    return out


def run(kind, beta=BH, arg=None, cal=None, bel=None):
    """(impact, risk) of J in bp for every program; forecasts are variances known at the close."""
    lam = CAL.lam(beta); prog = Program(X=1.0, S0=S0, days=DAYS, spd=SPD, lam=lam)
    if kind == "RAC":
        c_ = cal or CAL                # as in replay.py: each sample sets kappa M = 2 in its own market
        f = sell_fractions(c_.market(BH), Program(X=1.0, S0=S0, days=DAYS, spd=SPD, lam=c_.lam(beta)))
        B = BEL if bel is None else bel
    elif kind == "AC":
        f = sell_fractions(collapse(CAL.market(BH), CAL.pi), prog)[:, 0]
    elif kind == "const":
        f = ac_one(arg, BH, CAL, lam)
    else:
        tab = np.stack([ac_one(g, BH, CAL, lam) for g in GRID])
    x = np.ones(len(ST)); imp = np.zeros(len(ST)); risk = np.zeros(len(ST))
    for d in range(DAYS):
        t = ST + d; sd = np.sqrt(GK[t]); eta = CAL.eta(sd, beta)
        if kind == "vol":
            fe = tab[np.abs(np.log(GRID)[:, None] - 0.5 * np.log(arg[t - 1])[None]).argmin(0)]
        for j in range(SPD):
            k = d * SPD + j
            q = (x if k == M - 1 else x * (B[t - 1] @ f[k]) if kind == "RAC"
                 else x * fe[:, k] if kind == "vol" else x * f[k])
            x = x - q
            imp += eta * q ** 2; risk += lam * (S0 * sd) ** 2 / SPD * x ** 2
    return 1e4 * imp / S0, 1e4 * risk / S0


def sv(a, b, m=slice(None)):
    return 100 * (1 - b[m].mean() / a[m].mean())


def blocks(rng, n):
    return (rng.integers(0, n - BLOCK + 1, int(np.ceil(n / BLOCK)))[:, None]
            + np.arange(BLOCK)[None]).ravel()[:n]


def main():
    cr = Z0 == 3; ci = np.where(cr)[0]; yr = F.index[ST].year; rng = np.random.default_rng(0)
    parts = {"AC": run("AC"), "RAC": run("RAC"),
             "RAC full": run("RAC", cal=Calib(HM["full"]),
                             bel=forward_filter(HM["full"], F[["r", "lgk"]].to_numpy())),
             "EWMA 0.94": run("vol", arg=ewma(EWMA)),
             "EWMA 0.90": run("vol", arg=ewma(.90)), "EWMA 0.80": run("vol", arg=ewma(.80)),
             "HAR": run("vol", arg=har()),
             "AC, GK level 2005-15": run("const", arg=np.sqrt(GK[:IDX[0]].mean()))}
    J = {k: i + r for k, (i, r) in parts.items()}; a = J["AC"]
    ep = (pd.Series(np.diff(ST[ci], prepend=-99)) > 10).cumsum().to_numpy()
    eps = [ci[ep == e] for e in np.unique(ep)]
    covid = max(eps, key=len); rest = np.setdiff1d(ci, covid)
    bs = [blocks(rng, len(a)) for _ in range(2000)]
    be = [np.concatenate([eps[i] for i in rng.integers(0, len(eps), len(eps))]) for _ in range(4000)]
    rows = []
    for k, j in J.items():
        if k == "AC":
            continue
        c1 = np.percentile([sv(a, j, q) for q in bs], [2.5, 97.5])
        c2 = np.percentile([sv(a, j, q) for q in be], [2.5, 97.5])
        dl = np.percentile([sv(a, J["RAC"], q) - sv(a, j, q) for q in bs], [2.5, 97.5])
        rows.append(dict(policy=k, all=sv(a, j), all_lo=c1[0], all_hi=c1[1], crisis=sv(a, j, cr),
                         crisis_lo=c2[0], crisis_hi=c2[1], covid=sv(a, j, covid), other=sv(a, j, rest),
                         no2020=sv(a, j, yr != 2020), RAC_minus_lo=dl[0], RAC_minus_hi=dl[1],
                         years_beats_RAC=int(sum(sv(a, j, yr == y) > sv(a, J["RAC"], yr == y)
                                                 for y in range(2016, 2026)))))
    t = pd.DataFrame(rows); t.to_csv(OUT / "replay_checks.csv", index=False)
    print(t.round(2).to_string(index=False))
    e = pd.DataFrame([dict(start=F.index[ST[q[0]]].date(), end=F.index[ST[q[-1]]].date(), programs=len(q),
                           share_AC_cost=a[q].sum() / a[ci].sum(), RAC=sv(a, J["RAC"], q),
                           EWMA=sv(a, J["EWMA 0.94"], q), HAR=sv(a, J["HAR"], q)) for q in eps])
    e.to_csv(OUT / "replay_episodes.csv", index=False); print(e.round(2).to_string(index=False))
    for lab, m in (("all", slice(None)), ("crisis", cr)):
        print(lab, {k: (round(i[m].mean(), 1), round(r[m].mean(), 1)) for k, (i, r) in parts.items()})
    d0 = {z: (a[Z0 == z].sum() - J["RAC"][Z0 == z].sum()) / (a.sum() - J["RAC"].sum()) for z in range(4)}
    print("share of the bp saved by starting regime", {z: round(v, 3) for z, v in d0.items()})
    b_ = J["AC, GK level 2005-15"]; print("RAC over the GK-level static", round(sv(b_, J["RAC"]), 2), round(sv(b_, J["RAC"], cr), 2))
    print("programs by starting regime", np.bincount(Z0), "share", (np.bincount(Z0) / len(Z0)).round(3))
    text = {"share_of_bp_saved": d0, "RAC_over_GK_level": [sv(b_, J["RAC"]), sv(b_, J["RAC"], cr)],
            "parts": {k: [float(q[m].mean()) for m in (slice(None), cr) for q in parts[k]] for k in parts}}
    # break-even with intervals
    g = np.arange(0.7, 2.01, 0.1)
    for nm, k, kw in (("RAC", "RAC", {}), ("EWMA", "vol", {"arg": ewma(EWMA)}), ("HAR", "vol", {"arg": har()})):
        D = np.stack([sum(run("AC", b)) - sum(run(k, b, **kw)) for b in g])

        def root(y):
            for i in range(1, len(y)):
                if y[i - 1] > 0 >= y[i]:
                    return g[i - 1] + .1 * y[i - 1] / (y[i - 1] - y[i])
            return np.nan if y[0] > 0 else 0.7
        ci_ = np.nanpercentile([root(D[:, q].mean(1)) for q in bs], [2.5, 97.5])
        print("break-even", nm, round(root(D.mean(1)), 3), ci_.round(2))
        text[f"breakeven_{nm}"] = [root(D.mean(1)), *ci_]
    text["predicted"] = predicted()
    (OUT / "replay_checks_text.json").write_text(json.dumps(text, indent=1, default=float))


def predicted():
    """Saving expected by the frozen 2005-2015 model with the filter, by simulation."""
    from . import sensitivity as s
    from .sensitivity import Paths
    h = HM["oos"]; pi = CAL.pi; old = (s.P, s.PI)
    s.P, s.PI = h.transmat, pi
    try:
        pt = Paths(n=200_000, seed=5, params=h)
        eta = CAL.eta(CAL.sig, BH); lam = CAL.lam(BH)
        J = {p: sum(pt.run(CAL.sig, eta, lam, BH, p)) for p in ("AC", "filter", "oracle")}
    finally:
        s.P, s.PI = old
    zf = pt.p0[0].argmax(1); w = np.bincount(Z0) / len(Z0)
    out = {}
    for p in ("filter", "oracle"):
        A, B = (np.array([J[q][zf == z].mean() for z in range(4)]) for q in ("AC", p))
        print("predicted", p, "all %.2f" % sv(J["AC"], J[p]), "filtered-crisis starts %.2f" % (100 * (1 - B[3] / A[3])),
              "true-crisis starts %.2f" % sv(J["AC"], J[p], pt.z0[0] == 3),
              "realised start frequencies %.2f" % (100 * (1 - w @ B / (w @ A))))
        out[p] = {"all": sv(J["AC"], J[p]), "crisis": 100 * (1 - B[3] / A[3]),
                  "realised_starts": 100 * (1 - w @ B / (w @ A))}
    return out


if __name__ == "__main__":
    main()
