"""Numbers added in the revision of 24 December 2026.

  mv        break-even and minimax weight on J, on MV given the starting regime and on pooled MV
  bp        savings in bp by decile for one trader (risk aversion fixed) at 50% and 5% of daily volume
  exact     sign condition of the exact break-even, urgency, first-day sales, drift of the two sides
  volmodel  classic schedule scaled by market volume, in the model
  volume    the same schedule on the realised volume of SPY, 2016-2025, and the ten crisis episodes
  episodes  crisis episodes in histories simulated from the frozen model

Schedule in volume time (function desk of volume()). Relative volume is the volume of the day over the geometric
mean of the previous 60 days, raised to p (1 or 1/2) and divided by its own mean over the 250 trading days before
2016, so that an average day counts as one day. The schedule is anchored to the calendar and not to a volume clock.
At step k the desk sells 1 - (1 - f_k)^w of what is left, with f_k the fraction of the classic schedule at that
step and w the relative volume of the day, so volume above or below normal is not carried over to the next day.
On the last day w = 1 and the order is completed. The volume of the day is taken as known when the day starts.

Run from the root of noax-research:  python -m academic.papers.regime_execution.revision_checks <part>
or from code/ in regime-aware-execution:  python -m blanco.revision_checks <part>
Each part writes results/revision_<part>.csv.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .value_map import M, OUT, P as PHAT, PI, S0, SPD, R, lam_for, make_market, policies

SIG = np.array(R["daily_vol"]); I4 = np.eye(4)


def moments(mt, f, lam):
    """By starting regime: mean impact, second moment of impact, risk term (price units, X = 1)."""
    a, b, r = mt.eta.copy(), mt.eta ** 2, 0 * mt.eta
    for k in range(M - 2, -1, -1):
        Q = mt.P if (k + 1) % SPD == 0 else I4; g = (1 - f[k]) ** 2; h = mt.eta * f[k] ** 2
        ea, eb = Q @ a, Q @ b
        r = lam * mt.s ** 2 * g + g * (Q @ r); b = h * h + 2 * h * g * ea + g * g * eb; a = h + g * ea
    return a, b, r


def crit(mt, f, lam, how):
    a, b, r = moments(mt, f, lam); J = a + r
    return {"J": PI @ J, "J crisis": J[3], "MV given start": PI @ (J + lam * (b - a * a)),
            "MV pooled": PI @ J + lam * (PI @ b - (PI @ a) ** 2)}[how]


def design(bh, PP=PHAT, kM=2.0):
    mt = make_market(SIG, bh, PP)[0]
    lam = lam_for(mt) * (np.cosh(kM / M) - 1) / (np.cosh(2 / M) - 1)
    return lam, *policies(mt, lam)


def roots(bh, how, PP=PHAT, kM=2.0, lo=0.0, hi=4.0):
    lam, fr, fa = design(bh, PP, kM)
    d = lambda b: crit(make_market(SIG, b, PP)[0], fr, lam, how) - crit(make_market(SIG, b, PP)[0], fa, lam, how)
    g = np.arange(lo, hi + 1e-9, .05); y = [d(b) for b in g]
    return [round(brentq(d, g[i], g[i + 1]), 3) for i in range(len(g) - 1) if y[i] * y[i + 1] < 0]


def mv():
    rows = []
    for how in ("J", "MV given start", "MV pooled"):
        row = {"criterion": how}
        for bh in (.7, 1.0):
            row[f"be_{bh:g}"] = roots(bh, how)[0]; row[f"be_{bh:g}_noswitch"] = roots(bh, how, I4)[0]
        lam, fr, fa = design(.7); G = np.arange(0, 2.01, .1); W = np.arange(0, 1.01, .05)
        mk = [make_market(SIG, b, PHAT)[0] for b in G]
        best = [crit(m, policies(m, lam)[0], lam, how) for m in mk]
        reg = [max(crit(m, w * fr + (1 - w) * fa, lam, how) / o for m, o in zip(mk, best)) for w in W]
        row["w_minimax"] = round(W[int(np.argmin(reg))], 2)
        m = make_market(SIG, .7, PHAT)[0]
        row["saving"] = 100 * (1 - crit(m, fr, lam, how) / crit(m, fa, lam, how)); rows.append(row)
    return pd.DataFrame(rows)


def bp():
    """Impact level from the square-root law at the size of each order; lam as at 50% of daily volume."""
    v = pd.read_csv(OUT / "value_map_vols.csv"); t = pd.read_csv(OUT / "value_map.csv"); rows = []
    b_ = t[(t.measure == "range") & (t.beta_source == "beta_vol")].set_index("decile").beta
    for _, x in v.iterrows():
        if x.measure == "range":
            b = b_[str(x.decile)]
        elif x.decile == "SPY (CRSP)":
            b = .7
        else:
            continue
        sig = x.sig_bar_daily * np.exp(x[["ell_calm", "ell_normal", "ell_stressed", "ell_crisis"]].to_numpy(float))
        rows.append((x.decile, sig, b))
    rows.append(("SPY (paper)", SIG, .7)); out = []
    for d, sig, b in rows:
        row = {"decile": d, "beta": b}; m0 = make_market(sig, b, PHAT)[0]; l0 = lam_for(m0)
        for q in (.5, .05, .01):
            m = make_market(sig, b, PHAT)[0]; m.eta = m.eta * np.sqrt(q / .5); lam = l0 * q / .5
            fr, fa = policies(m, lam); a, r = (sum(moments(m, f, lam)[::2]) for f in (fa, fr))
            row.update({f"crisis_bp_{q:g}": 1e4 / S0 * (a[3] - r[3]), f"crisis_pct_{q:g}": 100 * (1 - r[3] / a[3]),
                        f"all_bp_{q:g}": 1e4 / S0 * PI @ (a - r)})
        out.append(row)
    return pd.DataFrame(out)


def exact():
    rows = []
    for nm, PP, bh, kM in [("persistent", I4, .7, k) for k in (1, 1.5, 2, 3, 4)] + \
            [("estimated", PHAT, .7, k) for k in (.5, 1, 1.5, 2, 3, 4)] + [("estimated", PHAT, 1.0, 2), ("doubled", I4 + 2 * (PHAT - I4), 1.0, 2)]:
        lam, fr, fa = design(bh, PP, kM); dn = np.zeros(4)
        for f, s in ((fr, 1), (fa, -1)):
            x2 = PI.copy()
            for k in range(M):
                dn += s * x2 * f[k] ** 2; x2 = x2 * (1 - f[k]) ** 2
                if (k + 1) % SPD == 0:
                    x2 = x2 @ PP
        sbar = np.sqrt(PI @ SIG ** 2)
        rows.append({"switching": nm, "beta_hat": bh, "kM": kM, "roots": roots(bh, "J", PP, kM),
                     "sign_condition": bool((np.sign(dn) == np.sign(np.log(SIG / sbar))).all())})
    t = pd.DataFrame(rows)
    lam, fr, fa = design(.7); mt = make_market(SIG, .7, PHAT)[0]
    day1 = lambda f: 1 - np.prod(1 - f[:13], 0)
    print("sold on day one, classic %.3f, regime-aware by regime %s" % (day1(fa)[0], day1(fr).round(2)))
    mu = np.array([13.3, 7.5, -7.1, -27.1]) / SPD       # bp per step, Table 1

    def held(f):                                        # expected drift earned on the inventory still held
        d = 0 * mu
        for k in range(M - 2, -1, -1):
            Q = PHAT if (k + 1) % SPD == 0 else I4; d = (1 - f[k]) * (mu + Q @ d)
        return d
    g = held(fr) - held(fa); print("drift gain of a seller, bp: crisis %.1f, all %.1f" % (g[3], PI @ g))
    print("saving in J, bp: crisis %.1f, all %.2f" % tuple(1e4 / S0 * z for z in (crit(mt, fa, lam, "J crisis") - crit(mt, fr, lam, "J crisis"), crit(mt, fa, lam, "J") - crit(mt, fr, lam, "J"))))
    return t


def volmodel(n=40000):
    """Regimes simulated on common paths, observed; volume = sigma^e times lognormal daily noise."""
    rng = np.random.default_rng(1); lam, fr, fa = design(.7); mt = make_market(SIG, .7, PHAT)[0]; fa = fa[:, 0]
    Z = np.empty((5, n), int); Z[0] = np.repeat(np.arange(4), n // 4); W = np.repeat(PI, n // 4) * 4 / n
    c = PHAT.cumsum(1); c[:, -1] = 1
    for d in range(1, 5):
        Z[d] = (rng.random(n)[:, None] > c[Z[d - 1]]).sum(1)
    N = rng.standard_normal((5, n)); cr = Z[0] == 3

    def run(e=None, noise=0.0):
        x, J = np.ones(n), np.zeros(n)
        if e is not None:
            v = SIG ** e; v = v / (PI @ v)
        for k in range(M):
            z = Z[k // SPD]
            if e is None:
                q = x * fr[k][z]
            else:
                w = v[z] * np.exp(noise * N[k // SPD] - noise ** 2 / 2) if k < 52 else 1.0
                q = x * (1 - (1 - fa[k]) ** w) if k < M - 1 else x.copy()
            x = x - q; J += mt.eta[z] * q * q + lam * mt.s[z] ** 2 * x * x
        return J
    a = run(0.0); rows = []
    for e, s in [(None, 0)] + [(e, s) for e in (.26, .42, .57, .71) for s in (0, .3)]:
        y = run(e, s); rows.append({"e": e, "noise": s, "all": 100 * (1 - W @ y / (W @ a)), "crisis": 100 * (1 - y[cr].mean() / a[cr].mean())})
    return pd.DataFrame(rows)


def volume():
    from . import replay_checks as rc
    from .replay import load_daily
    F, GK, ST, sv = rc.F, rc.GK, rc.ST, rc.sv
    V = np.log(load_daily("SPY")["Volume"].reindex(F.index).astype(float)); rel = np.exp(V - V.rolling(60).mean().shift(1)).to_numpy()
    lam = rc.CAL.lam(.7); f = rc.sell_fractions(rc.collapse(rc.CAL.market(.7), rc.CAL.pi), rc.Program(X=1.0, S0=S0, days=5, spd=13, lam=lam))[:, 0]
    s = np.sqrt(GK); base = rc.CAL.eta(s, .7); y = s * np.exp(-.5 * (V - V.rolling(250, center=True, min_periods=125).mean())).to_numpy()
    etas = {"power law": base, "with realised volume": y * base[ST[0]:].mean() / np.nanmean(y[ST[0]:])}

    def desk(p, eta):
        v = rel ** p; v = v / np.nanmean(v[ST[0] - 250:ST[0]]); x, J = np.ones(len(ST)), np.zeros(len(ST))
        for k in range(M):
            t = ST + k // SPD; w = v[t] if k < 52 else 1.0
            q = x * (1 - (1 - f[k]) ** w) if k < M - 1 else x.copy()
            x = x - q; J += eta[t] * q * q + lam * (S0 * s[t]) ** 2 / SPD * x * x
        return 1e4 * J / S0

    def other(kind, eta, **kw):                      # policies of the paper; the impact changes only their cost
        old = rc.CAL.eta; rc.CAL.eta = lambda sd, b: (lut[id(eta)][np.searchsorted(srt, sd)] if np.size(sd) == len(ST)
                                                      else old(sd, b))
        try:
            return sum(rc.run(kind, **kw))
        finally:
            rc.CAL.eta = old
    o = np.argsort(s); srt = s[o]; lut = {id(e): e[o] for e in etas.values()}
    ci = np.where(rc.Z0 == 3)[0]; ep = (pd.Series(np.diff(ST[ci], prepend=-99)) > 10).cumsum().to_numpy()
    eps = [ci[ep == u] for u in np.unique(ep)]; cov = max(eps, key=len); rest = np.setdiff1d(ci, cov)
    rng = np.random.default_rng(0); bs = [rc.blocks(rng, len(ST)) for _ in range(2000)]; rows = []
    yr = F.index[ST].year
    for nm, eta in etas.items():
        a = other("AC", eta); J = {"RAC": other("RAC", eta), "HAR": other("vol", eta, arg=rc.har()), "volume": desk(1, eta), "volume, half": desk(.5, eta)}
        for k, j in J.items():
            c = np.percentile([sv(a, j, b) for b in bs], [2.5, 97.5]); g = np.percentile([sv(a, J["RAC"], b) - sv(a, j, b) for b in bs], [2.5, 97.5])
            rows.append({"impact": nm, "policy": k, "all": sv(a, j), "lo": c[0], "hi": c[1], "crisis": sv(a, j, ci), "covid": sv(a, j, cov), "other": sv(a, j, rest), "rac_minus_lo": g[0], "rac_minus_hi": g[1]})
        if nm == "power law":
            E = pd.DataFrame([dict(start=F.index[ST[q[0]]].date(), end=F.index[ST[q[-1]]].date(), programs=len(q), AC_bp=a[q].mean(), saved_bp=(a - J["RAC"])[q].mean(),
                                   RAC=sv(a, J["RAC"], q), HAR=sv(a, J["HAR"], q), volume=sv(a, J["volume"], q)) for q in eps])
            E.to_csv(OUT / "revision_crisis_episodes.csv", index=False); print(E.round(2).to_string(index=False))
            print("saved over all starts, bp %.2f" % (a - J["RAC"]).mean(), "| years RAC gains", sum(sv(a, J["RAC"], yr == u) > 0 for u in range(2016, 2026)))
    lr, lg = np.log(rel), F["lgk"].to_numpy(); ok = np.isfinite(lr)
    print("corr of log relative volume and log volatility %.2f, sd %.2f" % (np.corrcoef(lr[ST], lg[ST])[0, 1], lr[ST].std()))
    lgr = (F["lgk"] - F["lgk"].rolling(60).mean().shift(1)).to_numpy(); r = F["r"].to_numpy(); ok &= np.isfinite(lgr); zb = np.r_[0, rc.BEL[:-1].argmax(1)]
    for nm, m in (("all days", ok), ("down days", ok & (r < 0)), ("up days", ok & (r > 0)), ("down days, stressed or crisis", ok & (r < 0) & (zb >= 2))):
        print("volume elasticity of SPY,", nm, round(np.polyfit(lgr[m], lr[m], 1)[0], 2), m.sum())
    return pd.DataFrame(rows)


def episodes(n=300):
    from . import replay_checks as rc
    from .replay import forward_filter
    h = rc.HM["oos"]; rng = np.random.default_rng(11); T = len(rc.ST) + 5 + 60; lam = rc.CAL.lam(.7)
    pr = rc.Program(X=1.0, S0=S0, days=5, spd=13, lam=lam); fr = rc.sell_fractions(rc.CAL.market(.7), pr); fa = rc.sell_fractions(rc.collapse(rc.CAL.market(.7), rc.CAL.pi), pr)[:, 0]
    L = [np.linalg.cholesky(c) for c in h.covars]; C = h.transmat.cumsum(1); C[:, -1] = 1; rows = []
    real = pd.read_csv(OUT / "replay_episodes.csv")
    for i in range(n):
        z = np.empty(T, int); z[0] = rng.choice(4, p=rc.CAL.pi); u = rng.random(T)
        for t in range(1, T):
            z[t] = (u[t] > C[z[t - 1]]).sum()
        e = rng.standard_normal((T, 2)); O = np.stack([h.means[k] + L[k] @ q for k, q in zip(z, e)])
        B = forward_filter(h, O); s = np.exp(O[:, 1]); st = np.arange(60, T - 5); z0 = B[st - 1].argmax(1); st = st[z0 == 3]
        if len(st) == 0:
            continue
        eta = rc.CAL.eta(s, .7); J = {}
        for p in ("AC", "RAC"):
            x, j = np.ones(len(st)), np.zeros(len(st))
            for k in range(M):
                t = st + k // SPD; q = x.copy() if k == M - 1 else x * fa[k] if p == "AC" else x * (B[t - 1] @ fr[k])
                x = x - q; j += eta[t] * q * q + lam * (S0 * s[t]) ** 2 / SPD * x * x
            J[p] = j
        ep = (pd.Series(np.diff(st, prepend=-99)) > 10).cumsum().to_numpy()
        for u_ in np.unique(ep):
            m = ep == u_; rows.append({"history": i, "starts": m.sum(), "saving": 100 * (1 - J["RAC"][m].mean() / J["AC"][m].mean())})
    t = pd.DataFrame(rows); g = t.groupby("history"); big = g.size() >= 5
    loss = g.saving.apply(lambda v: (v < 0).mean())[big]
    out = {"histories": n, "episodes": len(t), "share_losing": (t.saving < 0).mean(), "share_short": (t.starts <= 2).mean(),
           "median_starts": t.starts.median(), "p_share_losing_ge_80": (loss >= .8).mean(), "real_share_losing": (real.RAC < 0).mean(),
           "real_share_short": (real.programs <= 2).mean(), "short_losing": (t[t.starts <= 2].saving < 0).mean()}
    return pd.DataFrame([out])


if __name__ == "__main__":
    part = sys.argv[1]; t = globals()[part](); t.to_csv(OUT / f"revision_{part}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(t.round(3).to_string(index=False))
