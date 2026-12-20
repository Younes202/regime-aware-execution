"""Historical out-of-sample replay of regime-aware execution on SPY, 2016-2025.

Paper: "Impact Elasticity and the Value of Regime Information in Optimal Execution"
(Blanco and Sghyer). Every result in the paper is evaluated on paths simulated by the same HMM the
policy is built from. Here the policy meets history instead:

  * the 4-state HMM (same features and code as the paper, rae.regimes) is fitted on 2005-2015 and
    frozen; the forward filter runs through 2016-2025 with those parameters, in real time;
  * a 5-day sell program (13 steps a day) starts on every trading day from January 2016;
  * on each day the policy trades on the filtered belief at the previous close, exactly as in the
    paper's simulator (n = x * p @ f[k]);
  * the cost is the paper's time-consistent criterion J = sum(eta n^2 + lam s^2 y^2), evaluated with
    the volatility that was REALISED that day (Garman-Klass, the HMM's own volatility feature) and
    impact eta_d = eta0 (sigma_d / sigma_bar)^beta for a TRUE beta that need not equal the design.

Policies, all designed with the 2005-2015 parameters and a design beta_hat:
  AC        classic Almgren-Chriss for the unconditional average market (the benchmark);
  RAC       regime-aware, on the out-of-sample filtered belief;
  RAC-full  the same with full-sample (2005-2025) parameters: look-ahead, to price the cost of
            estimating the model out of sample;
  AC-EWMA   what a desk does without a regime model: each day, classic AC re-solved for the
            remaining horizon at an EWMA forecast of volatility (RiskMetrics, 0.94), with impact
            eta0 (sigma_e / sigma_bar)^beta_hat.

Inputs: SPY daily OHLC from CRSP (crsp_index.py, same format as the coauthor's Yahoo loader),
2005-2025. The fitted HMM parameters are aggregate and
are saved to results/replay_hmm_*.json, so the replay runs without hmmlearn once they exist.

Run from the root of noax-research:  python -m academic.papers.regime_execution.replay [--refit]
or from code/ in regime-aware-execution:  python -m blanco.replay [--refit]
(--refit needs hmmlearn on the path.)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .value_map import OUT, expected_J  # also sets sys.path
from rae.data import features  # noqa: E402
from .crsp_index import load_daily  # noqa: E402
from rae.execution import Market, Program, _stationary, collapse, sell_fractions  # noqa: E402
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

SPLIT = pd.Timestamp("2016-01-01")
DAYS, SPD = 5, 13
M = DAYS * SPD
S0, REF_PART = 100.0, 0.10
EWMA = 0.94
NAMES = ["calm", "normal", "stressed", "crisis"]
BETA_HATS = [0.7, 1.0]
BETA_TRUE = [0.0, 0.5, 0.7, 1.0, 1.5, 2.0]
EPISODES = {"Volmageddon (Feb 2018)": ("2018-01-29", "2018-02-28"),
            "Q4 2018 sell-off": ("2018-10-01", "2018-12-31"),
            "COVID (Feb-Apr 2020)": ("2020-02-19", "2020-04-30"),
            "2022 bear market": ("2022-01-03", "2022-10-31"),
            "Tariff shock (Apr 2025)": ("2025-03-31", "2025-04-30")}
BLOCK = 20                      # moving-block bootstrap: overlapping programs are dependent


# ----------------------------------------------------------------------------- regime model
class RegimeModel:
    """Fitted HMM parameters (same fields as rae.regimes.RegimeModel, without hmmlearn)."""

    def __init__(self, **d):
        self.__dict__.update(d)

    def stationary(self) -> np.ndarray:
        return _stationary(self.transmat)

    def expected_duration(self) -> np.ndarray:
        return 1.0 / (1.0 - np.diag(self.transmat))


def forward_filter(model: RegimeModel, X: np.ndarray) -> np.ndarray:
    """P(Z_t | X_1..t), copied from rae.regimes.forward_filter (real time, no look-ahead)."""
    n, K = len(X), model.k
    logB = np.column_stack([multivariate_normal(model.means[j], model.covars[j]).logpdf(X)
                            for j in range(K)])
    logT = np.log(model.transmat + 1e-300)
    alpha = np.empty((n, K))
    a = np.log(model.startprob + 1e-300) + logB[0]
    alpha[0] = a - logsumexp(a)
    for t in range(1, n):
        a = logsumexp(alpha[t - 1][:, None] + logT, axis=0) + logB[t]
        alpha[t] = a - logsumexp(a)
    return np.exp(alpha)


def _save(h, path) -> None:
    path.write_text(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                for k, v in h.__dict__.items()}, indent=1))


def _load(path) -> RegimeModel:
    d = json.loads(path.read_text())
    return RegimeModel(**{k: (np.array(v) if isinstance(v, list) else v) for k, v in d.items()})


def models(F: pd.DataFrame, refit: bool) -> dict[str, RegimeModel]:
    files = {"oos": OUT / "replay_hmm_2005_15.json", "full": OUT / "replay_hmm_2005_25.json"}
    if refit or not all(f.exists() for f in files.values()):
        from rae.regimes import fit_hmm
        from .regimes_crsp import maximum_likelihood
        maximum_likelihood()
        X = F[["r", "lgk"]].to_numpy()
        _save(fit_hmm(X[F.index < SPLIT], 4, seeds=10), files["oos"])
        _save(fit_hmm(X, 4, seeds=10), files["full"])
    return {k: _load(f) for k, f in files.items()}


# ----------------------------------------------------------------------------- calibration
class Calib:
    """Design market from a regime model, as in the paper's rq1.build."""

    def __init__(self, h: RegimeModel):
        self.h, self.pi = h, _stationary(h.transmat)
        self.sig = h.daily_vol
        self.sbar = float(np.sqrt(self.pi @ self.sig ** 2))
        self.eta0 = self.sbar * np.sqrt(REF_PART) * S0 * M

    def eta(self, sig_d, beta):
        return self.eta0 * (np.asarray(sig_d) / self.sbar) ** beta

    def market(self, beta) -> Market:
        return Market(s=S0 * self.sig / np.sqrt(SPD), eta=self.eta(self.sig, beta),
                      P=self.h.transmat)

    def lam(self, beta) -> float:
        mt = self.market(beta)
        return 2 * (np.cosh(2 / M) - 1) * (self.pi @ mt.eta) / (self.pi @ mt.s ** 2)


def ac_one(sig_e: float, beta_hat: float, cal: Calib, lam: float) -> np.ndarray:
    """Classic AC fractions (M,) for a one-regime market at volatility sig_e."""
    mt = Market(s=np.array([S0 * sig_e / np.sqrt(SPD)]), eta=np.array([cal.eta(sig_e, beta_hat)]),
                P=np.ones((1, 1)))
    return sell_fractions(mt, Program(X=1.0, S0=S0, days=DAYS, spd=SPD, lam=lam))[:, 0]


# ----------------------------------------------------------------------------- replay
def replay(F: pd.DataFrame, hm: dict, beta_hat: float, beta_true: float, truth: str) -> pd.DataFrame:
    cal, calf = Calib(hm["oos"]), Calib(hm["full"])
    lam = cal.lam(beta_true)                       # risk aversion is a preference of the trader
    prog = Program(X=1.0, S0=S0, days=DAYS, spd=SPD, lam=lam)
    X = F[["r", "lgk"]].to_numpy()
    belief = {"oos": forward_filter(hm["oos"], X), "full": forward_filter(hm["full"], X)}
    f = {"AC": sell_fractions(collapse(cal.market(beta_hat), cal.pi), prog)[:, 0],
         "RAC": sell_fractions(cal.market(beta_hat), prog),
         "RAC-full": sell_fractions(calf.market(beta_hat),
                                    Program(X=1.0, S0=S0, days=DAYS, spd=SPD,
                                            lam=calf.lam(beta_true)))}
    gk = np.exp(2 * F["lgk"].to_numpy())                         # realised daily variance
    var_true = gk if truth == "daily" else (
        pd.Series(gk).rolling(5, center=True, min_periods=3).mean().to_numpy())
    sig_true = np.sqrt(var_true)
    ew = pd.Series(gk).ewm(alpha=1 - EWMA, adjust=False).mean().to_numpy()   # through day t
    idx = np.where(F.index >= SPLIT)[0]
    starts = idx[idx + DAYS <= len(F)]
    n = len(starts)
    # EWMA fractions: one AC solve per distinct (rounded) forecast
    grid = np.exp(np.linspace(np.log(0.002), np.log(0.12), 600))
    ftab = np.stack([ac_one(g, beta_hat, cal, lam) for g in grid])          # (G, M)

    def ewma_f(t):                                  # forecast for day t uses data through t-1
        return ftab[np.abs(np.log(grid)[:, None] - np.log(np.sqrt(ew[t - 1]))[None]).argmin(0)]

    J = {}
    for name in ("AC", "RAC", "RAC-full", "AC-EWMA"):
        x = np.ones(n); cost = np.zeros(n)
        for d in range(DAYS):
            t = starts + d
            s_d = S0 * sig_true[t] / np.sqrt(SPD)
            eta_d = cal.eta(sig_true[t], beta_true)
            if name == "AC-EWMA":
                fe = ewma_f(t)                                       # (n, M)
            for j in range(SPD):
                k = d * SPD + j
                if k == M - 1:
                    q = x.copy()
                elif name == "AC":
                    q = x * f["AC"][k]
                elif name == "AC-EWMA":
                    q = x * fe[:, k]
                else:
                    p = belief["oos" if name == "RAC" else "full"][t - 1]
                    q = x * (p @ f[name][k])
                x = x - q
                cost += eta_d * q ** 2 + lam * s_d ** 2 * x ** 2
        J[name] = 1e4 * cost / S0
    out = pd.DataFrame(J, index=F.index[starts])
    out["z_start"] = belief["oos"][starts - 1].argmax(1)
    return out


def saving(J: pd.DataFrame, pol: str, mask=None) -> float:
    j = J if mask is None else J[mask]
    return 100 * (j["AC"].mean() - j[pol].mean()) / j["AC"].mean()


def block_ci(J: pd.DataFrame, pol: str, mask=None, B: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    j = (J if mask is None else J[mask])
    a, b = j["AC"].to_numpy(), j[pol].to_numpy()
    n = len(a)
    if n <= BLOCK:                  # same requirement as diff_ci: more programs than one block
        return np.nan, np.nan
    nb = int(np.ceil(n / BLOCK))
    sv = []
    for _ in range(B):
        st = rng.integers(0, n - BLOCK + 1, nb)
        ii = (st[:, None] + np.arange(BLOCK)[None]).ravel()[:n]
        sv.append(100 * (a[ii].mean() - b[ii].mean()) / a[ii].mean())
    return tuple(np.percentile(sv, [2.5, 97.5]))


def diff_ci(J: pd.DataFrame, mask=None, B: int = 2000, seed: int = 1):
    """RAC saving minus AC-EWMA saving (points of AC's J), with a moving-block bootstrap CI."""
    rng = np.random.default_rng(seed)
    j = J if mask is None else J[mask]
    a, r, e = (j[c].to_numpy() for c in ("AC", "RAC", "AC-EWMA"))
    n = len(a); nb = int(np.ceil(n / BLOCK)); out = []
    if n <= BLOCK:
        return "%.2f [--, --]" % (100 * (e.mean() - r.mean()) / a.mean())
    for _ in range(B):
        st = rng.integers(0, n - BLOCK + 1, nb)
        ii = (st[:, None] + np.arange(BLOCK)[None]).ravel()[:n]
        out.append(100 * (e[ii].mean() - r[ii].mean()) / a[ii].mean())
    lo, hi = np.percentile(out, [2.5, 97.5])
    return "%.2f [%.2f, %.2f]" % (100 * (e.mean() - r.mean()) / a.mean(), lo, hi)


def model_prediction(cal: Calib, beta_hat: float, beta_true: float) -> dict:
    """What the frozen 2005-2015 model promises for the same policies (observed regime)."""
    mt = cal.market(beta_true); lam = cal.lam(beta_true)
    prog = Program(X=1.0, S0=S0, days=DAYS, spd=SPD, lam=lam)
    des = cal.market(beta_hat)
    f_rac = sell_fractions(des, prog)
    f_ac = np.repeat(sell_fractions(collapse(des, cal.pi), prog), 4, axis=1)
    Jr, Ja = expected_J(mt, f_rac, lam), expected_J(mt, f_ac, lam)
    return {"model_all": 100 * (cal.pi @ (Ja - Jr)) / (cal.pi @ Ja),
            "model_crisis": 100 * (Ja[3] - Jr[3]) / Ja[3]}


def main(refit: bool = False) -> None:
    F = features(load_daily("SPY"))
    hm = models(F, refit)
    cal = Calib(hm["oos"])
    print("2005-15 HMM: annual vol by regime", np.round(100 * cal.sig * np.sqrt(252), 1),
          "durations", np.round(hm["oos"].expected_duration(), 1))
    print("sample", F.index[0].date(), F.index[-1].date())
    rows, ep_rows = [], []
    for truth in ("daily", "smooth5"):
        for bh in BETA_HATS:
            for bt in BETA_TRUE:
                J = replay(F, hm, bh, bt, truth)
                cr = J.z_start == 3
                r = {"truth": truth, "beta_hat": bh, "beta_true": bt, "programs": len(J),
                     "crisis_starts": int(cr.sum()), **model_prediction(cal, bh, bt)}
                for pol in ("RAC", "RAC-full", "AC-EWMA"):
                    r[f"{pol}_all"] = saving(J, pol)
                    r[f"{pol}_crisis"] = saving(J, pol, cr)
                    r[f"{pol}_stressed+"] = saving(J, pol, J.z_start >= 2)
                if truth == "daily" and bt == bh:
                    for pol in ("RAC", "AC-EWMA"):
                        r[f"{pol}_all_ci"] = "%.2f to %.2f" % block_ci(J, pol)
                        r[f"{pol}_crisis_ci"] = "%.2f to %.2f" % block_ci(J, pol, cr)
                    r["RAC_minus_EWMA_all"] = diff_ci(J)
                    r["RAC_minus_EWMA_crisis"] = diff_ci(J, cr)
                    for z in range(4):
                        m = J.z_start == z
                        ep_rows.append({"beta_hat": bh, "window": f"start regime: {NAMES[z]}",
                                        "programs": int(m.sum()), "AC_J_bps": J.AC[m].mean(),
                                        **{p: saving(J, p, m) for p in ("RAC", "RAC-full", "AC-EWMA")}})
                    for e, (a, b) in EPISODES.items():
                        m = (J.index >= a) & (J.index <= b)
                        ep_rows.append({"beta_hat": bh, "window": e, "programs": int(m.sum()),
                                        "AC_J_bps": J.AC[m].mean(),
                                        **{p: saving(J, p, m) for p in ("RAC", "RAC-full", "AC-EWMA")}})
                    yr = J.groupby(J.index.year)
                    for y, g in yr:
                        ep_rows.append({"beta_hat": bh, "window": f"year {y}", "programs": len(g),
                                        "AC_J_bps": g.AC.mean(),
                                        **{p: saving(g, p) for p in ("RAC", "RAC-full", "AC-EWMA")}})
                rows.append(r)
    res, ep = pd.DataFrame(rows), pd.DataFrame(ep_rows)
    res.to_csv(OUT / "replay.csv", index=False)
    ep.to_csv(OUT / "replay_windows.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(res.round(2).to_string(index=False))
    print(ep.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true")
    main(ap.parse_args().refit)
