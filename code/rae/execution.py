"""Optimal execution: classic and regime-switching Almgren-Chriss, plus a Monte Carlo simulator.

Setting (discrete time, sell program)
-------------------------------------
* Liquidate X shares over D trading days, `spd` steps per day, M = D*spd steps.
* Regime Z (from the HMM) changes only at day boundaries with the daily transition matrix P.
* Price: S_{k+1} = S_k + s(Z) * eps_{k+1} - gamma * n_k, with s(Z) the per-step price vol.
* Execution price of the n_k shares sold at step k: S_k - eta(Z) * n_k (linear temporary impact).
* Criterion (Almgren-Chriss mean-variance, sum of conditional variances, cf. Almgren 2012):
      min E[ sum_k eta(Z_k) n_k^2 + lam * sum_k s(Z_k)^2 y_k^2 ],   y_k = inventory after step k.

Regime-switching solution
-------------------------
The value function is quadratic, V_k(x, z) = A_k(z) x^2, with the backward recursion
      c_k(z)  = lam * s(z)^2 + sum_z' Pi_k(z, z') A_{k+1}(z')
      n*_k    = x * c_k(z) / (eta(z) + c_k(z))
      A_k(z)  = eta(z) c_k(z) / (eta(z) + c_k(z)),           A_{M-1}(z) = eta(z) (sell the rest)
where Pi_k = P at a day boundary and the identity inside a day. With one regime this is
exactly the discrete Almgren-Chriss solution.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Market:
    """Regime-dependent market parameters (per step, price units)."""
    s: np.ndarray          # (K,) per-step price volatility
    eta: np.ndarray        # (K,) temporary impact coefficient
    P: np.ndarray          # (K, K) daily transition matrix
    gamma: float = 0.0     # permanent impact
    drift: np.ndarray | None = None   # (K,) per-step price drift (0 = classic AC)

    @property
    def K(self) -> int:
        return len(self.s)


@dataclass
class Program:
    X: float = 1.0          # shares to sell
    S0: float = 100.0       # initial price
    days: int = 5
    spd: int = 13           # steps per day (30-minute bins in a 6.5h session)
    lam: float = 1e-3       # risk aversion

    @property
    def M(self) -> int:
        return self.days * self.spd


def sell_fractions(mkt: Market, prog: Program) -> np.ndarray:
    """f[k, z] = fraction of current inventory to sell at step k in regime z (regime-aware DP)."""
    M, K = prog.M, mkt.K
    A_next = mkt.eta.copy()                 # A_{M-1}
    f = np.ones((M, K))
    for k in range(M - 2, -1, -1):
        Pi = mkt.P if (k + 1) % prog.spd == 0 else np.eye(K)   # regime may change before step k+1
        c = prog.lam * mkt.s ** 2 + Pi @ A_next
        f[k] = c / (mkt.eta + c)
        A_next = mkt.eta * c / (mkt.eta + c)
    return f


def collapse(mkt: Market, w: np.ndarray) -> Market:
    """One-regime market with parameters averaged with weights w (for static benchmarks)."""
    s = np.sqrt(np.sum(w * mkt.s ** 2))
    eta = float(np.sum(w * mkt.eta))
    return Market(s=np.array([s]), eta=np.array([eta]), P=np.ones((1, 1)), gamma=mkt.gamma)


def ewma_fractions(var: np.ndarray, pol: dict, prog: Program) -> np.ndarray:
    """(M, n) classic AC fractions for one-regime markets at daily variances `var` (n,). The tail
    f[k:] is the solution for the remaining horizon, because the recursion starts at the end."""
    sig2 = pol["scale"] * var
    eta = pol["eta0"] * (sig2 / pol["sbar2"]) ** (pol["beta"] / 2)
    r = prog.lam * prog.S0 ** 2 * sig2 / prog.spd / eta
    f = np.ones((prog.M, len(var)))
    for k in range(prog.M - 2, -1, -1):
        c = r + f[k + 1]                    # A_{k+1} / eta = f_{k+1} in a one-regime market
        f[k] = c / (1 + c)
    return f


def ac_closed_form_check(eta: float, s: float, lam: float, M: int, X: float = 1.0) -> np.ndarray:
    """Inventory path of discrete Almgren-Chriss from the recursion (used in unit tests)."""
    mk = Market(s=np.array([s]), eta=np.array([eta]), P=np.ones((1, 1)))
    f = sell_fractions(mk, Program(X=X, days=1, spd=M, lam=lam))[:, 0]
    x, path = X, [X]
    for k in range(M):
        x -= x * f[k]
        path.append(x)
    return np.array(path)


# --------------------------------------------------------------------------- simulation
@dataclass
class Emission:
    """HMM emission for the daily observation (r, lgk) used by the real-time filter."""
    means: np.ndarray       # (K, 2)
    covars: np.ndarray      # (K, 2, 2)


@dataclass
class SimResult:
    shortfall: dict = field(default_factory=dict)      # policy -> (n_paths,) in bps of X*S0
    J: dict = field(default_factory=dict)              # policy -> (n_paths,) realised time-consistent
                                                       # criterion sum(eta n^2 + lam s^2 y^2), bps
    inventory: dict = field(default_factory=dict)      # policy -> (M+1,) mean inventory path
    start_regime: np.ndarray | None = None


def simulate(mkt_true: Market, prog: Program, policies: dict, n_paths: int = 20000,
             emission: Emission | None = None, burn_in: int = 20, seed: int = 0,
             start_dist: np.ndarray | None = None) -> SimResult:
    """Monte Carlo of all policies on the SAME random paths (common random numbers).

    policies: name -> dict(kind=..., ...):
        {"kind": "twap"}
        {"kind": "static", "f": (M,) fractions}                      one-regime AC
        {"kind": "oracle", "f": (M, K) fractions}                    knows the true regime
        {"kind": "filtered", "f": (M, K), "model": Market used by the filter (P),
                              "emission": Emission}                  uses HMM filter probs
        {"kind": "ewma", "decay", "scale", "sbar2", "eta0", "beta"}  AC re-solved at each close at an
                              EWMA volatility forecast (rq1.ewma_policy)
        {"kind": "start", "f_by_regime": (K, M)}                     AC tuned to regime at start
        {"kind": "rl_cost", "fn": fn(k, x_frac, p, slip), "eta_assumed": (K,), "noise_sd": float,
                              "model", "emission"}                   learned policy that also observes
                              the running mean of log(realised / predicted slippage) of its own child
                              orders; the measurement noise uses a separate random stream, so the
                              common random numbers of the other policies are unchanged
    """
    rng = np.random.default_rng(seed)
    K, M, spd = mkt_true.K, prog.M, prog.spd
    P = mkt_true.P
    pi0 = start_dist if start_dist is not None else _stationary(P)

    # ---- regime paths: burn-in days + execution days
    n_days = burn_in + prog.days
    Z = np.empty((n_paths, n_days), dtype=int)
    Z[:, 0] = rng.choice(K, size=n_paths, p=pi0)
    cumP = np.cumsum(P, axis=1)
    for d in range(1, n_days):
        u = rng.random(n_paths)
        Z[:, d] = (u[:, None] > cumP[Z[:, d - 1]]).sum(1).clip(max=K - 1)
    # to start execution in a regime drawn from pi0, re-anchor: execution day 0 regime
    z_exec = Z[:, burn_in:]                                       # (n, days)
    z_step = np.repeat(z_exec, spd, axis=1)                       # (n, M)

    eps = rng.standard_normal((n_paths, M))
    drift = mkt_true.drift if mkt_true.drift is not None else np.zeros(K)

    # ---- daily observations for the filter (burn-in days from the emission; execution
    # days use the realised intraday return plus a conditional draw of log range-vol)
    obs = None
    if emission is not None:
        obs = np.empty((n_paths, n_days, 2))
        for d in range(burn_in):
            z = Z[:, d]
            L = np.linalg.cholesky(emission.covars[z])
            obs[:, d] = emission.means[z] + np.einsum("nij,nj->ni", L, rng.standard_normal((n_paths, 2)))
        u_lgk = rng.standard_normal((n_paths, prog.days))

    res = SimResult(start_regime=z_exec[:, 0])
    for name, pol in policies.items():
        S = np.full(n_paths, prog.S0)
        x = np.full(n_paths, prog.X)
        cash = np.zeros(n_paths)
        Jcost = np.zeros(n_paths)
        inv_path = [prog.X]
        uses_filter = pol["kind"] in ("filtered", "rl", "rl_cost")
        if pol["kind"] == "rl_cost":
            rng_slip = np.random.default_rng(seed + 7919)
            slip_sum = np.zeros(n_paths); slip_cnt = np.zeros(n_paths)
        if uses_filter:
            p = _filter_burnin(pol, obs[:, :burn_in], n_paths)
        if pol["kind"] == "ewma":
            var = np.full(n_paths, pol["sbar2"] / pol["scale"])
            for d in range(burn_in):
                var = pol["decay"] * var + (1 - pol["decay"]) * np.exp(2 * obs[:, d, 1])
            f_ew = ewma_fractions(var, pol, prog)
        day_ret = np.zeros(n_paths)
        for k in range(M):
            z = z_step[:, k]
            if k == M - 1:
                n = x.copy()
            elif pol["kind"] == "twap":
                n = np.minimum(x, prog.X / M)
            elif pol["kind"] == "static":
                n = x * pol["f"][k]
            elif pol["kind"] == "ewma":
                n = x * f_ew[k]
            elif pol["kind"] == "oracle":
                n = x * pol["f"][k, z]
            elif pol["kind"] == "start":
                n = x * pol["f_by_regime"][z_exec[:, 0], k]
            elif pol["kind"] == "filtered":
                n = x * (p @ pol["f"][k])
            elif pol["kind"] == "rl":
                # learned policy: fn(k, x / X, regime probabilities) -> fraction of inventory
                n = x * np.clip(pol["fn"](k, x / prog.X, p), 0.0, 1.0)
            elif pol["kind"] == "rl_cost":
                slip = slip_sum / np.maximum(slip_cnt, 1.0)
                n = x * np.clip(pol["fn"](k, x / prog.X, p, slip), 0.0, 1.0)
            else:
                raise ValueError(pol["kind"])
            if pol["kind"] == "rl_cost":
                pred = p @ pol["eta_assumed"]
                o_slip = np.log(mkt_true.eta[z] / pred) + pol["noise_sd"] * rng_slip.standard_normal(n_paths)
                traded = n > 1e-12
                slip_sum += np.where(traded, o_slip, 0.0); slip_cnt += traded
            exec_px = S - mkt_true.eta[z] * n
            cash += n * exec_px
            x = x - n
            Jcost += mkt_true.eta[z] * n ** 2 + prog.lam * mkt_true.s[z] ** 2 * x ** 2
            inv_path.append(float(x.mean()))
            dS = drift[z] + mkt_true.s[z] * eps[:, k] - mkt_true.gamma * n
            S = S + dS
            day_ret += dS / prog.S0
            if (uses_filter or pol["kind"] == "ewma") and (k + 1) % spd == 0 and k < M - 1:
                d = (k + 1) // spd - 1
                # observation generated by the TRUE market's emission, filtered with the
                # policy's own (possibly misspecified) model inside _filter_step
                o = _obs_from_return(emission, z_exec[:, d], day_ret, u_lgk[:, d])
                if uses_filter:
                    p = _filter_step(pol, p, o)
                else:
                    var = pol["decay"] * var + (1 - pol["decay"]) * np.exp(2 * o[:, 1])
                    f_ew = ewma_fractions(var, pol, prog)
                day_ret = np.zeros(n_paths)
        res.shortfall[name] = 1e4 * (prog.X * prog.S0 - cash) / (prog.X * prog.S0)
        res.inventory[name] = np.array(inv_path)
        res.J[name] = 1e4 * Jcost / (prog.X * prog.S0)
    return res


def _stationary(P: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(P.T)
    p = np.real(v[:, np.argmin(np.abs(w - 1))])
    return p / p.sum()


def _loglik(em: Emission, o: np.ndarray) -> np.ndarray:
    K = len(em.means)
    out = np.empty((len(o), K))
    for j in range(K):
        d = o - em.means[j]
        inv = np.linalg.inv(em.covars[j])
        out[:, j] = -0.5 * np.einsum("ni,ij,nj->n", d, inv, d) - 0.5 * np.log(np.linalg.det(2 * np.pi * em.covars[j]))
    return out


def _filter_step(pol: dict, p: np.ndarray, o: np.ndarray) -> np.ndarray:
    prior = p @ pol["model"].P
    ll = _loglik(pol["emission"], o)
    a = np.log(prior + 1e-300) + ll
    a -= a.max(1, keepdims=True)
    w = np.exp(a)
    return w / w.sum(1, keepdims=True)


def _filter_burnin(pol: dict, obs: np.ndarray, n: int) -> np.ndarray:
    p = np.tile(_stationary(pol["model"].P), (n, 1))
    for d in range(obs.shape[1]):
        p = _filter_step(pol, p, obs[:, d])
    return p


def _obs_from_return(em: Emission, z: np.ndarray, r: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Daily observation (r, lgk): realised return r and lgk drawn from N(lgk | r, regime z)."""
    m, C = em.means[z], em.covars[z]
    cond_mean = m[:, 1] + C[:, 0, 1] / C[:, 0, 0] * (r - m[:, 0])
    cond_sd = np.sqrt(C[:, 1, 1] - C[:, 0, 1] ** 2 / C[:, 0, 0])
    return np.column_stack([r, cond_mean + cond_sd * u])


# --------------------------------------------------------------------------- metrics
def summarize(sf: np.ndarray, lam_bps: float | None = None) -> dict:
    q = np.quantile(sf, 0.95)
    out = {"mean_bps": sf.mean(), "std_bps": sf.std(ddof=1), "cvar95_bps": sf[sf >= q].mean(),
           "p95_bps": q}
    if lam_bps is not None:
        out["mv_objective"] = sf.mean() + lam_bps * sf.var(ddof=1)
    return out
