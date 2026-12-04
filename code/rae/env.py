"""Gymnasium environment for regime-aware optimal execution (RQ2 / RQ3).

Same market as rae.execution.simulate: regimes switch at day boundaries with the daily
transition matrix; the agent observes the real-time HMM filter, not the true regime.

Observation  [time left, inventory left, P(regime 1..K)]                     (2 + K,)
Action       a in [-1, 1]  ->  sell fraction  f = clip(f_twap(k) * exp(2a), 0, 1)
             where f_twap(k) = 1 / (M - k) is the TWAP fraction of what is left
             (a = 0 is TWAP; a = 1 sells ~7x faster, a = -1 ~7x slower). Last step sells all.
Reward       -(eta(z) n^2 + lam s(z)^2 y^2) in bps of notional, / REWARD_SCALE
             = the Almgren-Chriss mean-variance criterion, step by step, so the RL agent
             and the dynamic-programming benchmark optimise exactly the same objective.

`market_sampler` (optional) returns a fresh Market per episode: this is how RQ3 trains on
an ensemble of misspecified markets (domain randomisation).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .execution import Emission, Market, Program, _loglik, _obs_from_return, _stationary

REWARD_SCALE = 10.0


def fraction_from_action(a, k: int, M: int):
    f_twap = 1.0 / (M - k)
    return np.clip(f_twap * np.exp(2.0 * np.clip(a, -1.0, 1.0)), 0.0, 1.0)


class ExecutionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, mkt: Market, prog: Program, emission: Emission, filter_model: Market | None = None,
                 burn_in: int = 20, market_sampler=None, seed: int | None = None):
        super().__init__()
        self.base_mkt, self.prog, self.em = mkt, prog, emission
        self.filter_model = filter_model or mkt
        self.burn_in, self.market_sampler = burn_in, market_sampler
        K = mkt.K
        self.observation_space = spaces.Box(0.0, 1.0, shape=(2 + K,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.bps = 1e4 / (prog.X * prog.S0)

    # ---- filter helpers (single path)
    def _filter(self, p, o):
        prior = p @ self.filter_model.P
        a = np.log(prior + 1e-300) + _loglik(self.em, o[None, :])[0]
        a -= a.max()
        w = np.exp(a)
        return w / w.sum()

    def _obs(self):
        M = self.prog.M
        return np.concatenate([[(M - self.k) / M, self.x / self.prog.X], self.p]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.mkt = self.market_sampler(self.rng) if self.market_sampler else self.base_mkt
        K = self.mkt.K
        P = self.mkt.P
        z = self.rng.choice(K, p=_stationary(P))
        p = _stationary(self.filter_model.P)
        for _ in range(self.burn_in):                       # warm up the filter on past days
            L = np.linalg.cholesky(self.em.covars[z])
            o = self.em.means[z] + L @ self.rng.standard_normal(2)
            p = self._filter(p, o)
            z = self.rng.choice(K, p=P[z])
        self.z, self.p = z, p
        self.k, self.x, self.day_ret = 0, self.prog.X, 0.0
        return self._obs(), {}

    def step(self, action):
        prog, mkt = self.prog, self.mkt
        M, spd = prog.M, prog.spd
        z = self.z
        if self.k == M - 1:
            n = self.x
        else:
            n = self.x * float(fraction_from_action(float(np.asarray(action).ravel()[0]), self.k, M))
        y = self.x - n
        cost = mkt.eta[z] * n ** 2 + prog.lam * mkt.s[z] ** 2 * y ** 2
        reward = -cost * self.bps / REWARD_SCALE
        self.x = y
        self.day_ret += mkt.s[z] * self.rng.standard_normal() / prog.S0
        self.k += 1
        if self.k % spd == 0 and self.k < M:                # end of day: observe, filter, maybe switch
            u = self.rng.standard_normal()
            o = _obs_from_return(self.em, np.array([z]), np.array([self.day_ret]), np.array([u]))[0]
            self.p = self._filter(self.p, o)
            self.z = self.rng.choice(mkt.K, p=mkt.P[z])
            self.day_ret = 0.0
        terminated = self.k >= M
        return self._obs(), float(reward), terminated, False, {"cost_bps": cost * self.bps}


def policy_fn_from_sb3(model, M: int):
    """Wrap an SB3 model as the vectorised fn(k, x_frac, p) used by simulate(kind='rl')."""
    def fn(k, x_frac, p):
        obs = np.column_stack([np.full(len(x_frac), (M - k) / M), x_frac, p]).astype(np.float32)
        a, _ = model.predict(obs, deterministic=True)
        return fraction_from_action(a[:, 0], k, M)
    return fn
