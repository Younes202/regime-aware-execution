"""Cost-aware execution environment (revision, point 5c).

Same market, action and reward as `rae.env.ExecutionEnv`, but the agent also observes the
running mean, over the child orders it has executed so far in the program, of

    log( realised slippage / slippage predicted by the assumed model )
      = log( eta_true(Z_k) / sum_z p_k(z) eta_assumed(z) ) + noise_sd * N(0, 1),

i.e. what a desk's transaction-cost analysis reports in real time. The noise term is
measurement noise on the observation only; the costs paid are unchanged, so the agent and
the analytical policies still optimise exactly the same objective. With domain randomisation
over beta, this signal lets the agent infer whether impact in the current regime is higher
or lower than the assumed model says -- the information the base agents lacked.

Observation  [time left, inventory left, P(regime 1..K), mean log slippage ratio]   (3 + K,)
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

from .env import ExecutionEnv, fraction_from_action

SLIP_CLIP = 3.0


class CostAwareEnv(ExecutionEnv):
    def __init__(self, *args, eta_assumed: np.ndarray, noise_sd: float = 0.5, **kw):
        super().__init__(*args, **kw)
        K = self.base_mkt.K
        lo = np.r_[np.zeros(2 + K), -SLIP_CLIP].astype(np.float32)
        hi = np.r_[np.ones(2 + K), SLIP_CLIP].astype(np.float32)
        self.observation_space = spaces.Box(lo, hi, dtype=np.float32)
        self.eta_assumed, self.noise_sd = np.asarray(eta_assumed, float), float(noise_sd)

    def _obs(self):
        m = np.clip(self.slip_sum / max(self.slip_cnt, 1), -SLIP_CLIP, SLIP_CLIP)
        return np.r_[super()._obs(), m].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        self.slip_sum, self.slip_cnt = 0.0, 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        z, p, k, M = self.z, self.p.copy(), self.k, self.prog.M
        x_before = self.x
        n = x_before if k == M - 1 else x_before * float(fraction_from_action(float(np.asarray(action).ravel()[0]), k, M))
        if n > 1e-12:
            pred = float(p @ self.eta_assumed)
            self.slip_sum += np.log(self.mkt.eta[z] / pred) + self.noise_sd * self.rng.standard_normal()
            self.slip_cnt += 1
        return super().step(action)


def policy_fn_from_sb3_cost(model, M: int):
    """Wrap a cost-aware SB3 model as fn(k, x_frac, p, slip) for simulate(kind='rl_cost')."""
    def fn(k, x_frac, p, slip):
        obs = np.column_stack([np.full(len(x_frac), (M - k) / M), x_frac, p,
                               np.clip(slip, -SLIP_CLIP, SLIP_CLIP)]).astype(np.float32)
        a, _ = model.predict(obs, deterministic=True)
        return fraction_from_action(a[:, 0], k, M)
    return fn
