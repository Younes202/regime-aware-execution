"""Revision (point 5c): domain-randomised PPO that observes realised slippage.

Same market sampler, network, reward and hyper-parameters as step5 (PPO-robust); the only
change is the observation, which adds the running mean of log(realised / predicted slippage)
of the agent's own child orders (rae.env_cost). Measurement noise sd = NOISE_SD per order.

Usage: python step10_ppo_cost_aware.py [timesteps] [seed] [noise_sd]
       -> models/ppo_cost_seed{seed}.zip  (noise 0.5)  or  ppo_cost_n{noise}_seed{seed}.zip
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from rae.env_cost import CostAwareEnv  # noqa: E402
from rae.execution import _stationary  # noqa: E402
from rae.misspec import randomized_market  # noqa: E402
from rae.rq1 import BETA_BASE, build  # noqa: E402

TIMESTEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
NOISE_SD = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
MOD = ROOT / "models"; MOD.mkdir(exist_ok=True)
name = f"ppo_cost_seed{SEED}" if NOISE_SD == 0.5 else f"ppo_cost_n{NOISE_SD:g}_seed{SEED}"

hmm, pi, prog, mkt, em = build("SPY", K=4, days=5, beta=BETA_BASE, drift=False)
sig_d = hmm.daily_vol
sig_bar = float(np.sqrt(np.sum(_stationary(hmm.transmat) * sig_d ** 2)))
sampler = randomized_market(mkt, sig_d, sig_bar)

t0 = time.time()
venv = DummyVecEnv([lambda i=i: CostAwareEnv(mkt, prog, em, market_sampler=sampler, eta_assumed=mkt.eta,
                                             noise_sd=NOISE_SD, seed=9000 + 1000 * SEED + i) for i in range(8)])
model = PPO("MlpPolicy", venv, n_steps=520, batch_size=520, n_epochs=10, gamma=1.0, gae_lambda=0.95,
            learning_rate=3e-4, ent_coef=0.0, clip_range=0.2, policy_kwargs=dict(net_arch=[64, 64]),
            seed=100 + SEED, verbose=0, device="cpu")
model.learn(total_timesteps=TIMESTEPS)
model.save(MOD / name)
print(f"{name} trained, {TIMESTEPS} steps, {time.time()-t0:.0f}s", flush=True)
