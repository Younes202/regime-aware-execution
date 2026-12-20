"""RQ3 training: PPO with domain randomisation over impact level, liquidity exponent beta,
regime persistence and volatility (rae.misspec.randomized_market). Same env, reward and
hyper-parameters as the RQ2 agents, so the only difference is the training distribution.

Usage: python step5_rq3_train_robust.py [timesteps] [n_seeds]   -> models/ppo_robust_seed*.zip
"""
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from rae.env import ExecutionEnv  # noqa: E402
from rae.execution import _stationary  # noqa: E402
from rae.misspec import randomized_market  # noqa: E402
from rae.rq1 import BETA_BASE, build  # noqa: E402

TIMESTEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
FIRST_SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0   # to add seeds without retraining old ones
MOD = ROOT / "models"; MOD.mkdir(exist_ok=True)

hmm, pi, prog, mkt, em = build("SPY", K=4, days=5, beta=BETA_BASE, drift=False)
sig_d = hmm.daily_vol
sig_bar = float(np.sqrt(np.sum(_stationary(hmm.transmat) * sig_d ** 2)))
sampler = randomized_market(mkt, sig_d, sig_bar)

t0 = time.time()
for seed in range(FIRST_SEED, FIRST_SEED + N_SEEDS):
    venv = DummyVecEnv([lambda i=i: ExecutionEnv(mkt, prog, em, market_sampler=sampler, seed=5000 + 1000 * seed + i)
                        for i in range(8)])
    model = PPO("MlpPolicy", venv, n_steps=520, batch_size=520, n_epochs=10, gamma=1.0, gae_lambda=0.95,
                learning_rate=3e-4, ent_coef=0.0, clip_range=0.2, policy_kwargs=dict(net_arch=[64, 64]),
                seed=100 + seed, verbose=0)
    model.learn(total_timesteps=TIMESTEPS)
    model.save(MOD / f"ppo_robust_seed{seed}")
    print(f"robust seed {seed} trained ({time.time()-t0:.0f}s)", flush=True)
