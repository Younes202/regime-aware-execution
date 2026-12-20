"""RQ2: does a PPO agent trained in the calibrated simulator beat the regime-aware DP policy?

Base market: SPY, K=4, 5-day program, beta=0.7 (BETA_BASE), no drift.
Trains PPO (stable-baselines3) for each seed, then evaluates all policies on the SAME
30,000 simulated paths (common random numbers) with paired-bootstrap 95% CIs.

Usage: python step4_rq2_rl.py [timesteps] [n_seeds]
Outputs: results/rq2_summary.csv, results/rq2_learning_curves.csv, figures/rq2_*.png,
models/ppo_seed*.zip
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from rae.env import ExecutionEnv, policy_fn_from_sb3  # noqa: E402
from rae.execution import simulate  # noqa: E402
from rae.rq1 import BETA_BASE, BURN_IN, boot_saving, build, mv, policies_for  # noqa: E402

TIMESTEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
RES, FIG, MOD = ROOT / "results", ROOT / "figures", ROOT / "models"
MOD.mkdir(exist_ok=True)
TAG = "" if TIMESTEPS >= 1_000_000 else f"_{TIMESTEPS // 1000}k"     # short runs do not overwrite

hmm, pi, prog, mkt, em = build("SPY", K=4, days=5, beta=BETA_BASE, drift=False)
lam_bps = prog.lam * prog.X * prog.S0 / 1e4
check_env(ExecutionEnv(mkt, prog, em, seed=0))


class EpCost(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rows, self.buf = [], []

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if "episode" in info:
                self.buf.append(-info["episode"]["r"] * 10.0)       # back to bps (REWARD_SCALE)
        if len(self.buf) >= 200:
            self.rows.append({"timesteps": self.num_timesteps, "mv_cost_bps": float(np.mean(self.buf))})
            self.buf = []
        return True

    def _on_training_end(self):
        if self.buf:
            self.rows.append({"timesteps": self.num_timesteps, "mv_cost_bps": float(np.mean(self.buf))})


from stable_baselines3.common.monitor import Monitor  # noqa: E402

curves, models = [], []
t0 = time.time()
for seed in range(N_SEEDS):
    venv = DummyVecEnv([lambda i=i: Monitor(ExecutionEnv(mkt, prog, em, seed=1000 * seed + i)) for i in range(8)])
    model = PPO("MlpPolicy", venv, n_steps=520, batch_size=520, n_epochs=10, gamma=1.0, gae_lambda=0.95,
                learning_rate=3e-4, ent_coef=0.0, clip_range=0.2, policy_kwargs=dict(net_arch=[64, 64]),
                seed=seed, verbose=0)
    cb = EpCost()
    model.learn(total_timesteps=TIMESTEPS, callback=cb)
    model.save(MOD / f"ppo_seed{seed}" if not TAG else f"short{TAG}_seed{seed}")
    for r in cb.rows:
        r["seed"] = seed
    curves += cb.rows
    models.append(model)
    print(f"seed {seed} trained in {time.time()-t0:.0f}s; last train MV cost {cb.rows[-1]['mv_cost_bps']:.2f} bps", flush=True)
pd.DataFrame(curves).to_csv(RES / f"rq2_learning_curves{TAG}.csv", index=False)

# ---------------------------------------------------------------- evaluation on common paths
pols = policies_for(mkt, prog, pi, em)
for s, m in enumerate(models):
    pols[f"PPO-seed{s}"] = {"kind": "rl", "fn": policy_fn_from_sb3(m, prog.M), "model": mkt, "emission": em}
sim = simulate(mkt, prog, pols, n_paths=30_000, emission=em, burn_in=BURN_IN, seed=11)

K = mkt.K
crisis = sim.start_regime == K - 1
rows = []
for name in pols:
    for subset, msk in (("all", np.ones(len(crisis), bool)), ("crisis", crisis)):
        sf = sim.shortfall[name][msk]
        est, lo, hi = boot_saving(sim.shortfall["AC-uncond"][msk], sf, lam_bps, n_boot=300)
        rows.append({"policy": name, "subset": subset, "mv_bps": mv(sf, lam_bps), "mean_bps": sf.mean(),
                     "std_bps": sf.std(ddof=1), "saving_vs_AC_pct": est, "ci_lo": lo, "ci_hi": hi})
summary = pd.DataFrame(rows)
summary.to_csv(RES / f"rq2_summary{TAG}.csv", index=False)
print(summary.pivot(index="policy", columns="subset", values="saving_vs_AC_pct").round(2))

# PPO vs RAC-filtered (paired)
for s in range(len(models)):
    for subset, msk in (("all", np.ones(len(crisis), bool)), ("crisis", crisis)):
        est, lo, hi = boot_saving(sim.shortfall["RAC-filtered"][msk], sim.shortfall[f"PPO-seed{s}"][msk], lam_bps)
        print(f"PPO-seed{s} vs RAC-filtered ({subset}): {est:+.2f}% [{lo:+.2f}, {hi:+.2f}]")

# ---------------------------------------------------------------- figures
cv = pd.DataFrame(curves)
fig, ax = plt.subplots(figsize=(7, 4))
for s, g in cv.groupby("seed"):
    ax.plot(g.timesteps, g.mv_cost_bps.rolling(5, min_periods=1).mean(), label=f"PPO seed {s}")
ref = summary[(summary.subset == "all")].set_index("policy")["mv_bps"]
ax.axhline(ref["RAC-filtered"], color="k", ls="--", label="RAC-filtered (eval)")
ax.set_xlabel("training steps"); ax.set_ylabel("train episode cost (MV criterion, bps)")
ax.set_title("PPO learning curves"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / f"rq2_learning_curves{TAG}.png", dpi=150)

fig, ax = plt.subplots(figsize=(8, 4.5))
t = np.arange(prog.M + 1) / prog.spd
for name in ["TWAP", "AC-uncond", "RAC-filtered"] + [f"PPO-seed{s}" for s in range(len(models))]:
    ax.plot(t, sim.inventory[name], label=name, lw=1.2 if name.startswith("PPO") else 1.8)
ax.set_xlabel("days"); ax.set_ylabel("mean inventory left"); ax.legend(fontsize=8)
ax.set_title("Average liquidation path: PPO vs analytical policies")
fig.tight_layout(); fig.savefig(FIG / f"rq2_inventory{TAG}.png", dpi=150)
print(f"done in {time.time()-t0:.0f}s")
