"""Referee checks (Dec 2026 review).

(1) Exact time-consistent objective J = E[sum(eta n^2 + lam s^2 y^2)], the criterion the DP and PPO
    minimise, next to the MV metric, for the base case (all policies incl. PPO-base).
(2) Out-of-sample HMM: estimate on 2005-2015, filter 2016-2025 with frozen parameters; compare
    regimes, crisis detection and agreement with the full-sample filter.
(3) BIC for K = 1..6.

Outputs: results/ref_J_base.csv, results/ref_oos_*.csv, results/ref_bic.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from blanco.crsp_index import load_daily  # noqa: E402
from blanco import replay  # noqa: E402
from rae.data import features  # noqa: E402
from rae.env import policy_fn_from_sb3  # noqa: E402
from rae.execution import simulate  # noqa: E402
from rae.regimes import forward_filter, select_k  # noqa: E402
from rae.rq1 import BETA_BASE, BURN_IN, build, mv, policies_for, regime_fit  # noqa: E402

RES = ROOT / "results"
NAMES = ["Calm", "Normal", "Stressed", "Crisis"]

# ------------------------------------------------------------------ (1) J vs MV, base case
hmm, pi, prog, mkt, em = build("SPY", 4, 5, BETA_BASE, False)
lam_bps = prog.lam * prog.X * prog.S0 / 1e4
pols = policies_for(mkt, prog, pi, em)
for s in range(3):
    pols[f"PPO-base-s{s}"] = {"kind": "rl", "fn": policy_fn_from_sb3(PPO.load(ROOT / "models" / f"ppo_seed{s}.zip", device="cpu"), prog.M),
                              "model": mkt, "emission": em}
sim = simulate(mkt, prog, pols, n_paths=50_000, emission=em, burn_in=BURN_IN, seed=7)
cr = sim.start_regime == 3
rows = []
for name in pols:
    J, sf = sim.J[name], sim.shortfall[name]
    se = J.std(ddof=1) / np.sqrt(len(J))
    rows.append({"policy": name, "EJ_bps": J.mean(), "EJ_se": se, "EJ_crisis_bps": J[cr].mean(),
                 "MV_bps": mv(sf, lam_bps), "MV_crisis_bps": mv(sf[cr], lam_bps)})
t = pd.DataFrame(rows).set_index("policy")
for c in ("EJ_bps", "EJ_crisis_bps", "MV_bps", "MV_crisis_bps"):
    t[c.replace("_bps", "") + "_saving_pct"] = 100 * (t.loc["AC-uncond", c] - t[c]) / t.loc["AC-uncond", c]
t["EJ_regret_vs_oracle_pct"] = 100 * (t["EJ_bps"] - t.loc["RAC-oracle", "EJ_bps"]) / t.loc["RAC-oracle", "EJ_bps"]
t.to_csv(RES / "ref_J_base.csv")
print(t.round(3).to_string())
# paired test: oracle vs filtered on J
d = sim.J["RAC-filtered"] - sim.J["RAC-oracle"]
print(f"\nJ(filtered) - J(oracle): {d.mean():.4f} bps, t = {d.mean()/(d.std(ddof=1)/np.sqrt(len(d))):.1f}")

# ------------------------------------------------------------------ (3) BIC K = 1..6
F = features(load_daily("SPY")); X = F[["r", "lgk"]].to_numpy()
_, bic = select_k(X, ks=(1, 2, 3, 4, 5, 6), seeds=10)
h4 = regime_fit("SPY", 4); bic.loc[4] = [h4.loglik, h4.bic]      # the frozen fit
bic.to_csv(RES / "ref_bic.csv"); print("\nBIC:\n", bic.round(1))

# ------------------------------------------------------------------ (2) out-of-sample HMM
split = pd.Timestamp("2016-01-01")
Xin, Xout = F.loc[F.index < split, ["r", "lgk"]].to_numpy(), F.loc[F.index >= split, ["r", "lgk"]].to_numpy()
h_in = replay.models(F, refit=False)["oos"]        # frozen 2005-2015 fit of the replay
h_full = regime_fit("SPY", 4)
par = pd.DataFrame({"regime": NAMES,
                    "vol_in_2005_15": 100 * h_in.daily_vol * np.sqrt(252), "vol_full": 100 * h_full.daily_vol * np.sqrt(252),
                    "dur_in": h_in.expected_duration(), "dur_full": h_full.expected_duration()})
par.to_csv(RES / "ref_oos_params.csv", index=False); print("\nparameters in-sample vs full:\n", par.round(2))
# filter the whole sample with the 2005-2015 parameters (real-time, frozen), evaluate on 2016-2025
p_oos = forward_filter(h_in, X)[F.index >= split]
p_full = forward_filter(h_full, X)[F.index >= split]
agree = float((p_oos.argmax(1) == p_full.argmax(1)).mean())
conf = pd.crosstab(pd.Series(p_full.argmax(1)).map(dict(enumerate(NAMES))).rename("full-sample filter"),
                   pd.Series(p_oos.argmax(1)).map(dict(enumerate(NAMES))).rename("2005-15 filter"), normalize="index")
conf.to_csv(RES / "ref_oos_confusion.csv")
print(f"\nagreement of most likely regime, 2016-2025: {agree:.3f}\n", conf.round(3))
dates = F.index[F.index >= split]
eps = [("2018-02-05", "2018-02-09"), ("2018-12-19", "2018-12-27"), ("2020-02-24", "2020-04-15"), ("2025-04-03", "2025-04-11")]
rows = []
for s, e in eps:
    m = (dates >= s) & (dates <= e)
    for lab, p in (("oos", p_oos), ("full", p_full)):
        hit = np.where(p[m, 3] > 0.5)[0]
        rows.append({"episode": f"{s}..{e}", "filter": lab, "lag_days": int(hit[0]) if len(hit) else np.nan,
                     "share_flagged": float((p[m, 3] > 0.5).mean())})
ep = pd.DataFrame(rows); ep.to_csv(RES / "ref_oos_episodes.csv", index=False)
print("\ncrisis detection, out-of-sample vs full-sample parameters:\n", ep.to_string(index=False))
