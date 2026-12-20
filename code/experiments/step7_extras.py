"""Extra analyses for the long report.

(a) Value of regime information vs urgency dispersion: fine grid of beta in [0, 2] (5-day program)
(b) Filter diagnostics on SPY: filtered vs smoothed regimes, confusion matrix, crisis episodes and
    detection lag
(c) Per-regime results for 10- and 20-day programs (base case)
(d) Shrinkage policy: f = w * f_RAC + (1 - w) * f_AC, w in {0.25, 0.5, 0.75}, in key RQ3 markets
(e) What PPO learned: sell fractions of PPO vs the DP when one regime is known with certainty

Outputs: results/extra_*.csv, figures/extra_*.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from blanco.crsp_index import load_daily  # noqa: E402
from rae.data import features  # noqa: E402
from rae.env import fraction_from_action  # noqa: E402
from rae.execution import _stationary, collapse, sell_fractions, simulate  # noqa: E402
from rae.misspec import true_market  # noqa: E402
from rae.regimes import forward_filter  # noqa: E402
from rae.rq1 import BETA_BASE, BURN_IN, boot_saving, build, mv, policies_for, regime_fit  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
NAMES = ["Calm", "Normal", "Stressed", "Crisis"]

# ------------------------------------------------------------------ (a) kappa dispersion
rows = []
for beta in np.round(np.arange(0, 2.01, 0.25), 2):
    hmm, pi, prog, mkt, em = build("SPY", 4, 5, float(beta), False)
    lam_bps = prog.lam * prog.X * prog.S0 / 1e4
    kappa2 = prog.lam * mkt.s ** 2 / mkt.eta
    disp = float(np.sqrt(kappa2.max() / kappa2.min()))          # ratio of max to min urgency
    cv = float(np.sqrt(np.sum(pi * (np.sqrt(kappa2) - np.sum(pi * np.sqrt(kappa2))) ** 2)) / np.sum(pi * np.sqrt(kappa2)))
    pols = policies_for(mkt, prog, pi, em, float(beta))
    pols = {k: pols[k] for k in ("AC-uncond", "RAC-filtered", "RAC-oracle")}
    sim = simulate(mkt, prog, pols, n_paths=30_000, emission=em, burn_in=BURN_IN, seed=31)
    cr = sim.start_regime == 3
    r = {"beta": beta, "kappa_ratio_max_min": disp, "kappa_cv": cv}
    for sub, m in (("all", np.ones(len(cr), bool)), ("crisis", cr)):
        for pol in ("RAC-filtered", "RAC-oracle"):
            est, lo, hi = boot_saving(sim.shortfall["AC-uncond"][m], sim.shortfall[pol][m], lam_bps, n_boot=150)
            r[f"{sub}_{pol}"] = est; r[f"{sub}_{pol}_lo"] = lo; r[f"{sub}_{pol}_hi"] = hi
    rows.append(r); print("beta", beta, "ratio %.2f" % disp, "crisis %.2f" % r["crisis_RAC-filtered"], flush=True)
ka = pd.DataFrame(rows); ka.to_csv(RES / "extra_kappa_grid.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for pol, mk in (("RAC-filtered", "o-"), ("RAC-oracle", "s--")):
    for a, sub in zip(ax, ("crisis", "all")):
        a.errorbar(ka.kappa_ratio_max_min, ka[f"{sub}_{pol}"],
                   yerr=[ka[f"{sub}_{pol}"] - ka[f"{sub}_{pol}_lo"], ka[f"{sub}_{pol}_hi"] - ka[f"{sub}_{pol}"]],
                   fmt=mk, capsize=3, label=pol)
for a, sub in zip(ax, ("crisis starts", "all paths")):
    a.axhline(0, color="grey", lw=0.8); a.set_xlabel("urgency dispersion  max kappa(z) / min kappa(z)")
    a.set_ylabel("saving vs classic AC (%)"); a.set_title(f"Value of regime information, {sub}"); a.legend(fontsize=8)
for x, b in zip(ka.kappa_ratio_max_min, ka.beta):
    ax[0].annotate(f"beta={b:g}", (x, ka.loc[ka.beta == b, "crisis_RAC-filtered"].iloc[0]), fontsize=7,
                   textcoords="offset points", xytext=(4, 4))
fig.tight_layout(); fig.savefig(FIG / "extra_kappa_dispersion.png", dpi=150)

# ------------------------------------------------------------------ (b) filter diagnostics
df = load_daily("SPY"); F = features(df); X = F[["r", "lgk"]].to_numpy()
hm = regime_fit("SPY", 4)
filt = forward_filter(hm, X)
# forward-backward smoothing (uses future data; for diagnostics only)
logB = np.column_stack([multivariate_normal(hm.means[j], hm.covars[j]).logpdf(X) for j in range(4)])
logT = np.log(hm.transmat + 1e-300); n = len(X)
la = np.empty((n, 4)); lb = np.zeros((n, 4))
a = np.log(hm.startprob + 1e-300) + logB[0]; la[0] = a
for t in range(1, n):
    la[t] = logsumexp(la[t - 1][:, None] + logT, axis=0) + logB[t]
for t in range(n - 2, -1, -1):
    lb[t] = logsumexp(logT + (logB[t + 1] + lb[t + 1])[None, :], axis=1)
g = la + lb; g -= logsumexp(g, axis=1, keepdims=True); smooth = np.exp(g)
zf, zs = filt.argmax(1), smooth.argmax(1)
conf = pd.crosstab(pd.Series(zs, name="smoothed").map(dict(enumerate(NAMES))),
                   pd.Series(zf, name="filtered").map(dict(enumerate(NAMES))), normalize="index")
conf = conf.loc[NAMES, NAMES]; conf.to_csv(RES / "extra_filter_confusion.csv")
print("\nfilter vs smoothed (row-normalised):\n", conf.round(3))
# crisis episodes from smoothed path (>= 5 days), detection lag of the filter (P>0.5)
dates = F.index; ep = []
in_c = zs == 3; t = 0
while t < n:
    if in_c[t]:
        s = t
        while t < n and in_c[t]:
            t += 1
        e = t - 1
        if e - s + 1 >= 5:
            hit = np.where(filt[s:e + 1, 3] > 0.5)[0]
            ep.append({"start": dates[s].date(), "end": dates[e].date(), "days": e - s + 1,
                       "filter_lag_days": int(hit[0]) if len(hit) else np.nan,
                       "share_days_filter_crisis": float((filt[s:e + 1, 3] > 0.5).mean())})
    else:
        t += 1
ep = pd.DataFrame(ep); ep.to_csv(RES / "extra_crisis_episodes.csv", index=False)
print("\ncrisis episodes:\n", ep.to_string(index=False))

# ------------------------------------------------------------------ (c) per-regime, 10 and 20 days
rows = []
for days in (5, 10, 20):
    hmm, pi, prog, mkt, em = build("SPY", 4, days, BETA_BASE, False)
    lam_bps = prog.lam * prog.X * prog.S0 / 1e4
    pols = policies_for(mkt, prog, pi, em)
    sim = simulate(mkt, prog, pols, n_paths=40_000, emission=em, burn_in=BURN_IN, seed=41)
    for z in range(4):
        m = sim.start_regime == z
        for name in pols:
            sf = sim.shortfall[name][m]
            rows.append({"days": days, "start": NAMES[z], "policy": name, "mv_bps": mv(sf, lam_bps),
                         "mean_bps": sf.mean(), "std_bps": sf.std(ddof=1), "n": int(m.sum())})
pr = pd.DataFrame(rows); pr.to_csv(RES / "extra_per_regime_horizons.csv", index=False)
print("\nper regime MV (bps):\n", pr.pivot_table(index=["days", "start"], columns="policy", values="mv_bps").round(2))

# ------------------------------------------------------------------ (d) shrinkage policy
hmm, pi, prog, mkt, em = build("SPY", 4, 5, BETA_BASE, False)
lam_bps = prog.lam * prog.X * prog.S0 / 1e4
sig_d = hmm.daily_vol; sig_bar = float(np.sqrt(np.sum(_stationary(hmm.transmat) * sig_d ** 2)))
f_rac = sell_fractions(mkt, prog); f_unc = sell_fractions(collapse(mkt, pi), prog)[:, :1]
rows = []
for sc in ("base", "impact_x0.5", "impact_x2", "beta0", "beta2", "persist_short", "K5_true"):
    mt, et = true_market(sc, mkt, em, sig_d, sig_bar)
    P = {"AC-uncond": {"kind": "static", "f": f_unc[:, 0]}}
    for w in (0.25, 0.5, 0.75, 1.0):
        P[f"Shrink-{w:g}"] = {"kind": "filtered", "f": w * f_rac + (1 - w) * f_unc, "model": mkt, "emission": em}
    P["Oracle-true"] = {"kind": "oracle", "f": sell_fractions(mt, prog)}
    sim = simulate(mt, prog, P, n_paths=20_000, emission=et, burn_in=BURN_IN, seed=21)
    orc = mv(sim.shortfall["Oracle-true"], lam_bps)
    for name in P:
        if name != "Oracle-true":
            rows.append({"scenario": sc, "policy": name, "regret_pct": 100 * (mv(sim.shortfall[name], lam_bps) - orc) / orc})
sh = pd.DataFrame(rows); sh.to_csv(RES / "extra_shrinkage.csv", index=False)
sht = sh.pivot(index="scenario", columns="policy", values="regret_pct")
sht["worst"] = np.nan
print("\nshrinkage regret (%):\n", sht.round(2))
print("max regret per policy:\n", sh.groupby("policy").regret_pct.max().round(2))

# ------------------------------------------------------------------ (e) PPO policy map
from stable_baselines3 import PPO  # noqa: E402
model = PPO.load(ROOT / "models" / "ppo_seed2.zip", device="cpu")
M = prog.M
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
rows = []
for z in range(4):
    x = 1.0; xs_dp, xs_rl = [1.0], [1.0]
    x_rl = 1.0
    for k in range(M):
        p = np.eye(4)[z][None, :]
        f_dp = 1.0 if k == M - 1 else f_rac[k, z]
        obs = np.column_stack([[(M - k) / M], [x_rl], p]).astype(np.float32)
        a, _ = model.predict(obs, deterministic=True)
        f_rl = 1.0 if k == M - 1 else float(fraction_from_action(a[0, 0], k, M))
        rows.append({"regime": NAMES[z], "step": k, "f_dp": f_dp, "f_ppo": f_rl})
        x -= x * f_dp; x_rl -= x_rl * f_rl; xs_dp.append(x); xs_rl.append(x_rl)
    t = np.arange(M + 1) / prog.spd
    ax[z].plot(t, xs_dp, "k-", label="DP (regime known)"); ax[z].plot(t, xs_rl, "r--", label="PPO seed 2")
    ax[z].set_title(f"{NAMES[z]} regime"); ax[z].set_xlabel("days")
ax[0].set_ylabel("inventory left"); ax[0].legend(fontsize=8)
fig.suptitle("Inventory paths when the regime is known and fixed: what PPO learned vs the exact policy")
fig.tight_layout(); fig.savefig(FIG / "extra_ppo_policy_map.png", dpi=150)
pd.DataFrame(rows).to_csv(RES / "extra_ppo_policy_map.csv", index=False)
print("done")
