"""Revision 2 (Blanco, 14 Dec, point 2): Section 5 on the criterion J.

Same designs and seeds as steps 2, 3 and 7, but the yardstick is the time-consistent criterion J
that every policy minimises. Savings over AC-uncond with 95% intervals from the paired per-path
differences in J (a mean, so a normal interval on the 20,000+ paired differences is exact enough
and replaces the bootstrap).

Outputs: results/rev2_J_base_by_regime.csv, rev2_J_kappa_grid.csv, rev2_J_horizon.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from rae.execution import simulate  # noqa: E402
from rae.rq1 import BETA_BASE, BURN_IN, build, policies_for  # noqa: E402

RES = ROOT / "results"
NAMES = ["Calm", "Normal", "Stressed", "Crisis"]


def saving(Jref, Jpol):
    d = Jref - Jpol
    est = 100 * d.mean() / Jref.mean()
    half = 100 * 1.96 * d.std(ddof=1) / np.sqrt(len(d)) / Jref.mean()
    return est, est - half, est + half


t0 = time.time()
# (a) base case by starting regime: step 2 design (50,000 paths, seed 7)
hmm, pi, prog, mkt, em = build("SPY", 4, 5, BETA_BASE, False)
pols = {k: v for k, v in policies_for(mkt, prog, pi, em).items() if k != "AC-start"}
sim = simulate(mkt, prog, pols, n_paths=50_000, emission=em, burn_in=BURN_IN, seed=7)
rows = []
for z, nm in list(enumerate(NAMES)) + [(None, "All")]:
    m = np.ones(len(sim.start_regime), bool) if z is None else sim.start_regime == z
    r = {"start": nm, "n": int(m.sum())}
    for p in pols:
        r[p] = sim.J[p][m].mean()
    r["saving_filtered"], r["lo"], r["hi"] = saving(sim.J["AC-uncond"][m], sim.J["RAC-filtered"][m])
    r["saving_ewma"], r["ewma_lo"], r["ewma_hi"] = saving(sim.J["AC-uncond"][m], sim.J["AC-EWMA"][m])
    r["saving_oracle"] = saving(sim.J["AC-uncond"][m], sim.J["RAC-oracle"][m])[0]
    rows.append(r)
pd.DataFrame(rows).to_csv(RES / "rev2_J_base_by_regime.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string(), f"\n[{time.time()-t0:.0f}s]", flush=True)

# (b) kappa / beta grid: step 7 design (30,000 paths, seed 31)
rows = []
for beta in np.round(np.arange(0, 2.01, 0.25), 2):
    hmm, pi, prog, mkt, em = build("SPY", 4, 5, float(beta), False)
    kappa2 = prog.lam * mkt.s ** 2 / mkt.eta
    P = policies_for(mkt, prog, pi, em, float(beta))
    P = {k: P[k] for k in ("AC-uncond", "AC-EWMA", "RAC-filtered", "RAC-oracle")}
    sim = simulate(mkt, prog, P, n_paths=30_000, emission=em, burn_in=BURN_IN, seed=31)
    cr = sim.start_regime == 3
    r = {"beta": beta, "kappa_ratio": float(np.sqrt(kappa2.max() / kappa2.min()))}
    for sub, m in (("all", np.ones(len(cr), bool)), ("crisis", cr)):
        for pol in ("AC-EWMA", "RAC-filtered", "RAC-oracle"):
            r[f"{sub}_{pol}"], r[f"{sub}_{pol}_lo"], r[f"{sub}_{pol}_hi"] = saving(sim.J["AC-uncond"][m], sim.J[pol][m])
    rows.append(r); print("beta", beta, f"[{time.time()-t0:.0f}s]", flush=True)
pd.DataFrame(rows).to_csv(RES / "rev2_J_kappa_grid.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string(), flush=True)

# (c) program length: step 3 design (30,000 paths, seed 11)
rows = []
for days in (5, 10, 20):
    for beta in (0.0, BETA_BASE, 2.0):
        hmm, pi, prog, mkt, em = build("SPY", 4, days, beta, False)
        P = policies_for(mkt, prog, pi, em, float(beta))
        P = {k: P[k] for k in ("AC-uncond", "RAC-filtered")}
        sim = simulate(mkt, prog, P, n_paths=30_000, emission=em, burn_in=BURN_IN, seed=11)
        cr = sim.start_regime == 3
        a = saving(sim.J["AC-uncond"], sim.J["RAC-filtered"])
        c = saving(sim.J["AC-uncond"][cr], sim.J["RAC-filtered"][cr])
        rows.append({"days": days, "beta": beta, "all": a[0], "crisis": c[0], "crisis_lo": c[1], "crisis_hi": c[2]})
        print(days, beta, f"[{time.time()-t0:.0f}s]", flush=True)
pd.DataFrame(rows).to_csv(RES / "rev2_J_horizon.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string(), flush=True)
