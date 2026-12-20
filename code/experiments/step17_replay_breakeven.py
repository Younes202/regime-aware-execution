"""Revision 3: true beta at which each policy designed at beta_hat stops beating classic AC, by root search:
in the 2016-2025 replay (regime-aware and EWMA) and in the exact recursion of the frozen 2005-2015 model.
Output: results/rev3_replay_breakeven.csv
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from blanco.crsp_index import load_daily  # noqa: E402
from blanco.replay import Calib, features, model_prediction, models, replay, saving  # noqa: E402

F = features(load_daily("SPY"))
hm = models(F, False)
cal = Calib(hm["oos"])
key = list(model_prediction(cal, 0.7, 0.7))
rows = []
for bh in (0.7, 1.0):
    cache = {}

    def J(b):
        if b not in cache:
            cache[b] = replay(F, hm, bh, b, "daily")
        return cache[b]
    for k in key:
        rows.append((bh, f"model: {k}", brentq(lambda b: model_prediction(cal, bh, b)[k], 0.8, 2.2, xtol=1e-3)))
    for pol in ("RAC", "AC-EWMA"):
        for nm, cr in (("all", False), ("crisis", True)):
            f = lambda b: saving(J(b), pol, (J(b).z_start == 3) if cr else None)
            rows.append((bh, f"replay {pol} {nm}", brentq(f, 0.8, 2.2, xtol=2e-3)))
out = pd.DataFrame(rows, columns=["beta_hat", "quantity", "breakeven"]).round(3)
out.to_csv(ROOT / "results" / "rev3_replay_breakeven.csv", index=False)
print(out.to_string(index=False))
