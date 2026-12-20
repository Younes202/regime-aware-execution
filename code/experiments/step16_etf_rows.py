"""Revision 3: the SPY and QQQ rows of the CRSP beta table, measured like the stocks.

Same monthly measures and 2SLS as blanco.crsp_beta_panel (2005-2024, Parkinson volatility instrumented
by the volatility of daily CRSP value-weighted returns within the month, year fixed effects), on one
ETF at a time. Two differences: volume is share volume, not turnover, because the shares outstanding
of an ETF change with creations and redemptions; and the standard errors are Newey-West (6 monthly
lags), because there is one series per regression.
Output: results/rev3_etf_rows.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from blanco._paths import RAW  # noqa: E402
from blanco.crsp_beta_panel import LN2x4, MIN_DAYS, YEARS  # noqa: E402
from blanco.crsp_index import CLEAN, PERMNO  # noqa: E402

LAGS = 6


def monthly(p: int) -> pd.DataFrame:
    parts = []
    for y in YEARS:
        d = pd.read_parquet(RAW / "crsp_daily" / f"dsf_{y}.parquet",
                            columns=["permno", "date", "ret", "prc", "vol", "vwretd"])
        mk = d.drop_duplicates("date").set_index("date").vwretd
        hl = pd.read_parquet(RAW / "crsp_daily_highlow" / f"hl_{y}.parquet", columns=["permno", "date", "askhi", "bidlo"])
        op = pd.read_parquet(RAW / "crsp_daily_open" / f"open_{y}.parquet", columns=["permno", "date", "openprc"])
        d = d[d.permno == p].merge(hl, on=["permno", "date"]).merge(op, on=["permno", "date"])
        parts.append(d.assign(vwretd=mk.reindex(d.date).to_numpy()))
    d = pd.concat(parts).sort_values("date")
    c, o = d.prc.abs(), d.openprc.abs()                   # cleaning rule of blanco.crsp_index
    lo, hi = np.minimum(o, c), np.maximum(o, c)
    lw = d.bidlo.where(d.bidlo >= (1 - CLEAN) * lo, lo); hg = d.askhi.where(d.askhi <= (1 + CLEAN) * hi, hi)
    d["pk2"] = np.log(hg / lw) ** 2 / LN2x4
    d["dv"] = c * d.vol; d["amh"] = d.ret.abs() / d.dv * 1e6
    g = d.groupby(d.date.dt.to_period("M"))
    m = pd.DataFrame({"n": g.ret.count(), "sig": np.sqrt(g.pk2.mean()), "mkt": g.vwretd.std(),
                      "vol": g.vol.mean(), "amh": g.amh.mean(), "dv": g.dv.mean()})
    return m[m.n >= MIN_DAYS]


def iv_nw(y, x, z, year):
    W = pd.DataFrame({"y": y, "x": x, "z": z}); W = W - W.groupby(year).transform("mean")
    zx = W.z @ W.x; b = (W.z @ W.y) / zx
    s = (W.z * (W.y - b * W.x)).to_numpy()
    v = s @ s + 2 * sum((1 - l / (LAGS + 1)) * (s[l:] @ s[:-l]) for l in range(1, LAGS + 1))
    return b, np.sqrt(v) / abs(zx), (W.z @ W.x) / (W.z @ W.z)


rows = []
for t, p in PERMNO.items():
    m = monthly(p); yr = m.index.year
    x, z = np.log(m.sig), np.log(m.mkt)
    r = {"asset": t, "months": len(m)}
    e, r["e_se"], r["first_stage"] = iv_nw(np.log(m.vol), x, z, yr)
    r["e"], r["beta_d05"], r["beta_d1"] = e, 1 - e / 2, 1 - e
    r["amihud_usd"], r["amihud_usd_se"], _ = iv_nw(np.log(m.amh), x, z, yr)
    r["amihud_sh"], r["amihud_sh_se"], _ = iv_nw(np.log(m.amh) + np.log(m.dv) - np.log(m.vol), x, z, yr)
    rows.append(r)
t = pd.DataFrame(rows); t.to_csv(ROOT / "results" / "rev3_etf_rows.csv", index=False); print(t.round(3).to_string())
