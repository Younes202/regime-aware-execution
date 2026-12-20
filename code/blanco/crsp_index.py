"""Daily SPY and QQQ from CRSP, in the format of rae.data.load_daily.

All the data in the paper come from CRSP (Ivan, 18 December 2026). This loader replaces Yahoo
Finance for the index: it returns Open, High, Low, Close and Volume with a "Date" index, prices
adjusted for distributions as in the Yahoo loader, so rae.data.features and every script that uses
load_daily run unchanged.

  * Close is the CRSP total-return index (cumulative product of 1 + ret, distributions included);
    Open, High and Low are scaled by the same factor as Close, so intraday ratios are CRSP's own.
  * High and low are askhi and bidlo, open is openprc (all present for SPY and QQQ every day in
    2005-2025). One cleaning rule: a low more than 10% below min(open, close), or a high more than
    10% above max(open, close), is a recording error and is replaced by min(open, close) or
    max(open, close). In 2005-2025 it fires once, on SPY's low of 26 January 2006 (57.29, against
    about 126; the Yahoo low that day is 126.4).
  * Volume is CRSP vol in shares.

Sample: 3 January 2005 to 31 December 2025, the last day in our CRSP files.
"""
from __future__ import annotations

import pandas as pd

from ._paths import RAW

PERMNO = {"SPY": 84398, "QQQ": 86755}
INDEX_YEARS = range(2005, 2026)
CLEAN = 0.10


def load_daily(ticker: str = "SPY", start: str = "2005-01-01", end: str = "2026-01-01",
               report: bool = False) -> pd.DataFrame:
    p = PERMNO[ticker]
    parts = []
    for y in INDEX_YEARS:
        d = pd.read_parquet(RAW / "crsp_daily" / f"dsf_{y}.parquet",
                            columns=["permno", "date", "ret", "prc", "vol"])
        d = d[d.permno == p]
        hl = pd.read_parquet(RAW / "crsp_daily_highlow" / f"hl_{y}.parquet",
                             columns=["permno", "date", "askhi", "bidlo"])
        op = pd.read_parquet(RAW / "crsp_daily_open" / f"open_{y}.parquet",
                             columns=["permno", "date", "openprc"])
        d = d.merge(hl[hl.permno == p], on=["permno", "date"], how="left")
        parts.append(d.merge(op[op.permno == p], on=["permno", "date"], how="left"))
    d = pd.concat(parts).sort_values("date").set_index("date")
    d = d[(d.index >= pd.Timestamp(start)) & (d.index < pd.Timestamp(end))]
    c, o = d.prc.abs(), d.openprc.abs()
    h, l = d.askhi.abs(), d.bidlo.abs()
    lo, hi = pd.concat([o, c], axis=1).min(1), pd.concat([o, c], axis=1).max(1)
    bad_l, bad_h = l < (1 - CLEAN) * lo, h > (1 + CLEAN) * hi
    if report:
        for t in d.index[bad_l | bad_h]:
            print(f"{ticker} {t.date()}: high {h[t]:.2f} low {l[t]:.2f} open {o[t]:.2f} "
                  f"close {c[t]:.2f} -> cleaned")
    l, h = l.where(~bad_l, lo), h.where(~bad_h, hi)
    tr = (1 + d.ret.fillna(0)).cumprod()
    f = tr / c
    out = pd.DataFrame({"Open": o * f, "High": h * f, "Low": l * f, "Close": tr,
                        "Volume": d.vol.astype(float)})
    out.index.name = "Date"
    if out[["Open", "High", "Low", "Close"]].isna().any().any():
        raise ValueError(f"missing prices for {ticker}")
    return out
