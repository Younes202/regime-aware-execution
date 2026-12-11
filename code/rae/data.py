"""Daily market data for regime estimation.

Data source: Yahoo Finance through yfinance (free). Cached to code/data/<ticker>.csv so
results are reproducible offline once downloaded.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_daily(ticker: str = "SPY", start: str = "2005-01-01", end: str = "2026-11-30",
               refresh: bool = False) -> pd.DataFrame:
    """Return daily OHLCV with a DatetimeIndex (cached)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{ticker}_{start}_{end}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    df = pd.DataFrame()
    try:
        import yfinance as yf

        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    except Exception:
        df = pd.DataFrame()
    if df is None or len(df) == 0:
        df = _yahoo_chart(ticker, start, end)
        df = df.loc[df.index < pd.Timestamp(end)]   # end is exclusive, as in yfinance
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if len(df) == 0:
        raise RuntimeError(f"no data downloaded for {ticker}")
    df.to_csv(path)
    return df


def _yahoo_chart(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fallback: Yahoo Finance v8 chart endpoint, prices adjusted by adjclose/close."""
    import json

    local = DATA_DIR / f"{ticker}_chart.json"   # saved by the download step (PowerShell)
    if local.exists():
        js = json.loads(local.read_text())
    else:
        import requests

        p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
        p2 = int(pd.Timestamp(end, tz="UTC").timestamp())
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
               f"?period1={p1}&period2={p2}&interval=1d&events=div,split")
        js = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60).json()
    res = js["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", q["close"])
    idx = pd.to_datetime(res["timestamp"], unit="s").normalize()
    raw = pd.DataFrame({"Open": q["open"], "High": q["high"], "Low": q["low"],
                        "Close": q["close"], "Volume": q["volume"], "Adj": adj}, index=idx).dropna()
    f = raw["Adj"] / raw["Close"]
    out = raw[["Open", "High", "Low", "Close"]].mul(f, axis=0)
    out["Volume"] = raw["Volume"]
    out.index.name = "Date"
    return out


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Features used by the HMM.

    r      : daily log return of the close
    lgk    : log of the Garman-Klass daily volatility estimate (range-based, much less
             noisy than |r|; see Garman & Klass 1980)
    """
    o, h, l, c = (np.log(df[k]) for k in ("Open", "High", "Low", "Close"))
    r = c.diff()
    gk_var = 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2
    gk_var = gk_var.clip(lower=1e-10)
    out = pd.DataFrame({"r": r, "lgk": 0.5 * np.log(gk_var)}, index=df.index).dropna()
    return out
