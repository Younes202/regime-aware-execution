"""Build the CRSP extract that lets Younes rerun every CRSP table from his repository.

Iván decided on 18 December 2026 to share the CRSP data with Younes. The extract travels by a
private link, never through git: CRSP is licensed to CUNEF and Younes's repository is public. In
his repository it goes to code/data/crsp/, which is gitignored (see _paths.py).

The extract keeps only what the scripts read: years 2005--2025, the columns they use, US common
stocks on NYSE, Amex and Nasdaq (share codes 10 and 11, exchange codes 1--3), and SPY and QQQ with
their open prices (crsp_index.py). The stock scripts use 2005--2024 and apply the same filters
again, so the results do not change.

Run from the root of noax-research (Iván only, it reads the full CRSP files):
    python -m academic.papers.regime_execution.make_crsp_package [--out C:/data/regime_execution_crsp]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from ._paths import RAW
from .crsp_index import INDEX_YEARS, PERMNO

DSF = ["permno", "date", "ret", "prc", "vol", "shrout", "shrcd", "exchcd", "vwretd"]
HL = ["permno", "date", "askhi", "bidlo"]


def main(out: Path) -> None:
    etf = list(PERMNO.values())
    for sub in ("crsp_daily", "crsp_daily_highlow", "crsp_daily_open"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for y in INDEX_YEARS:
        d = pd.read_parquet(RAW / "crsp_daily" / f"dsf_{y}.parquet", columns=DSF)
        keep = (d.shrcd.isin([10, 11]) & d.exchcd.isin([1, 2, 3])) | d.permno.isin(etf)
        d = d[keep]
        d.to_parquet(out / "crsp_daily" / f"dsf_{y}.parquet", index=False)
        hl = pd.read_parquet(RAW / "crsp_daily_highlow" / f"hl_{y}.parquet", columns=HL)
        hl = hl[hl.permno.isin(d.permno.unique())]
        hl.to_parquet(out / "crsp_daily_highlow" / f"hl_{y}.parquet", index=False)
        op = pd.read_parquet(RAW / "crsp_daily_open" / f"open_{y}.parquet",
                             columns=["permno", "date", "openprc"])
        op[op.permno.isin(etf)].to_parquet(out / "crsp_daily_open" / f"open_{y}.parquet", index=False)
        print(y, len(d), len(hl))
    (out / "README.txt").write_text(
        "CRSP daily extract for 'Impact Elasticity and the Value of Regime Information in Optimal\n"
        "Execution' (Blanco and Sghyer). CRSP is licensed to CUNEF Universidad through WRDS: use it\n"
        "only for this paper, do not share it and never commit it to git.\n\n"
        "Put this folder at code/data/crsp/ in regime-aware-execution (gitignored), so that it holds\n"
        "crsp_daily/, crsp_daily_highlow/ and crsp_daily_open/. Then, from code/:\n"
        "    python -m blanco.regimes_crsp            (needs hmmlearn)\n"
        "    python -m blanco.crsp_beta_panel --rebuild\n"
        "    python -m blanco.value_map --rebuild\n"
        "    python -m blanco.regime_beta --rebuild\n"
        "    python -m blanco.basket_map --rebuild\n"
        "    python -m blanco.replay --refit           (needs hmmlearn)\n"
        "    python -m blanco.theory_check\n"
        "    python -m blanco.note_tables\n", encoding="utf-8")
    z = shutil.make_archive(str(out), "zip", root_dir=out)
    print("zip:", z, round(Path(z).stat().st_size / 2**20), "MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("C:/data/regime_execution_crsp"))
    main(ap.parse_args().out)
