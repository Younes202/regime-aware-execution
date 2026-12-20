"""Where Younes's code, the CRSP data and the stock-level intermediates live.

The same scripts run in two places:
  * noax-research, academic/papers/regime_execution/ (Ivan), with Younes's repository cloned
    next to noax-research as ../regime-aware-execution;
  * regime-aware-execution, code/blanco/ (Younes), next to his rae package.

In regime-aware-execution the CRSP files go in code/data/crsp/ and the intermediates in
code/data/crsp_work/. code/data/ is gitignored there, and the data must stay out of git: CRSP is
licensed to CUNEF and the repository is public. Environment variables override the defaults:
RAE_DIR (root of regime-aware-execution), CRSP_DIR (folder with crsp_daily/ and
crsp_daily_highlow/) and CRSP_WORK_DIR (intermediates).
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
IN_RAE = (HERE.parent / "rae").is_dir()           # code/blanco sits next to code/rae

if os.environ.get("RAE_DIR"):
    RAE = Path(os.environ["RAE_DIR"])
elif IN_RAE:
    RAE = HERE.parents[1]
else:
    RAE = HERE.parents[3] / "regime-aware-execution"

if os.environ.get("CRSP_DIR"):
    RAW = Path(os.environ["CRSP_DIR"])
elif IN_RAE:
    RAW = RAE / "code" / "data" / "crsp"
else:
    RAW = Path(os.environ.get("FUNCAS_RAW_DIR", "C:/data/funcas_raw"))

if os.environ.get("CRSP_WORK_DIR"):
    WORK = Path(os.environ["CRSP_WORK_DIR"])
elif IN_RAE:
    WORK = RAE / "code" / "data" / "crsp_work"
else:
    WORK = Path(os.environ.get("FUNCAS_WORK_DIR", "C:/data/funcas_work")) / "regime_beta"
