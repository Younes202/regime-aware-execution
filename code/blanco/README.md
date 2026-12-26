# code/blanco — CRSP evidence, cross-section, baskets and out-of-sample replay

Scripts by Iván Blanco for *Impact Elasticity and the Value of Regime Information in Optimal
Execution* (Blanco and Sghyer). They sit next to the `rae` package and use its execution model,
its HMM features and its forward filter. Each one writes aggregate results to `results/`.

## Data

Every number in the paper comes from CRSP daily. CRSP is licensed to CUNEF Universidad through
WRDS, so **the data are not in this repository and must never be committed**. The authors have a
private extract (2005–2025, US common stocks, SPY and QQQ, only the columns the scripts use),
built by `make_crsp_package.py`. Unzip it into `code/data/crsp/`. That folder is covered by
`code/data/` in the repository's `.gitignore`. The scripts write stock-level intermediates to
`code/data/crsp_work/`, which is ignored too.

Only code and aggregate results (decile, regime or design level) are published here.

## Running

From `code/`, with Python 3.11 or later and numpy, pandas, scipy, pyarrow and hmmlearn:

```
python -m blanco.regimes_crsp
python -m blanco.crsp_beta_panel
python -m blanco.value_map
python -m blanco.regime_beta
python -m blanco.basket_map
python -m blanco.replay
python -m blanco.theory_check
python -m blanco.nonlinear_impact
python -m blanco.nonlinear_cross
python -m blanco.sensitivity
python -m blanco.replay_checks
python -m blanco.beta_checks
python -m blanco.spread_beta
python -m blanco.revision_checks mv        # and bp, exact, volmodel, volume, episodes
python -m blanco.math_checks
python -m blanco.implied_elasticity
python -m blanco.note_tables
python -m blanco.figures <output folder>   # add names to draw only some, e.g. paths urgency
```

Run them in this order: the first writes the regime parameters and filtered probabilities that the
others read, and `value_map` builds the volatility profiles used by `regime_beta` and
`basket_map`. The first run of the stock-level scripts builds the intermediates; `--rebuild`
forces it again. Environment variables `RAE_DIR`, `CRSP_DIR` and `CRSP_WORK_DIR` override the
default locations (see `_paths.py`).

## What each script produces

| Script | Paper | Output |
|---|---|---|
| `crsp_index.py` | data for all index results | SPY and QQQ from CRSP in the format of `rae.data.load_daily` (drop-in replacement for the Yahoo loader) |
| `regimes_crsp.py` | `tab:regimes` (step 1 on CRSP) | `regime_params.json`, `regime_probs.csv`, `regimes_bic.csv` |
| `crsp_beta_panel.py` | `tab:crsp` | `crsp_deciles.csv`, `crsp_panel_elasticities.csv`, `crsp_ps_beta.csv`, `crsp_summary.txt` |
| `regime_beta.py` | `tab:regimebeta`, OA `tab:regimevalue` | `regime_beta.csv`, `regime_beta_value.csv` |
| `value_map.py` | `tab:valuemap` | `value_map.csv`, `value_map_vols.csv` |
| `basket_map.py` | `tab:baskets`, OA `tab:basketmoments` | `basket_map.csv`, `basket_breakeven.csv`, `basket_moments.csv` |
| `replay.py` | `tab:replay`, `tab:replaywin`, `tab:breakevenhist`, OA `tab:replaygrid` | `replay.csv`, `replay_windows.csv`, `replay_hmm_*.json` |
| `theory_check.py` | checks of `tab:theory` and `tab:breakeven` | `theory_value.csv`, `theory_breakeven.csv`, `theory_switching.csv` |
| `nonlinear_impact.py` | robustness, impact cost proportional to n^p (p = 3/2), index | `nonlinear_check.csv`, `nonlinear_value.csv`, `nonlinear_breakeven.csv`, `nonlinear_breakeven_grid.csv` |
| `nonlinear_cross.py` | the same for size deciles, baskets and p = 1.75 and 1.6 | `nonlinear_powers.csv`, `nonlinear_deciles.csv`, `nonlinear_baskets.csv` |
| `sensitivity.py` | `tab:urgency`, `tab:baskets`, `tab:valuemap`, OA `tab:betamap` | `sens_urgency.csv`, `sens_baskets.csv`, `sens_crossimpact.csv`, `sens_filter.csv`, `sens_mapping.csv` |
| `replay_checks.py` | `tab:replay` (other volatility forecasts, crisis episodes, intervals) | `replay_checks.csv`, `replay_episodes.csv`, `replay_checks_text.json` |
| `beta_checks.py` | robustness of beta in the data section | `beta_checks_monthly.csv`, `beta_checks_regimes.csv` |
| `spread_beta.py` | OA `tab:liquidity`, panel A (bid-ask spread of Abdi and Ranaldo 2017) | `spread_beta.csv`, `spread_beta_null.csv` |
| `revision_checks.py mv` | OA `tab:mvexact` (exact mean-variance criterion) | `revision_mv.csv` |
| `revision_checks.py bp` | `tab:valuemap`, savings in basis points by order size | `revision_bp.csv` |
| `revision_checks.py exact` | break-even with switching regimes, by urgency; prints the gain from the estimated drift (Section 4) | `revision_exact.csv` |
| `revision_checks.py volmodel` | schedule in volume time in the simulated market (Section 5) | `revision_volmodel.csv` |
| `revision_checks.py volume` | `tab:replay`, schedules in volume time; the rule is in the docstring | `revision_volume.csv`, `revision_crisis_episodes.csv` |
| `revision_checks.py episodes` | crisis episodes in histories simulated from the frozen model (Section 5) | `revision_episodes.csv` |
| `math_checks.py` | conditions of the break-even results, regimes that switch faster than estimated, linear policy with its impact level recalibrated (Section 6.2) | printed; copy in `math_checks.txt` |
| `implied_elasticity.py` | elasticities implied by the estimates of Collin-Dufresne et al. (2020), Section 3 | `implied_elasticity.csv` |
| `figures.py` | all the figures of the paper and the Online Appendix, including `inventory_paths.png` and `urgency.png` | the PNG files, in the folder given |
| `floats.py` | title and notes of every table and figure, used by `note_tables.py` | none |
| `note_tables.py` | the LaTeX of all the tables above | `notes/tables_2026-12-18.tex` |
| `make_crsp_package.py` | none | the private CRSP extract (run by Iván only, from the full CRSP files) |

The HMM is fitted by maximum likelihood: hmmlearn's default prior on the covariances
(`covars_prior = 0.01`) is set to zero by `regimes_crsp.maximum_likelihood()`, which `replay.py
--refit` also uses (21 Dec). `notes/ml_refit.md` compares the results before and after, and
`notes/reframe_ewma.md` proposes how the replay result enters the paper.

`nonlinear_impact.py --p175 <beta> <X>` computes the cells for p = 1.75 that `nonlinear_powers.csv` does
not have (`nonlinear_p175_*.csv`).

The tables in the paper are generated by `note_tables.py` from the CSV files, never typed by hand.

To move your own scripts to CRSP, replace `from rae.data import load_daily` by
`from blanco.crsp_index import load_daily`; nothing else changes. Once step 1 is rerun with this
loader, its three output files should be identical to the ones `regimes_crsp.py` writes here.

The same scripts also run from Iván's research repository, where they were developed;
`_paths.py` resolves the locations in either place.
