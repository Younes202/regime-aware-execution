# Regime-Aware Optimal Execution

Code, results and paper for **"Regime-Aware Optimal Execution: Stochastic Control Benchmarks versus Reinforcement Learning under Model Misspecification"** (Younes Sghyer, working paper, December 2026).

📄 Paper: [`paper/Sghyer_2026_Regime_Aware_Optimal_Execution.pdf`](paper/Sghyer_2026_Regime_Aware_Optimal_Execution.pdf)

**Revised version (December 2026, branch `revision-blanco`):** *"When Is Regime Information Worth Anything in Optimal Execution? Urgency Dispersion and the Volatility Elasticity of Impact"*: source in [`paper_v2/`](paper_v2/) (`main.tex` + online appendix `supplement.tex`), changes listed in [`paper_v2/CHANGELOG_revision.md`](paper_v2/CHANGELOG_revision.md). The original `paper/` is unchanged.

## What the paper does

A trader liquidates a large position over several days in a market whose volatility and liquidity switch between regimes. The paper

1. estimates four market regimes (calm, normal, stressed, crisis) with a Gaussian hidden Markov model on 22 years of daily S&P 500 (SPY) data;
2. solves the regime-switching discrete Almgren–Chriss problem exactly (quadratic value function, backward Riccati recursion per regime) and uses it through a real-time HMM filter;
3. compares it on common random numbers with classic Almgren–Chriss, TWAP and PPO reinforcement-learning agents;
4. stress-tests every policy in ten misspecified markets.

**Main findings**

- The value of regime information is governed by the dispersion of the optimal urgency κ(z) = √(λσ(z)²/η(z)) across regimes: about 1–2% of the mean–variance objective on average, about 5–10% when a program starts in a crisis (base case), up to 35–40% if liquidity does not deteriorate with volatility, and zero if impact scales with variance.
- With a correctly specified model, PPO learns a schedule within 0.2–1.7% of the analytical optimum but never beats it.
- The regime-aware policy is robust to errors in the regime structure (persistence, volatility level, number of regimes) but fragile to a wrong elasticity of impact to volatility. Domain-randomised PPO agents reduce this fragility only partly and unreliably (median regret 13.3%, range 10.6–30.6% over five seeds, vs 17.6% for the regime-aware policy) and lose to it in 42 of 55 agent–market comparisons. A shrinkage rule between the classic and regime-aware policies controls the worst case better (7.9% worst-case regret).

## Repository layout

```
code/rae/            library: data, HMM regimes, execution models + simulator, Gymnasium env, RQ helpers
code/experiments/    one script per experiment (step1 ... step13), each writes results/*.csv and figures/*.png
code/tests/          unit tests (regime-aware recursion reproduces closed-form Almgren-Chriss to 1e-9)
results/             all result tables (CSV/JSON)
figures/             all figures used in the paper
models/              trained PPO agents (Stable-Baselines3 .zip)
paper/               LaTeX source (main.tex, sections/, references.bib) and the compiled PDF (first version)
paper_v2/            revised paper: main.tex, supplement.tex (online appendix), sections/, change log
RESULTS_LOG.md       chronological log of every experiment and its numbers
```

## Reproducing the results

```bash
python -m venv .venv            # Python 3.12 recommended
.venv/Scripts/activate          # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
# for PyTorch CPU: pip install torch --index-url https://download.pytorch.org/whl/cpu

python code/tests/test_execution.py
python code/experiments/step1_regimes.py          # downloads SPY/QQQ daily data on first run
python code/experiments/step2_rq1.py
python code/experiments/step3_rq1_robust.py
python code/experiments/step4_rq2_rl.py 1500000 3 # ~10 min per seed on a laptop CPU
python code/experiments/step5_rq3_train_robust.py 2000000 5
python code/experiments/step6_rq3_eval.py
python code/experiments/step7_extras.py
python code/experiments/step8_descriptives.py
python code/experiments/step9_referee.py
# revision (paper_v2)
for s in 0 1 2 3 4; do python code/experiments/step10_ppo_cost_aware.py 2000000 $s; done  # cost-aware PPO
python code/experiments/step11_beta_grid_shrinkage.py     # beta grid, shrinkage weight chosen out of sample
python code/experiments/step11b_breakeven_metrics.py      # break-even beta (J and MV)
python code/experiments/step11c_fig_breakeven.py
python code/experiments/step12_beta_empirical.py          # direct estimates of beta from daily volume
python code/experiments/step13_eval_cost_aware.py         # stress test incl. cost-aware agents
```

**Data.** Daily SPY and QQQ prices (2005-01-01 to 2026-11-30) come from Yahoo Finance and are not redistributed here. `rae.data.load_daily` downloads them with `yfinance`; if that fails, save the JSON returned by `https://query1.finance.yahoo.com/v8/finance/chart/SPY?period1=1104537600&period2=1796083200&interval=1d&events=div,split` as `code/data/SPY_chart.json` (same for QQQ) and the loader will read it.

**Paper.** Build with any LaTeX distribution, e.g. [Tectonic](https://tectonic-typesetting.github.io): `cd paper && tectonic -X compile main.tex`. For the revision: `cd paper_v2 && pdflatex supplement && pdflatex main && bibtex main && pdflatex supplement && pdflatex main && pdflatex main` (the two documents cross-reference each other through `xr`).

## Citation

```
@misc{sghyer2026regime,
  author = {Sghyer, Younes},
  title  = {Regime-Aware Optimal Execution: Stochastic Control Benchmarks versus Reinforcement Learning under Model Misspecification},
  year   = {2026},
  note   = {Working paper},
  url    = {https://github.com/Younes202/regime-aware-execution}
}
```

## License

Code: MIT (see `LICENSE`). Paper: © 2026 Younes Sghyer.
