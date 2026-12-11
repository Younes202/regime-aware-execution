# Regime information in optimal execution

Code, results and paper for **"When Is Regime Information Worth Anything in Optimal Execution? Urgency Dispersion and the Volatility Elasticity of Impact"** (Younes Sghyer, working paper, December 2026).

📄 Paper: [`paper_v2/Sghyer_2026_Regime_Information_Optimal_Execution_revised.pdf`](paper_v2/Sghyer_2026_Regime_Information_Optimal_Execution_revised.pdf)
📄 Online appendix: [`paper_v2/Sghyer_2026_Regime_Information_Optimal_Execution_Online_Appendix.pdf`](paper_v2/Sghyer_2026_Regime_Information_Optimal_Execution_Online_Appendix.pdf)

The first version, "Regime-Aware Optimal Execution: Stochastic Control Benchmarks versus Reinforcement Learning under Model Misspecification", is kept in [`paper/`](paper/). The changes are listed in [`paper_v2/CHANGELOG_revision.md`](paper_v2/CHANGELOG_revision.md).

## What the paper does

A trader liquidates a large position over several days in a market whose volatility and liquidity switch between regimes. The paper asks when it is worth knowing the regime. Execution is simulated in a market calibrated to 22 years of daily S&P 500 (SPY) data, with four regimes estimated by a Gaussian hidden Markov model and used through a real-time filter.

**Main findings**

- Regime information is worth something only if the optimal urgency κ(z) = √(λσ(z)²/η(z)) differs across regimes. With impact proportional to σ^β, that dispersion is set by β, and it vanishes at β = 2.
- For programs that start in a crisis, the regime-aware policy saves about a third of the mean–variance cost at β = 0, 10–17% at β = 0.75–0.5, about 5–6% in the base case β = 1 and nothing at β = 2. Averaged over all programs the base-case saving is below 1%.
- Daily SPY and QQQ volume data imply β between about 0.25 and 0.9. These are ETF-level estimates, not estimates from actual orders.
- Errors in the regime structure cost little; errors in β do not. At a true β of 2 the policy designed at β = 1 has a regret of 17.6%, against 3.1% for classic Almgren–Chriss.
- A shrinkage weight chosen by minimax on separate tuning scenarios has a worst-case regret of 7.2% out of sample, against 9.1% for classic Almgren–Chriss and 19.7% for the full regime-aware policy (fresh paths).
- PPO agents become robust to β only when they observe their realised costs (median regret 2.3% at β = 2), and they pay about 3% for it when the model is right.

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
  title  = {When Is Regime Information Worth Anything in Optimal Execution? Urgency Dispersion and the Volatility Elasticity of Impact},
  year   = {2026},
  note   = {Working paper},
  url    = {https://github.com/Younes202/regime-aware-execution}
}
```

## License

Code: MIT (see `LICENSE`). Paper: © 2026 Younes Sghyer.
