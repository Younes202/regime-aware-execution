# Impact elasticity and the value of regime information in optimal execution

Code, aggregate results and paper for **"Impact Elasticity and the Value of Regime Information in Optimal Execution"** (Iván Blanco and Younes Sghyer, working paper, December 2026).

📄 Paper: [`paper_v3/Blanco_Sghyer_2026_Impact_Elasticity_Regime_Information.pdf`](paper_v3/Blanco_Sghyer_2026_Impact_Elasticity_Regime_Information.pdf)
📄 Online appendix: [`paper_v3/Blanco_Sghyer_2026_Online_Appendix.pdf`](paper_v3/Blanco_Sghyer_2026_Online_Appendix.pdf)

This is a working draft (21 December 2026) and will change. The first version of the paper, "Regime-Aware Optimal Execution: Stochastic Control Benchmarks versus Reinforcement Learning under Model Misspecification", is kept in [`paper/`](paper/); the second version is in the git history (`paper_v2/`, before 21 December 2026).

## What the paper does

A trader liquidates a large position over several days in a market whose volatility and liquidity switch between regimes. The paper asks when it is worth knowing the regime. Four regimes are estimated by a Gaussian hidden Markov model on daily SPY data from CRSP, 2005–2025, and used through a real-time filter.

**Main findings**

- Regime information is worth something only if the optimal urgency κ(z) = √(λσ(z)²/η(z)) differs across regimes. With impact proportional to σ^β, that dispersion is set by the elasticity β, and it vanishes at β = 2.
- β can be measured. On CRSP it is about 0.7 for SPY, QQQ and large stocks and rises to about 1 in the smallest size decile; it is close to stable across regimes.
- At β = 0.7 the regime-aware policy saves 3.0% of the expected execution cost on all programs and 8.0% for programs that start in a crisis. The value grows with stock size and with basket size: about 7% for one large stock and 14% for a basket of 20 in crisis starts.
- The policy stops beating classic Almgren–Chriss when the true β exceeds a break-even of about 1 + β̂/2, less a correction for regime switching (1.13 in simulation for β̂ = 0.7).
- Out of sample (estimated on 2005–2015, replayed on 2016–2025) the policy keeps about three quarters of the predicted value and the break-even holds. A schedule re-solved daily at an EWMA volatility forecast does about as well and stops paying at a similar β.
- With square-root impact the savings become ranges that depend on order size.

## Repository layout

```
code/rae/            library: data, HMM regimes, execution models + simulator, Gymnasium env, helpers
code/experiments/    simulation scripts (step1 ... step17), each writes results/*.csv and figures/*.png
code/blanco/         CRSP evidence: beta by size decile, value by size, baskets, beta across regimes,
                     out-of-sample replay, theory checks, non-linear impact (README inside)
code/tests/          unit tests (the regime-aware recursion reproduces closed-form Almgren-Chriss)
results/             aggregate result tables (CSV/JSON)
figures/             figures
models/              trained PPO agents (Stable-Baselines3 .zip)
paper_v3/            current paper: main.tex, supplement.tex (online appendix), sections/, tables/, PDFs
paper/               first version of the paper
RESULTS_LOG.md       chronological log of the experiments
```

## Data

Every number in the paper comes from CRSP daily data, 2005–2025 (2005–2024 for the stock panel). CRSP is licensed through WRDS and **cannot be redistributed, so this repository contains no CRSP data**, only code and aggregate results. A reader with a licence builds the extract described in [`code/blanco/README.md`](code/blanco/README.md) and places it in `code/data/crsp/`, which is ignored by git.

## Reproducing the results

```bash
python -m venv .venv            # Python 3.12 recommended
.venv/Scripts/activate          # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
# for PyTorch CPU: pip install torch --index-url https://download.pytorch.org/whl/cpu
export CRSP_DIR=code/data/crsp CRSP_WORK_DIR=code/data/crsp_work

python code/tests/test_execution.py
```

1. Run the CRSP scripts in `code/blanco/`, in the order given in its README (regimes first).
2. Run the simulation scripts in `code/experiments/` in numerical order, `step1_regimes.py` to `step17_replay_breakeven.py`. PPO training (`step4`, `step5`, `step10`) takes the longest, about 30–40 minutes per agent on a laptop CPU.

Tables in the Online Appendix map every table and figure to the script that produces it. All results use one maximum-likelihood fit of the four-state model, stored in `code/blanco/results`.

**Paper.** Build with any LaTeX distribution, e.g. [Tectonic](https://tectonic-typesetting.github.io), from `paper_v3/`: compile `supplement.tex`, then `main.tex`, then both again (the two documents cross-reference each other through `xr`).

## Citation

```
@misc{blanco2026impact,
  author = {Blanco, Iv{\'a}n and Sghyer, Younes},
  title  = {Impact Elasticity and the Value of Regime Information in Optimal Execution},
  year   = {2026},
  note   = {Working paper},
  url    = {https://github.com/Younes202/regime-aware-execution}
}
```

## License

Code: MIT (see `LICENSE`). Paper: © 2026 Iván Blanco and Younes Sghyer.
