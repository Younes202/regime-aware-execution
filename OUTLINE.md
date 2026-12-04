# Regime-Aware Optimal Execution: Stochastic Control Benchmarks versus Reinforcement Learning under Model Misspecification

Author: Younes Sghyer (independent research, written as a master's-thesis-level paper aligned with the MSc in Financial Engineering, WorldQuant University).
Target: arXiv (q-fin.TR, cross-list q-fin.CP / cs.LG) + GitHub code; then ACM ICAIF (deadline ~Aug 2027) or *Quantitative Finance* / *Journal of Computational Finance*.
Length: **at least 40 pages** (Younes, 1 Dec 2026) = ~32 pages main text + ~10 pages appendix. References: 40–50.
Status: outline + first code and results (1 Dec 2026).

### Page budget (40+ pages)
| Part | Pages |
|---|---|
| Abstract, contents, list of figures/tables | 2 |
| 1. Introduction | 3 |
| 2. Literature review | 6 |
| 3. Model (price, impact, regimes, objective, DP solution) | 6 |
| 4. Data and calibration (SPY 2005–2026, HMM, BIC, impact) | 5 |
| 5. Methods and experimental design | 3 |
| 6. Results (RQ1, RQ2, RQ3, policy behaviour, robustness) | 9 |
| 7. Conclusion and future work | 2 |
| References | 3 |
| Appendix A–E (derivations, HMM, hyperparameters, extra tables, reproducibility) | 8 |
| **Total** | **~47** |

---

## Research question

When a trader must liquidate a large position over a short horizon, how much does it help to **know the market regime** (calm vs. stressed), and is a **reinforcement-learning** policy trained in a simulator better than the **closed-form stochastic-control** policy (Almgren–Chriss and its regime-switching extension) **once the simulator is wrong**?

Sub-questions:
1. **RQ1 (value of regime information).** How much implementation shortfall (mean and CVaR95) is saved by a regime-switching Almgren–Chriss policy compared with the classic constant-parameter one, when volatility and liquidity switch between regimes detected by a Hidden Markov Model?
2. **RQ2 (RL vs. control).** Does an RL agent (PPO / DQN) trained in a calibrated simulator beat the regime-aware analytical policy, and when?
3. **RQ3 (misspecification).** When the test market differs from the training simulator (wrong impact, wrong regime persistence, wrong volatility), which policy degrades least? Does training on an ensemble of simulators (domain randomisation) make RL robust?

## Contribution (what is new)
- A **regime-aware benchmark**: closed-form or numerically solved Almgren–Chriss with Markov-switching volatility/liquidity, regimes estimated by HMM on real data (links to the author's earlier HMM regime-detection research).
- A **fair, reproducible horse race** between this benchmark and RL, with the same simulator, same costs and statistical tests (Diebold–Mariano on per-episode shortfall).
- A **misspecification stress test**: performance when train and test markets differ, plus an ensemble-trained RL agent.
- Open code (Gymnasium environment + notebooks) so results can be reproduced.

---

## Chapter plan

### 1. Introduction (2–3 pages)
Why execution cost matters (it is often larger than the alpha); why regimes matter (liquidity dries up in stress); why RL is popular but fragile; the three RQs; summary of findings; roadmap.

### 2. Literature review (4–5 pages)
2.1 Optimal execution by stochastic control (Almgren–Chriss; Bertsimas–Lo; Obizhaeva–Wang; Gatheral; Guéant; Cartea–Jaimungal–Penalva).
2.2 Stochastic liquidity / regime switching in execution (Almgren 2012 stochastic liquidity and volatility; regime-switching execution papers) and regime models (Hamilton 1989; HMMs in finance).
2.3 RL for execution and market making (Nevmyvaka–Feng–Kearns 2006; Ning–Lin–Jaimungal; Spooner et al.; recent queue-reactive RL, arXiv 2511.15262; surveys by Hambly–Xu–Yang).
2.4 Model uncertainty and robustness (Cartea–Donnelly–Jaimungal, ambiguity aversion; domain randomisation / distributionally robust RL).
2.5 Gap: no paper combines HMM-estimated regimes on real data, a regime-aware analytical benchmark and an RL comparison under explicit misspecification.

### 3. Model (5–6 pages)
3.1 Price dynamics: arithmetic Brownian motion with regime-dependent volatility σ(Z_t); Z_t a continuous-time (or discrete-step) Markov chain with K = 2 or 3 states.
3.2 Market impact: temporary impact η(Z_t)·v (linear, then square-root variant), permanent impact γ·v.
3.3 Objective: minimise E[shortfall] + λ·Var[shortfall] (mean–variance), and a CVaR variant.
3.4 Benchmarks:
  - TWAP;
  - classic Almgren–Chriss (constant parameters, closed form);
  - regime-aware Almgren–Chriss: solve the HJB / dynamic programme with regime switching (Riccati-type system per regime, or backward induction on a grid). Give the 2-regime closed form or numerical scheme.
3.5 RL formulation: state (time left, inventory left, current regime probability from the HMM filter, recent volatility, spread), action (fraction of inventory to trade this step), reward (negative cost with risk penalty).

### 4. Data and calibration (3–4 pages)
4.1 Data: LOBSTER free sample files (Nasdaq stocks, 1 day, 5–10 levels) for impact and spread; daily/minute prices (e.g., yfinance / free minute data) for regime estimation over several years.
4.2 HMM estimation: Gaussian HMM on returns and realised volatility (and spread/volume if available); choose K by BIC; filtered regime probabilities as the online signal.
4.3 Impact calibration: temporary impact from LOBSTER (price change vs. traded volume), by regime where possible; literature values as fallback.
4.4 Simulator: regime-switching price + impact model, plus the misspecified variants used in RQ3.

### 5. Methods and experimental design (3 pages)
5.1 RL agents: PPO (stable-baselines3) and DQN with discretised actions; hyperparameters; training budget; seeds.
5.2 Evaluation: 10,000+ test episodes per setting; metrics = mean shortfall (bps), std, CVaR95, completion rate; Diebold–Mariano and bootstrap CIs.
5.3 Misspecification grid: impact ×{0.5, 1, 2}, regime persistence ×{shorter, longer}, volatility ×{0.8, 1.2}, wrong number of regimes.
5.4 Robust RL: domain randomisation over the grid during training.

### 6. Results (6–8 pages)
6.1 RQ1: value of regime information (table + shortfall distribution plots).
6.2 RQ2: RL vs. analytical benchmarks in the well-specified world.
6.3 RQ3: degradation under misspecification (heatmaps); ensemble-trained RL.
6.4 Policy behaviour: trading trajectories by regime (front-loading in calm, slowing in stress or the reverse, explained by the model).
6.5 Robustness checks: square-root impact, different λ, 3 regimes, different stocks.

### 7. Conclusion (1–2 pages)
Answers to the RQs, practical advice (when a desk should prefer the analytical policy), limitations (simulated market, no queue position, single asset), future work → PhD: generative order-book simulators, multi-asset execution, market making.

### Appendix
A. Derivation of the regime-switching Almgren–Chriss policy. B. HMM estimation details. C. Hyperparameters and training curves. D. Reproducibility (repo, seeds, versions).

---

## Code plan (GitHub: `regime-aware-execution`)
```
data/            download + LOBSTER sample loading
regimes/         HMM fit (hmmlearn), filtered probabilities
models/          almgren_chriss.py, regime_ac.py (DP / Riccati), impact calibration
env/             Gymnasium ExecutionEnv (regime-switching, misspecification switches)
agents/          PPO / DQN training (stable-baselines3)
experiments/     rq1.py, rq2.py, rq3.py → results/*.csv
paper/           LaTeX (arXiv template), figures
```

## Timeline (evenings, ~10 h/week)
| Weeks | Work |
|---|---|
| 1–2 | Literature reading (LITERATURE.md), notation, derivation of regime AC |
| 3–4 | HMM on real data, impact calibration on LOBSTER sample, simulator |
| 5–6 | Benchmarks coded and tested (TWAP, AC, regime AC) → RQ1 results |
| 7–9 | RL agents, RQ2, RQ3, robust RL |
| 10–11 | Writing chapters 1–7, figures |
| 12 | Review, arXiv submission, GitHub release |
Target: arXiv by **end of February / March 2027**, before most UK funded-PhD deadlines close and in time to attach to applications.

## Risks
- RL does not beat the analytical policy → still publishable (clear negative result + robustness lesson).
- Regime-switching AC has no closed form for the chosen variant → use backward induction on a grid (documented in appendix).
- LOBSTER sample is small → use it only for impact calibration; regimes come from multi-year minute/daily data.
