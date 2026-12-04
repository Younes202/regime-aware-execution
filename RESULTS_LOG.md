# Results log

How to run (from this folder):
```
.venv\Scripts\python.exe code\tests\test_execution.py
.venv\Scripts\python.exe code\experiments\step1_regimes.py
.venv\Scripts\python.exe code\experiments\step2_rq1.py
```
Data: Yahoo Finance daily SPY/QQQ 2005-01-04 → 2026-11-27, saved in `code/data/*_chart.json` (downloaded with PowerShell, because Python HTTP calls to Yahoo were refused on this machine; the loader reads the local file).

## 1 Dec 2026: Step 1, regimes (SPY, 5,510 days)
4-state Gaussian HMM on [daily log return, log Garman–Klass range volatility]; BIC: K=1 −23,087, K=2 −28,697, K=3 −30,413, **K=4 −31,014** (BIC still falling; K=4 kept for interpretability, K=5 as robustness).

| Regime | Ann. vol | Mean (bp/day) | Share of days | Expected duration |
|---|---|---|---|---|
| Calm | 7.9% | +13.4 | 41% | 12 days |
| Normal | 14.7% | +5.3 | 36% | 7 days |
| Stressed | 25.0% | −9.3 | 19% | 10 days |
| Crisis | 61.9% | −41.1 | 4% | 12 days |

Real-time (forward-filtered) crisis probability is high in 2008–09, Aug 2011, Mar 2020, 2022 and Apr 2025 (figures/regimes_spy.png).

## 1 Dec 2026: Unit tests
One-regime DP recursion = closed-form discrete Almgren–Chriss (max error < 1e-9); identical regimes give the classic policy; the stressed regime sells faster. All pass.

## 1 Dec 2026: Step 2, RQ1 (value of regime information), first run
Setting: sell X over 5 days, 13 steps/day; impact ∝ volatility (square-root law, 10% participation, Y=1 → TWAP ≈ 29 bp in the average market); risk aversion so that κT = 2 in the average market; 50,000 paths, common random numbers; start regime from the stationary distribution; 20 burn-in days for the filter.

Mean–variance objective (bps), lower is better:

| Start regime | TWAP | AC-uncond | AC-start | RAC-filtered | RAC-oracle |
|---|---|---|---|---|---|
| Calm | 26.21 | 25.11 | 24.84 | 24.62 | 24.61 |
| Normal | 51.94 | 49.70 | 48.94 | 49.01 | 48.92 |
| Stressed | 115.84 | 101.91 | 101.90 | 102.30 | 101.73 |
| **Crisis** | 527.14 | **415.59** | 388.23 | **390.98** | 387.95 |
| All paths | 72.70 | 64.90 | 64.61 | 64.39 | 64.28 |

First reading:
- Over all paths, regime information saves only ~0.8% of the objective (RAC-filtered vs AC-uncond): most days are calm/normal, where the classic policy is already close to optimal.
- **The value is concentrated in crisis starts: −5.9% (415.6 → 391.0 bp)**, and the real-time filter gets ~90% of the oracle's gain.
- AC-start ≈ RAC-oracle: regimes last 7–12 days, longer than the 5-day program, so knowing the starting regime captures most of the value. Expect a bigger gap for longer programs (test 10–20 days).
- Mean shortfall difference filtered vs uncond is not significant (−0.03 bp, t = −0.4): the gain comes from lower risk, not lower average cost.

To do next for RQ1: bootstrap CIs per regime; longer horizons (10, 20 days); impact NOT scaling with vol and impact scaling faster (liquidity dry-up); drift on (crisis mean −41 bp/day); K=3 and K=5; QQQ as second asset.

## 2 Dec 2026: Step 3, RQ1 robustness (27 configs, 30,000 paths each, paired bootstrap 95% CI)
Saving of RAC-filtered vs classic AC (mean-variance objective), all paths | crisis starts. Full table: results/rq1_robust.csv; figures/rq1_robust_heatmap.png, figures/rq1_horizon.png.

| Days | beta 0 (liquidity same in all regimes) | beta 1 (impact ∝ vol, base) | beta 2 (liquidity dries up) |
|---|---|---|---|
| 5 | 8.3% [7.4, 9.3] / **34.7%** [31.0, 37.8] | 0.8% [0.3, 1.2] / 5.7% [4.0, 7.1] | 1.4% / 0.0% (n.s.) |
| 10 | 13.4% / **40.0%** | 2.0% [1.3, 2.8] / 8.5% [6.7, 10.5] | 1.7% / −0.1% (n.s.) |
| 20 | 12.7% / **36.6%** | 1.4% [0.7, 2.1] / 6.1% [3.6, 8.1] | 1.9% / 0.5% |

With drift on (crisis loses ~41 bp/day): beta 0 → 14–32% all / 38–43% crisis; beta 1 → 3.6–12.3% all / 7.7–11.7% crisis; beta 2 → about 0 or slightly negative.
Other checks (beta 1, no drift), crisis starts: K=3 1.5–2.7%; K=5 7.3–9.7%; QQQ 4.1–6.0% (all CIs above 0).

Key insight for the paper: the value of regime information is governed by how much the AC urgency κ(z) = sqrt(λ σ(z)² / η(z)) differs across regimes. If impact grows like σ² (beta = 2), κ is the same in every regime and knowing the regime is worth ~nothing; if liquidity does not deteriorate (beta = 0), κ ∝ σ and the crisis saving reaches 35–40%. Empirically beta is closer to 1 (square-root law, impact ∝ σ), giving ~6–9% in crises and ~1–2% on average, more with negative crisis drift. The real-time filter delivers most of the oracle value. → Section 6.1 + a short proposition in Section 3 (κ-dispersion result).

## 2 Dec 2026: Step 4, RQ2 (PPO vs analytical policies), first run, 300k steps x 3 seeds
Environment: code/rae/env.py (obs = time left, inventory left, filtered regime probs; action = log-multiplier of the TWAP fraction; reward = per-step AC mean-variance cost, the same criterion as the DP). PPO (SB3 2.9, MLP 64x64, gamma 1, 8 envs). Evaluation on 30,000 common paths, bootstrap CIs. Results: results/rq2_summary_300k.csv.

Saving vs classic AC (MV objective): all paths | crisis starts
- RAC-filtered +0.78% | +5.70%; RAC-oracle +0.90% | +6.50%; TWAP −12.2% | −27.7%
- PPO seeds: −3.0 / −5.9 / −2.9% (all) | +2.9 / −0.7 / +3.2% (crisis)
- PPO vs RAC-filtered: −3.7% to −6.7% (all), significant.
Reading: PPO learns a sensible regime-dependent schedule (beats TWAP by far and beats classic AC in crisis starts for 2 of 3 seeds) but is still below the DP optimum; learning curves were still falling at 300k steps → re-run with 1.5M steps per seed (running).

## 2 Dec 2026: Step 4b, RQ2 final, 1.5M steps x 3 seeds (≈10 min CPU per seed)
Learning curves flatten after ~0.8M steps at the DP level (figures/rq2_learning_curves.png). Results: results/rq2_summary.csv.

| Policy | Saving vs AC, all paths | Saving vs AC, crisis starts |
|---|---|---|
| TWAP | −12.16% | −27.66% |
| RAC-filtered (DP + HMM filter) | +0.78% | +5.70% |
| RAC-oracle | +0.90% | +6.50% |
| PPO seed 0 | −0.94% | +5.09% |
| PPO seed 1 | −0.46% | +4.49% |
| PPO seed 2 | +0.54% | +5.19% |

PPO vs RAC-filtered (paired bootstrap): all paths −1.74% [−1.96, −1.55], −1.25% [−1.45, −1.06], −0.24% [−0.39, −0.09]; crisis −0.65% [−1.53, −0.01], −1.29% [−1.78, −0.82], −0.54% [−1.04, +0.02].

Answer to RQ2 (well-specified world): PPO learns a regime-dependent schedule that reaches 0.2–1.7% of the DP optimum and captures ~80–90% of the crisis gain, but never beats it, needs ~1M simulated episodes-steps, and varies across seeds. When the model is right, the analytical regime-aware policy is cheaper, exact and stable → motivates RQ3: does RL's advantage appear only when the simulator is wrong?

## 4 Dec 2026: Step 5-6, RQ3 (misspecification, 11 true markets, 20,000 common paths each)
Robust PPO: 2 seeds x 2M steps, domain randomisation (impact x[0.5,2] log-uniform, beta U[0,2], persistence x[0.5,2], vol x[0.8,1.2]); ~23 min per seed. Results: results/rq3_eval.csv, rq3_pairwise.csv, rq3_regret_table.csv; figures/rq3_regret_heatmap.png.

Regret vs true-market oracle (%), PPO averaged over seeds:
| True market | TWAP | AC-uncond | RAC-filtered | PPO-base | PPO-robust |
|---|---|---|---|---|---|
| base | 13.29 | 0.76 | 0.01 | 1.04 | 1.11 |
| impact x0.5 | 32.49 | 6.34 | 3.76 | 4.85 | 5.49 |
| impact x2 | 4.11 | 2.90 | 4.81 | 5.97 | 5.69 |
| beta 0 | 20.59 | 9.76 | 3.93 | 4.61 | 3.69 |
| beta 2 | 6.87 | 3.07 | 17.65 | 20.13 | 21.44 |
| persist short | 13.33 | 0.76 | 0.45 | 1.57 | 1.89 |
| persist long | 14.31 | 1.40 | 0.00 | 0.94 | 0.87 |
| vol x0.8 | 7.34 | 1.83 | 1.21 | 2.24 | 1.93 |
| vol x1.2 | 20.55 | 1.63 | -0.08 | 0.89 | 1.22 |
| K3 true | 13.49 | 1.01 | 0.83 | 1.93 | 2.08 |
| K5 true | 13.79 | 1.10 | -0.02 | 0.92 | 0.90 |

Answer to RQ3: RAC-filtered is robust to regime-structure errors (persistence, vol level, number of regimes: regret < 1.3%) and best in 8/11; its weak point is the impact-volatility elasticity beta (true beta=2 → 17.6% regret vs 3.1% for classic AC). PPO (base or domain-randomised) inherits the weakness and gives no systematic robustness gain; robust seeds disagree (beta2: +3.7% vs −10.2% vs RAC).
Note: the first robust-training run was wrongly believed dead and restarted; the duplicate was stopped, models come from the original run (09:20 start).

## 4 Dec 2026: Review response (external AI referee report)
- Exact objective J reported next to MV (results/ref_J_base.csv): oracle is a true lower bound; RAC-filtered saves 1.8% on J (0.8% on MV), 5.1% in crisis starts; no PPO agent beats RAC-filtered on either metric.
- Out-of-sample HMM (results/ref_oos_*.csv): parameters estimated on 2005-2015, filter run on 2016-2026: 81% agreement with the full-sample filter; COVID detected after 3 days (1 with full-sample parameters), Apr 2025 after 1 day (same).
- BIC up to K=6 (results/ref_bic.csv): still falling (-31,106 at K=5, -31,206 at K=6), gains shrink to ~95-100 per state.
- Robust PPO with 5 seeds (seeds 2-4 added): beta=2 market median regret 13.3% (range 10.6-30.6%) vs RAC-filtered 17.6%, 3 of 5 agents significantly better there; over all 11 markets 8 of 55 agent-market comparisons significantly better than RAC-filtered, 42 significantly worse (results/rq3_robust_5seeds_summary.csv). Conclusion revised: domain randomisation helps partly and unreliably in the beta=2 market only.
