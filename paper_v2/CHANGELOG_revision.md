# Revision for Prof. Ivan Blanco's review (December 2026)

The revised paper is in `paper_v2/`: the main text is `main.tex` (18 pages including references) and the online appendix is `supplement.tex` (13 pages). The original `paper/` is unchanged. Every number in the revision comes from a CSV file in `results/` written by a script in `code/experiments/`. The script for each result is listed in Online Appendix "Reproducibility".

## Point 1: lead with Proposition 2 and beta

- **New title:** *When Is Regime Information Worth Anything in Optimal Execution? Urgency Dispersion and the Volatility Elasticity of Impact.*
- **New abstract:** built around urgency dispersion, with beta as the deciding parameter. It has few numbers.
- **Introduction (`sections/01_introduction.tex`):** rewritten. It opens with the question, then states Proposition 2 and the dispersion formula (sigma_max/sigma_min)^((2-beta)/2), then gives three findings:
  1. value follows dispersion;
  2. beta is measurable and below one for index ETFs;
  3. beta is where the model risk sits.
- **Research questions:** the three equal research questions (RQ1–RQ3) are gone, including all "RQ" wording in the text, tables and appendix.
- **RL:** now a benchmark inside the stress-test section (Section 6.6), no longer a headline.
- **Structure:**
  - Section 5: value of information, governed by dispersion.
  - Section 6: stress test, with break-even beta, plausibility of beta = 2, shrinkage and the RL benchmark.

## Point 2: about 25 pages

- **Length:** the main text is 18 pages including references (the first version had 42 pages including the appendices).
- **Literature:** cut to three paragraphs of about one page:
  - execution with state-dependent liquidity;
  - how impact depends on volatility;
  - learning and robustness.
- **Moved to the separate online appendix (`supplement.tex`):**
  - notation and algorithms;
  - the continuous-time limit;
  - HMM details and the K = 3/5 estimates;
  - BIC and descriptive statistics;
  - filter quality;
  - J versus MV;
  - longer horizons;
  - all 27 robustness configurations;
  - the per-agent stress-test table;
  - the RL benchmark in the correctly specified market;
  - training length;
  - PPO settings;
  - the new cost-aware agent tables;
  - reproducibility.
- **Removed:** the table of contents, list of figures and list of tables.

## Point 3: novelty relative to Almgren (2012), Li & Mulvey (2023), Chevalier et al. (2025)

**Check against Almgren (2012), reported to you before writing the claim.**
- The urgency kappa and the time-consistent objective are already in Almgren (2012).
- His tractable "coordinated variation" assumes sigma^2·eta is constant. That is beta = -2: liquidity improves with volatility. He notes it fails in stress episodes.
- He does not state that regime information is worthless at beta = 2, does not quantify the value of adapting, and does not vary the exponent.
- He cites Walia (2006) for a discrete-state solution.

**"What is new" paragraph (end of the introduction).**
- Credits kappa to Almgren & Chriss (2001) and Almgren (2012), and Walia (2006) for a discrete-state solution.
- Describes Li & Mulvey (2023): multi-asset, non-linear impact, regime observed, assumed transition matrix.
- Describes Chevalier et al. (2025): two-state, risk-neutral, singular control.
- States the contributions:
  1. the dispersion characterisation with beta as the deciding parameter;
  2. estimated regimes used through a real-time filter;
  3. direct evidence on beta;
  4. a stress test with break-even beta, out-of-sample shrinkage and a model-free benchmark.

**Section 3.** Proposition 2 is presented as an elementary consequence of the structure; the contribution is the quantification and the mapping to beta.

## Point 4: strengthen beta

**Empirical literature (Section 2, Section 4.3).**
- Square-root law and its volatility proportionality: Tóth et al. 2011; Bacry et al. 2015; Sato & Kanazawa 2025; Almgren et al. 2005.
- Logarithmic alternatives: Zarinelli et al. 2015.
- Caution on volatility as the only driver: Bucci et al. 2019.
- Nagel (2012) on liquidity provision in volatile markets.

**Decomposition.** beta = 1 - delta·e (eq. 6), where e = dlnV/dlnsigma and delta is the impact exponent in participation.

**Direct estimates (new Table 2, `step12_beta_empirical.py`).**
- Built from daily SPY and QQQ volume and Garman–Klass volatility.
- Specifications: daily, 5-day blocks, levels with year fixed effects, Amihud ratio, regime medians.
- beta ≈ 0.6–0.7 under the square-root law and 0.25–0.45 under linear impact.
- No specification comes close to 2.
- The original calibration (0.88) mixed detrended volume with volatility levels. Year-demeaned, it gives 0.78.
- **Intraday data:** none was available, so there is no order-level estimate. This is stated in Section 4.3 and in the limitations.

**Main results on a grid of beta (Table 4).**
- Crisis saving at beta = 0, 0.25, …, 2: 33.5%, 24.7%, 16.8%, 10.2%, 5.3%, 2.2%, 0.6%, 0.1%, 0.1%.
- At the empirical beta ≈ 0.7, the crisis saving lies between 10.2% and 16.8%.

**Break-even beta (new Figure 2 and Table 7; `step11b`, `step11c`).**

| Policy designed at | Yardstick | Break-even true beta |
|---|---|---|
| beta-hat = 1 | J (the criterion both policies minimise) | 1.34 / 1.35 |
| beta-hat = 1 | MV, crisis starts | 1.25 / 1.26 |
| beta-hat = 1 | MV, all paths | 1.03 / 1.05 |
| beta-hat = 0.7 | J | 1.18 / 1.19 |
| beta-hat = 0.7 | MV, crisis starts | 1.10 |
| beta-hat = 0.7 | MV, all paths | 0.88 / 0.89 |

Each pair of values comes from two independent path sets. A regime-aware policy that knows the true beta beats the classic policy on J at every beta in [0, 2.5].

## Point 5: stress test

### (a) Plausibility of beta = 2 (new Section 6.4)

- beta = 2 requires volume to fall like sigma^-2 under the square-root law.
- In the data, volume rises with volatility (elasticity 0.4–0.8).
- beta = 2 is therefore an implausible stress case for index ETFs. It could be relevant for illiquid assets, liquidity spirals or very large orders.

### (b) Shrinkage weight chosen out of sample (Section 6.5, Table 8; `step11_beta_grid_shrinkage.py`)

**Method.**
- **Tuning set:** true beta in {0, 0.2, …, 2.0}, on path seed 101.
- **Selection criteria:**

  | Criterion | Weight w |
  |---|---|
  | Minimax regret | 0.30 |
  | Uniform prior on [0, 2] | 0.20 |
  | Normal prior N(0.9, 0.3²) | 0.65 |

- **Evaluation:** fresh paths (seed 202), held-out beta in {0.1, 0.3, …, 2.5}, and the 11 stress markets. Nine of those markets play no role in the choice.

**Results.**

| Policy | Worst-case regret, 11 markets | Worst case, held-out beta ≤ 1.9 |
|---|---|---|
| Minimax shrinkage (w = 0.3) | 7.16% | 5.98% |
| Classic AC | 9.06% | 8.06% |
| Full regime-aware | 19.71% | 15.62% |

- The minimax shrinkage matches or beats AC in 9 of the 11 markets.
- **Correction:** the first version chose the weight on the evaluation scenarios. Its "7.9% worst case" in the README summary refers to that in-sample choice.

### (c) PPO with realised costs as an observation (Section 6.6, Online Appendix "Cost-aware PPO agents"; `rae/env_cost.py`, `step10`, `step13`)

**Design.**
- New observation: the running mean of log(realised / predicted slippage), with measurement noise (sd 0.5).
- Same domain randomisation, hyper-parameters and budget as the robust agents: 2M steps, 5 seeds.
- The analytical policies are evaluated on the same paths.

**Results (Table 6; medians over the 5 agents).**

| Market | Cost-aware PPO | Classic AC | Regime-aware (RAC-filtered) | Domain-randomised PPO |
|---|---|---|---|---|
| beta = 2 | 2.25% | 3.07% | 17.65% | 13.30% |
| Base case | 2.98% | 0.76% | 0.01% | 0.58% |
| beta = 2.5 (outside the training range) | 6.7% | 14.2% | 49.8% | — |

- When beta = 2, all 5 cost-aware agents are significantly better than RAC-filtered.
- Per-agent worst case over the 11 markets is 3.5–9.6%, against AC 9.8% and RAC 17.6%.
- At beta = 2.5, one agent is worse than AC.
- Over the 55 agent–market pairs, the cost-aware agents are significantly worse than RAC-filtered in 40 and better in 12.
- Seed dispersion is large: base-case regrets range from 0.9% to 4.8%.

**Stated design choice and caveats.**
- Most stress markets lie inside the training distribution.
- The analytical policies were not given the slippage signal. An analytical policy that learns beta from realised costs is named as future work.
- Conclusion: robustness comes from observing costs, not from the learning method.

## Point 6: argument-driven text; references verified

- Every section now serves the beta argument.
- The report-style material moved to the online appendix: the "RQ" structure, the per-seed narration and the full robustness listing.
- The data and verification reruns reproduce the first version: the refitted HMM matches to 1e-6, and the base-case and robustness tables match to within 0.03 percentage points.
- **Fix:** the Yahoo JSON fallback in `rae/data.py` now treats the end date as exclusive, as yfinance does.

### Reference check

- **arXiv:** all 9 arXiv references were checked against arXiv (title, authors, year).
- **DOIs:** all 33 DOIs in `references.bib` resolve on Crossref (rechecked on 11 December 2026).
- **Journal articles:** checked on Crossref.
- **Description corrected:** Garcin et al. (2026) is about fractional Brownian motion with H ≠ 1/2, not rough-volatility misspecification.
- **DOIs added:** Bertsimas–Lo, Obizhaeva–Wang, Gatheral, Bouchaud et al. (book), Guéant, Hamilton, Rabiner, Garman–Klass, Nevmyvaka et al., Tobin et al., Kyle, Brunnermeier–Pedersen, Amihud, Ang–Bekaert, Buehler et al.
- **New references, all verified:** Tóth et al. 2011 (PRX), Bacry et al. 2015 (MML), Zarinelli et al. 2015 (MML), Sato & Kanazawa 2025 (PRL), Bucci et al. 2019 (QF).

### Not verifiable from this environment (please check by hand)

- **Almgren, Thum, Hauptmann & Li (2005), "Direct estimation of equity market impact", *Risk* 18(7):58–62.** Risk magazine has no DOI.
- **Walia, N. (2006), "Optimal trading: dynamic stock liquidation strategies", senior thesis, Princeton University.** Known only through the citation in Almgren (2012). The author's first name is not given.
- **Cartea, Jaimungal & Penalva (2015), *Algorithmic and High-Frequency Trading*, Cambridge University Press.** Crossref returned no match, and the Google Books API was over its daily quota.
- **Raffin et al. (2021), JMLR.** This is in `references.bib` but no longer cited in the paper, so it does not appear in the PDF.

## Final check (11 December 2026)

- **RL sentence (Section 3):** the RL agents do not improve on the filtered policy *when the model is correctly specified*. The earlier wording, "in any experiment", contradicted the stress-test table.
- **Break-even margin:** the abstract, introduction, Section 6 and conclusion now say which yardstick the margin refers to: 0.25 to 0.5 on J and in crisis starts, below 0.2 on the all-paths mean-variance cost.
- **Wording:** references to earlier versions of the paper removed from Sections 4 and 6.
- **Bibliography:** ten entries that were never cited removed, including Raffin et al. (2021).
- **README:** now presents the revised paper first.
