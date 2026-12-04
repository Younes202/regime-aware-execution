# Literature notes: Regime-Aware Optimal Execution (RL vs. stochastic control)

Status 1 Dec 2026. "[verify]" = details from memory or abstracts only; open the paper and check year, journal and claims before citing.
Recent items were found by web search on 1 Dec 2026 (abstracts/snippets, full texts not read yet).

## A. Classic optimal execution (stochastic control): the benchmarks
| Reference | What it does | Use in our paper |
|---|---|---|
| Bertsimas & Lo (1998), *Optimal control of execution costs*, J. Financial Markets [verify] | Dynamic programming for execution with linear impact | First DP formulation |
| Almgren & Chriss (2001), *Optimal execution of portfolio transactions*, J. Risk [verify year 2000/2001] | Mean–variance trade-off, closed-form trajectory with linear temporary/permanent impact | Main benchmark (constant parameters) |
| Obizhaeva & Wang (2013), *Optimal trading strategy and supply/demand dynamics*, J. Financial Markets [verify] | Transient impact with order-book resilience | Robustness variant |
| Gatheral (2010), *No-dynamic-arbitrage and market impact*, Quantitative Finance [verify] | Conditions on impact models | Justify impact choices |
| Almgren (2012), *Optimal trading with stochastic liquidity and volatility*, SIAM J. Financial Mathematics [verify] | Execution when volatility and liquidity are random | Closest classic ancestor of our regime-aware benchmark |
| Cartea, Jaimungal & Penalva (2015), *Algorithmic and High-Frequency Trading*, Cambridge UP | Textbook: HJB methods for execution and market making | Notation and derivations |
| Guéant (2016), *The Financial Mathematics of Market Liquidity*, CRC | Textbook on execution / liquidity | Derivations, closed forms |
| Avellaneda & Stoikov (2008), *High-frequency trading in a limit order book*, Quantitative Finance [verify] | Market-making closed form | Only for the future-work section |

## B. Regime switching in execution (closest to our RQ1). Read first.
| Reference | What it does | Gap left for us |
|---|---|---|
| Yang, Ching, Siu & Zhang (2018), *A Markov-driven portfolio execution strategy with market impact*, Numerical Mathematics: Theory, Methods and Applications 11(4) | Almgren–Chriss impact with a discrete-time Markov chain for market conditions, several venues, value iteration | Theory/numerics; regimes not estimated from data; no RL |
| Li & Mulvey (2023), *Optimal Portfolio Execution in a Regime-switching Market with Non-linear Impact Costs*, arXiv 2306.08809 | DP + neural network for regime-switching execution with non-linear impact | Closest! Check: do they estimate regimes with an HMM on real data? Do they compare with RL and test misspecification? |
| Chevalier, Hafsi, Ly Vath & Pulido (2025), *Optimal Execution under Liquidity Uncertainty*, HAL hal-05114420 / arXiv 2506.11813 | Regime-switching liquidity + stochastic resilience, singular control, free boundary | Pure control theory, no learning |
| Chevalier, Hafsi & Ly Vath (2024), *Optimal Execution under Incomplete Information*, arXiv 2411.04616 | Hidden Markov liquidity driving Hawkes order arrivals | Hidden-regime idea; no RL horse race |
| Colaneri, Eksi, Frey & Szölgyenyi, *Optimal Liquidation under Partial Information with Price Impact*, arXiv 1606.05079 (published SPA 2020 [verify]) | Unobserved Markov chain, filtering | Justifies using HMM filtered probabilities as the state |
| Fu, Shi & Xu (2024/25), regime-switching liquidation via BSDEs, arXiv 2412.19058 [verify title] | BSDE characterisation | Theory reference |
| Hamilton (1989), *A new approach to the economic analysis of nonstationary time series and the business cycle*, Econometrica | Markov-switching models | Regime model foundation |
| Rabiner (1989), *A tutorial on hidden Markov models*, Proc. IEEE | HMM estimation (Baum–Welch, Viterbi, filtering) | Methods for chapter 4 |

## C. Reinforcement learning for execution (RQ2)
| Reference | What it does | Note |
|---|---|---|
| Nevmyvaka, Feng & Kearns (2006), *Reinforcement learning for optimized trade execution*, ICML | First large-scale RL execution on order-book data | Classic starting point |
| Hendricks & Wilcox (2014), *A reinforcement learning extension to the Almgren–Chriss framework*, IEEE CIFEr [verify] | RL on top of AC | Very close in spirit: AC as baseline |
| Ning, Lin & Jaimungal (2021), *Double deep Q-learning for optimal execution*, Applied Mathematical Finance [verify] | DDQN for execution vs. TWAP/AC | Standard RL-vs-benchmark design |
| Lin & Beling (2020), *An end-to-end optimal trade execution framework based on PPO*, IJCAI (ijcai.org/proceedings/2020/0633) | PPO for execution | Our PPO baseline |
| Actor–critic RL for optimal execution (2026), *Finance and Stochastics*, doi 10.1007/s00780-026-00589-5 [get authors] | Closed-form value function + Gaussian policy used to parametrise RL; convergence proof | Shows the "model-based RL" middle ground |
| RL in queue-reactive models for optimal execution, arXiv 2511.15262 | RL in a microstructure simulator calibrated to data | Generalisation across market states |
| Optimal execution in a fractional setting with RL, arXiv 2611.11373 | RL with rough/fractional prices; tests misspecified Hurst exponent and volatility | Has a misspecification section: compare our design |
| Diverse approaches to optimal execution schedule generation, arXiv 2601.22113 | Survey/comparison of schedule generators | Related-work paragraph |
| Hambly, Xu & Yang (2023), *Recent advances in reinforcement learning in finance*, Mathematical Finance [verify] | Survey | Background |
| A Review of RL in Financial Applications, arXiv 2411.12746 | Review; argues model-free RL can be more robust under misspecification | Motivation for RQ3 |

## D. Robustness / model uncertainty (RQ3)
| Reference | What it does | Note |
|---|---|---|
| Robust RL with market impact and elliptic uncertainty sets, arXiv 2510.19950 | Robust RL for execution; worst-case impact uncertainty during training | **Main competitor for RQ3.** Our difference must be: regimes estimated from data + regime-aware analytical benchmark + explicit misspecification grid incl. regime persistence and number of regimes |
| Robust strategies for optimal order execution in the Almgren–Chriss framework, arXiv 1204.2717 | Robustness of AC to misspecified price dynamics | Analytical robustness baseline |
| Cartea, Donnelly & Jaimungal (2017), *Algorithmic trading with model uncertainty*, SIAM J. Financial Mathematics [verify] | Ambiguity-averse execution / market making | Robust control alternative to robust RL |
| Tobin et al. (2017), *Domain randomization*, IROS [verify] | Train on many simulators to transfer to reality | Our ensemble-training method |

## E. Data / impact facts
| Reference | Use |
|---|---|
| LOBSTER (lobsterdata.com), free sample files | Impact and spread calibration |
| Almgren, Thum, Hauptmann & Li (2005), *Direct estimation of equity market impact*, Risk [verify] | Square-root / power-law impact values |
| Bouchaud, Bonart, Donier & Gould (2018), *Trades, Quotes and Prices*, Cambridge UP | Stylised facts, square-root law |

---

## Positioning (draft paragraph for chapter 2.5)
Regime-switching execution has been solved analytically (Yang et al. 2018; Chevalier et al. 2025) and with DP plus neural networks (Li & Mulvey 2023), and RL execution has been tested for robustness to impact uncertainty (arXiv 2510.19950) and to misspecified rough-volatility parameters (arXiv 2611.11373). What is missing is an **empirical, data-calibrated comparison** in which (i) regimes are **estimated by an HMM on real data** and used online through the filtered probability, (ii) a **regime-aware analytical policy** is the benchmark, not only constant-parameter Almgren–Chriss or TWAP, and (iii) both policies are stress-tested on a **grid of misspecifications that includes the regime structure itself** (persistence, number of regimes). This paper fills that gap.

## Reading order (weeks 1–2)
1. Li & Mulvey 2023 (closest; decide how to differ)
2. arXiv 2510.19950 (robust RL competitor)
3. Almgren & Chriss 2001 + Almgren 2012 (derivations)
4. Yang et al. 2018 (regime value iteration we can reuse)
5. Ning, Lin & Jaimungal; Lin & Beling (RL design)
6. Colaneri et al. (filtering as state)
