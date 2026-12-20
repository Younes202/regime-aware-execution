# HMM refitted by maximum likelihood (21 Dec 2026)

Younes found (20 Dec) that `rae.regimes.fit_hmm` uses hmmlearn's default `covars_prior = 0.01`.
In hmmlearn 0.3.3, with full covariances, the M-step is
`covars = (covars_prior + scatter) / post`, so 0.01 is added to every entry of each state's
scatter matrix. Next to daily return variances of about 1e-4 that is not small, and the fit was a
MAP estimate, not the maximum likelihood the paper describes. Decision (Iván, 21 Dec): remove the
prior and rerun everything.

`regimes_crsp.maximum_likelihood()` sets the prior to zero without touching `rae.regimes`, and
`replay.py --refit` uses it too. Everything downstream was rerun with `--rebuild` (value_map,
regime_beta, basket_map, replay, theory_check, note_tables, nonlinear_impact, nonlinear_cross).
The old regime-dependent intermediates are kept in `WORK/with_prior_2026-12-20/`. `spread_beta`
(left out of the paper) was not rerun.

## Regimes (SPY, CRSP 2005-2025)

| | Calm | Normal | Stressed | Crisis |
|---|---|---|---|---|
| Annual vol, with prior | 7.9% | 14.6% | 24.3% | 60.0% |
| Annual vol, ML | 6.1% | 12.9% | 22.2% | 56.2% |
| Share, with prior / ML | 40% / 32% | 36% / 39% | 20% / 24% | 4.5% / 5.2% |
| Duration (days), with prior / ML | 11.5 / 7.4 | 7.4 / 6.7 | 10.9 / 10.8 | 9.1 / 8.9 |

BIC still picks four regimes. The prior mattered most for the calm state, whose variance is the
smallest.

## Paper numbers, before → after

- **Index (tab:valuemap, SPY CRSP, β = 0.7):** saving 4.15 → 4.39% (all starts) and 11.12 → 9.70%
  (crisis starts). The all-start saving rises because the calm state is now calmer.
- **Single stocks (tab:valuemap, crisis starts):** decile 10 7.64 → 6.53%, decile 5 5.31 → 4.20%,
  decile 1 1.45 → 0.88%.
- **Baskets (tab:baskets, decile 10, crisis starts):** 20 stocks 15.5 → 13.9%, 100 stocks
  16.4 → 14.7%. Break-evens: 1.45 and 1.48, unchanged. Small-cap baskets gain a little (decile 1,
  100 stocks: 13.5 → 14.2%).
- **Break-even of the index (tab:breakevenhist):** exact 1.15 / 1.11 → 1.16 / 1.13; replay
  1.19 / 1.14 → 1.19 / 1.12.
- **Regime β (tab:regimebeta):** pooled β unchanged except decile 1 (1.07 → 1.03). The Wald test
  of equal segment β moves: turnover, all stocks 1.2 → 5.9 (5% critical value 5.99); Amihud, all
  stocks 9.1 → 5.7, so the Amihud rejection for the pooled sample disappears. Deciles 2-3 and 4-7
  still reject for turnover (8.2 and 7.8).
- **Replay 2016-2025 (tab:replay):** crisis starts 36 → 56. Regime-aware saving 3.00 → 3.01%
  (all) and 9.57 → 7.87% (crisis), with the crisis interval now [0.71, 14.40]. EWMA 2.85 → 2.73%
  and 6.29 → 5.41%. **Regime-aware minus EWMA on crisis starts: 3.28 [0.83, 5.30] → 2.46
  [−1.57, 5.48], no longer significant.** All starts 0.15 → 0.28 [−0.43, 1.00].

## What it changes for the paper

1. The headline numbers fall by about a sixth in crisis starts (index 11 → 10%, large stock
   8 → 7%, basket 16 → 14%); the mechanism and the break-evens do not move.
2. The out-of-sample edge of the regime model over a desk's EWMA is no longer significant in
   crisis starts. It was the one place where the replay separated the two; the text must say they
   are statistically close everywhere.
3. The Wald sentences about constant β across regimes need rereading against the new table.
