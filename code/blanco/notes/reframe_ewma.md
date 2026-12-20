# Reframing the EWMA result after the maximum-likelihood refit (21 Dec 2026)

After the refit (`notes/ml_refit.md`), the regime-aware policy no longer beats the EWMA benchmark
significantly at the onset of crises: 2.46 points [−1.57, 5.48] on 56 crisis starts, against 3.28
[0.83, 5.30] on 36 before. The paper uses that result in the abstract, in Section 6 and in the
conclusion. This note proposes a reframing that does not depend on it and, we think, makes the
contribution broader.

## New evidence: the break-even also governs the EWMA schedule

Replay 2016-2025, true β at which each policy designed at β̂ stops beating classic AC on J,
found by root search on the replay (not by the linear interpolation of `tab:breakevenhist`):

| Design | Policy | All starts | Crisis starts | Midpoint rule $1+\hat\beta/2$ |
|---|---|---|---|---|
| β̂ = 0.7 | Regime-aware | 1.21 | 1.14 | 1.35 |
| β̂ = 0.7 | AC at EWMA forecast | 1.26 | 1.24 | 1.35 |
| β̂ = 1 | Regime-aware | 1.39 | 1.32 | 1.50 |
| β̂ = 1 | AC at EWMA forecast | 1.40 | 1.33 | 1.50 |

Beyond the break-even the EWMA schedule loses too, though less (β = 2, β̂ = 0.7: −4.4% on all
starts and −10.5% on crisis starts, against −7.2% and −21.4% for the regime-aware policy), because
its response to volatility is milder.

## The argument

1. **The question of the paper is when conditioning execution on the volatility state pays, and
   the answer is β.** A schedule that speeds up when volatility is high is a bet that impact rises
   less than variance. That bet is the same whether the state comes from a regime filter or from
   a volatility forecast. The replay shows that the break-even governs both.
2. **Most of the value comes from conditioning on volatility at all.** A daily EWMA forecast
   captures most of it; the regime model adds about 2.5 points at the onset of crises (COVID 9.4%
   against 5.1%, April 2025 3.7% against −3.5%), which over 56 crisis starts in ten years is not
   distinguishable from zero.
3. **Why the regime model, then.** It is the model in which the question has an answer before
   trading:
   - the value of conditioning and the break-even β have closed forms, which a desk can evaluate
     ex ante from its own β; the EWMA schedule has no model of future volatility, so it says
     neither how much it will save nor where it stops paying;
   - these ex-ante numbers hold out of sample: the frozen 2005-2015 model predicts 4.3% (10.2% in
     crisis starts) and delivers 3.0% (7.9%), about three quarters, and the break-even it predicts
     (1.16 / 1.13) is close to the historical one (1.21 / 1.14);
   - the same break-even describes the EWMA schedule, so the HMM is a measuring instrument for a
     class of policies, not only a policy;
   - a generative model is what the stress test and the comparison with learning agents need.
4. **For a desk** the implication becomes simpler: what decides whether volatility-conditioned
   scheduling pays is β, whichever forecast drives it, and the paper says where the line is.

## Proposed text

**Abstract, last sentence** (replaces "a simple volatility forecast captures most of the value on
average, but the regime model adds value at the onset of crises"):

> In an out-of-sample replay over 2016--2025, a policy estimated on 2005--2015 keeps about three
> quarters of the predicted value and the break-even $\beta$ it predicts holds. A schedule
> re-solved daily at a simple volatility forecast does about as well and stops paying at a similar
> $\beta$, which suggests that the condition applies to any execution schedule that responds to
> volatility, while the regime model is what makes its value and its break-even computable in
> advance.

**Section 6, end of the first results paragraph** (replaces "The difference is at the onset of
crises, where the regime-aware policy beats it by 3.3 points [0.8, 5.3]"):

> The EWMA benchmark matches the regime-aware policy on average, 2.73\% against 3.01\%, so most
> of the value can be had from a good volatility forecast. At the onset of crises the regime-aware
> policy saves 2.5 points more, but over 56 crisis starts the difference is not statistically
> distinguishable from zero ([$-$1.6, 5.5]). More importantly, the EWMA schedule is subject to the
> same condition: designed at $\hat\beta=0.7$, it stops beating classic AC at a true $\beta$ of
> 1.26 on all starts and 1.24 on crisis starts, against 1.21 and 1.14 for the regime-aware policy
> (Table~X). The break-even is therefore a property of execution that responds to volatility, not
> of the regime model. What the regime model adds is the ability to compute the value and the
> break-even before trading, and these predictions hold out of sample.

**Conclusion** (replaces "but the regime model adds about three points at the onset of crises,
because the filter recognises a crisis within a day and the transition matrix says how long it
will last"):

> A daily volatility forecast captures most of the value and stops paying at a similar $\beta$, so
> the break-even describes any execution schedule that responds to volatility. The regime model
> is what turns that condition into numbers a desk can compute in advance.

**Introduction, contribution (ii)** (Iván's pass): something like "(ii) out-of-sample evidence
that the value and the break-even the model predicts hold in history, and that the same
break-even governs a schedule driven by a simple volatility forecast".

**Table.** Add the EWMA row to `tab:breakevenhist`, and compute both rows by root search rather
than by interpolation between β = 1 and 1.5.

## Other text affected by the refit

- Numbers in the abstract and conclusion: 8% and 16% become about 7% and 14%; the microcap 1.5%
  becomes about 0.9%.
- "β is stable across regimes": the crisis-minus-rest differences stay small (0.06 to 0.13), but
  the turnover Wald for all stocks is now 5.9 (critical value 5.99) and deciles 2-7 reject, as
  before. Suggested: "close to stable across regimes; the differences are small, although
  statistically detectable for mid-caps".
