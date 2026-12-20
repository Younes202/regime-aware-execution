# Non-linear temporary impact (cost ∝ n^{3/2}): a first look

2026-12-20. Script: `nonlinear_impact.py`. Tables: `results/nonlinear_value.csv`,
`results/nonlinear_breakeven.csv`, `results/nonlinear_breakeven_grid.csv` and
`results/nonlinear_check.csv`. No data: SPY regimes on CRSP (`results/regime_params.json`).
Younes had this robustness on his list (18 Dec). This is a first pass to see how it comes out,
not a replacement for his.

## Design

- Cost per step $\eta_p(z)\,n^{p}$ with $p = 3/2$ (square-root law), in place of $\eta(z)\,n^2$.
  Everything else is the paper's: SPY regimes, $\eta\propto\sigma^\beta$, five days of 13 steps,
  switching at day boundaries, risk $\lambda s(z)^2 y^2$, and the same $\lambda$.
- $\eta_p = \eta\, n_{ref}^{2-p}$: a TWAP of the reference order (half a day's volume) costs the
  same as in the linear model.
- With $p<2$ the problem is not scale-free (impact $\propto X^{p}$, risk $\propto X^2$), so the
  results depend on order size. Two sizes: the reference order ($X=1$) and 5% of a day's volume
  ($X=0.1$).
- Solved by dynamic programming on a grid of 1,601 inventory points. Expected $J$ is exact on the
  grid, with no simulation. **Validation at $p=2$** against the closed form: savings of 4.01% (all)
  and 11.16% (crisis starts) against 4.01% and 11.10% at $\beta=0.7$, and break-even 1.170 and
  1.142 against the exact 1.171 and 1.141.

## Results

Saving of the regime-aware policy over AC, both solved for the true impact law and the true
$\beta$ (% of $J$):

| | $\beta$ | Linear, all | Linear, crisis | $p=3/2$, $X=1$, all | $p=3/2$, $X=1$, crisis | $p=3/2$, $X=0.1$, all | $p=3/2$, $X=0.1$, crisis |
|---|---|---|---|---|---|---|---|
| | 0.5 | 5.59 | 16.80 | 6.51 | 21.09 | 2.61 | 11.80 |
| | 0.7 | 4.01 | 11.16 | 4.82 | 14.22 | 1.74 | 6.86 |
| | 1.0 | 2.05 | 4.94 | 2.62 | 6.52 | 0.75 | 2.24 |
| | 1.5 | 0.23 | 0.35 | 0.38 | 0.60 | 0.18 | 0.12 |
| | 2.0 | 0.44 | 0.51 | 0.44 | 0.53 | 1.08 | 1.36 |

Break-even true $\beta$ for a policy designed at $\hat\beta=0.7$:

| | All starts | Crisis starts |
|---|---|---|
| Linear (any size) | 1.17 | 1.14 |
| $p=3/2$, $X=1$ | 1.22 | 1.19 |
| $p=3/2$, $X=0.1$ | 1.09 | 1.07 |

The paper's linear policies evaluated in the $p=3/2$ market, at $\beta=0.7$, against the AC policy
solved for $p=3/2$: $-1.8\%$ (all) and $+0.4\%$ (crisis) at $X=1$; $+1.6\%$ and $+6.5\%$ at
$X=0.1$, close to the 1.7% and 6.9% of the correctly specified policy.

## How to read it

1. **The mechanism is unchanged.** Value still falls with $\beta$, from a third of the cost in
   crisis starts at $\beta=0$ to the timing channel at $\beta=2$, with the same minimum near 1.5.
   With $p<2$ urgency is still equal across regimes when $\eta\propto\sigma^2$, so $\beta=2$ is
   still the null.
2. **The level depends on order size, which the linear model hides.** For the reference order the
   value is a little larger than in the linear model (14.2% against 11.2% in crisis starts at 0.7).
   For an order of 5% of a day's volume it is smaller (6.9%), because with a square-root law a small
   order is less urgent. So "8% for a large stock, 16% for a basket" would become a range by order
   size.
3. **The break-even moves with size too.** It is 1.22 for the reference order and 1.09 for a 5%
   order. That is still above the 0.70–0.74 of large stocks, but at 1.07–1.09 it is right at the
   turnover $\beta$ of decile 1 (1.02–1.07). So with square-root impact, small orders in microcaps go from
   "at the break-even" to "at or beyond it". It reinforces the message, not against it.
4. **Getting the curvature wrong is a model risk of its own.** At the reference size, the paper's
   linear regime-aware policy does worse than a regime-blind policy solved for the right impact law
   ($-1.8\%$ on all starts). A desk gains more from the right impact curve than from the regime.
   For small orders the linear policy is close to optimal. This belongs in the model-risk section
   next to the $\beta$ error.

## For the paper (proposal, to discuss)

- One subsection or appendix with the two tables above. The headline sentence would be that the
  conclusions hold with square-root impact, and that value and break-even then depend on order
  size, lower for small orders.
- In Section 7, add a sentence on the curvature error (point 4).
- Still not done: the filtered policy (here the regime is observed, as in the exact recursion of
  the paper).

## Extension (20 Dec): other powers, size deciles and baskets

Script `nonlinear_cross.py`. Tables `results/nonlinear_powers.csv`, `nonlinear_deciles.csv` and
`nonlinear_baskets.csv`. The generic DP was checked against the closed form on a basket of 20
stocks of decile 10: 15.59% against 15.53% in crisis starts, and a break-even of 1.451 against
1.448.

**Index, by power** (β = 0.7, crisis starts; break-even for β̂ = 0.7, all starts / crisis starts):

| $p$ | Value, $X=1$ | Value, $X=0.1$ | Break-even, $X=1$ | Break-even, $X=0.1$ |
|---|---|---|---|---|
| 2 (paper) | 11.16 | 11.16 | 1.17 / 1.14 | 1.17 / 1.14 |
| 1.75 | 12.95 | 9.09 | 1.19 / 1.16 | 1.13 / 1.11 |
| 1.6 | 13.86 | 7.76 | 1.21 / 1.18 | 1.10 / 1.08 |
| 1.5 | 14.22 | 6.87 | 1.22 / 1.19 | 1.09 / 1.07 |

Everything moves monotonically with $p$, so 3/2 is the end of the range, not a special case.

**One stock per size decile** (decile β from volume, crisis starts):

| Decile | Linear | $p=3/2$, $X=1$ | $p=3/2$, $X=0.1$ |
|---|---|---|---|
| 1 | 1.47 | 1.97 | 0.52 |
| 5 | 5.35 | 6.91 | 2.76 |
| 10 | 7.69 | 9.87 | 4.31 |

The ranking by size is the same at every power and size. The levels rise by about a third for the
reference order and halve for a 5% order.

**Baskets** (crisis starts; break-even for β̂ = 0.7, all / crisis):

| | Linear | $p=3/2$, $X=1$ | $p=3/2$, $X=0.1$ | Break-even, linear | Break-even, $p=3/2$, $X=0.1$ |
|---|---|---|---|---|---|
| Decile 10, 1 stock | 7.92 | 10.16 | 4.46 | 1.19 / 1.16 | 1.10 / 1.07 |
| Decile 10, 20 stocks | 15.59 | 19.64 | 10.63 | 1.45 / 1.35 | 1.33 / 1.25 |
| Decile 10, 100 stocks | 16.44 | 20.68 | 11.39 | 1.48 / 1.36 | 1.35 / 1.27 |
| Decile 5, 20 stocks | 12.79 | 16.15 | 8.34 | 1.51 / 1.40 | 1.38 / 1.29 |
| Decile 1, 1 stock | 0.82 | 1.13 | 0.23 | 1.13 / 1.08 | 1.04 / 0.99 |
| Decile 1, 100 stocks | 11.35 | 14.37 | 7.20 | 1.75 / 1.67 | 1.61 / 1.54 |

## What changes in the message

1. **The three claims survive.** β decides the value. Value is concentrated in large stocks,
   baskets and crisis starts. The break-even sits well above the measured β for large stocks and
   for every basket of 20 or more, at every power and both sizes (lowest: 1.25 for a 5% order in a
   decile-10 basket, against β = 0.74).
2. **The numbers become a range by order size.** With square-root impact, a crisis-start program
   saves 4.5% (5% order) to 10% (half a day's volume) for one large stock, and 10.6% to 19.6% for a
   basket of 20 large stocks. That is against 7.9% and 15.6% in the linear model. The abstract could
   say "about 5 to 10% for a single large stock and 10 to 20% for a basket of 20, depending on the
   size of the order".
3. **Small orders in single microcaps are past the break-even.** For a 5% order in one decile-1
   stock the break-even is 1.04 / 0.99, against a measured β of 1.02. Baskets remove the problem,
   even in microcaps (1.61 / 1.54 for 100 stocks).
4. **Curvature error** (first pass, point 4) stays the open model-risk point. It was computed only
   for the index.
