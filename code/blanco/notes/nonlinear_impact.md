# Non-linear temporary impact (cost ∝ n^p): robustness

First pass 20 Dec, extended the same day, numbers updated on 21 Dec after the HMM was refitted by
maximum likelihood (no hmmlearn covariance prior; see `notes/ml_refit.md`). Scripts
`nonlinear_impact.py` (index) and `nonlinear_cross.py` (size deciles, baskets, other powers).
Tables in `results/nonlinear_*.csv`. No data beyond what the paper's scripts already use.
Younes had this robustness on his list (18 Dec).

## Design

- Cost per step $\eta_p(z)\,n^{p}$, $p$ from 3/2 (square-root law) to 2, in place of
  $\eta(z)\,n^2$. Everything else is the paper's: SPY regimes on CRSP, $\eta\propto\sigma^\beta$,
  five days of 13 steps, switching at day boundaries, risk $\lambda s(z)^2 y^2$, the same
  $\lambda$.
- $\eta_p = \eta\, n_{ref}^{2-p}$: a TWAP of the reference order (half a day's volume) costs the
  same as in the linear model.
- With $p<2$ the problem is not scale-free (impact $\propto X^{p}$, risk $\propto X^2$), so the
  results depend on order size. Sizes: the reference order ($X=1$), 15% ($X=0.3$) and 5%
  ($X=0.1$) of a day's volume.
- Solved by dynamic programming on a grid of 1,601 inventory points; expected $J$ is exact on the
  grid. **Validation at $p=2$** against the closed form: 3.88% (all) and 9.78% (crisis starts)
  against 3.88% and 9.73% at $\beta=0.7$; break-even 1.159 and 1.128 against the exact 1.159 and
  1.127. On a basket of 20 stocks of decile 10, a break-even of 1.45 against 1.448. Younes found
  the same savings on a coarser and a finer grid.

## Index

Saving of the regime-aware policy over AC, both solved for the true impact law and the true
$\beta$ (% of $J$, all starts / crisis starts):

| $\beta$ | Linear | $p=3/2$, $X=1$ | $p=3/2$, $X=0.1$ |
|---|---|---|---|
| 0.5 | 5.50 / 15.05 | 6.49 / 19.00 | 2.56 / 10.26 |
| 0.7 | 3.88 / 9.78 | 4.73 / 12.54 | 1.71 / 5.77 |
| 1.0 | 1.95 / 4.16 | 2.54 / 5.54 | 0.82 / 1.75 |
| 1.5 | 0.28 / 0.25 | 0.43 / 0.46 | 0.45 / 0.15 |
| 2.0 | 0.64 / 0.54 | 0.63 / 0.56 | 1.51 / 1.44 |

By power ($\beta = 0.7$, crisis starts; break-even for $\hat\beta = 0.7$, all / crisis):

| $p$ | Value, $X=1$ | Value, $X=0.1$ | Break-even, $X=1$ | Break-even, $X=0.1$ |
|---|---|---|---|---|
| 2 (paper) | 9.78 | 9.78 | 1.16 / 1.13 | 1.16 / 1.13 |
| 1.75 | 11.40 | 7.83 | 1.18 / 1.15 | 1.12 / 1.09 |
| 1.6 | 12.22 | 6.59 | 1.20 / 1.16 | 1.10 / 1.06 |
| 1.5 | 12.54 | 5.77 | 1.21 / 1.18 | 1.09 / 1.05 |

Everything moves monotonically with $p$, so 3/2 is the end of the range, not a special case.

## Size deciles and baskets

One stock per decile (decile β from volume, crisis starts):

| Decile | Linear | $p=3/2$, $X=1$ | $p=3/2$, $X=0.1$ |
|---|---|---|---|
| 1 | 0.90 | 1.21 | 0.28 |
| 5 | 4.24 | 5.51 | 2.06 |
| 10 | 6.58 | 8.50 | 3.53 |

Baskets (crisis starts; break-even for $\hat\beta = 0.7$, all / crisis):

| | Linear | $p=3/2$, $X=1$ | $p=3/2$, $X=0.1$ | Break-even, linear | Break-even, $p=3/2$, $X=0.1$ |
|---|---|---|---|---|---|
| Decile 10, 1 stock | 6.82 | 8.80 | 3.69 | 1.19 / 1.15 | 1.08 / 1.06 |
| Decile 10, 20 stocks | 13.95 | 17.66 | 9.23 | 1.45 / 1.35 | 1.32 / 1.25 |
| Decile 10, 100 stocks | 14.76 | 18.65 | 9.92 | 1.48 / 1.37 | 1.34 / 1.26 |
| Decile 5, 20 stocks | 12.14 | 15.37 | 7.84 | 1.57 / 1.46 | 1.42 / 1.34 |
| Decile 1, 1 stock | 1.07 | 1.45 | 0.36 | 1.21 / 1.16 | 1.11 / 1.06 |
| Decile 1, 100 stocks | 12.00 | 15.18 | 7.81 | 1.94 / 1.83 | 1.77 / 1.68 |

## The curvature error is a level error

Younes pointed out (21 Dec) that the loss of the paper's linear policy in a square-root market
comes from its level of urgency, not from the curvature itself. Index, $\beta = 0.7$, $p = 3/2$.
The linear regime-aware policy is designed with impact level $c\eta$ and evaluated in the
$p = 3/2$ market, against the regime-blind policy solved for $p = 3/2$ (all / crisis):

| Order | $c = 1$ (calibrated) | Best $c$ | At best $c$ | Full solution |
|---|---|---|---|---|
| Half a day's volume ($X=1$) | −1.95 / −1.04 | about 0.3 | 4.29 / 11.55 | 4.73 / 12.54 |
| 15% of a day's volume ($X=0.3$) | 1.96 / 6.47 | about 0.6 | 2.83 / 8.61 | 3.07 / 9.24 |
| 5% of a day's volume ($X=0.1$) | 1.53 / 5.38 | about 1.1 | 1.57 / 5.45 | 1.71 / 5.77 |

At $X=1$ the linear model is already calibrated on that order (a TWAP of it costs the same in both
models) and still needs a level about a third as large. It is calibrated on the cost of a uniform
schedule, and the regime-aware policy trades much faster in crises. The right level depends on the
rates actually traded, so it falls with order size.

## What changes in the message

1. **The three claims survive.** β decides the value; value is concentrated in large stocks,
   baskets and crisis starts; the break-even sits above the measured β for large stocks and every
   basket of 20 or more, at every power and size (lowest 1.25, for a 5% order in a decile-10
   basket, against β = 0.74).
2. **The numbers become a range by order size.** With square-root impact a crisis-start program
   saves about 4% (5% order) to 9% (half a day's volume) for one large stock, and 9% to 18% for a
   basket of 20 large stocks, against 7% and 14% in the linear model.
3. **Single microcaps sit at the edge.** For a 5% order in one decile-1 stock the break-even is
   1.11 / 1.06, against a measured β of 1.02 (before the refit it was just below). Baskets remove
   the problem (1.77 / 1.68 for 100 stocks).
4. **A linear model calibrated on a uniform schedule** can cost more than ignoring the regime for
   very large orders; recalibrating its level to the rates actually traded recovers most of the
   loss.

## For the paper (agreed with Younes, 21 Dec)

A short subsection with the index and basket tables, the range in the abstract, and point 4 in
Section 7 next to the β error.
