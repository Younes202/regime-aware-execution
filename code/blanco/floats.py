r"""Title and notes of every table and figure of the paper and the Online Appendix. Single source.

Format (23 December 2026), as in Quantitative Finance:
  * title above a table and below a figure: short, descriptive, sentence case, with a final period and
    without units, samples or results;
  * notes always below, with the macro \floatnotes{...} of both preambles, and self-contained, in this
    order: what it shows, sample and design, definition of every row, column and abbreviation, inference;
  * the definitions that repeat (policies, J, saving, regret, starts) use the same sentence everywhere;
  * the notes of the paper stay near 100 words (24 December 2026, as in recent QF papers). Details of the
    design that the text already gives are not repeated there; the notes of the appendix keep them.

note_tables.py takes the title and notes of the tables that it writes from here. For the rest:

    python -m academic.papers.regime_execution.floats <folder of the Overleaf clone>

replaces the title and the notes of every table and figure in the .tex files and leaves the tabular and
the image as they are, inside \fittotext{...}, which scales a table down only if it is wider than the text.
It can be run again at any time.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# ------------------------------------------------------------------ sentences that repeat
J = r"$J$ is the risk-adjusted execution cost, the impact cost plus the penalty for price risk."
JBP = (r"$J$ is the risk-adjusted execution cost, the impact cost plus the penalty for price risk, in "
       r"basis points of the order's notional.")
MV = (r"MV is the mean--variance objective, the mean shortfall plus $\lambda_{\mathrm{bp}}$ times the "
      r"variance of the shortfall across paths.")
TWAP = r"TWAP sells the same amount at every step."
AC = r"AC is the classic Almgren--Chriss schedule for the average market, which ignores the regime."
START = r"AC-start is the classic schedule for the true starting regime, kept fixed during the program."
EWMA = (r"AC-EWMA re-solves the classic schedule every day at an exponentially weighted forecast of "
        r"volatility.")
RACF = r"RAC-filtered is the regime-aware policy used with the real-time filter of the regime."
RACF_S = r"RAC-f is RAC-filtered, the regime-aware policy used with the real-time filter of the regime."
RACO = r"RAC-oracle is the regime-aware policy with the true regime observed."
SAV = r"Saving is the reduction of $J$ relative to AC, in percent."
SAV_MV = r"Saving is the reduction of MV relative to AC, in percent."
REG = (r"Regret is the percentage by which the $J$ of a policy exceeds that of an oracle that knows the "
       r"true market and the true regime.")
REG_MV = (r"Regret is the percentage by which the MV of a policy exceeds that of an oracle that knows the "
          r"true market and the true regime; it can be slightly negative because the oracle minimises $J$ "
          r"and not MV.")
ALL = r"All starts are all programs; crisis starts are the programs that begin in the crisis regime."
SIM = (r"Programs last five days of 13 steps and are simulated with the four-regime model estimated on "
       r"daily SPY data for 2005--2025.")
EXACT = (r"All values come from the exact backward recursion of the expected criterion, with the regime "
         r"observed and the estimated transition matrix.")
MARKETS = (r"Each row is a true market that differs from the estimated one in one respect, which is the impact level "
           r"(multiplied by 0.5 or 2), $\beta$ (0 or 2 instead of 0.7), the duration of regimes (switching "
           r"probabilities doubled or halved), volatility in every regime (multiplied by 0.8 or 1.2) or the "
           r"number of regimes $K$ (3 or 5 instead of 4).")
PPO = (r"The PPO columns are medians over reinforcement-learning agents. PPO-base is three agents trained on "
       r"the estimated market, PPO-robust five agents trained on markets drawn at random around it (domain "
       r"randomisation), and PPO-cost five agents trained like the robust ones that also observe their realised "
       r"execution costs.")
BE = (r"The break-even is the true elasticity of impact to volatility $\beta$ above which a policy has a "
      r"higher $J$ than the classic Almgren--Chriss schedule.")
SEEDS = (r"PPO seeds 0, 1 and 2 are reinforcement-learning agents trained on the same market from different "
         r"random seeds.")


def _n(*parts: str) -> str:
    return " ".join(parts)


# ------------------------------------------------------------------ label: (title, notes)
MAIN = {
    "tab:regimes": (
        r"Estimated regimes and calibrated execution parameters",
        _n(r"This table reports the four regimes of the S\&P~500 and the parameters of the execution model in "
           r"each of them. Regimes are estimated with a Gaussian hidden Markov model on daily SPY returns and "
           r"log Garman--Klass range volatility, CRSP, 2005--2025. The stationary probability is the long-run "
           r"share of days in the regime. $s(z)$ and $\eta(z)$ are in price units, for an order $X=1$ and an "
           r"initial price $S_0=100$. Urgency is $\kappa(z)=\sqrt{\lambda s(z)^2/\eta(z)}$, and $\beta$ is the "
           r"elasticity of impact to volatility. The program lasts five days of 13 half-hour steps ($M=65$), and "
           r"risk aversion, $\lambda=0.174$, is set so that $\kappa M=2$ in the average market.")),
    "tab:crsp": (
        r"Elasticity of impact to volatility by firm size",
        _n(r"This table reports 2SLS estimates of $\beta$, the elasticity of impact to volatility, by NYSE size "
           r"decile, from monthly CRSP data for 2005--2024. The Parkinson volatility of the stock is "
           r"instrumented by market volatility. $e$ is the elasticity of share turnover to volatility, and "
           r"$\delta$ the power of order size in the impact law. In the Amihud columns $\beta$ is the elasticity "
           r"of the Amihud ratio, per dollar traded or for an order fixed in shares. Online Appendix "
           r"Table~\ref{OA-tab:betamap} adds the turnover estimates of deciles 4, 6, 7 and 9. ``All'' pools the ten "
           r"deciles. Regressions include stock and year fixed effects, and standard errors, in parentheses, are "
           r"clustered by stock and by month. The SPY and QQQ rows use share volume, year fixed effects and "
           r"Newey--West standard errors with six lags.")),
    "fig:regimes": (
        r"SPY and the filtered probability of the crisis regime",
        _n(r"Panel (a) plots the value of one dollar invested in SPY at the start of 2005, with distributions "
           r"reinvested, on a logarithmic scale. Shaded days are those with a filtered probability of the crisis "
           r"regime above 0.5. Panel (b) plots that probability, from the four-state hidden Markov model. It "
           r"comes from the real-time filter, which uses only data up to that day; the parameters are estimated "
           r"on the full sample, CRSP, 2005--2025.")),
    "tab:rq1regime": (
        r"Risk-adjusted execution cost by starting regime",
        _n(r"This table reports the mean of $J$ for each policy, by the regime in which the program starts, with "
           r"an elasticity of impact to volatility $\beta=0.7$.", JBP,
           r"Programs last five days. The 50,000 paths are simulated with the four-regime model of SPY, "
           r"2005--2025, and are common to all policies.", TWAP, AC, EWMA, RACF, RACO,
           SAV, r"The 95\% confidence intervals, in brackets, come from the paired differences by path. They measure "
           r"simulation error and not uncertainty about the model.")),
    "fig:paths": (
        r"Inventory of the classic and the regime-aware policies by starting regime",
        _n(r"This figure plots the expected fraction of the order that is left during a five-day program, by the "
           r"regime in which the program starts, with an elasticity of impact to volatility $\beta=0.7$. The "
           r"classic policy (AC) is the Almgren--Chriss schedule for the average market, which ignores the "
           r"regime, so its path is the same for every start. The regime-aware policy observes the regime, which "
           r"can change from one day to the next with the estimated transition matrix. Values are exact, for the "
           r"four-regime model of SPY, 2005--2025.")),
    "fig:urgency": (
        r"Value of regime information by urgency of the trader and length of the program",
        _n(r"This figure plots the saving of the regime-aware policy over the classic one (AC) at $\beta=0.7$, "
           r"in panels (a) and (b), and the break-even elasticity of a policy designed at $\hat\beta=0.7$, in "
           r"panels (c) and (d). $\beta$ is the elasticity of impact to volatility. Saving is the reduction of "
           r"$J$, the impact cost plus the penalty for price risk. The break-even is the true $\beta$ above which "
           r"the classic policy has a lower $J$. Panels (a) and (c) change risk aversion in a five-day program, "
           r"and $\kappa M=2$ is the base case. Panels (b) and (d) keep the trader of the base case. Values are "
           r"exact, with the regime observed, for the four-regime model of SPY, 2005--2025.")),
    "tab:valuemap": (
        r"Value of regime information by firm size",
        _n(r"This table reports the saving of the regime-aware policy over the classic one in a five-day program, "
           r"by NYSE size decile. Saving is the reduction of $J$, the impact cost plus the penalty for price "
           r"risk. The volatility of a stock in each regime is its Parkinson volatility on the days of that "
           r"regime, CRSP, 2005--2024, and the decile takes the median profile of its stocks. $\beta$ is the "
           r"elasticity of impact to volatility in Table~\ref{tab:crsp}, with $\delta=\tfrac12$ or from the "
           r"Amihud ratio with fixed shares. Values are exact, with the regime observed, except in the column "
           r"``Crisis, filter'', which simulates the real-time filter. Savings in basis points, for crisis starts, "
           r"are those of one trader with orders of 50\% and 5\% of average daily volume (ADV). Risk aversion is "
           r"the one of the 50\% order, and the level of impact follows the square-root law. The SPY rows take the "
           r"volatility of each regime from daily returns or from Table~\ref{tab:regimes}.")),
    "tab:baskets": (
        r"Value of regime information for baskets of stocks",
        _n(r"This table reports the saving of the regime-aware policy over the classic one and the break-even "
           r"elasticity, for equal-weighted baskets of $N$ stocks of the same NYSE size decile, sold as one "
           r"five-day program. Saving is the reduction of $J$, the impact cost plus the penalty for price risk. "
           r"The break-even is the true elasticity of impact to volatility $\beta$ above which the policy "
           r"designed at $\hat\beta=0.7$ does worse than the classic one, for all starts. ``Same urgency'' sets "
           r"risk aversion for each basket so that $\kappa M=2$, and ``Same $\lambda$'' keeps the risk aversion "
           r"of a single stock. The volatility of the basket comes from the mean variance and covariance of the "
           r"decile in each regime, CRSP, 2005--2024. Values are exact, with the regime observed. Online Appendix "
           r"Table~\ref{OA-tab:basketsfull} reports the ten deciles.")),
    "tab:nonlinear": (
        r"Value of regime information for the index with non-linear impact",
        _n(r"This table reports the saving of the regime-aware policy over the classic one, when the impact cost "
           r"of a step is proportional to $n^p$, with $n$ the amount sold. $p=2$ is the linear impact of the "
           r"model and $p=3/2$ the square-root law. Saving is the reduction of $J$, the impact cost plus the "
           r"penalty for price risk. The break-even is the true elasticity of impact to volatility $\beta$ above "
           r"which the policy designed at $\hat\beta=0.7$ does worse than the classic one. Values are for all "
           r"starts and, in parentheses, for crisis starts. The order is 5\% or 50\% of average daily volume "
           r"(ADV), sold over five days. Policies are solved by dynamic programming, with the regime observed, "
           r"for the four-regime model of SPY, 2005--2025.")),
    "tab:replay": (
        r"Out-of-sample savings by policy",
        _n(r"This table reports the saving of each policy over the classic one for the 2,510 five-day programs "
           r"that start on each trading day of 2016--2025. Saving is the reduction of $J$, the impact cost plus "
           r"the penalty for price risk, evaluated at the realised volatility of SPY with $\beta=0.7$. The "
           r"four-regime model is estimated on 2005--2015 and frozen. Model prediction is the saving that it "
           r"expects, in the crisis column for programs that start in the filtered crisis regime, as in the other "
           r"rows. Of the programs, 56 start in the filtered crisis regime, 35 of them in the COVID episode. "
           r"RAC-filtered is the regime-aware policy with the real-time filter; its 2005--2025 parameters are not "
           r"out of sample. AC-EWMA and AC-HAR re-solve the classic schedule every day at a volatility forecast. "
           r"The next row sets the level of the classic schedule at the mean range volatility of 2005--2015. The "
           r"schedules in volume time sell faster on days with more volume than the average of the previous 60 "
           r"days, one for one or with an exponent of one half. "
           r"Intervals come from a moving-block bootstrap with blocks of 20 days.")),
    "tab:replaywin": (
        r"Out-of-sample savings by starting regime and crisis episode",
        _n(r"This table reports the cost of the classic schedule (AC) and the saving of the other two policies "
           r"for five-day programs on the realised history of SPY, 2016--2025, by starting regime (Panel A) and "
           r"for the programs that start in the crisis regime, by episode (Panel B). An episode groups crisis "
           r"starts separated by at most ten trading days.", JBP, r"Saving is the reduction of $J$ relative to AC, "
           r"in percent. The regime model is estimated on 2005--2015 and frozen, and the starting regime is the "
           r"most likely one at the previous close.", RACF, EWMA)),
    "tab:rq3": (
        r"Regret under model misspecification",
        _n(r"This table reports the regret of policies designed for the estimated market (SPY, $K=4$ regimes, "
           r"elasticity of impact to volatility $\hat\beta=0.7$) when the true market differs from it in one "
           r"respect, the one of the row.", REG, J, r"There are 20,000 paths per market, common to all policies.",
           TWAP, AC, EWMA, RACF_S, r"Worst case is the highest value of each column over the eleven markets. "
           r"The last row is outside that set.")),
    "fig:breakeven": (
        r"Regret and the true elasticity of impact to volatility",
        _n(r"This figure plots the regret of each policy against the true elasticity of impact to volatility "
           r"$\beta$.", REG, J, AC, r"RAC-filtered is the regime-aware policy used with the real-time filter, "
           r"designed at $\hat\beta=1$, at $\hat\beta=0.7$ or at the true $\beta$. The break-even is the point "
           r"where its line crosses that of AC. The shaded area is the range of $\beta$ measured for the index "
           r"and large stocks in Table~\ref{tab:crsp}. There are 20,000 paths per value of $\beta$, simulated "
           r"with the four-regime model of SPY, 2005--2025.")),
    "tab:breakeven": (
        r"Break-even elasticity of impact to volatility",
        _n(r"This table reports the true elasticity of impact to volatility $\beta$ above which a policy designed "
           r"at $\hat\beta$ has a higher $J$ than the classic one.", J, r"The first five columns are for the "
           r"regime-aware policy in the four-regime model of SPY, 2005--2025. Prop.~\ref{prop:breakeven} is the "
           r"second-order formula. The exact columns observe the regime, which never changes (persistent) or "
           r"follows the estimated transition matrix (switching), and the simulated one uses the real-time "
           r"filter on two sets of 20,000 paths, separated by a slash. The last three columns use the model "
           r"estimated on 2005--2015 and frozen, its own prediction and the realised history of SPY for "
           r"2016--2025. AC-EWMA re-solves the classic schedule every day at a volatility forecast.")),
    "fig:kappa": (
        r"Saving from regime information and dispersion of urgency across regimes",
        _n(r"This figure plots the saving of the regime-aware policies against the ratio of the highest to the "
           r"lowest urgency $\kappa$ across regimes. Each point is a value of $\beta$, the elasticity of impact "
           r"to volatility, and policies are designed at the true $\beta$.", SAV, J, AC, RACF, RACO,
           r"There are 30,000 paths per value of $\beta$, simulated with the four-regime model of SPY, "
           r"2005--2025, and risk aversion is recalibrated at each one. Vertical bars are 95\% confidence "
           r"intervals from the paired differences by path.")),
}
SUPP = {
    "tab:urgency": (
        r"Value of regime information by urgency of the trader",
        _n(r"This table reports the saving of the regime-aware policy over the classic Almgren--Chriss schedule for the average market, which ignores the regime, and the break-even elasticity, for traders and programs of different urgency. Saving is the reduction of $J$, the risk-adjusted execution cost (impact cost plus the penalty for price risk), when both policies know the true parameters and the elasticity of impact to volatility is $\beta=0.7$. The break-even is the true $\beta$ above which the regime-aware policy designed at $\hat\beta=0.7$ has a higher $J$ than the classic schedule. Panel A changes risk aversion so that the urgency of the average market over the five days, $\kappa M$, takes the value of the row; 2 is the base case. Panel B keeps the risk aversion and the impact coefficients of the base case and changes the length of the program.",
           ALL,
           r"The model is the four-regime model of SPY, 2005--2025.",
           EXACT)),
    "tab:notation": (
        r"Notation",
        r"This table lists the main symbols of the paper and of this appendix."),
    "tab:regimesK": (
        r"Estimated regimes with three, four and five states",
        _n(r"This table reports the regimes of Gaussian hidden Markov models with $K=3$, 4 and 5 states, estimated "
           r"on daily SPY returns and log Garman--Klass range volatility, CRSP, 2005--2025. Ann.\ vol.\ is the "
           r"annualised volatility of returns, Mean the mean daily return, Share the stationary probability of "
           r"the state and Duration its expected length. States are ordered by volatility. The model with "
           r"$K=4$ is the one used in the paper.")),
    "tab:emission": (
        r"Distribution of log range volatility by regime",
        _n(r"This table reports, for each regime of the four-state hidden Markov model, the mean and the standard "
           r"deviation of the log of daily Garman--Klass range volatility, $\ln\hat\sigma^{\mathrm{GK}}$, and its "
           r"correlation with the daily return. The model is estimated on daily SPY data, CRSP, 2005--2025.")),
    "tab:bic": (
        r"Selection of the number of regimes",
        _n(r"This table reports the log-likelihood and the Bayesian information criterion (BIC) of Gaussian hidden "
           r"Markov models with $K$ states, estimated on daily SPY returns and log Garman--Klass range volatility, "
           r"CRSP, 2005--2025. A lower BIC is better.")),
    "tab:desc": (
        r"Descriptive statistics by regime",
        _n(r"This table reports statistics of daily SPY returns and volume by regime, CRSP, 2005--2025. A day "
           r"belongs to the regime with the highest filtered probability in the four-state hidden Markov model. "
           r"Mean, Std., Skew.\ and Ex.\ kurt.\ are the mean, standard deviation, skewness and excess kurtosis of "
           r"daily returns. Median GK vol.\ is the median Garman--Klass range volatility, annualised. Rel.\ volume "
           r"is the median of daily volume divided by its trailing 60-day median.")),
    "fig:stacked": (
        r"Filtered probabilities of the four regimes",
        _n(r"This figure plots, for each day, the probability of the calm, normal, stressed and crisis regimes of "
           r"the four-state hidden Markov model of SPY, CRSP, 2005--2025. The four probabilities are stacked and "
           r"add up to one. They come from the real-time filter, which uses only data up to that day; the "
           r"parameters are estimated on the full sample.")),
    "tab:confusion": (
        r"Real-time and ex-post classification of regimes",
        _n(r"This table reports how the real-time filter classifies the days of each ex-post regime, for daily SPY "
           r"data, 2005--2025. Rows are the most likely regime given the whole sample (smoothed) and columns the "
           r"most likely regime given the data up to that day (filtered), both from the four-state hidden Markov "
           r"model. Entries are shares of the days of the row, so rows sum to one. Bold marks the days on which the "
           r"two classifications agree.")),
    "tab:episodes": (
        r"Crisis episodes and their detection in real time",
        _n(r"This table lists the episodes of at least five consecutive trading days in the crisis regime, for "
           r"daily SPY data, 2005--2025, according to the smoothed regime of the four-state hidden Markov model, "
           r"which uses the whole sample. Days is the length of the episode in trading days. Filter lag is the "
           r"number of trading days from its start until the real-time filter first gives the crisis regime a "
           r"probability above 0.5. Days flagged is the share of the days of the episode with a filtered "
           r"probability above 0.5.")),
    "tab:oos": (
        r"Crisis detection with out-of-sample parameters",
        _n(r"This table compares the detection of the crisis episodes of 2016--2025 in daily SPY data by two "
           r"real-time filters. The out-of-sample filter uses the parameters of the four-state hidden Markov model "
           r"estimated on 2005--2015 only, and the full-sample filter those estimated on 2005--2025. Episodes are "
           r"those of Table~\ref{tab:episodes}. Lag is the number of trading days from the start of the episode "
           r"until the filtered probability of the crisis regime first exceeds 0.5, and Days flagged the share of "
           r"the days of the episode above that value.")),
    "tab:J": (
        r"Policies on the criterion $J$ and on the mean--variance objective",
        _n(r"This table compares the policies on two criteria in the base case, with an elasticity of impact to "
           r"volatility $\beta=0.7$.", JBP, r"$\E[J]$ is its mean over paths.", MV, r"Regret is the percentage by "
           r"which the $J$ of a policy exceeds that of RAC-oracle. Saving is the reduction of $J$, or of MV in the "
           r"last column, relative to AC, in percent, for all programs and for those that start in the "
           r"crisis regime.", SIM, r"There are 50,000 paths, common to all policies.", TWAP, AC, START, EWMA, RACF,
           RACO, SEEDS, r"Standard errors of $\E[J]$ are 0.26 to 0.38~bp; differences between policies are measured "
           r"on common paths and are much more precise.")),
    "tab:rq3mv": (
        r"Regret under model misspecification on the mean--variance objective",
        _n(r"This table repeats Table~\ref{P-tab:rq3} on the mean--variance objective and adds the learned policies of "
           r"Section~\ref{app:rl}. It reports the regret of "
           r"policies designed for the estimated market (SPY, $K=4$ regimes, elasticity of impact to volatility "
           r"$\hat\beta=0.7$) when the true market is another one.", MV, REG_MV, MARKETS, r"Programs last five days "
           r"of 13 steps, with 20,000 paths per market, common to all policies.", TWAP, AC, EWMA, RACF_S, PPO,
           r"Worst case is the highest value of each column over the eleven markets.")),
    "tab:shrink": (
        r"Regret of shrinkage policies",
        _n(r"This table reports the regret of policies that sell the fraction "
           r"$w f^{\mathrm{RAC}}+(1-w)f^{\mathrm{AC}}$ of the remaining inventory, between the classic policy "
           r"($w=0$) and the regime-aware policy with the real-time filter ($w=1$), both designed at an elasticity "
           r"of impact to volatility $\hat\beta=0.7$.", REG, J, r"The rows are the eleven markets of "
           r"Table~\ref{P-tab:rq3} and a grid of the true $\beta$. The weight $w=0.6$ minimises the highest regret "
           r"over $\beta\in[0,2]$ on a separate set of paths. The evaluation uses 20,000 new paths per market. "
           r"Bold marks the lowest worst case.")),
    "tab:mvexact": (
        r"Saving and break-even elasticity on the two criteria",
        _n(r"This table compares the regime-aware and the classic policy on $J$ and on the mean--variance objective.",
           J, r"MV is the mean shortfall plus $\lambda$ times its variance. The second row takes the variance among "
           r"programs that start in the same regime and then averages over regimes, and the third the variance "
           r"among all programs. Saving is the reduction of the criterion relative to the classic schedule, in "
           r"percent, at an elasticity of impact to volatility $\beta=0.7$. The break-even is the true $\beta$ above "
           r"which the regime-aware policy designed at $\hat\beta$ does worse than the classic one, for all starts, "
           r"with the estimated transition matrix or with regimes that never change. The minimax $w$ is the weight "
           r"of the regime-aware policy in Section~\ref{app:shrink} that minimises the highest regret over "
           r"$\beta\in[0,2]$, in steps of 0.1 for $\beta$ and 0.05 for $w$. Values are exact, with the regime observed, for the four-regime model "
           r"of SPY, 2005--2025, and risk aversion is fixed.")),
    "tab:theory": (
        r"Value of regime information in closed form and from the exact recursion",
        _n(r"This table compares the value of regime information in the second-order formula of "
           r"Proposition~\ref{P-prop:value} with its exact value, for each true elasticity of impact to volatility "
           r"$\beta$. The value is $(J_{AC}-J^*)/J^*$ in percent, with $J^*$ the expected cost of the regime-aware "
           r"policy, which is optimal, and $J_{AC}$ that of the classic Almgren--Chriss schedule for the average "
           r"market, which ignores the regime.", J, r"Table~\ref{tab:kappagrid} divides by $J_{AC}$ instead. Exact "
           r"values come from the backward recursion of the expected criterion, with the regime observed, and use "
           r"regimes that never change (persistent) or the estimated transition matrix (switching).", ALL,
           r"The model is the four-regime model of SPY, 2005--2025, with programs of five days of 13 steps, and "
           r"risk aversion is fixed at its calibration for $\beta=1$.")),
    "tab:kappagrid": (
        r"Value of regime information by elasticity of impact to volatility",
        _n(r"This table reports the saving of each policy for values of the elasticity of impact to volatility "
           r"$\beta$ from 0 to 2, when policies are designed at the true $\beta$. It contains the data of "
           r"Figure~\ref{P-fig:kappa}. $\max\kappa/\min\kappa$ is the ratio of the highest to the lowest urgency "
           r"across regimes.", SAV, J, ALL, AC, RACF, EWMA, RACO, SIM, r"There are 30,000 paths per row, common to "
           r"all policies, and risk aversion is recalibrated at each $\beta$. The 95\% confidence intervals, in "
           r"brackets, come from the paired differences by path.")),
    "tab:robust": (
        r"Value of regime information by program length",
        _n(r"This table reports the saving of RAC-filtered for programs of five, ten and twenty days of 13 steps, "
           r"and three values of the elasticity of impact to volatility $\beta$, when policies are designed at the "
           r"true $\beta$. The first number is for all programs and the second, after the slash, for those that "
           r"start in the crisis regime, with its 95\% confidence interval in brackets for $\beta=0.7$, from the "
           r"paired differences by path.", SAV, J, AC, RACF, r"Programs are simulated with the four-regime model "
           r"estimated on daily SPY data for 2005--2025, with 30,000 paths per cell, common to both policies.")),
    "tab:betaemp": (
        r"Elasticity of impact to volatility for SPY and QQQ",
        _n(r"This table reports time-series estimates of $\beta$, the elasticity of impact to volatility, for two "
           r"index ETFs, from daily CRSP data for 2005--2025. $V$ is daily share volume, $\sigma$ the "
           r"Garman--Klass range volatility and $e$ the elasticity of volume to volatility, which gives "
           r"$\beta=1-\delta e$ by \eqref{P-eq:betadecomp} for an impact that grows with order size to the power "
           r"$\delta$. Each row is a regression of log volume on log volatility with the specification shown, "
           r"except for two. The regime medians compare the median volume and volatility of crisis and calm days. "
           r"The Amihud rows regress the log of the ratio $|r_t|/(P_tV_t)$ on log volatility, and the slope is "
           r"$\beta$ under linear impact. FE are fixed effects. Newey--West standard errors are in parentheses, "
           r"with 10 lags for daily data and 4 for five-day blocks.")),
    "tab:regimevalue": (
        r"Value of regime information with impact measured regime by regime",
        _n(r"This table reports the saving of the regime-aware policy over the classic Almgren--Chriss schedule for "
           r"the average market, which ignores the regime, for US common stocks by group of NYSE size deciles, "
           r"under two profiles of impact across regimes. Saving is the reduction of $J$, the risk-adjusted "
           r"execution cost (impact cost plus the penalty for price risk), in percent. Measured uses the impact of "
           r"each regime as estimated in Table~\ref{tab:regimebeta}, from turnover or from the Amihud ratio. "
           r"Constant uses $\eta\propto\sigma^\beta$ with the pooled estimate of $\beta$, the elasticity of impact "
           r"to volatility, on the same volatilities.", ALL, EXACT, r"Volatilities by regime are measured within a "
           r"stock and year, CRSP, 2005--2024, so savings are lower than in Table~\ref{P-tab:valuemap} and the "
           r"comparison is between columns.")),
    "tab:basketmoments": (
        r"Stock volatility and correlation by market regime",
        _n(r"This table reports the volatility of single stocks and the correlation between stocks in each market "
           r"regime, by NYSE size decile, from daily CRSP data for US common stocks, 2005--2024. The regime of a "
           r"day is the most likely filtered regime of the SPY hidden Markov model. Stocks is the average number of "
           r"stocks per day, and days with fewer than 20 stocks in the decile are excluded. Stock volatility is the "
           r"square root of the cross-sectional mean of squared returns. Mean correlation is the mean pairwise "
           r"covariance, from the equal-weighted return of the decile, divided by the mean variance. The last two "
           r"columns are ratios of volatility in the crisis regime to volatility in the calm regime, for a single "
           r"stock and for the systematic part, the square root of the mean pairwise covariance.")),
    "tab:replaywindows": (
        r"Out-of-sample savings in five market episodes",
        _n(r"This table reports the cost of the classic schedule (AC) and the saving of the other two policies for "
           r"the five-day programs that start in five periods of market stress, on the realised history of SPY, "
           r"whatever the starting regime.", JBP, r"Saving is the reduction of $J$ relative to AC, in percent. The regime "
           r"model is estimated on 2005--2015 and frozen.", AC, RACF, EWMA)),
    "tab:replaygrid": (
        r"Out-of-sample savings when the true elasticity differs from the design",
        _n(r"This table reports the saving of policies designed at an elasticity of impact to volatility "
           r"$\hat\beta=0.7$ or $\hat\beta=1$ when the true elasticity is $\beta$. The first number is for all "
           r"programs and the number in parentheses for those that start in the crisis regime, the true one in the "
           r"model prediction and the filtered one in the realised rows. Saving is "
           r"the reduction of $J$ relative to the classic Almgren--Chriss schedule for the average market, which "
           r"ignores the regime, designed at the same $\hat\beta$, in percent.", J, r"The four-regime model is "
           r"estimated on SPY data for 2005--2015 and frozen. Model prediction is the saving that it expects, from "
           r"the exact backward recursion with the regime observed. The realised rows use the history of SPY for "
           r"2016--2025, with a five-day program starting on every trading day.", RACF, EWMA,
           r"Risk aversion is set in the true market.")),
    "tab:switching": (
        r"Regime switching, break-even elasticity and value of regime information",
        _n(r"This table reports how the frequency of regime changes affects the regime-aware policy. The transition "
           r"matrix is $P_m=I+m(P-I)$, with $P$ the matrix estimated on SPY data for 2005--2025. Regimes never "
           r"change at $m=0$, change as estimated at $m=1$ and twice as often at $m=2$. The break-even is the true "
           r"elasticity of impact to volatility $\beta$ above which the policy designed at $\hat\beta$ has a higher "
           r"$J$ than the classic Almgren--Chriss schedule for the average market, which ignores the regime. The "
           r"value is $(J_{AC}-J^*)/J^*$ in percent, with $J^*$ the expected cost of the regime-aware policy "
           r"designed at the true $\beta$ and $J_{AC}$ that of the classic schedule.", J, ALL, r"All numbers come "
           r"from the exact backward recursion of the expected criterion, with the regime observed. Risk aversion is "
           r"fixed at its calibration for $\beta=1$.")),
    "tab:horizon": (
        r"Mean--variance objective by starting regime and program length",
        _n(r"This table reports MV, in basis points of the order's notional, for programs of five, ten and twenty "
           r"days of 13 steps, by the regime in which the program starts, in the base case with an elasticity of "
           r"impact to volatility $\beta=0.7$.", MV, TWAP, AC, START, RACF, RACO, r"Programs are simulated with the "
           r"four-regime model estimated on daily SPY data for 2005--2025, with 40,000 paths per program length, "
           r"common to all policies.")),
    "fig:shorthist": (
        r"Distribution of implementation shortfall",
        _n(r"This figure plots the density of the implementation shortfall, in basis points of the order's "
           r"notional, of three policies in the base case, with an elasticity of impact to volatility "
           r"$\beta=0.7$.", TWAP, AC, RACF, SIM, r"There are 50,000 paths, common to all policies. The horizontal "
           r"axis covers the 0.1 to 99.9 percentiles of TWAP.")),
    "tab:robustfull": (
        r"Value of regime information in all robustness configurations",
        _n(r"This table reports the saving of three policies in 27 configurations of the simulated market. The "
           r"regime model is estimated on daily data for SPY or QQQ, 2005--2025, with $K$ regimes; programs last 5, "
           r"10 or 20 days of 13 steps; $\beta$ is the elasticity of impact to volatility, known to the policies; "
           r"and Drift says whether prices have the estimated mean return of each regime, which the policies "
           r"ignore.", SAV_MV, MV, r"All starts are all programs; crisis starts are the programs that begin in the "
           r"most volatile regime.", AC, RACF, RACO, START, r"There are 30,000 paths per configuration, common to "
           r"all policies. The 95\% confidence intervals, in brackets, come from a paired bootstrap over paths.")),
    "tab:rlmedian": (
        r"Regret of learned policies under model misspecification",
        _n(r"This table reports the regret of reinforcement-learning (PPO) agents and of the regime-aware policy "
           r"when the true market is not the estimated one (SPY, $K=4$ regimes, elasticity of impact to volatility "
           r"$\hat\beta=0.7$), for which the regime-aware policy is designed.", REG, J, MARKETS, r"Programs last five days of "
           r"13 steps, with 20,000 paths per market, common to all policies and to Table~\ref{P-tab:rq3}.", RACF_S,
           PPO, r"Worst case is the highest value of each column over the eleven markets. The last row, a true "
           r"$\beta$ of 2.5, is outside the stress set and uses another set of paths.")),
    "tab:rq3full": (
        r"Regret under model misspecification by learning agent",
        _n(r"This table reports the stress test of Table~\ref{P-tab:rq3} for each reinforcement-learning (PPO) agent. "
           r"B0 to B2 are trained on the estimated market, and R0 to R4 on markets drawn at random around it (domain "
           r"randomisation). The first number is the regret, in percent.", REG, J, r"The number in parentheses is the "
           r"saving over RAC-filtered, the regime-aware policy used with the real-time filter of the regime, that is, the "
           r"reduction of $J$ relative to that policy, in percent, negative when the agent does worse.", MARKETS,
           r"There are 20,000 paths per market, common to all policies. An asterisk marks savings different from "
           r"zero at the 5\% level in a paired $t$-test on the differences by path.")),
    "fig:learning": (
        r"Training cost of the PPO agents",
        _n(r"This figure plots the cost per program during the training of three reinforcement-learning (PPO) "
           r"agents, with the same settings and different random seeds, over 1.5 million steps. The cost is $J$, the "
           r"risk-adjusted execution cost (impact cost plus the penalty for price risk), in basis points of the "
           r"order's notional. Each point averages about 200 programs, and lines are rolling means of five points. The "
           r"dotted line is the mean $J$ of RAC-filtered, the regime-aware policy used with the real-time filter of "
           r"the regime, in the base case of Table~\ref{P-tab:rq1regime}. The market is the four-regime model of SPY "
           r"with an elasticity of impact to volatility $\beta=0.7$.")),
    "tab:rq2": (
        r"PPO agents and analytical policies in the correctly specified market",
        _n(r"This table compares reinforcement-learning (PPO) agents with the analytical policies in the market in "
           r"which the agents were trained, the four-regime model of SPY with an elasticity of impact to volatility "
           r"$\beta=0.7$.", MV, r"It is in basis points of the order's notional. Saving is the reduction of MV "
           r"relative to AC or, in the last column, relative to RAC-filtered, in percent, for all programs "
           r"and for those that start in the crisis regime.", TWAP, AC, EWMA, RACF, RACO, SEEDS, r"There are 30,000 "
           r"new paths of five-day programs, common to all policies. The 95\% confidence intervals, in brackets, "
           r"come from a paired bootstrap over paths.")),
    "fig:ppomap": (
        r"Inventory paths with a known and constant regime",
        _n(r"This figure plots the inventory left during a five-day program when one regime holds throughout and is "
           r"known with certainty, one panel per regime.", RACO, r"PPO seed 2 is the best of the three "
           r"reinforcement-learning agents of Table~\ref{tab:rq2}. Both policies are designed for the four-regime "
           r"model of SPY with an elasticity of impact to volatility $\beta=0.7$. Inventory is a fraction of the "
           r"order.")),
    "fig:rq2inv": (
        r"Average inventory of PPO agents and analytical policies",
        _n(r"This figure plots the inventory left during a five-day program, as a fraction of the order, averaged "
           r"over the 30,000 paths of Table~\ref{tab:rq2}.", TWAP, AC, RACF, SEEDS, r"The market is the four-regime "
           r"model of SPY with an elasticity of impact to volatility $\beta=0.7$.")),
    "fig:train300": (
        r"Training cost of the PPO agents in a shorter run",
        _n(r"This figure plots the cost per program during the training of three reinforcement-learning (PPO) agents "
           r"in a first run of 300,000 steps, with the same settings and random seeds as in Figure~\ref{fig:learning}. "
           r"The cost is $J$, the risk-adjusted execution cost (impact cost plus the penalty for price risk), in "
           r"basis points of the order's notional. Each point averages about 200 programs, and lines are rolling means of "
           r"five points. The dotted line is the mean $J$ of RAC-filtered, the regime-aware policy used with the "
           r"real-time filter of the regime, in the base case of Table~\ref{P-tab:rq1regime}. The market is the "
           r"four-regime model of SPY with an elasticity of impact to volatility $\beta=0.7$.")),
    "tab:costaware": (
        r"Regret under model misspecification by cost-aware agent",
        _n(r"This table reports the stress test of Table~\ref{P-tab:rq3} for each of the five cost-aware "
           r"reinforcement-learning (PPO) agents, C0 to C4, which are trained on markets drawn at random around the "
           r"estimated one and observe their realised execution costs. The first number is the regret, in percent.",
           REG, J, r"The number in parentheses is the saving over RAC-f, that is, the reduction of $J$ relative to that "
           r"policy, in percent, negative when the agent does worse.", AC, RACF_S, MARKETS, r"There are 20,000 "
           r"paths per market, common to all policies. An asterisk marks savings different from zero at the 5\% "
           r"level in a paired $t$-test on the differences by path.")),
    "tab:costbeta": (
        r"Regret of cost-aware agents by true elasticity",
        _n(r"This table reports the regret, in percent, for values of the true elasticity of impact to volatility "
           r"$\beta$, of policies designed for the estimated market ($\hat\beta=0.7$).", REG, J, AC, RACF_S,
           r"C0 to C4 are the cost-aware reinforcement-learning (PPO) agents, which are trained on markets drawn at "
           r"random around the estimated one and observe their realised execution costs. Robust is the median of the "
           r"five agents trained in the same way that do not observe them. Training covers values of $\beta$ "
           r"between 0 and 2, so $\beta=2.5$ is outside it. There are 20,000 new paths per value of $\beta$, common "
           r"to all policies.")),
    "tab:ppo": (
        r"Settings of the PPO agents",
        _n(r"This table lists the settings of the reinforcement-learning agents, trained with proximal policy "
           r"optimisation (PPO) in Stable-Baselines3 2.9 with PyTorch 2.15 on CPU. Base agents are trained on the "
           r"estimated market, robust agents on markets drawn at random around it (domain randomisation), and "
           r"cost-aware agents like the robust ones, with their realised execution costs as an additional "
           r"observation. $M$ is the number of steps of the program, $k$ the current step, $n$ the amount sold and "
           r"$y$ the inventory left.")),
    "tab:transition": (
        r"Daily transition matrix of the regimes",
        _n(r"This table reports the probability of moving from the regime of the row to the regime of the column from one trading day to the next, in the four-state hidden Markov model of SPY estimated on daily returns and log Garman--Klass range volatility, CRSP, 2005--2025.")),
    "tab:betamap": (
        r"Elasticity of impact and value of regime information under other impact laws",
        _n(r"This table reports the elasticity of impact to volatility $\beta$ and the saving that it implies, by NYSE size decile, under three laws for impact. $e$ is the 2SLS elasticity of share turnover to volatility in Table~\ref{P-tab:crsp}. The first two laws are $\beta=1-\delta e$, with impact proportional to volatility at a fixed participation rate and to the power $\delta$ of order size. Linear invariance is $\beta=\tfrac43-\tfrac23e$, from the linear version of market microstructure invariance. Saving is the reduction of $J$, the risk-adjusted execution cost (impact cost plus the penalty for price risk), of the regime-aware policy relative to the classic Almgren--Chriss schedule for the average market, which ignores the regime, for programs that start in the crisis regime. Policies are those of the linear model in every column, both know the true parameters, and risk aversion is set so that $\kappa M=2$ in the average market. Volatilities by regime are those of Table~\ref{P-tab:valuemap}.",
           EXACT)),
    "tab:regimebeta": (
        r"Elasticity of impact to volatility across market regimes",
        _n(r"This table reports estimates of $\beta$, the elasticity of impact to volatility, between market "
           r"regimes, for US common stocks by NYSE size decile, from daily CRSP data for 2005--2024. The unit of "
           r"observation is a stock, year and regime cell with at least five days (246,824 cells, 9,482 stocks), "
           r"and the regime of a day is the most likely filtered regime of the SPY hidden Markov model. The "
           r"elasticity between two regimes is the ratio of the jump in log liquidity to the jump in log "
           r"Parkinson volatility within a stock and year. In the turnover columns liquidity is share turnover "
           r"and $\beta=1-\delta e$, with $e$ its elasticity and $\delta=\tfrac12$; in the Amihud columns it is "
           r"the Amihud ratio for an order fixed in shares. C, N and S are the calm, normal and stressed "
           r"regimes, and S$\to$C is the step from stressed to crisis. Pooled is the 2SLS estimate with the "
           r"three regime dummies as instruments. Crisis $-$ rest is S$\to$C minus the mean of the other two "
           r"steps. Wald is the $\chi^2_2$ statistic for the equality of the three steps, with a 5\% critical "
           r"value of 5.99. Standard errors, in parentheses, are clustered by stock and by year and regime.")),
    "tab:basketsfull": (
        r"Value of regime information for baskets of stocks, all size deciles",
        _n(r"This table reports the saving of the regime-aware policy over the classic one and the break-even "
           r"elasticity, for equal-weighted baskets of $N$ stocks of the same NYSE size decile, sold as one "
           r"five-day program. Saving is the reduction of $J$, the impact cost plus the penalty for price risk. "
           r"The break-even is the true elasticity of impact to volatility $\beta$ above which the policy "
           r"designed at $\hat\beta=0.7$ does worse than the classic one, for all starts. ``Same urgency'' sets "
           r"risk aversion for each basket so that $\kappa M=2$, and ``Same $\lambda$'' keeps the risk aversion "
           r"of a single stock. The volatility of the basket comes from the mean variance and covariance of the "
           r"decile in each regime, CRSP, 2005--2024. Values are exact, with the regime observed.")),
    "tab:liquidity": (
        r"Spread and return reversal across market volatility",
        _n(r"This table reports two measures of trading costs that do not use the ratio of returns to volume, for US "
           r"common stocks by NYSE size decile, from daily CRSP data for 2005--2024. Panel A gives the bid--ask "
           r"spread of \citet{abdi2017simple}, estimated from close, high and low prices with the moment version "
           r"of their estimator, on calm and crisis days of the SPY hidden Markov model, and the elasticity of the "
           r"spread to Parkinson volatility between the two. A dash means that the average moment is negative. "
           r"Standard errors, in parentheses, are clustered by stock and by year and regime. Panel B is based on "
           r"the return reversal of \citet{pastor2003liquidity}, the response of the excess return of a stock to "
           r"its signed dollar volume of the previous day, relative to its median volume. The $t$-statistic is for "
           r"that response at median volatility, and a negative value is a reversal. The elasticity is how the "
           r"response changes with the volatility of the stock or of the market. Standard errors are clustered by "
           r"month.")),
    "tab:nonlinearbaskets": (
        r"Value of regime information with non-linear impact for single stocks and baskets",
        _n(r"This table reports the saving of the regime-aware policy over the classic policy for the average "
           r"market, which ignores the regime, and the break-even elasticity, for one stock and for "
           r"equal-weighted baskets of 20 and 100 stocks of NYSE size deciles 1, 5 and 10. The impact cost of a "
           r"step is proportional to $n^p$, with $n$ the amount sold. ``Linear'' is $p=2$ and $p=3/2$ is the "
           r"square-root law. Saving is the reduction of $J$, the risk-adjusted execution cost (impact cost plus "
           r"the penalty for price risk), for programs that start in the crisis regime, when both policies are "
           r"solved for the true $p$ and the true elasticity of impact to volatility $\beta$ (1.02, 0.77 and "
           r"0.74 in deciles 1, 5 and 10). The break-even is the true $\beta$ above which the regime-aware policy "
           r"designed at $\hat\beta=0.7$ has a higher $J$ than the classic policy, for all programs and, in "
           r"parentheses, for those that start in the crisis regime. The order is 5\% or 50\% of average daily "
           r"volume (ADV), sold over five days. Volatilities and correlations by regime come from CRSP data for "
           r"2005--2024. Policies are solved by dynamic programming on 1,601 inventory points, with the regime "
           r"observed and the estimated transition matrix.")),
}
FLOATS = {**MAIN, **SUPP}


def rewrite(tex: str) -> tuple[str, list[str]]:
    """Every table and figure of tex in the common format, with the title and notes of FLOATS."""
    done = []

    def one(m: re.Match) -> str:
        kind, s = m.group(1), m.group(0)
        label = re.search(r"\\label\{((?:tab|fig):[^}]+)\}", s).group(1)
        title, notes = FLOATS[label]
        done.append(label)
        cap = f"\\caption{{{title}.}}\\label{{{label}}}"
        note = f"\\floatnotes{{{notes}}}"
        if kind == "figure":
            img = re.search(r"\\includegraphics\[[^\]]*\]\{[^}]+\}", s).group(0)
            return f"\\begin{{figure}}[ht]\\centering\n{img}\n{cap}\n{note}\n\\end{{figure}}"
        i = s.index("\\begin{tabular}")
        body = "\\fittotext{" + s[i:s.index("\\end{tabular}") + len("\\end{tabular}")] + "}"
        pre = s[:i]
        size = next((z for z in ("\\scriptsize", "\\footnotesize") if z in pre), "\\small")
        sep = re.search(r"\\setlength\{\\tabcolsep\}\{[^}]+\}", pre)
        return (f"\\begin{{table}}[ht]\\centering{size}{sep.group(0) if sep else ''}\n{cap}\n{body}\n{note}\n"
                f"\\end{{table}}")

    out = re.sub(r"\\begin\{(table|figure)\}.*?\\end\{\1\}", one, tex, flags=re.S)
    return out, done


def main() -> None:
    root = Path(sys.argv[1])
    seen = []
    for p in [*sorted((root / "sections").glob("*.tex")), *sorted((root / "tables").glob("*.tex")),
              root / "supplement.tex"]:
        old = p.read_text(encoding="utf-8")
        new, done = rewrite(old)
        seen += done
        if new != old:
            p.write_text(new, encoding="utf-8", newline="\n")
            print(p.name, len(done))
    missing, twice = set(FLOATS) - set(seen), {x for x in seen if seen.count(x) > 1}
    print("floats:", len(seen), "| not found:", missing or "none", "| repeated:", twice or "none")


if __name__ == "__main__":
    main()
