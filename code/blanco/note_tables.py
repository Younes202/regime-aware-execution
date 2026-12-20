"""Paper-ready LaTeX tables for the new results, built from the aggregate CSVs in results/.

Writes notes/tables_2026-12-18.tex: booktabs tables with caption, label and table notes, ready to
paste into the paper's sections. Numbers are never typed by hand; rerun this script after any
change to the underlying results.

Run from the root of noax-research:  python -m academic.papers.regime_execution.note_tables
or from code/ in regime-aware-execution:  python -m blanco.note_tables
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "notes" / "tables_2026-12-18.tex"


def f(x, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def table(caption, label, colspec, header, rows, notes):
    body = "\n".join(rows)
    wide = len(colspec) > 9            # wide tables are scaled to the text width (needs graphicx)
    open_ = "\\resizebox{\\textwidth}{!}{" if wide else ""
    close_ = "}" if wide else ""
    return rf"""
\begin{{table}}[ht]\centering\small
\caption{{{caption}}}\label{{{label}}}
{open_}\begin{{tabular}}{{{colspec}}}
\toprule
{header}
\midrule
{body}
\bottomrule
\end{{tabular}}{close_}
\begin{{minipage}}{{0.95\textwidth}}\footnotesize\smallskip
{notes}
\end{{minipage}}
\end{{table}}
"""


# ----------------------------------------------------------------------------- beta by regime
def t_regime_beta() -> str:
    r = pd.read_csv(RES / "regime_beta.csv")
    lab = {"1": "1", "2-3": "2--3", "4-7": "4--7", "8-10": "8--10", "all": "All"}
    rows = []
    for g in ["1", "2-3", "4-7", "8-10", "all"]:
        v = r[(r.group == g) & (r.measure == "vol")].iloc[0]
        a = r[(r.group == g) & (r.measure == "amihud")].iloc[0]
        rows.append(f"{lab[g]} & {f(v.pooled)} ({f(v.pooled_se)}) & {f(v.beta_calm_normal)} & "
                    f"{f(v.beta_normal_stressed)} & {f(v.beta_stressed_crisis)} & "
                    f"{f(v.crisis_minus_rest)} ({f(v.crisis_minus_rest_se)}) & {f(v.wald_equal_2df, 1)} & "
                    f"{f(a.pooled)} ({f(a.pooled_se)}) & {f(a.crisis_minus_rest)} "
                    f"({f(a.crisis_minus_rest_se)}) & {f(a.wald_equal_2df, 1)} \\\\")
    st = r[r.measure == "vol"].set_index("group")
    head = (r"& \multicolumn{6}{c}{Turnover} & \multicolumn{3}{c}{Amihud}\\"
            r"\cmidrule(lr){2-7}\cmidrule(lr){8-10}" "\n"
            r"NYSE size deciles & Pooled & C$\to$N & N$\to$S & S$\to$C & Crisis $-$ rest & Wald & "
            r"Pooled & Crisis $-$ rest & Wald\\")
    notes = (r"$\beta$ estimated on stock $\times$ year $\times$ regime cells, CRSP daily 2005--2024 "
             f"({st.loc['all', 'cells']:,.0f} cells with at least 5 days, "
             f"{st.loc['all', 'stocks']:,.0f} stocks), regime = most likely filtered regime of the SPY "
             r"HMM. Each log outcome is regressed on regime dummies within stock-year; the elasticity "
             r"between two regimes is the ratio of the jumps in the outcome and in log volatility "
             r"(Parkinson), so the regime dummies act as instruments. Turnover: $\beta=1-\delta e$ with "
             r"$\delta=\tfrac12$; Amihud: ratio for an order fixed in shares. C, N, S: calm, normal, "
             r"stressed. Pooled: 2SLS with all three dummies. Crisis $-$ rest: S$\to$C minus the mean of "
             r"the other two segments. Wald: equality of the three segment $\beta$s, $\chi^2_2$ (5\% "
             r"critical value 5.99). Standard errors clustered by stock and by year-regime.")
    return table(r"Elasticity of impact to volatility across market regimes", "tab:regimebeta",
                 "lccccccccc", head, rows, notes)


# ----------------------------------------------------------------------------- decile map
def t_value_map() -> str:
    v = pd.read_csv(RES / "value_map.csv")
    rows = []
    for d in [str(i) for i in range(1, 11)]:
        x = v[(v.measure == "range") & (v.decile == d) & (v.beta_source == "beta_vol")].iloc[0]
        y = v[(v.measure == "range") & (v.decile == d) & (v.beta_source == "beta_amihud")].iloc[0]
        rows.append(f"{d} & {f(x.beta)} & {f(x.kappa_ratio)} & {f(x.save_all_pct)} & "
                    f"{f(x.save_crisis_pct)} & {f(x.save_crisis_bp_1pct_sqrt, 1)} & "
                    f"{f(x.save_crisis_bp_5pct_sqrt, 1)} & {f(y.beta)} & {f(y.save_crisis_pct)} \\\\")
    rows.append(r"\midrule")
    for name, meas in (("SPY, CRSP", "close"), ("SPY, HMM calibration", "hmm")):
        x = v[(v.measure == meas) & v.decile.str.startswith("SPY")]
        x = x.iloc[(x.beta - 0.7).abs().argsort()].iloc[0]
        rows.append(f"{name} & {f(x.beta)} & {f(x.kappa_ratio)} & {f(x.save_all_pct)} & "
                    f"{f(x.save_crisis_pct)} & {f(x.save_crisis_bp_1pct_sqrt, 1)} & "
                    f"{f(x.save_crisis_bp_5pct_sqrt, 1)} & & \\\\")
    head = (r"& \multicolumn{6}{c}{$\beta$ from turnover} & \multicolumn{2}{c}{$\beta$ from Amihud}\\"
            r"\cmidrule(lr){2-7}\cmidrule(lr){8-9}" "\n"
            r"& & $\kappa_{\text{crisis}}/\kappa_{\text{calm}}$ & \multicolumn{2}{c}{Saving (\% of $J$)} "
            r"& \multicolumn{2}{c}{Crisis starts (bp)} & & Crisis\\"
            r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
            r"Decile & $\beta$ & & All & Crisis & 1\% ADV & 5\% ADV & $\beta$ & (\%)\\")
    notes = (r"Saving of the regime-aware policy over classic Almgren--Chriss on $J$, both correctly "
             r"specified, exact recursion with the estimated switching matrix and the regime observed; "
             r"five-day programs. Each stock's volatility in each market regime is its Parkinson "
             r"range volatility on the days of that regime, CRSP 2005--2024; stocks need at least 10 "
             r"days in every regime, and each stock enters the decile it spends most time in. $\beta$ "
             r"is the 2SLS estimate of the decile (the paper's CRSP table, \texttt{tab:crsp}). Basis points: square-root "
             r"law calibrated at the order's own size (1\% or 5\% of a day's volume over five days). "
             r"SPY, CRSP: SPY measured like a stock, with close-to-close volatility; "
             r"SPY, HMM calibration: the volatilities of the four regimes estimated on CRSP SPY (\texttt{tab:regimes}); both at $\beta=0.7$.")
    return table(r"Value of regime information by NYSE size decile", "tab:valuemap",
                 "lcccccccc", head, rows, notes)


# ----------------------------------------------------------------------------- baskets
def t_baskets() -> str:
    m = pd.read_csv(RES / "basket_map.csv")
    b = pd.read_csv(RES / "basket_breakeven.csv")
    m = m[m.beta_source == "decile beta (volume)"]
    sizes = ["1", "5", "20", "100", "decile EW"]
    rows = []
    for d in range(1, 11):
        x = m[m.decile == d].set_index("N")
        y = b[b.decile == d].set_index("N")
        rows.append(f"{d} & " + " & ".join(f(x.loc[n, "save_crisis_pct"], 1) for n in sizes) + " & "
                    + " & ".join(f(x.loc[n, "save_all_pct"], 1) for n in ("1", "20", "decile EW"))
                    + " & " + " & ".join(f(y.loc[n, "breakeven_all"]) for n in ("1", "20", "decile EW"))
                    + r" \\")
    head = (r"& \multicolumn{5}{c}{Crisis starts, saving (\%)} & \multicolumn{3}{c}{All starts (\%)} "
            r"& \multicolumn{3}{c}{Break-even $\beta$}\\"
            r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}" "\n"
            r"Decile & $N=1$ & 5 & 20 & 100 & All & 1 & 20 & All & 1 & 20 & All\\")
    notes = (r"A basket of $N$ stocks from one NYSE size decile, equal dollar weights, sold as one "
             r"program with a common schedule. Risk follows the basket's volatility, "
             r"$\sigma_N^2(z)=\overline{\text{var}}(z)/N+(1-1/N)\overline{\text{cov}}(z)$, with the "
             r"mean variance and mean pairwise covariance of the decile in regime $z$ measured day by "
             r"day from CRSP 2005--2024; impact is the mean across stocks of "
             r"$(\sigma_i(z)/\bar\sigma_i)^\beta$, with $\beta$ the decile's turnover estimate. All: "
             r"the whole decile, equal-weighted. Saving: regime-aware over classic AC on $J$, both "
             r"correctly specified. Break-even: true $\beta$ beyond which a policy designed at "
             r"$\hat\beta=0.7$ does worse than AC designed at $\hat\beta$, all starts.")
    return table(r"Baskets: value of regime information and break-even $\beta$ by basket size",
                 "tab:baskets", "lccccccccccc", head, rows, notes)


def t_basket_moments() -> str:
    m = pd.read_csv(RES / "basket_moments.csv")
    z = ["calm", "normal", "stressed", "crisis"]
    rows = [f"{int(r['decile'])} & {r.stocks_per_day:.0f} & "
            + " & ".join(f(100 * r[f'stock_vol_{k}'], 1) for k in z) + " & "
            + " & ".join(f(r[f'corr_{k}']) for k in z) + f" & {f(r['stock_vol_crisis_calm'], 1)} & "
            f"{f(r['systematic_vol_crisis_calm'], 1)} \\\\" for _, r in m.iterrows()]
    rows = [r.replace("nan", "--") for r in rows]
    head = (r"& & \multicolumn{4}{c}{Stock volatility (\% daily)} & \multicolumn{4}{c}{Mean correlation}"
            r" & \multicolumn{2}{c}{Crisis / calm}\\"
            r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-12}" "\n"
            r"Decile & Stocks & Calm & Normal & Stressed & Crisis & Calm & Normal & Stressed & Crisis "
            r"& Stock & Systematic\\")
    notes = (r"CRSP daily 2005--2024, days with at least 20 stocks in the decile. Stock volatility: "
             r"square root of the cross-sectional mean squared return. Mean correlation: mean pairwise "
             r"covariance over mean variance, from the equal-weighted decile return. Systematic: square "
             r"root of the mean pairwise covariance.")
    return table(r"Stock volatility and correlation by market regime", "tab:basketmoments",
                 "lcccccccccccc", head, rows, notes)


def t_regime_value() -> str:
    r = pd.read_csv(RES / "regime_beta_value.csv")
    lab = {"1": "1", "2-3": "2--3", "4-7": "4--7", "8-10": "8--10", "all": "All"}
    rows = []
    for g in ["1", "2-3", "4-7", "8-10", "all"]:
        cells = []
        for meas in ("vol", "amihud"):
            x = r[(r.group == g) & (r.measure == meas)].iloc[0]
            cells += [f(x.measured_save_crisis_switching_pct), f(x.constbeta_save_crisis_switching_pct),
                      f(x.measured_save_all_switching_pct), f(x.constbeta_save_all_switching_pct)]
        rows.append(f"{lab[g]} & " + " & ".join(cells) + r" \\")
    head = (r"& \multicolumn{4}{c}{Turnover} & \multicolumn{4}{c}{Amihud}\\"
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}" "\n"
            r"& \multicolumn{2}{c}{Crisis starts} & \multicolumn{2}{c}{All} & "
            r"\multicolumn{2}{c}{Crisis starts} & \multicolumn{2}{c}{All}\\" "\n"
            r"Deciles & Measured & Constant & Measured & Constant & Measured & Constant & Measured & "
            r"Constant\\")
    notes = (r"Saving of the regime-aware policy over classic AC on $J$ (\%), exact recursion with the "
             r"estimated switching matrix. Measured: impact profile across regimes as estimated in "
             r"Table~\ref{tab:regimebeta}. Constant: $\eta\propto\sigma^\beta$ with the pooled $\beta$, "
             r"on the same volatility profile. Volatility profiles are measured within stock-year, so "
             r"levels are below those of Table~\ref{tab:valuemap}; the comparison is between columns.")
    return table(r"Value with the impact profile measured regime by regime", "tab:regimevalue",
                 "lcccccccc", head, rows, notes)


# ----------------------------------------------------------------------------- replay
def _be(x, y, lo, hi):
    """Linear interpolation of the zero crossing between beta = lo and hi."""
    return lo + (hi - lo) * x / (x - y)


def t_replay() -> str:
    r = pd.read_csv(RES / "replay.csv")
    a = r[(r.truth == "daily") & (r.beta_hat == 0.7) & (r.beta_true == 0.7)].iloc[0]
    rac_ci = a.RAC_all_ci.split(" to "); racc_ci = a.RAC_crisis_ci.split(" to ")
    ew_ci = a["AC-EWMA_all_ci"].split(" to "); ewc_ci = a["AC-EWMA_crisis_ci"].split(" to ")
    d_all, d_cr = a.RAC_minus_EWMA_all, a.RAC_minus_EWMA_crisis

    def ci(c):
        return "[" + ", ".join(f(float(v)) for v in c) + "]"

    def dci(s):
        v, rest = s.split(" [")
        lo, hi = rest.rstrip("]").split(", ")
        return f"{f(float(v))} [{f(float(lo))}, {f(float(hi))}]"

    rows = [f"Model prediction (2005--2015 model, regime observed) & {f(a.model_all)} & & "
            f"{f(a.model_crisis)} & \\\\",
            f"Regime-aware, out-of-sample filter & {f(a.RAC_all)} & {ci(rac_ci)} & {f(a.RAC_crisis)} & "
            f"{ci(racc_ci)} \\\\",
            f"Regime-aware, full-sample parameters & {f(a['RAC-full_all'])} & & "
            f"{f(a['RAC-full_crisis'])} & \\\\",
            f"AC re-solved daily at an EWMA volatility forecast & {f(a['AC-EWMA_all'])} & {ci(ew_ci)} & "
            f"{f(a['AC-EWMA_crisis'])} & {ci(ewc_ci)} \\\\",
            r"\midrule",
            f"Regime-aware minus EWMA (points) & \\multicolumn{{2}}{{c}}{{{dci(d_all)}}} & "
            f"\\multicolumn{{2}}{{c}}{{{dci(d_cr)}}} \\\\"]
    head = (r"& \multicolumn{2}{c}{All starts} & \multicolumn{2}{c}{Crisis starts}\\"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
            r"Policy & Saving (\%) & 95\% interval & Saving (\%) & 95\% interval\\")
    notes = (r"SPY. The four-state HMM is estimated on 2005--2015 and frozen; the forward filter runs in "
             r"real time through 2016--2025. A five-day program (13 steps a day) starts on every "
             f"trading day from January 2016: {int(a.programs):,} programs, {int(a.crisis_starts)} of "
             r"them starting in the filtered crisis regime. Each day the policy trades on the filtered "
             r"belief at the previous close. $J$ is evaluated with the Garman--Klass volatility "
             r"realised that day, $\eta_d\propto\sigma_d^{\beta}$, $\hat\beta=\beta=0.7$. Saving over "
             r"classic AC designed for the unconditional 2005--2015 market. EWMA: RiskMetrics, decay "
             r"0.94, on Garman--Klass variance; AC re-solved each day for the remaining horizon. "
             r"Intervals: moving-block bootstrap over start dates, blocks of 20.")
    t1 = table(r"Out-of-sample historical replay, SPY 2016--2025", "tab:replay", "lcccc", head, rows,
               notes)

    w = pd.read_csv(RES / "replay_windows.csv")
    w = w[(w.beta_hat == 0.7) & ~w.window.str.startswith("year")]
    rows = []
    for i, (_, x) in enumerate(w.iterrows()):
        name = x.window.replace("start regime: ", "Starts in ").replace(" (", ", ").replace(")", "")
        name = name.replace("Feb-Apr", "Feb--Apr")
        if i == 4:
            rows.append(r"\midrule")
        rows.append(f"{name} & {x.programs:,} & {f(x.AC_J_bps, 0)} & {f(x['RAC'])} & {f(x['AC-EWMA'])} \\\\")
    head = r"Window & Programs & AC, $J$ (bp) & Regime-aware (\%) & EWMA (\%)\\"
    notes = (r"Saving over classic AC on realised $J$ for programs starting in each window; design as "
             r"in Table~\ref{tab:replay}. Start regime: most likely filtered regime at the previous "
             r"close. $J$ in the paper's bp convention (linear impact calibrated at 10\% "
             r"participation).")
    t2 = table(r"Historical replay by start regime and episode", "tab:replaywin", "lcccc", head, rows,
               notes)

    rows = []
    for bh in (0.7, 1.0):
        g = r[(r.truth == "daily") & (r.beta_hat == bh)].set_index("beta_true")
        for lab, col in (("Model prediction", "model"), ("Replay, regime-aware", "RAC"),
                         ("Replay, EWMA", "AC-EWMA")):
            rows.append(f"$\\hat\\beta={bh:g}$, {lab} & "
                        + " & ".join(f"{f(g.loc[b, f'{col}_all'], 1)} ({f(g.loc[b, f'{col}_crisis'], 1)})"
                                     for b in g.index) + r" \\")
        if bh == 0.7:
            rows.append(r"\midrule")
    bts = r[(r.truth == "daily") & (r.beta_hat == 0.7)].beta_true.tolist()
    # largest change from smoothing the realised volatility, over the replay entries shown
    cols = [f"{c}_{w}" for c in ("RAC", "AC-EWMA") for w in ("all", "crisis")]
    dd = r[r.truth == "daily"].set_index(["beta_hat", "beta_true"])[cols]
    ds = r[r.truth == "smooth5"].set_index(["beta_hat", "beta_true"])[cols]
    smooth = (dd - ds).abs()
    smax, sall = smooth.to_numpy().max(), smooth[[c for c in cols if c.endswith("all")]].to_numpy().max()
    head = r"& " + " & ".join(f"$\\beta={b:g}$" for b in bts) + r"\\"
    notes = (r"Saving over classic AC on $J$ (\%), all starts and, in brackets, crisis starts, when the "
             r"true $\beta$ differs from the design $\hat\beta$. Both policies are designed at "
             r"$\hat\beta$; risk aversion is set in the true market. Smoothing the realised volatility "
             f"over five days changes no entry by more than {sall:.1f} points on all starts and "
             f"{smax:.1f} on crisis starts (results/replay.csv).")
    t3 = table(r"Model risk in history: saving against the true $\beta$", "tab:replaygrid",
               "l" + "c" * len(bts), head, rows, notes)

    g = r[(r.truth == "daily") & (r.beta_hat == 0.7)].set_index("beta_true")
    be = {k: (_be(g.loc[1.0, c], g.loc[1.5, c], 1.0, 1.5)) for k, c in
          (("m_all", "model_all"), ("m_cr", "model_crisis"), ("h_all", "RAC_all"), ("h_cr", "RAC_crisis"))}
    rows = [f"Exact recursion, frozen 2005--2015 model & {f(be['m_all'])} & {f(be['m_cr'])} \\\\",
            f"Historical replay, 2016--2025 & {f(be['h_all'])} & {f(be['h_cr'])} \\\\",
            r"Simulation (paper's break-even table, \texttt{tab:breakeven}) & & \\"]
    head = r"& All starts & Crisis starts\\"
    notes = (r"True $\beta$ at which the regime-aware policy designed at $\hat\beta=0.7$ stops beating "
             r"classic AC on $J$, interpolated linearly between $\beta=1$ and $\beta=1.5$. The "
             r"simulation row is to be filled from the paper's own break-even table at $\hat\beta=0.7$.")
    t4 = table(r"Break-even $\beta$: model and history ($\hat\beta=0.7$)", "tab:breakevenhist", "lcc",
               head, rows, notes)
    return t1 + t2 + t3 + t4


def main() -> None:
    parts = [
        "% Generated by academic/papers/regime_execution/note_tables.py from results/*.csv.\n"
        "% Do not edit by hand: rerun the script.\n",
        "% ---- Main text, Section 4.3", t_regime_beta(),
        "% ---- Main text, Section 5.3", t_value_map(),
        "% ---- Main text, Section 5.4", t_baskets(),
        "% ---- Main text, Section 6 (two tables) and Section 7.3 (break-even), appendix (grid)",
        t_replay(),
        "% ---- Appendix", t_regime_value(), t_basket_moments(),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
