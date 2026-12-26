r"""Paper-ready LaTeX tables for the new results, built from the aggregate CSVs in results/.

Writes notes/tables_2026-12-18.tex: booktabs tables with the title and the notes of floats.py, in the
format of the draft (\floatnotes and \fittotext are defined in the preambles of the paper). Numbers are never typed by hand; rerun this script after any
change to the underlying results.

Run from the root of noax-research:  python -m academic.papers.regime_execution.note_tables
or from code/ in regime-aware-execution:  python -m blanco.note_tables
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .floats import FLOATS

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "notes" / "tables_2026-12-18.tex"


def f(x, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def table(label, colspec, header, rows, *facts):
    """Title and notes come from floats.py; `facts` are numbers of the notes checked against the data."""
    title, notes = FLOATS[label]
    for x in facts:
        assert x in notes, f"{label}: the notes in floats.py do not say {x!r}"
    body = "\n".join(rows)
    return rf"""
\begin{{table}}[ht]\centering\small
\caption{{{title}.}}\label{{{label}}}
\fittotext{{\begin{{tabular}}{{{colspec}}}
\toprule
{header}
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\floatnotes{{{notes}}}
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
    return table("tab:regimebeta", "lccccccccc", head, rows,
                 f"{st.loc['all', 'cells']:,.0f} cells", f"{st.loc['all', 'stocks']:,.0f} stocks")


# ----------------------------------------------------------------------------- decile map
def t_value_map() -> str:
    v = pd.read_csv(RES / "value_map.csv")
    flt = pd.read_csv(RES / "sens_filter.csv").set_index("asset").filter_crisis
    bp = pd.read_csv(RES / "revision_bp.csv").set_index("decile")     # one trader, two order sizes
    rows = []
    for d in [str(i) for i in range(1, 11)]:
        x = v[(v.measure == "range") & (v.decile == d) & (v.beta_source == "beta_vol")].iloc[0]
        y = v[(v.measure == "range") & (v.decile == d) & (v.beta_source == "beta_amihud")].iloc[0]
        rows.append(f"{d} & {f(x.beta)} & {f(x.kappa_ratio)} & {f(x.save_all_pct)} & "
                    f"{f(x.save_crisis_pct)} & {f(flt['D' + d])} & {f(bp.loc[d, 'crisis_bp_0.5'], 1)} & "
                    f"{f(bp.loc[d, 'crisis_bp_0.05'], 1)} & {f(y.beta)} & {f(y.save_crisis_pct)} \\\\")
    rows.append(r"\midrule")
    for name, meas in (("SPY, daily returns", "close"), ("SPY, hidden Markov model", "hmm")):
        x = v[(v.measure == meas) & v.decile.str.startswith("SPY")]
        x = x.iloc[(x.beta - 0.7).abs().argsort()].iloc[0]
        b = bp.loc["SPY (CRSP)" if meas == "close" else "SPY (paper)"]
        rows.append(f"{name} & {f(x.beta)} & {f(x.kappa_ratio)} & {f(x.save_all_pct)} & "
                    f"{f(x.save_crisis_pct)} & {f(flt['SPY']) if meas == 'hmm' else ''} & "
                    f"{f(b['crisis_bp_0.5'], 1)} & {f(b['crisis_bp_0.05'], 1)} & & \\\\")
    head = (r"& \multicolumn{7}{c}{$\beta$ from turnover} & \multicolumn{2}{c}{$\beta$ from Amihud}\\"
            r"\cmidrule(lr){2-8}\cmidrule(lr){9-10}" "\n"
            r"& & $\kappa_{\text{crisis}}/\kappa_{\text{calm}}$ & \multicolumn{3}{c}{Saving (\% of $J$)} "
            r"& \multicolumn{2}{c}{Crisis starts (bp)} & & Crisis\\"
            r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}" "\n"
            r"Decile & $\beta$ & & All & Crisis & Crisis, filter & 50\% ADV & 5\% ADV & $\beta$ & (\%)\\")
    return table("tab:valuemap", "lccccccccc", head, rows)


# ----------------------------------------------------------------------------- baskets
def t_baskets() -> str:
    """Main text: deciles 1, 5 and 10, one stock and 20 stocks."""
    m = pd.read_csv(RES / "sens_baskets.csv").set_index(["convention", "decile", "N"]).sort_index()
    u, r = "same urgency", "same lam per notional"
    cols = [(v, c, n, k) for v, k in (("save_crisis", 1), ("save_all", 1), ("be_all", 2))
            for c, n in ((u, 1), (u, 20), (r, 20))]
    rows = [f"{d} & " + " & ".join(f(m.loc[(c, d, n), v], k) for v, c, n, k in cols) + r" \\" for d in (1, 5, 10)]
    three = r"\multicolumn{2}{c}{Same urgency} & Same $\lambda$"
    head = (r"& \multicolumn{3}{c}{Crisis starts, saving (\%)} & \multicolumn{3}{c}{All starts, saving (\%)} "
            r"& \multicolumn{3}{c}{Break-even $\beta$}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}" "\n"
            f"& {three} & {three} & {three}" r"\\\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-6}"
            r"\cmidrule(lr){7-7}\cmidrule(lr){8-9}\cmidrule(lr){10-10}" "\n"
            r"Decile & $N=1$ & $N=20$ & $N=20$ & $N=1$ & $N=20$ & $N=20$ & $N=1$ & $N=20$ & $N=20$\\")
    return table("tab:baskets", "lccccccccc", head, rows)


def t_baskets_full() -> str:
    m = pd.read_csv(RES / "sens_baskets.csv").set_index(["convention", "decile", "N"]).sort_index()
    u, r = "same urgency", "same lam per notional"
    cols = [("save_crisis", u, 1, 1), ("save_crisis", u, 20, 1), ("save_crisis", u, 100, 1),
            ("save_crisis", r, 20, 1), ("save_crisis", r, 100, 1), ("save_all", u, 1, 1), ("save_all", u, 20, 1),
            ("save_all", r, 20, 1), ("be_all", u, 1, 2), ("be_all", u, 20, 2), ("be_all", r, 20, 2)]
    rows = [f"{d} & " + " & ".join(f(m.loc[(c, d, n), v], k) for v, c, n, k in cols) + r" \\"
            for d in range(1, 11)]
    head = (r"& \multicolumn{5}{c}{Crisis starts, saving (\%)} & \multicolumn{3}{c}{All starts, saving (\%)} "
            r"& \multicolumn{3}{c}{Break-even $\beta$}\\"
            r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}" "\n"
            r"& \multicolumn{3}{c}{Same urgency} & \multicolumn{2}{c}{Same $\lambda$} & "
            r"\multicolumn{2}{c}{Same urgency} & Same $\lambda$ & \multicolumn{2}{c}{Same urgency} & Same $\lambda$\\"
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}\cmidrule(lr){10-11}"
            r"\cmidrule(lr){12-12}" "\n"
            r"Decile & $N=1$ & 20 & 100 & 20 & 100 & 1 & 20 & 20 & 1 & 20 & 20\\")
    return table("tab:basketsfull", "lccccccccccc", head, rows)


def t_urgency() -> str:
    t = pd.read_csv(RES / "sens_urgency.csv"); v = ["save_all", "save_crisis", "be_all", "be_crisis"]
    cells = lambda x: " & ".join(f(x[k], 1 if k.startswith("save") else 2) for k in v)
    rows = [r"\multicolumn{5}{l}{\textit{Panel A. Urgency of the average market, $\kappa M$, in a five-day program}}\\"]
    rows += [f"{x.x:g} & {cells(x)} \\\\" for _, x in t[(t.kind == "kM") & (t.x >= 1)].iterrows()]
    rows += [r"\midrule", r"\multicolumn{5}{l}{\textit{Panel B. Length of the program in days, same trader and impact}}\\"]
    rows += [f"{x.x:g} & {cells(x)} \\\\" for _, x in t[t.kind.str.contains("fixed")].iterrows()]
    head = (r"& \multicolumn{2}{c}{Saving (\%)} & \multicolumn{2}{c}{Break-even $\beta$}\\"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n" r"& All starts & Crisis starts & All starts & Crisis starts\\")
    return table("tab:urgency", "lcccc", head, rows)


def t_betamap() -> str:
    t = pd.read_csv(RES / "sens_mapping.csv").sort_values("decile")
    rows = [f"{int(x.decile)} & {f(x.e)} & " + " & ".join(
        f"{f(x['b_' + k])} & {f(x['cr_' + k], 1)}" for k in ("sqrt", "linear", "invariance_linear")) + r" \\"
        for _, x in t.iterrows()]
    head = (r"& & \multicolumn{2}{c}{$\delta=\tfrac12$} & \multicolumn{2}{c}{$\delta=1$} & "
            r"\multicolumn{2}{c}{Linear invariance}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}" "\n"
            r"Decile & $e$ & $\beta$ & Saving (\%) & $\beta$ & Saving (\%) & $\beta$ & Saving (\%)\\")
    return table("tab:betamap", "lccccccc", head, rows)


def t_transition() -> str:
    P = np.array(json.loads((RES / "regime_params.json").read_text())["transmat"])
    nm = ["Calm", "Normal", "Stressed", "Crisis"]
    return table("tab:transition", "lcccc", r"From $\backslash$ to & Calm & Normal & Stressed & Crisis\\",
                 [f"{nm[i]} & " + " & ".join(f(v, 3) for v in P[i]) + r" \\" for i in range(4)])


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
    return table("tab:basketmoments", "lcccccccccccc", head, rows)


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
            r"& \multicolumn{2}{c}{Crisis starts} & \multicolumn{2}{c}{All starts} & "
            r"\multicolumn{2}{c}{Crisis starts} & \multicolumn{2}{c}{All starts}\\" "\n"
            r"Deciles & Measured & Constant & Measured & Constant & Measured & Constant & Measured & "
            r"Constant\\")
    return table("tab:regimevalue", "lcccccccc", head, rows)


# ----------------------------------------------------------------------------- replay
def t_replay() -> str:
    r = pd.read_csv(RES / "replay.csv")
    a = r[(r.truth == "daily") & (r.beta_hat == 0.7) & (r.beta_true == 0.7)].iloc[0]
    c = pd.read_csv(RES / "replay_checks.csv").set_index("policy")
    pr = json.loads((RES / "replay_checks_text.json").read_text())["predicted"]
    # replay.py and replay_checks.py are two codes for the same replay
    for k, col in (("RAC", "RAC"), ("RAC full", "RAC-full"), ("EWMA 0.94", "AC-EWMA")):
        assert abs(c.loc[k, "all"] - a[f"{col}_all"]) < .02 and abs(c.loc[k, "crisis"] - a[f"{col}_crisis"]) < .02
    lo, hi = a.RAC_minus_EWMA_all.split(" [")[1].rstrip("]").split(", ")

    def line(name, k):
        x = c.loc[k]
        return (f"{name} & {f(x['all'])} & [{f(x.all_lo)}, {f(x.all_hi)}] & {f(x.crisis)} & {f(x.covid)} & "
                f"{f(x.other)} \\\\")
    vv = pd.read_csv(RES / "revision_volume.csv").query("impact == 'power law'").set_index("policy")
    assert abs(vv.loc["RAC", "all"] - c.loc["RAC", "all"]) < .01

    def vol(name, k):
        x = vv.loc[k]
        return (f"{name} & {f(x['all'])} & [{f(x.lo)}, {f(x.hi)}] & {f(x.crisis)} & {f(x.covid)} & "
                f"{f(x.other)} \\\\")
    g = c.loc["RAC"] - c.loc["EWMA 0.94"]
    rows = [f"Model prediction, observed regime & {f(a.model_all)} & & {f(pr['oracle']['crisis'])} & & \\\\",
            f"Model prediction, filtered regime & {f(pr['filter']['all'])} & & {f(pr['filter']['crisis'])} & & \\\\", r"\midrule",
            line("RAC-filtered, 2005--2015 parameters", "RAC"),
            line("RAC-filtered, 2005--2025 parameters", "RAC full"),
            line("AC-EWMA, decay 0.94", "EWMA 0.94"), line("AC-EWMA, decay 0.80", "EWMA 0.80"),
            line("AC-HAR", "HAR"), line("AC, level of range volatility", "AC, GK level 2005-15"),
            vol("AC in volume time, one for one", "volume"), vol("AC in volume time, half response", "volume, half"),
            r"\midrule",
            f"RAC-filtered minus AC-EWMA 0.94 (points) & {f(g['all'])} & [{f(float(lo))}, {f(float(hi))}] & "
            f"{f(g.crisis)} & {f(g.covid)} & {f(g.other)} \\\\"]
    head = (r"& \multicolumn{2}{c}{All starts} & \multicolumn{3}{c}{Crisis starts, saving (\%)}\\"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}" "\n"
            r"Policy & Saving (\%) & 95\% interval & All & COVID & Other\\")
    t1 = table("tab:replay", "lccccc", head, rows, f"{int(a.programs):,} five-day programs",
               f"{int(a.crisis_starts)} start in")

    w = pd.read_csv(RES / "replay_windows.csv")
    w = w[(w.beta_hat == 0.7) & ~w.window.str.startswith("year")]
    lines = []
    for _, x in w.iterrows():
        name = x.window.replace("start regime: ", "Starts in ").replace(" (", ", ").replace(")", "")
        name = name.replace("Feb-Apr", "Feb--Apr")
        lines.append(f"{name} & {x.programs:,} & {f(x.AC_J_bps, 0)} & {f(x['RAC'])} & {f(x['AC-EWMA'])} \\\\")
    ep = pd.read_csv(RES / "replay_episodes.csv"); bp = pd.read_csv(RES / "revision_crisis_episodes.csv")
    assert (ep.start == bp.start).all() and np.allclose(ep.RAC, bp.RAC)

    def days(a, b):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        if a == b:
            return f"{a.day} {a:%b %Y}"
        return f"{a.day}--{b.day} {b:%b %Y}" if a.month == b.month else f"{a.day} {a:%b} to {b.day} {b:%b %Y}"
    crises = [f"{days(x.start, x.end)} & {x.programs} & {f(y, 0)} & {f(x.RAC)} & {f(x.EWMA)} \\\\"
              for (_, x), y in zip(ep.iterrows(), bp.AC_bp)]
    head = (r"& & AC & \multicolumn{2}{c}{Saving (\%)}\\\cmidrule(lr){4-5}" "\n"
            r"& Programs & $J$ (bp) & RAC-filtered & AC-EWMA\\")
    pan = r"\multicolumn{5}{l}{\textit{%s}}\\"
    t2 = table("tab:replaywin", "lcccc", head, [pan % "Panel A. Regime at the start of the program", *lines[:4], r"\midrule",
                                               pan % "Panel B. Episodes in the crisis regime, by date of the starts", *crises])
    t2 += table("tab:replaywindows", "lcccc", head, lines[4:])

    rows = []
    for bh in (0.7, 1.0):
        g = r[(r.truth == "daily") & (r.beta_hat == bh)].set_index("beta_true")
        for lab, col in (("Model prediction", "model"), ("Realised, RAC-filtered", "RAC"),
                         ("Realised, AC-EWMA", "AC-EWMA")):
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
    t3 = table("tab:replaygrid", "l" + "c" * len(bts), head, rows)
    print(f"text of the appendix: smoothing over five days moves entries by up to {sall:.1f} points on "
          f"all starts and {smax:.1f} on crisis starts")
    return t1 + t2 + t3


# ----------------------------------------------------------------------------- criterion and other measures
def t_mv() -> str:
    t = pd.read_csv(RES / "revision_mv.csv")
    nm = {"J": "$J$", "MV given start": "MV, given the starting regime", "MV pooled": "MV, all starts pooled"}
    rows = [f"{nm[x.criterion]} & {f(x.saving, 1)} & {f(x['be_0.7'])} & {f(x['be_1'])} & {f(x['be_0.7_noswitch'])} & "
            f"{f(x['be_1_noswitch'])} & {f(x.w_minimax, 1)} \\\\" for _, x in t.iterrows()]
    head = (r"& & \multicolumn{2}{c}{Break-even $\beta$} & \multicolumn{2}{c}{Break-even, persistent regimes} & Minimax\\"
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}" "\n"
            r"Criterion & Saving (\%) & $\hat\beta=0.7$ & $\hat\beta=1$ & $\hat\beta=0.7$ & $\hat\beta=1$ & $w$\\")
    return table("tab:mvexact", "lcccccc", head, rows)


def t_liquidity() -> str:
    s = pd.read_csv(RES / "spread_beta.csv").query("measure == 'moment'").set_index("group")
    r = pd.read_csv(RES / "crsp_ps_beta.csv", dtype={"decile": str}).set_index(["decile", "sigma"])
    rows = [r"\multicolumn{4}{l}{\textit{Panel A. Bid--ask spread}}\\", r"Deciles & Calm (\%) & Crisis (\%) & Elasticity\\"]
    for g, n in (("1", "1"), ("2-3", "2--3"), ("4-7", "4--7"), ("8-10", "8--10")):
        x = s.loc[g]
        rows.append(f"{n} & {f(x.spread_calm_pct)} & {f(x.spread_crisis_pct)} & "
                    + (f"{f(x.beta_calm_crisis)} ({f(x.beta_calm_crisis_se)})" if np.isfinite(x.beta_calm_crisis) else "--") + r" \\")
    rows += [r"\midrule", r"\multicolumn{4}{l}{\textit{Panel B. Return reversal}}\\",
             r"Deciles & $t$ of the response & Elasticity, own volatility & Elasticity, market volatility\\"]
    for d in ("1", "2", "3", "5", "10", "all"):
        o, m = r.loc[(d, "own")], r.loc[(d, "market")]
        rows.append(f"{d.capitalize()} & {f(o.gamma0_t, 1)} & {f(o.beta_ps)} ({f(o.se)}) & {f(m.beta_ps)} ({f(m.se)}) \\\\")
    title, notes = FLOATS["tab:liquidity"]
    out = table("tab:liquidity", "lccc", "%", rows)
    return out.replace("%\n\\midrule\n", "")


def main() -> None:
    parts = [
        "% Generated by academic/papers/regime_execution/note_tables.py from results/*.csv.\n"
        "% Do not edit by hand: rerun the script.\n",
        "% ---- Main text, Section 5.2", t_urgency(),
        "% ---- Main text, Section 5.3", t_value_map(),
        "% ---- Main text, Section 5.4", t_baskets(),
        "% ---- Main text, Section 6 (two tables), appendix (grid)",
        t_replay(),
        "% ---- Appendix", t_baskets_full(), t_mv(), t_liquidity(), t_transition(), t_betamap(), t_regime_beta(), t_regime_value(), t_basket_moments(),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
