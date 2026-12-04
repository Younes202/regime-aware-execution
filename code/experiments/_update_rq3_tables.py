"""Write the 5-seed RQ3 numbers into paper/sections/06_results.tex and appendix.tex."""
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
BS = "\\"
e = pd.read_csv(ROOT / "results/rq3_eval.csv")
p = pd.read_csv(ROOT / "results/rq3_pairwise.csv")
order = ["base", "impact_x0.5", "impact_x2", "beta0", "beta2", "persist_short", "persist_long",
         "vol_x0.8", "vol_x1.2", "K3_true", "K5_true"]
labels = ["Base (well specified)", r"Impact $\times0.5$", r"Impact $\times2$", r"Liquidity $\beta=0$",
          r"Liquidity $\beta=2$", "Regimes shorter", "Regimes longer", r"Volatility $\times0.8$",
          r"Volatility $\times1.2$", "True $K=3$", "True $K=5$"]
rob = e[e.policy.str.startswith("PPO-robust")].groupby("scenario").regret_vs_oracle_pct
rmean, rmed, rmin, rmax = rob.mean(), rob.median(), rob.min(), rob.max()
racR = e[e.policy == "RAC-filtered"].set_index("scenario").regret_vs_oracle_pct
pr = p[p.policy.str.startswith("PPO-robust")]
better = pr[pr.ci_lo > 0].groupby("scenario").size().reindex(order, fill_value=0)
worse = pr[pr.ci_hi < 0].groupby("scenario").size().reindex(order, fill_value=0)

f = ROOT / "paper/sections/06_results.tex"
s = f.read_text(encoding="utf-8")

# 1) main RQ3 table: last column -> robust "mean (median)"
lines = s.split("\n")
start = next(i for i, l in enumerate(lines) if "label{tab:rq3}" in l)
end = next(i for i in range(start, len(lines)) if lines[i].startswith(BS + "end{tabular}"))
for i in range(start, end):
    for sc, lab in zip(order, labels):
        if lines[i].startswith(lab + " &"):
            parts = lines[i].split("&")
            last = parts[5]
            tail = BS * 2
            if "midrule" in last:
                tail = BS * 2 + BS + "midrule"
            if "bottomrule" in last:
                tail = BS * 2 + BS + "bottomrule"
            parts[5] = f" {rmean[sc]:.2f} ({rmed[sc]:.2f}){tail}"
            lines[i] = "&".join(parts)
        if lines[i].startswith("True market & TWAP"):
            lines[i] = ("True market & TWAP & AC-uncond & RAC-filtered & PPO-base & PPO-robust, mean (median)"
                        + BS * 2 + BS + "midrule")
s = "\n".join(lines)
s = s.replace("PPO-robust: two agents trained with domain randomisation",
              "PPO-robust: five agents trained with domain randomisation")
s = s.replace("PPO results are averaged over seeds;",
              "PPO results are averaged over seeds (three base agents, five robust agents, with the median of the robust agents in brackets);")

# 2) replace the per-agent pair table by a 5-seed summary
a = s.index(BS + "begin{table}[ht]" + BS + "centering\n" + BS + "caption{RQ3: saving of each PPO agent")
b = s.index(BS + "end{table}", a) + len(BS + "end{table}")
rows = []
for sc, lab in zip(order, labels):
    lab2 = lab.replace(" (well specified)", "")
    rows.append(f"{lab2} & {racR[sc]:.2f} & {rmed[sc]:.2f} & {rmin[sc]:.2f}--{rmax[sc]:.2f} & {int(better[sc])} & {int(worse[sc])}" + BS * 2)
new = "\n".join([
    BS + "begin{table}[ht]" + BS + "centering",
    BS + "caption{RQ3: the five domain-randomised PPO agents against RAC-filtered (regret vs." + BS + " oracle, " + BS + "%)}" + BS + "label{tab:rq3pair}",
    BS + "small",
    BS + "begin{tabular}{lrrrrr}" + BS + "toprule",
    " & RAC-filtered & " + BS + "multicolumn{2}{c}{PPO-robust, 5 seeds} & " + BS + "multicolumn{2}{c}{Agents vs RAC-filtered}"
    + BS * 2 + BS + "cmidrule(lr){3-4}" + BS + "cmidrule(lr){5-6}",
    "True market & regret & median & range & better & worse" + BS * 2 + BS + "midrule",
    *rows,
    BS + "midrule",
    f"All markets & & & & {int(better.sum())} & {int(worse.sum())}" + BS * 2 + BS + "bottomrule",
    BS + "end{tabular}" + BS * 2 + "[4pt]",
    BS + "footnotesize Better/worse: number of the five agents whose saving over RAC-filtered has a 95" + BS
    + "% paired-bootstrap interval entirely above/below zero (20,000 common paths). Per-agent results, including the three base agents, are in Appendix~"
    + BS + "ref{app:rq3}.",
    BS + "end{table}",
])
s = s[:a] + new + s[b:]
f.write_text(s, encoding="utf-8")

# 3) appendix: per-agent table with all 8 agents
fa = ROOT / "paper/sections/appendix.tex"
sa = fa.read_text(encoding="utf-8")
reg = e.pivot(index="scenario", columns="policy", values="regret_vs_oracle_pct")
agents = [f"PPO-base-s{i}" for i in range(3)] + [f"PPO-robust-s{i}" for i in range(5)]
short = ["B0", "B1", "B2", "R0", "R1", "R2", "R3", "R4"]
arows = []
for sc, lab in zip(order, labels):
    cells = []
    for ag in agents:
        q = p[(p.scenario == sc) & (p.policy == ag)].iloc[0]
        star = "*" if (q.ci_lo > 0 or q.ci_hi < 0) else ""
        cells.append(f"{reg.loc[sc, ag]:.1f} ({q.vs_RAC_saving_pct:+.1f}{star})")
    arows.append(lab.replace(" (well specified)", "") + " & " + " & ".join(cells) + BS * 2)
a2 = sa.index(BS + "section{Full RQ3 results by agent}")
b2 = sa.index(BS + "end{table}", a2) + len(BS + "end{table}")
newapp = "\n".join([
    BS + "section{Full RQ3 results by agent}" + BS + "label{app:rq3}",
    "",
    BS + "begin{table}[ht]" + BS + "centering",
    BS + "caption{RQ3 by agent: regret versus the true-market oracle (" + BS + "%), and in brackets the saving over RAC-filtered (" + BS + "%; * = 95" + BS + "% interval excludes zero)}" + BS + "label{tab:rq3full}",
    BS + "scriptsize",
    BS + "resizebox{" + BS + "textwidth}{!}{%",
    BS + "begin{tabular}{l" + "c" * 8 + "}" + BS + "toprule",
    "True market & " + " & ".join(short) + BS * 2 + BS + "midrule",
    *arows,
    BS + "bottomrule",
    BS + "end{tabular}}" + BS * 2 + "[4pt]",
    BS + "footnotesize B0--B2: base PPO agents trained on the estimated market; R0--R4: robust agents trained with domain randomisation. Example: ``0.3 ($-0.2$*)'' is a regret of 0.3" + BS + "% and a significant saving of $-0.2" + BS + "%$ relative to RAC-filtered, i.e.\\ the agent is significantly worse than the analytical policy.",
    BS + "end{table}",
])
sa = sa[:a2] + newapp + sa[b2:]
fa.write_text(sa, encoding="utf-8")
print("updated; robust beta2 median", round(rmed["beta2"], 2), "better", int(better.sum()), "worse", int(worse.sum()))
