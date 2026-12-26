"""All the figures of the paper and the Online Appendix, in one style.

Rules (23 December 2026): no title inside the image, the title and the notes go in the LaTeX caption;
panels are labelled (a), (b), ...; one colour per policy in every figure; "bp", "all starts" and
"crisis starts" as in the tables; drawn at printed size, so the text is 8 points on the page.

Seven figures read stored results of ../regime-aware-execution. The histogram of the shortfall and the
average inventory repeat the simulations of steps 2 and 4 with their seeds, and the script stops if the
repeated runs do not reproduce the stored summaries. The PPO agents are read from their saved weights.

The expected inventory by starting regime is computed exactly, with the recursion of sensitivity.py.

Run from the root of noax-research, with the names of the functions to draw only some of them:
    python -m academic.papers.regime_execution.figures <output folder> [paths urgency ...]
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._paths import RAE

RES = RAE / "results"
HERE = Path(__file__).resolve().parent
INK, GREY = "#191919", "#8a8a8a"
COL = {"TWAP": GREY, "AC-uncond": "#257de0", "RAC-filtered": "#00b894", "RAC-oracle": INK,
       "hat1": "#f47230", "true": "#f2a600", "PPO seed 0": "#6a4ce2", "PPO seed 1": "#ee7fac",
       "PPO seed 2": "#f2a600"}
NAME = {"AC-uncond": "AC"}          # name in the paper of a policy, when the stored results use another
REGIME = {"Calm": "#9cc9e8", "Normal": "#4f8fc0", "Stressed": "#e3a44d", "Crisis": "#c0392b"}
FULL, SINGLE = 6.3, 4.72          # inches: the text width and 0.75 of it

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.markersize": 4,
    "mathtext.fontset": "dejavusans", "savefig.dpi": 300})


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / name)
    plt.close(fig)
    print("wrote", name)


def legend_below(fig, ax, ncol: int, bottom: float) -> None:
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=ncol)
    fig.tight_layout(rect=(0, bottom, 1, 1))


def kappa(out: Path) -> None:
    k = pd.read_csv(RES / "rev2_J_kappa_grid.csv")
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.75))
    for ax, sub, title in zip(axes, ("all", "crisis"), ("(a) All starts", "(b) Crisis starts")):
        for pol, fmt in (("RAC-filtered", "o-"), ("RAC-oracle", "s--")):
            y = k[f"{sub}_{pol}"]
            ax.errorbar(k.kappa_ratio, y, yerr=[y - k[f"{sub}_{pol}_lo"], k[f"{sub}_{pol}_hi"] - y],
                        fmt=fmt, color=COL[pol], capsize=2, elinewidth=0.8, label=pol)
        for x, b, yy in zip(k.kappa_ratio, k.beta, k[f"{sub}_RAC-filtered"]):
            if b <= 1.0 or b == 2.0:
                ax.annotate(rf"$\beta={b:g}$", (x, yy), fontsize=7, textcoords="offset points",
                            xytext=(-2, 9) if b == 2 else (5, -7))
        ax.set_xlim(0.5, 10.6)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_title(title)
        ax.set_xlabel(r"Urgency ratio, $\max\kappa/\min\kappa$")
    axes[0].set_ylabel(r"Saving over AC (% of $J$)")
    legend_below(fig, axes[0], 2, 0.07)
    save(fig, out, "rev2_kappa_dispersion_J.png")


def breakeven(out: Path) -> None:
    d = pd.read_csv(RES / "rev2_breakeven.csv")
    d = d[d.seed == 202]
    series = [("AC", "hat1.0", "AC", "AC-uncond", "-", "o"),
              ("RAC", "hat1.0", r"RAC-filtered, $\hat\beta=1$", "hat1", "-", "s"),
              ("RAC", "hat0.7", r"RAC-filtered, $\hat\beta=0.7$", "RAC-filtered", "--", "^"),
              ("RAC", "true", r"RAC-filtered, true $\beta$", "true", ":", "D")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.85))
    for ax, met, title in zip(axes, ("regret_J", "regret_J_crisis"),
                              ("(a) All starts", "(b) Crisis starts")):
        for pol, des, lab, c, ls, mk in series:
            s = d[(d.policy == pol) & (d.design == des)].set_index("beta_true")[met].sort_index()
            ax.plot(s.index, s.values, ls, color=COL[c], marker=mk, markevery=5, label=lab, clip_on=False)
        ax.axvspan(0.25, 0.9, color="#000000", alpha=0.07, lw=0)
        ax.set_title(title)
        ax.set_xlabel(r"True elasticity of impact to volatility, $\beta$")
        ax.set_xlim(0, 2.5)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Regret (%)")
    legend_below(fig, axes[0], 4, 0.07)
    save(fig, out, "rev2_beta_breakeven_J.png")


def regimes(out: Path) -> None:
    from .crsp_index import load_daily
    p = pd.read_csv(RES / "regime_probs.csv", parse_dates=["Date"], index_col="Date")
    p.columns = list(REGIME)
    fig, ax = plt.subplots(figsize=(FULL, 2.4))
    ax.stackplot(p.index, p.T.to_numpy(), labels=list(REGIME), colors=list(REGIME.values()), linewidth=0)
    ax.set_ylim(0, 1)
    ax.margins(x=0)
    ax.set_ylabel("Filtered probability")
    legend_below(fig, ax, 4, 0.08)
    save(fig, out, "extra_regime_probs_stacked.png")

    c = load_daily("SPY")["Close"]
    fig, ax = plt.subplots(2, 1, figsize=(FULL, 3.7), sharex=True, height_ratios=[2, 1])
    ax[0].plot(c.index, c, color=INK, lw=0.7)
    ax[0].set_yscale("log")
    ticks = [0.6, 1, 2, 4, 8]
    ax[0].set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax[0].minorticks_off()
    ax[0].fill_between(p.index, 0, 1, where=p.Crisis > 0.5, transform=ax[0].get_xaxis_transform(),
                       color=REGIME["Crisis"], alpha=0.2, lw=0)
    ax[0].set_ylabel("SPY (log scale)")
    ax[0].set_title("(a) SPY total return index")
    ax[1].plot(p.index, p.Crisis, color=REGIME["Crisis"], lw=0.6)
    ax[1].set_ylim(0, 1)
    ax[1].set_ylabel("Probability")
    ax[1].set_title("(b) Filtered probability of the crisis regime")
    ax[1].margins(x=0.01)
    fig.tight_layout()
    save(fig, out, "regimes_spy.png")


def paths(out: Path) -> None:
    """Expected inventory by starting regime, exact: base case, regime observed, estimated switching."""
    from . import sensitivity as s
    eta = s.eta_of(s.SIG, s.BH)
    lam = s.lam_of(s.SIG, eta)
    v = s.risk_steps(s.SIG, 5)
    fr, fa = s.pair(v, eta, lam)
    got = s.save(v, eta, lam, fr, fa)
    ref = pd.read_csv(HERE / "results" / "sens_urgency.csv")
    ref = ref[(ref.kind == "kM") & (ref.x == 2)].iloc[0]
    assert abs(got[0] - ref.save_all) < 1e-6 and abs(got[1] - ref.save_crisis) < 1e-6
    M = len(v)
    t = np.arange(M + 1) / s.SPD

    def inventory(f, z0):
        m, x = s.I4[z0].copy(), [1.0]                # m[z] = E[x_k 1{Z_k = z}]
        for k in range(M):
            m = m * (1 - f[k])
            x.append(m.sum())
            if (k + 1) % s.SPD == 0:
                m = m @ s.P
        return np.array(x)

    fig, ax = plt.subplots(figsize=(SINGLE, 2.9))
    for z, name in enumerate(REGIME):
        x = inventory(fr, z)
        print(f"  {name:9s} left after day 1: {x[s.SPD]:.3f}, day 2: {x[2 * s.SPD]:.3f}")
        ax.plot(t, x, color=REGIME[name], label=f"Regime-aware, {name.lower()} start")
    x = inventory(fa, 0)
    print(f"  AC        left after day 1: {x[s.SPD]:.3f}, day 2: {x[2 * s.SPD]:.3f}")
    ax.plot(t, x, "--", color=INK, label="Classic (AC), any start")
    ax.set_xlabel("Days")
    ax.set_ylabel("Inventory left (fraction)")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1)
    legend_below(fig, ax, 2, 0.17)
    save(fig, out, "inventory_paths.png")


def urgency(out: Path) -> None:
    d = pd.read_csv(HERE / "results" / "sens_urgency.csv")
    left, right = d[(d.kind == "kM") & (d.x >= 1)], d[d.kind.str.contains("fixed")]
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 4.3), sharey="row", sharex="col")
    lines = (("all", "All starts", COL["RAC-filtered"], "o-"), ("crisis", "Crisis starts", REGIME["Crisis"], "s--"))
    for i, var in enumerate(("save", "be")):
        for j, g in enumerate((left, right)):
            ax = axes[i, j]
            for sub, lab, c, fmt in lines:
                ax.plot(g.x, g[f"{var}_{sub}"], fmt, color=c, label=lab)
            if var == "be":
                ax.axhline(0.7, color=GREY, ls=":", lw=1.2, label=r"Design value, $\hat\beta=0.7$")
            ax.set_title(f"({'abcd'[2 * i + j]}) " + ("Saving" if var == "save" else "Break-even elasticity")
                         + (" and urgency" if j == 0 else " and program length"))
    axes[0, 0].set_ylabel(r"Saving over AC (% of $J$)")
    axes[1, 0].set_ylabel(r"Break-even $\beta$")
    axes[0, 0].set_ylim(0, 16)
    axes[1, 0].set_ylim(0.6, 1.35)
    axes[1, 0].set_xticks([1, 1.5, 2, 3, 4])
    axes[1, 1].set_xticks([1, 2, 3, 5, 10, 20], ["1", "", "3", "5", "10", "20"])
    axes[1, 0].set_xlabel(r"Urgency of the average market, $\kappa M$")
    axes[1, 1].set_xlabel("Length of the program (days)")
    legend_below(fig, axes[1, 0], 3, 0.05)
    save(fig, out, "urgency.png")


def learning(out: Path) -> None:
    # the training cost is J, so the reference is the mean J of RAC-filtered, not its MV objective
    ref = pd.read_csv(RES / "rev2_J_base_by_regime.csv").set_index("start").loc["All", "RAC-filtered"]
    for tag in ("", "_300k"):
        d = pd.read_csv(RES / f"rq2_learning_curves{tag}.csv")
        fig, ax = plt.subplots(figsize=(SINGLE, 2.7))
        for (s, g), ls in zip(d.groupby("seed"), ("-", "--", "-.")):
            ax.plot(g.timesteps / 1e6, g.mv_cost_bps.rolling(5, min_periods=1).mean(), ls,
                    color=COL[f"PPO seed {s}"], label=f"PPO seed {s}")
        ax.axhline(ref, color=COL["RAC-filtered"], ls=":", lw=1.6, label="RAC-filtered")
        ax.set_xlabel("Training steps (millions)")
        ax.set_ylabel("Cost per program (bp)")
        legend_below(fig, ax, 4, 0.07)
        save(fig, out, f"rq2_learning_curves{tag}.png")


def policy_map(out: Path) -> None:
    d = pd.read_csv(RES / "extra_ppo_policy_map.csv")
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 2.1), sharey=True)
    for ax, z, letter in zip(axes, REGIME, "abcd"):
        g = d[d.regime == z].sort_values("step")
        t = np.arange(len(g) + 1) / 13
        for col, lab, c, ls in (("f_dp", "RAC-oracle", "RAC-oracle", "-"),
                                ("f_ppo", "PPO seed 2", "PPO seed 2", "--")):
            ax.plot(t, np.r_[1.0, np.cumprod(1 - g[col])], ls, color=COL[c], label=lab)
        ax.set_title(f"({letter}) {z}")
        ax.set_xlabel("Days")
        ax.set_xticks(range(6))
    axes[0].set_ylabel("Inventory left (fraction)")
    legend_below(fig, axes[0], 2, 0.1)
    save(fig, out, "extra_ppo_policy_map.png")


def _ppo(seed: int, M: int):
    """Deterministic action of a saved agent: a tanh network with two layers of 64 units."""
    import torch
    with zipfile.ZipFile(RAE / "models" / f"ppo_seed{seed}.zip") as z:
        sd = torch.load(io.BytesIO(z.read("policy.pth")), weights_only=True)
    w = {k: v.numpy() for k, v in sd.items()}
    n = "mlp_extractor.policy_net."

    def fn(k, x, p):
        h = np.column_stack([np.full(len(x), (M - k) / M), x, p]).astype(np.float32)
        for i in (0, 2):
            h = np.tanh(h @ w[f"{n}{i}.weight"].T + w[f"{n}{i}.bias"])
        a = (h @ w["action_net.weight"].T + w["action_net.bias"])[:, 0]
        return np.clip(np.exp(2 * np.clip(a, -1, 1)) / (M - k), 0, 1)
    return fn


def simulated(out: Path) -> None:
    sys.path.insert(0, str(RAE / "code"))
    from rae.execution import simulate
    from rae.rq1 import BETA_BASE, BURN_IN, build, mv, policies_for
    _, pi, prog, mkt, em = build("SPY", 4, 5, BETA_BASE, False)
    lam = prog.lam * prog.X * prog.S0 / 1e4

    def check(sim, stored: pd.Series) -> None:
        for pol, v in stored.items():
            got = mv(sim.shortfall[pol], lam)
            print(f"  {pol:13s} MV {got:.3f} bp, stored {v:.3f}")
            assert abs(got - v) < 0.01, pol

    sim = simulate(mkt, prog, policies_for(mkt, prog, pi, em), n_paths=50_000, emission=em,
                   burn_in=BURN_IN, seed=7)
    check(sim, pd.read_csv(RES / "rq1_summary.csv").set_index("policy").mv_objective)
    for pol in ("TWAP", "AC-uncond", "RAC-filtered"):
        x = sim.shortfall[pol]
        print(f"  {pol:13s} mean {x.mean():.1f} sd {x.std(ddof=1):.1f} "
              + " ".join(f"q{q}: {np.percentile(x, q):.0f}" for q in (1, 5, 95, 99)))
    fig, ax = plt.subplots(figsize=(SINGLE, 2.7))
    tw = sim.shortfall["TWAP"]
    bins = np.linspace(np.quantile(tw, 0.001), np.quantile(tw, 0.999), 120)
    for pol in ("TWAP", "AC-uncond", "RAC-filtered"):
        d, e = np.histogram(sim.shortfall[pol], bins=bins, density=True)
        ax.stairs(1000 * d, e, color=COL[pol], lw=1.1, label=NAME.get(pol, pol))
    ax.set_xlabel("Implementation shortfall (bp)")
    ax.set_ylabel(r"Density ($\times 10^{-3}$)")
    legend_below(fig, ax, 3, 0.07)
    save(fig, out, "rq1_shortfall_hist.png")

    pols = policies_for(mkt, prog, pi, em)
    for s in range(3):
        pols[f"PPO-seed{s}"] = {"kind": "rl", "fn": _ppo(s, prog.M), "model": mkt, "emission": em}
    sim = simulate(mkt, prog, pols, n_paths=30_000, emission=em, burn_in=BURN_IN, seed=11)
    st = pd.read_csv(RES / "rq2_summary.csv")
    check(sim, st[st.subset == "all"].set_index("policy").mv_bps)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.9))
    t = np.arange(prog.M + 1) / prog.spd
    for pol, ls in (("TWAP", "-"), ("AC-uncond", "-"), ("RAC-filtered", "-"), ("PPO-seed0", "--"),
                    ("PPO-seed1", "-."), ("PPO-seed2", ":")):
        lab = pol.replace("-seed", " seed ")
        ax.plot(t, sim.inventory[pol], ls, color=COL[lab], label=NAME.get(lab, lab))
    ax.set_xlabel("Days")
    ax.set_ylabel("Average inventory left (fraction)")
    legend_below(fig, ax, 3, 0.12)
    save(fig, out, "rq2_inventory.png")


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    only = sys.argv[2:]
    for f in (kappa, breakeven, regimes, paths, urgency, learning, policy_map, simulated):
        if not only or f.__name__ in only:
            f(out)


if __name__ == "__main__":
    main()
