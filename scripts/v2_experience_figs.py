"""Core figures of the repeat-decision estimates (2026-12-07): simulation recovery and estimates by tier.

fig_exp_sim.png  estimated vs true c_e and rho in the simulation (with CF, and without CF for contrast)
fig_exp_est.png  c_e, rho and the surviving share of every index weight, by author type and quality tier, per
                 author-subsample tier (seed mean, 95% CI from the mean delta-method variance)
-> also v2x_est_summary (seed means by frac x tier x group x spec)
usage: python scripts/v2_experience_figs.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hfpa import paths  # noqa: E402
from hfpa.v2data import write  # noqa: E402

T = paths.TABLES / "v2"
F = paths.FIGURES / "v2"
INK, MUTED = "#191919", "#666666"
TCOL = {"Q0": "#257de0", "Q2": "#f2a600", "Q3": "#ee7fac"}
GROUPS = ["all", "novice individuals", "experienced individuals", "organizations"]
plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})


def load_est():
    E = pd.concat([pd.read_csv(f) for f in sorted(T.glob("v2x_est_*_full.csv"))], ignore_index=True)
    return E.drop_duplicates(["frac", "seed", "tier", "group", "spec"], keep="last")


def summary(E):
    vals = ["c_e", "rho", "f_old", "r_old", "a_old", "c_e_fit", "rho_v1", "rho_iv"]
    g = E.groupby(["frac", "tier", "group", "spec"])
    S = g[vals + ["decisions", "authors", "share_old"]].mean()
    for v in vals:
        S[f"{v}_se"] = g[f"{v}_se"].apply(lambda s: float(np.sqrt(np.mean(s ** 2))))
        S[f"{v}_seed_sd"] = g[v].std()
    S["seeds"] = g.size()
    S = S.reset_index()
    write(S, "v2x_est_summary", "Repeat-decision estimates: seed means by author-subsample tier, quality tier, author "
          "type and specification", "*_se = root mean delta-method variance over seeds; *_seed_sd = SD across seeds.")
    return S


def fig_sim():
    files = sorted(T.glob("v2x_sim_*.csv"))
    if not files:
        return
    D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
    fr = sorted(D.frac.unique())
    off = {f: (i - (len(fr) - 1) / 2) * 0.025 for i, f in enumerate(fr)}
    for ax, v, other in ((axs[0], "c_e", "rho"), (axs[1], "rho", "c_e")):
        tv = D[f"true_{v}"].to_numpy()
        for f in fr:
            d = D[D.frac == f]
            x = d[f"true_{v}"].to_numpy() + off[f] + 0.012 * (d.seed.to_numpy() - 0.5)
            ax.errorbar(x, d[f"main_{v}"], yerr=1.96 * d[f"main_{v}_se"], fmt="o", ms=2.6, lw=0.6, color="#257de0",
                        alpha=0.85, label="with CF" if f == fr[0] else None)
            if v == "c_e":
                ax.plot(x, d["nocf_c_e"], "x", ms=3, color="#f47230", label="without CF" if f == fr[0] else None)
        lim = [min(tv) - 0.2, max(tv) + 0.2]
        ax.plot(lim, lim, color=MUTED, lw=0.6, ls="--")
        ax.set_xlim(lim)
        ax.set_ylim(min(-0.6, D[f"main_{v}"].quantile(0.02)), max(1.6, D[f"main_{v}"].quantile(0.98)))
        ax.set_xlabel(f"true {v}")
        ax.set_ylabel(f"estimated {v}")
        ax.set_title({"c_e": "(a) popularity weight surviving experience, c_e",
                      "rho": "(b) persistence of the first-choice taste shock, rho"}[v], loc="left", fontsize=7)
    axs[0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.suptitle("Simulation recovery on the real repeat-decision sets (Q0; 9 truths x tiers " +
                 ", ".join(f"{f:.0%}" for f in fr) + " x 2 seeds; bars = 95% CI; dashed = truth)", x=0.01, ha="left",
                 fontsize=7.5)
    fig.savefig(F / "fig_exp_sim.png", dpi=220)
    print("saved", F / "fig_exp_sim.png")


def fig_est(S):
    S = S[S.spec == "main"]
    fr = sorted(S.frac.unique())
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.3), constrained_layout=True, sharey=True)
    ypos = {g: i for i, g in enumerate(GROUPS[::-1])}
    toff = {"Q0": 0.22, "Q2": 0.0, "Q3": -0.22}
    foff = {f: (j - (len(fr) - 1) / 2) * 0.06 for j, f in enumerate(fr)}
    for ax, v, title in ((axs[0], "c_e", "(a) popularity weight surviving experience, c_e"),
                         (axs[1], "rho", "(b) first-choice taste shock, rho"),
                         (axs[2], "f_old", "(c) fit weight surviving experience, f_old")):
        for _, r in S.iterrows():
            if r.group not in ypos:
                continue
            y = ypos[r.group] + toff[r.tier] + foff[r.frac]
            big = r.frac == fr[-1]
            ax.errorbar(r[v], y, xerr=1.96 * r[f"{v}_se"], fmt="o", ms=3.2 if big else 2, lw=0.9 if big else 0.5,
                        color=TCOL[r.tier], alpha=1 if big else 0.4)
        ax.axvline(0, color=MUTED, lw=0.5)
        ax.axvline(1, color=MUTED, lw=0.5, ls=":")
        ax.set_title(title, loc="left", fontsize=7)
    axs[0].set_yticks(list(ypos.values()))
    axs[0].set_yticklabels(list(ypos.keys()))
    hs = [plt.Line2D([], [], marker="o", ls="", color=c, label=t) for t, c in TCOL.items()]
    axs[2].legend(handles=hs, frameon=False, fontsize=6, loc="lower right", title="quality tier", title_fontsize=6)
    fig.suptitle(f"Repeat decisions: what survives once the author has used the parent (dark = {fr[-1]:.0%} authors, "
                 f"faint = smaller tiers; seed means, 95% CI; 1 = same weight as for new parents)", x=0.01, ha="left",
                 fontsize=7.5)
    fig.savefig(F / "fig_exp_est.png", dpi=220)
    print("saved", F / "fig_exp_est.png")


if __name__ == "__main__":
    E = load_est()
    S = summary(E)
    fig_sim()
    fig_est(S)
