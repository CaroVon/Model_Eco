"""Figures for Sections 5-7 (kernel narrative), from results/tables/v2/*.csv. Called by scripts/paper_figures.py.
fig_puzzle     real vs closed-loop linear-kernel trajectory of the cumulative top-10 share     (Section 5)
fig_kernel     f(d) and g(r): linear, hinge (all data) and fine steps (50% author subsample)    (Section 6.1)
fig_boxcox     profile log-likelihood over the Box-Cox curvature lambda                         (Section 6.2)
fig_typekernel implied f(d) by author type (hinge, 50% subsample)                              (Section 6.4)
fig_traj       real vs closed loops of the linear, hinge and Box-Cox kernels, 5 seeds (range)    (Section 7.1)
fig_phase      phase diagram: trajectories by kernel scale c, two kernels                       (Section 7.2)
fig_phase_sum  phase diagram summary: end level and direction against c                         (Section 7.2)
Colours: categorical slots of the dataviz reference palette in fixed order (linear = blue, hinge = green, steps =
amber); one-hue sequential ramp for the scale c; the real network is always near-black dashed."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hfpa import paths

T = paths.TABLES / "v2"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
GRAY, INK, MUTED = "#8a8984", "#1f1f1d", "#5c5b57"
LIN, HIN, STEP = C[0], C[2], C[3]
W = 5.4
KD = [np.log(10), np.log(100), np.log(1000)]
KR = [np.log1p(3), np.log1p(10), np.log1p(30), np.log1p(100)]


def pw(x, slopes, knots):
    """piecewise-linear function with value 0 at x = 0, slope slopes[i] on segment i."""
    y = slopes[0] * x
    for i, k in enumerate(knots):
        y = y + (slopes[i + 1] - slopes[i]) * np.maximum(x - k, 0)
    return y


def quarters_axis(ax, q):
    ax.set_xticks(range(0, len(q), 2))
    ax.set_xticklabels(q[::2], rotation=45, ha="right")


def fig_puzzle(save, outs):
    TR = pd.read_csv(T / "v2m_phase_traj.csv")
    real = TR[TR.kernel == "REAL"].set_index("quarter").top10
    q = list(real.index)
    L = TR[(TR.kernel == "LIN") & (TR.c == 1.0)].pivot_table(index="quarter", columns="seed", values="top10").reindex(q)
    fig, ax = plt.subplots(figsize=(W, 2.3))
    x = np.arange(len(q))
    ax.fill_between(x, L.min(axis=1), L.max(axis=1), color=LIN, alpha=0.18, lw=0)
    ax.plot(x, L.mean(axis=1), color=LIN, lw=2, label="Linear (power-law) kernel, closed loop (range over seeds)")
    ax.plot(x, real, color=INK, lw=2, ls="--", label="Real network")
    quarters_axis(ax, q)
    ax.set_ylabel("Cumulative top-10 share")
    ax.set_ylim(0, 0.6)
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="lower center")
    save(fig, "fig_puzzle", outs)


def fig_traj(save, outs):
    """Section 7.1: cumulative top-10 share by quarter, real network vs the closed loops of tab_growth (5 seeds each;
    line = mean, band = min-max over seeds). Marked honestly: (1) before 2024 no kernel reproduces the real early
    concentration (shaded); (2) the seed ranges at the end of the data are wide (in the legend)."""
    D = pd.read_csv(T / "v2m_traj_kernels.csv")
    real = D[D.network == "REAL"].set_index("quarter").top10
    q = list(real.index)
    x = np.arange(len(q))
    fig, ax = plt.subplots(figsize=(W, 2.5))
    i24 = q.index("2024Q1")
    ax.axvspan(-0.5, i24 - 0.5, color="#f0efec", lw=0, zorder=0)
    ax.text(0.2, 0.635, "Before 2024: no kernel reproduces the early concentration\n"
            f"(real peak {real.max():.2f} in {real.idxmax()})", fontsize=6.5, color=MUTED, va="top")
    ax.axvline(i24 - 0.5, color=MUTED, lw=0.6)
    ax.text(i24 - 0.35, 0.02, "2024Q1 on: compare the direction", fontsize=6.5, color=MUTED, va="bottom")
    for net, col, lab in [("K_LIN", LIN, "Linear (power law)"), ("K_HINGE", HIN, "Hinge (S-shaped)"),
                          ("K_BC", STEP, "Box\u2013Cox (bounded)")]:
        P = D[D.network == net].pivot_table(index="quarter", columns="seed", values="top10").reindex(q)
        ax.fill_between(x, P.min(axis=1), P.max(axis=1), color=col, alpha=0.16, lw=0)
        end = P.iloc[-1]
        ax.plot(x, P.mean(axis=1), color=col, lw=2,
                label=f"{lab}: end {end.mean():.2f} (seeds {end.min():.2f}\u2013{end.max():.2f})")
    ax.plot(x, real, color=INK, lw=2, ls="--", label=f"Real network: end {real.iloc[-1]:.2f}")
    quarters_axis(ax, q)
    ax.set_xlim(-0.5, len(q) - 0.5)
    ax.set_ylabel("Cumulative top-10 share")
    ax.set_ylim(0, 0.65)
    ax.grid(axis="y")
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    save(fig, "fig_traj", outs)


def fig_kernel(save, outs):
    K = pd.read_csv(T / "v2m_kernel_full.csv").set_index("model")
    N = pd.read_csv(T / "v2m_shape_np.csv")
    F = N[(N.model == "steps_fine") & (N.frac == 0.5)]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.2))
    xd = np.linspace(0, np.log(30000), 300)
    xr = np.linspace(0, np.log1p(3000), 300)
    for m, col, lab in [("K_LIN", LIN, "Linear"), ("K_HINGE", HIN, "Hinge")]:
        r = K.loc[m]
        axes[0].plot(np.exp(xd), pw(xd, [r[f"log_deg_slope_{i}"] for i in range(4)], KD), color=col, lw=2, label=lab)
        axes[1].plot(np.exp(xr) - 1, pw(xr, [r[f"lrec30_slope_{i}"] for i in range(5)], KR), color=col, lw=2, label=lab)
    dc = sorted([c for c in F.columns if c.startswith("b_d_bin") and F[c].notna().all()], key=lambda c: int(c.split("_")[-1]))
    rc = sorted([c for c in F.columns if c.startswith("b_r_bin") and F[c].notna().all()], key=lambda c: int(c.split("_")[-1]))
    axes[0].plot([1] + [int(c.split("_")[-1]) for c in dc], [0] + list(F[dc].mean()), "o", ms=3.5, color=STEP,
                 label="Fine steps (50% subsample)")
    axes[1].plot([0.5] + [int(c.split("_")[-1]) for c in rc], [0] + list(F[rc].mean()), "o", ms=3.5, color=STEP,
                 label="Fine steps (50% subsample)")
    axes[0].set_xscale("log"); axes[1].set_xscale("log")
    axes[0].set_xlabel("Cumulative adoptions $d$"); axes[1].set_xlabel("Adoptions in the last 30 days $r$")
    axes[0].set_ylabel("Utility relative to $d = 1$ / $r = 0$")
    axes[0].set_title("Degree $f(d)$", loc="left"); axes[1].set_title("Momentum $g(r)$", loc="left")
    for ax in axes:
        ax.grid(axis="y")
    axes[1].set_xlim(0.4, 4000)
    axes[1].legend(frameon=False, loc="upper left")
    save(fig, "fig_kernel", outs)


def fig_boxcox(save, outs, table="v2m_shape_bc_full", frac=1.0):
    B = pd.read_csv(T / f"{table}.csv")
    B["var"] = B.model.str.split().str[0]
    B["lam"] = B.model.str.split("=").str[1].astype(float)
    B = B[B.frac == frac]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.0), sharey=True)
    for ax, v, ttl in zip(axes, ["deg", "rec"], ["Degree: $\\lambda_d$", "Momentum: $\\lambda_r$"]):
        g = B[B["var"] == v].groupby("lam")[["ll", "n"]].mean()
        y = (g.ll - g.ll.max()) / g.n * 1000
        ax.plot(g.index, y, "o-", color=HIN, lw=1.8, ms=3.5)
        ax.axvline(0, color=INK, lw=0.9, ls="--")
        ax.text(0.04, y.min() * 0.18, "power law\n($\\lambda = 0$)", fontsize=7, color=INK, va="top")
        ax.set_xlabel("Curvature $\\lambda$"); ax.set_title(ttl, loc="left"); ax.grid(axis="y")
    axes[0].set_ylabel("Log-likelihood $-$ maximum\nper 1,000 choices")
    save(fig, "fig_boxcox", outs)


def fig_typekernel(save, outs):
    TY = pd.read_csv(T / "v2m_shape_type.csv")
    t = TY[TY.frac == 0.5].groupby("model").mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.2))
    xd = np.linspace(0, np.log(30000), 300)
    for m, col, lab in [("novice individuals", C[0], "Novice individuals"),
                        ("experienced individuals", C[1], "Experienced individuals"),
                        ("organizations", C[2], "Organizations")]:
        ax.plot(np.exp(xd), pw(xd, [t.loc[m, f"log_deg_slope_{i}"] for i in range(4)], KD), color=col, lw=2, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("Cumulative adoptions $d$"); ax.set_ylabel("$f(d) - f(1)$")
    ax.grid(axis="y"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_typekernel", outs)


def fig_phase(save, outs):
    TR = pd.read_csv(T / "v2m_phase_traj.csv")
    real = TR[TR.kernel == "REAL"].set_index("quarter").top10
    q = list(real.index)
    cs = sorted(TR.c.dropna().unique())
    blues = plt.cm.Blues(np.linspace(0.3, 1.0, len(cs)))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
    x = np.arange(len(q))
    for ax, k, ttl in zip(axes, ["LIN", "HINGE"], ["Linear (power-law) kernel", "Hinge (S-shaped) kernel"]):
        M = TR[TR.kernel == k].groupby(["c", "quarter"]).top10.mean()
        for col, c in zip(blues, cs):
            ax.plot(x, M.loc[c].reindex(q), color=col, lw=2.2 if c == 1.0 else 0.9,
                    label=f"$c = {c:.2f}$" + (" (estimate)" if c == 1.0 else ""))
        ax.plot(x, real, color=INK, lw=1.8, ls="--", label="Real network")
        quarters_axis(ax, q)
        ax.set_title(ttl, loc="left"); ax.set_ylim(0, 0.85); ax.grid(axis="y")
    axes[0].set_ylabel("Cumulative top-10 share")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=6.5)
    save(fig, "fig_phase", outs)


def fig_phase_sum(save, outs):
    PH = pd.read_csv(T / "v2m_phase.csv")
    R = PH[PH.kernel == "REAL"].set_index("until").top10
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.1))
    for k, col, lab in [("LIN", LIN, "Linear"), ("HINGE", HIN, "Hinge")]:
        A = PH[PH.kernel == k].pivot_table(index="c", columns="until", values="top10")
        axes[0].plot(A.index, A["full"], "o-", color=col, lw=1.8, ms=3.5, label=lab)
        axes[1].plot(A.index, A["full"] - A["2024-09"], "o-", color=col, lw=1.8, ms=3.5, label=lab)
    axes[0].axhline(R["full"], color=INK, ls="--", lw=1, label="Real")
    axes[1].axhline(R["full"] - R["2024-09"], color=INK, ls="--", lw=1, label="Real")
    axes[1].axhline(0, color=MUTED, lw=0.6)
    axes[0].set_title("Level: top-10 share at the end", loc="left")
    axes[1].set_title("Direction: change after 2024-09", loc="left")
    for ax in axes:
        ax.set_xlabel("Kernel scale $c$"); ax.axvline(1.0, color=GRAY, lw=0.6); ax.grid(axis="y")
    axes[0].legend(frameon=False)
    save(fig, "fig_phase_sum", outs)


def fig_flowstock(save, outs):
    t = pd.read_csv(T / "v2m_phase_traj.csv")
    x = t[t.c.isna() | (t.c == 1.0)].groupby(["kernel", "quarter"])[["stock_top10_start", "flow_share_stock_top10"]].mean()
    gap = (x.flow_share_stock_top10 - x.stock_top10_start).unstack("kernel")
    gap = gap.loc[[q for q in gap.index if q >= "2023Q1"]]
    q = list(gap.index)
    fig, ax = plt.subplots(figsize=(W, 2.0))
    xx = np.arange(len(q))
    for k, col, lab, ls in [("LIN", LIN, "Linear kernel, closed loop", "-"), ("HINGE", HIN, "Hinge kernel, closed loop", "-"),
                            ("REAL", INK, "Real network", "--")]:
        ax.plot(xx, gap[k], ls, color=col, lw=1.8, marker="o", ms=3, label=lab)
    ax.axhline(0, color=MUTED, lw=0.7)
    quarters_axis(ax, q)
    ax.set_ylabel("Flow share $-$ stock share\nof the top 10")
    ax.grid(axis="y")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save(fig, "fig_flowstock", outs)


def fig_eta(save, outs):
    X = pd.read_csv(T / "v2m_eta_trend.csv")
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.4))
    for k, col, mk, lab in [("LIN", LIN, "o", "Linear kernel, scale $c$"), ("HINGE", HIN, "o", "Hinge kernel, scale $c$"),
                            ("BC", STEP, "s", "Box--Cox kernel"), ("REAL", INK, "*", "Real network")]:
        x = X[X.kernel == k]
        ax.scatter(x.eta, x.trend, color=col, marker=mk, s=40 if k in ("BC", "REAL") else 18, label=lab, zorder=3)
    ax.axvline(1, color=MUTED, lw=0.8, ls="--")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("Effective flow elasticity $\\hat\\eta$ (2024Q1 on)")
    ax.set_ylabel("Change in top-10 share,\n2024Q1 to the end")
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_eta", outs)


def all_figures(save, outs):
    for f in (fig_puzzle, fig_traj, fig_kernel, fig_boxcox, fig_typekernel, fig_phase, fig_phase_sum, fig_flowstock, fig_eta):
        f(save, outs)
