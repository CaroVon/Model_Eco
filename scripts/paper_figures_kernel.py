"""Figures for Sections 5-7 (kernel narrative), from results/tables/v2/*.csv. Called by scripts/paper_figures.py.
fig_puzzle     real vs closed-loop linear-kernel trajectory of the cumulative top-10 share     (Section 5)
fig_kernel     f(d) and g(r): linear, hinge (all data) and fine steps (50% author subsample)    (Section 6.1)
fig_boxcox     profile log-likelihood over the Box-Cox curvature lambda                         (Section 6.2)
fig_typekernel implied f(d) by author type (hinge, 50% subsample)                              (Section 6.4)
fig_traj       real vs closed loops of the linear, hinge and Box-Cox kernels, 5 seeds (range)    (Section 7.1)
fig_worlds     three worlds (+ appendix 3x): quarterly top-10 vs the real network, seed range      (Section 4, new)
fig_worlds_bars ecosystem and welfare measures of the worlds, small multiples                    (Section 4, new)
fig_popweight_curves / _frontier / _surface / _bytype, fig_child_outcome: popularity-weight scan (Section 5, new)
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


# worlds: one fixed colour per world (categorical slots in fixed order); the real network near-black dashed
WORLD_STYLE = {"W_POP": (C[0], "1: popularity only"), "PF_BASE": (C[2], "2: all features"),
               "W_FIT": (C[3], "3: fit only"), "W_FITX": (C[1], "3x: fit only, fit $\\times k$ (appendix)")}


def fig_worlds(save, outs):
    """Quarterly cumulative top-10 share of each world's closed loop (mean; band = range over seeds) against the real
    network, one panel per world (v2m_worlds_traj)."""
    D = pd.read_csv(T / "v2m_worlds_traj.csv")
    real = D[D.network == "REAL"].set_index("quarter").top10
    q = list(real.index)
    x = np.arange(len(q))
    fig, axes = plt.subplots(2, 2, figsize=(W, 3.9), sharex=True, sharey=True)
    for ax, (net, (col, lab)) in zip(axes.ravel(), WORLD_STYLE.items()):
        P = D[D.network == net].pivot_table(index="quarter", columns="seed", values="top10").reindex(q)
        ax.fill_between(x, P.min(axis=1), P.max(axis=1), color=col, alpha=0.18, lw=0)
        ax.plot(x, P.mean(axis=1), color=col, lw=2, label=f"closed loop ({P.shape[1]} seeds)")
        ax.plot(x, real, color=INK, lw=1.6, ls="--", label="real network")
        e = P.iloc[-1]
        ax.set_title(f"World {lab}", loc="left", fontsize=8)
        ax.text(len(q) - 1, 0.58, f"end {e.mean():.3f}, {P.shape[1]} seeds (real {real.iloc[-1]:.3f})", ha="right", va="top", fontsize=6.5,
                color=MUTED)
        ax.grid(axis="y")
        ax.set_ylim(0, 0.6)
    for ax in axes[1]:
        quarters_axis(ax, q)
    for ax in axes[:, 0]:
        ax.set_ylabel("Top-10 share")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=MUTED, lw=2), Line2D([], [], color=INK, lw=1.6, ls="--")],
               ["closed loop: mean, band = range over seeds", "real network"], frameon=False, fontsize=6.5, ncol=2,
               loc="lower center")
    save(fig, "fig_worlds", outs)


def fig_worlds_bars(save, outs):
    """Ecosystem and developer-welfare measures of the worlds at the full horizon, one small multiple per measure
    (mean over seeds; whisker = range over seeds; real network where defined) (v2m_worlds)."""
    D = pd.read_csv(T / "v2m_worlds.csv")
    D = D[D.until == "full"]
    order = ["W_POP", "PF_BASE", "W_FIT", "W_FITX", "REAL"]
    meas = [("eff_parents", "Effective parents (log)", True), ("org_top10", "Org. top-10 share", False),
            ("share_young90", "Share to models < 90 days", False), ("d_stay_real_pp", "Stay rate vs world 2 (pp)", False),
            ("d_child_real_pct", "Child outcome vs world 2 (%)", False), ("cover_stay", "Coverage (real data)", False)]
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.4), sharey=True)
    axes = axes.ravel()
    y = np.arange(len(order))
    for ax, (m, lab, logx) in zip(axes, meas):
        for i, net in enumerate(order):
            v = D[D.network == net][m].dropna()
            if v.empty:
                continue
            col = INK if net == "REAL" else WORLD_STYLE[net][0]
            ax.barh(i, v.mean(), height=0.62, color=col, alpha=0.9 if net != "REAL" else 0.55)
            if len(v) > 1:
                ax.errorbar(v.mean(), i, xerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt="none", ecolor=INK,
                            lw=0.8, capsize=1.5)
        if logx:
            ax.set_xscale("log")
        else:
            ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_title(lab, fontsize=7, loc="left")
        ax.grid(axis="x")
        ax.tick_params(labelsize=6.5)
    for ax in (axes[0], axes[3]):
        ax.set_yticks(y)
        ax.set_yticklabels(["1: popularity only", "2: all features", "3: fit only", "3x: fit $\\times k$", "Real"], fontsize=6.5)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    save(fig, "fig_worlds_bars", outs)


# popularity-weight scan: fit scale f is ordinal -> one-hue ramp (blue steps 250 ... 650); quality upper bound orange
PW_FIT_STYLE = [("F05", "#84b9f3", "fit $\\times 0.5$"), ("F1", "#519ced", "fit $\\times 1$"), ("F2", "#257de0", "fit $\\times 2$"),
                ("F4", "#1b64be", "fit $\\times 4$"), ("FK", "#0f4a96", "fit $\\times k$")]
PW_Q_STYLE = ("Q", C[1], "quality upper bound (hub FE)")


def _pw(until):
    D = pd.read_csv(T / "v2m_popweight.csv")
    return D[D.until == until]


def fig_popweight_curves(save, outs, until="full"):
    """Popularity-weight scan: each measure against c, one line per fit scale (ordinal ramp) and the quality upper
    bound (dashed); band = range over seeds; vertical line at c = 1 (world 2) (v2m_popweight)."""
    D = _pw(until)
    meas = [("d_stay_real_pp", "Stay rate vs world 2 (pp)"), ("d_child_real_pct", "Child outcome vs world 2 (%)"),
            ("eff_parents", "Effective parents (log)"), ("share_young90", "Share to models < 90 days"),
            ("cover_stay", "Coverage (real data)"), ("top10", "Top-10 share")]
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.8), sharex=True)
    for ax, (m, lab) in zip(axes.ravel(), meas):
        for fs, col, flab in PW_FIT_STYLE + [PW_Q_STYLE]:
            G = D[D.fit_scale == fs].groupby("c")[m]
            if not len(G):
                continue
            mu = G.mean()
            ax.plot(mu.index, mu.values, "--" if fs == "Q" else "-", color=col, lw=1.5, marker="o", ms=2.5, label=flab)
            ax.fill_between(mu.index, G.min().values, G.max().values, color=col, alpha=0.12, lw=0)
        ax.axvline(1.0, color=MUTED, lw=0.7)
        if m == "eff_parents":
            ax.set_yscale("log")
        ax.set_title(lab, fontsize=6.5, loc="left")
        ax.grid(axis="y")
        ax.tick_params(labelsize=6)
    for ax in axes[1]:
        ax.set_xlabel("Popularity weight $c$ (1 = world 2)", fontsize=7)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, frameon=False, fontsize=6.5, ncol=3, loc="lower center")
    save(fig, "fig_popweight_curves", outs)


def fig_popweight_frontier(save, outs, until="full"):
    """Frontier: diversity (effective parents, log) against developer welfare (real stay rate of the chosen parents vs
    world 2), one point per c, one line per fit scale; whiskers = seed range; c labelled on the fit x 1 line; the real
    network's diversity as a vertical dashed line (v2m_popweight, v2m_worlds)."""
    D = _pw(until)
    R = pd.read_csv(T / "v2m_worlds.csv")
    real_eff = R[(R.network == "REAL") & (R.until == until)].eff_parents.iloc[0]
    fig, ax = plt.subplots(figsize=(W * 0.75, 3.0))
    for fs, col, flab in PW_FIT_STYLE + [PW_Q_STYLE]:
        G = D[D.fit_scale == fs].groupby("c")
        if not len(G):
            continue
        mx, my = G.eff_parents.mean(), G.d_stay_real_pp.mean()
        ax.plot(mx.values, my.values, "--" if fs == "Q" else "-", color=col, lw=1.4, marker="o", ms=3, label=flab)
        ax.errorbar(mx.values, my.values, yerr=[my - G.d_stay_real_pp.min(), G.d_stay_real_pp.max() - my], fmt="none",
                    ecolor=col, lw=0.5, alpha=0.6)
        if fs == "F1":
            for c in mx.index:
                ax.annotate(f"{c:g}", (mx[c], my[c]), textcoords="offset points", xytext=(3, 3), fontsize=5.5, color=MUTED)
    ax.axvline(real_eff, color=INK, ls="--", lw=1, label="real network (diversity)")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("Effective parents (diversity, log scale); labels = $c$ on the fit $\\times 1$ line", fontsize=7)
    ax.set_ylabel("Stay rate of chosen parents vs world 2 (pp)", fontsize=7)
    ax.grid(axis="y")
    ax.tick_params(labelsize=6.5)
    ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_popweight_frontier", outs)


def fig_popweight_surface(save, outs, until="full"):
    """Welfare surface over (c, f): real stay rate and child outcome of the chosen parents vs world 2 (diverging,
    neutral at 0 = world 2) and diversity (sequential), mean over seeds (v2m_popweight)."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    D = _pw(until)
    D = D[D.fit_scale != "Q"]
    fl = [f for f, _, _ in PW_FIT_STYLE if f in set(D.fit_scale)]
    div = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#c0392b"])
    seq = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#0e3d7e"])
    panels = [("d_stay_real_pp", "Stay rate vs world 2 (pp)", div, True), ("d_child_real_pct", "Child outcome vs world 2 (%)", div, True),
              ("eff_parents", "Effective parents (log)", seq, False)]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.2), sharey=True)
    for ax, (m, lab, cm, diverging) in zip(axes, panels):
        M = D.groupby(["fit_scale", "c"])[m].mean().unstack("c").reindex(fl)
        Z = M.to_numpy(float)
        if m == "eff_parents":
            Z = np.log10(Z)
        if diverging:
            v = np.nanmax(np.abs(Z))
            im = ax.imshow(Z, cmap=cm, norm=TwoSlopeNorm(0, -v, v), aspect="auto")
        else:
            im = ax.imshow(Z, cmap=cm, aspect="auto")
        for (a, b), z in np.ndenumerate(Z):
            if np.isfinite(z):
                if m == "eff_parents":
                    v_ = 10 ** z
                    txt = f"{v_ / 1000:.0f}k" if v_ >= 1000 else f"{v_:.0f}"
                else:
                    txt = f"{z:.1f}"
                ax.text(b, a, txt, ha="center", va="center", fontsize=5, color="white" if (m == "eff_parents" and z > 3.5) else INK)
        ax.set_xticks(range(M.shape[1]))
        ax.set_xticklabels([f"{c:g}" for c in M.columns], fontsize=6)
        ax.set_xlabel("$c$", fontsize=7)
        ax.set_title(lab, fontsize=6.5, loc="left")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02).ax.tick_params(labelsize=5.5)
    axes[0].set_yticks(range(len(fl)))
    axes[0].set_yticklabels([dict((f, l) for f, _, l in PW_FIT_STYLE)[f] for f in fl], fontsize=6)
    fig.tight_layout()
    save(fig, "fig_popweight_surface", outs)


def fig_popweight_bytype(save, outs, until="full"):
    """Real stay-rate welfare against c by author type of the choosing author, fit x 1 and fit x k
    (v2m_popweight_bytype)."""
    B = pd.read_csv(T / "v2m_popweight_bytype.csv")
    B = B[B.until == until]
    groups = ["novice individuals", "experienced individuals", "organizations"]
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.9), sharey=True)
    for ax, g in zip(axes, groups):
        for fs, col, flab in [PW_FIT_STYLE[1], PW_FIT_STYLE[4]]:
            G = B[(B.group == g) & (B.fit_scale == fs)].groupby("c").d_stay_real_pp
            mu = G.mean()
            ax.plot(mu.index, mu.values, color=col, lw=1.5, marker="o", ms=2.5, label=flab)
            ax.fill_between(mu.index, G.min().values, G.max().values, color=col, alpha=0.15, lw=0)
        ax.axvline(1.0, color=MUTED, lw=0.7)
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.set_title(g.capitalize(), fontsize=7, loc="left")
        ax.set_xlabel("$c$", fontsize=7)
        ax.grid(axis="y")
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("Stay rate vs world 2 (pp)", fontsize=6.5)
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "fig_popweight_bytype", outs)


def _replay(frac=None):
    """Replay welfare: author subsamples plus the full sample (frac = 1) when available."""
    D = pd.read_csv(T / "v2m_replay_welfare.csv")
    if (T / "v2m_replay_welfare_full.csv").exists():
        D = pd.concat([D, pd.read_csv(T / "v2m_replay_welfare_full.csv")], ignore_index=True)
    return D if frac is None else D[D.frac == frac]


def fig_replay_curves(save, outs):
    """Replay developer welfare against c, one line per fit scale (ordinal ramp) and the quality upper bound
    (dashed): mean over the 50% subsamples, band = range over all author subsamples (10/25/50%, 2 seeds), i.e. the
    stability across tiers; probability mass on candidates with real data (v2m_replay_welfare)."""
    D = _replay()
    meas = [("d_stay_pp", "Stay rate vs world 2 (pp)"), ("d_child_pct", "Child outcome vs world 2 (%)"),
            ("mass_stay", "Probability on candidates with data")]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.2), sharex=True)
    for ax, (m, lab) in zip(axes, meas):
        for fs, col, flab in PW_FIT_STYLE + [PW_Q_STYLE]:
            G = D[D.fit_scale == fs]
            if G.empty:
                continue
            mu = G[G.frac == G.frac.max()].groupby("c")[m].mean()
            A = G.groupby("c")[m]
            ax.plot(mu.index, mu.values, "--" if fs == "Q" else "-", color=col, lw=1.5, marker="o", ms=2.5, label=flab)
            ax.fill_between(mu.index, A.min().values, A.max().values, color=col, alpha=0.12, lw=0)
        ax.axvline(1.0, color=MUTED, lw=0.7)
        if m != "mass_stay":
            ax.axhline(0, color=MUTED, lw=0.5)
        ax.set_title(lab, fontsize=6.5, loc="left")
        ax.set_xlabel("$c$", fontsize=7)
        ax.grid(axis="y")
        ax.tick_params(labelsize=6)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(h, l, frameon=False, fontsize=6, ncol=6, loc="lower center")
    save(fig, "fig_replay_curves", outs)


def fig_replay_frontier(save, outs):
    """Frontier combining the two tools: diversity from the closed loop (effective parents at the end, v2m_popweight)
    against developer welfare from the replay (50% subsamples, v2m_replay_welfare), one line per fit scale; dashed
    horizontal line = the real choices on the same yardstick; dashed vertical line = the real network's diversity."""
    D = _replay()
    D50 = D[D.frac == D.frac.max()].groupby(["fit_scale", "c"])[["d_stay_pp", "d_child_pct", "w_stay_cov",
                                                                   "w_child_cov", "real_stay_cov", "real_child_cov"]].mean()
    P = pd.read_csv(T / "v2m_popweight.csv")
    E = P[P.until == "full"].groupby(["fit_scale", "c"]).eff_parents.mean()
    R = pd.read_csv(T / "v2m_worlds.csv")
    real_eff = R[(R.network == "REAL") & (R.until == "full")].eff_parents.iloc[0]
    base = D50.loc[("F1", 1.0)]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), sharex=True)
    for ax, (m, raw, ref, lab) in zip(axes, [("d_stay_pp", "w_stay_cov", "real_stay_cov", "Stay rate vs world 2 (pp)"),
                                             ("d_child_pct", "w_child_cov", "real_child_cov", "Child outcome vs world 2 (%)")]):
        for fs, col, flab in PW_FIT_STYLE + [PW_Q_STYLE]:
            if fs not in D50.index.get_level_values(0):
                continue
            y = D50.loc[fs][m]
            x = E.reindex(pd.MultiIndex.from_product([[fs], y.index])).to_numpy()
            ax.plot(x, y.values, "--" if fs == "Q" else "-", color=col, lw=1.4, marker="o", ms=2.8, label=flab)
            if fs == "F1":
                for xi, (c, yi) in zip(x, y.items()):
                    ax.annotate(f"{c:g}", (xi, yi), textcoords="offset points", xytext=(3, 2), fontsize=5.5, color=MUTED)
        ax.axhline(100 * (base[ref] - base[raw]), color=INK, ls="--", lw=0.9, label="real choices")
        ax.axvline(real_eff, color=INK, ls=":", lw=0.9, label="real diversity")
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.set_xscale("log")
        ax.set_title(lab, fontsize=7, loc="left")
        ax.set_xlabel("Effective parents in the closed loop (log)", fontsize=6.5)
        ax.grid(axis="y")
        ax.tick_params(labelsize=6)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.legend(h, l, frameon=False, fontsize=6, ncol=5, loc="lower center")
    save(fig, "fig_replay_frontier", outs)


def fig_child_outcome(save, outs):
    """Child-outcome regression (y_children180 with author FE): coefficients on I_pop and I_match by author subsample
    and seed, 95% CI (v2m_child_outcome)."""
    D = pd.read_csv(T / "v2m_child_outcome.csv")
    if (T / "v2m_child_outcome_full.csv").exists():
        D = pd.concat([D, pd.read_csv(T / "v2m_child_outcome_full.csv")], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.0))
    for ax, x in zip(axes, ["I_pop", "I_match"]):
        for j, (fe, col) in enumerate([("month+modality", GRAY), ("month+modality+author", C[0])]):
            G = D[(D.outcome == "y_children180") & (D.x == x) & (D.fe == fe)].sort_values(["frac", "seed"])
            pos = np.arange(len(G)) + 0.18 * (j - 0.5)
            ax.errorbar(pos, G.coef, yerr=1.96 * G.se, fmt="o", ms=3, color=col, lw=0.9, capsize=1.5,
                        label="author FE" if "author" in fe else "month + modality FE")
        ax.set_xticks(np.arange(len(G)))
        ax.set_xticklabels(["all" if f >= 1 else f"{int(f * 100)}%\ns{s}" for f, s in zip(G.frac, G.seed)], fontsize=6)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(f"Coefficient on {x.replace('_', ' ')}", fontsize=7, loc="left")
        ax.grid(axis="y")
        ax.tick_params(labelsize=6.5)
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "fig_child_outcome", outs)


def fig_kernel(save, outs):
    K = pd.read_csv(T / "v2m_kernel_full.csv").set_index("model")
    N = pd.read_csv(T / "v2m_shape_np.csv")
    NF = T / "v2m_shape_np_full.csv"  # all training first adoptions when available, else the 50% subsample
    F = pd.read_csv(NF)[lambda x: x.model == "steps_fine"] if NF.exists() else N[(N.model == "steps_fine") & (N.frac == 0.5)]
    step_lab = "Fine steps (all data)" if NF.exists() else "Fine steps (50% subsample)"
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
                 label=step_lab)
    axes[1].plot([0.5] + [int(c.split("_")[-1]) for c in rc], [0] + list(F[rc].mean()), "o", ms=3.5, color=STEP,
                 label=step_lab)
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
    for f in (fig_worlds, fig_worlds_bars, fig_popweight_curves, fig_popweight_frontier, fig_popweight_surface,
              fig_popweight_bytype, fig_child_outcome, fig_replay_curves, fig_replay_frontier, fig_puzzle, fig_traj, fig_kernel, fig_boxcox, fig_typekernel, fig_phase, fig_phase_sum, fig_flowstock, fig_eta):
        f(save, outs)
