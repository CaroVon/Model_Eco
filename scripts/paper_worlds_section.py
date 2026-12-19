"""Main-text figures and table of the three-worlds section (narrative of 2026-12-11), from saved tables only.

No estimation or simulation: reads results/tables/v2 and writes
  fig_worlds_market   (a) quarterly top-10 share, (b) effective parents, (c) share to models < 90 days
  fig_worlds_match    five match indices of the chosen parents (+ real choices), (f) match index by candidate degree
  fig_worlds_welfare  developer welfare (logsum replay) of worlds 1 and 3 relative to world 2, quality Q0 / Q2 / Q3
  tab_worlds_v2       market, match and welfare in one table (csv / md in results/tables/v2, .tex in the paper)
  numbers_worlds.tex  \newcommand macros for every number quoted in Sections 4.5 and 5 (paper tables/, input in
                      main.tex after numbers.tex); asserts the claims the text makes (orderings, the Q2 exception)
World 3 is always "fit + quality" with its quality bound (Q0 benchmark only = lower bound, Q2 + externally explained
hub FE, Q3 + all hub FE = upper bound). Its Q2 / Q3 closed loops are the c = 0 points of the popularity-weight scan and
keep self-supply and habit; the Q0 world 3 drops both (the Q0 c = 0 scan point differs little, v2r_world3_tiers).
Sources: v2m_worlds (+_traj), v2r_q2_closed (+_traj) closed loops, 5 seeds, full horizon; v2m_match_robust_f50 (50%
author subsample, 2 seeds); v2m_match_by_deg; v2x_rob_worlds_1, v2x_rob_worlds_pop_1 (welfare, 100% authors).
Colours (one per world, same in every figure): world 1 orange, world 2 green, world 3 blue, world 3x amber
(hatched, appendix), real near-black / gray.
Usage: python scripts/paper_worlds_section.py [--paper "paper/TODO-Foundation Model Race"] [--only figures|table|macros]
"""
import argparse
import pickle
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from hfpa import paths  # noqa: E402
from hfpa.v2data import write  # noqa: E402

T = paths.TABLES / "v2"
CDIR = paths.PROCESSED / "choices" / "v2_pps"  # = v2_grow.CDIR (SPEC v2_pps)
FIG = paths.FIGURES / "v2"
W1C, W2C, W3C, W3XC = "#eb6834", "#1baf7a", "#2a78d6", "#eda100"
W3Q = ["#7fb0ea", "#2a78d6", "#12427f"]  # world 3 at quality Q0 / Q2 / Q3: one hue, light -> dark = more quality
INK, MUTED, GRAY, GRID = "#1f1f1d", "#5c5b57", "#8a8984", "#e6e6e6"
WIDTH = 5.4
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.titlesize": 7, "axes.titlelocation": "left", "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})

# closed-loop networks: (key, label, colour, source); Q2 / Q3 world 3 from v2r_q2_closed
NETS = [("W_POP", "1: popularity only", W1C, "W"),
        ("PF_BASE", "2: estimated model", W2C, "W"),
        ("W_FIT", "3: fit + quality, Q0 (lower)", W3Q[0], "W"),
        ("PWQ2_0.00", "3: fit + quality, Q2", W3Q[1], "Q"),
        ("PWQ_0.00", "3: fit + quality, Q3 (upper)", W3Q[2], "Q"),
        ("REAL", "real network", GRAY, "W")]


TRAJ_NETS = [("W_POP", "grow"), ("PF_BASE", "grow"), ("W_FIT", "grow"), ("PW_F1_0.00", "mech"),
             ("PWQ2_0.00", "mech"), ("PWQ_0.00", "mech")]


def gini_of(par):
    """Gini of first adoptions over adopted parents (same formula as v2_networks.metrics)."""
    x = np.sort(pd.Series(par).value_counts().to_numpy())
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def part_traj():
    """Quarterly cumulative Gini, effective parents (exp of the Shannon entropy) and top-10 share of the worlds'
    closed loops (saved networks only; 5 seeds, full horizon) and the real network -> v2m_worlds_gini_traj.
    End-of-data values must equal v2m_worlds / v2r_q2_closed (checked)."""
    import glob
    from hfpa.v2data import cdir
    grow = cdir("v2_pps") / "v2_est" / "grow"
    ch = pd.read_parquet(cdir("v2_pps") / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t

    def stats(par, t):
        q = pd.to_datetime(t, unit="s").to_period("Q")
        out = []
        for qq in sorted(set(q)):
            c = pd.Series(par[q <= qq]).value_counts()
            p = c.to_numpy() / c.sum()
            out.append(dict(quarter=str(qq), gini=gini_of(par[q <= qq]), eff_parents=float(np.exp(-(p * np.log(p)).sum())),
                            top10=float(p[:10].sum()), n_parents=len(c)))
        return out

    rows, real = [], None
    for net, sub in TRAJ_NETS:
        pat = f"{net}_[0-9].parquet" if sub == "grow" else f"mech/{net}__full__[0-9].parquet"
        files = sorted(glob.glob(str(grow / pat)))
        assert len(files) == 5, (net, len(files))
        for f in files:
            sd = int(Path(f).stem[-1])
            r = pd.read_parquet(f, columns=["choice_id", "sim_parent", "real_parent"])
            t = ch.loc[r.choice_id].to_numpy()
            rows += [dict(network=net, seed=sd, **x) for x in stats(r.sim_parent.to_numpy(), t)]
            if real is None:
                real = stats(r.real_parent.to_numpy(), t)
            print(net, sd, flush=True)
    rows += [dict(network="REAL", seed=0, **x) for x in real]
    D = pd.DataFrame(rows)
    end = D[D.quarter == D.quarter.max()].groupby("network").gini.mean()
    ref = pd.concat([pd.read_csv(T / "v2m_worlds.csv"), pd.read_csv(T / "v2r_q2_closed.csv")])
    ref = ref[ref.until == "full"].groupby("network").gini.mean()
    assert np.allclose(end, ref.reindex(end.index), atol=1e-6), pd.concat([end, ref.reindex(end.index)], axis=1)
    write(D, "v2m_worlds_gini_traj", "Three worlds: quarterly cumulative Gini, effective parents and top-10 share "
          "(closed loop, full horizon, 5 seeds) and the real network",
          "Gini over adopted parents; effective parents = exp of the Shannon entropy of first adoptions over parents. "
          "World 3 (fit + quality): W_FIT = Q0 without self-supply and habit, PW_F1_0.00 = Q0 with them, PWQ2_0.00 = Q2, "
          "PWQ_0.00 = Q3 (both with them). End-of-data values equal v2m_worlds / v2r_q2_closed.")
    return D


def closed_loop():
    W = pd.read_csv(T / "v2m_worlds.csv")
    Q = pd.read_csv(T / "v2r_q2_closed.csv")
    W, Q = W[W.until == "full"], Q[Q.until == "full"]
    return {"W": W, "Q": Q}


def save(fig, name, paper):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", dpi=220)
    if paper is not None:
        shutil.copy(FIG / f"{name}.pdf", paper / "figures" / f"{name}.pdf")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def tidy(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------------------------------------ Shapley
SELFC, HABC = MUTED, "#b5b4af"


def fig_shapley(paper):
    """(a) Shapley shares of the log-likelihood gain, five groups (main specification, no FE): in-sample with 95%
    multiplier-bootstrap interval, holdout as a marker (v2s_P5_shapley); (b) the same by author type, fit = quality +
    match (v2s_robustness, P5_<type>). Popularity orange and fit blue, as worlds 1 and 3 in the other figures."""
    S = pd.read_csv(T / "v2s_P5_shapley.csv")
    S = S[(S.variant == "no FE") & (S.partition == "groups")]
    I = S[S.measure == "in-sample"].set_index("group")
    H = S[S.measure == "holdout"].set_index("group").share
    order = [("popularity", "Popularity", W1C), ("demand match", "Demand match", W3C),
             ("general quality", "General quality (benchmarks)", W3Q[0]), ("self-supply", "Self-supply", SELFC),
             ("habit", "Habit", HABC)]
    R = pd.read_csv(T / "v2s_robustness.csv").set_index("config")
    types = [("indiv_light", "Individuals, < 10 models"), ("indiv_mid", "Individuals, 10\u201399"),
             ("indiv_heavy", "Individuals, \u2265 100"), ("org_other", "Other organizations"),
             ("org_redistributor", "Re-distribution accounts"), ("org_major", "Major organizations")]
    X = R.loc[[f"P5_{t}" for t, _ in types]]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(WIDTH, 3.9), gridspec_kw=dict(height_ratios=[1, 1.1], hspace=0.55))
    for i, (g, lab, col) in enumerate(order):
        v, lo, hi = 100 * I.loc[g, "share"], 100 * I.loc[g, "lo"], 100 * I.loc[g, "hi"]
        a1.barh(i, v, color=col, height=0.6)
        a1.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, lw=0.7, capsize=1.5)
        a1.plot(100 * H.loc[g], i, marker="D", ms=3.5, mfc="white", mec=INK, mew=0.8, ls="none")
        txt = f"{v:.1f}  (holdout {100 * H.loc[g]:.1f})" if v >= 0.05 else "< 0.01  (holdout < 0.01)"
        a1.text(max(v, 100 * H.loc[g]) + 1.5, i, txt, va="center", fontsize=6, color=INK)
    a1.set_yticks(range(len(order)))
    a1.set_yticklabels([o[1] for o in order])
    a1.invert_yaxis()
    a1.set_xlim(0, 115)
    a1.set_xticks(range(0, 101, 20))
    a1.spines["bottom"].set_bounds(0, 100)
    a1.set_title("(a) All first adoptions: bar = in-sample share (95% bootstrap interval), \u25c7 = holdout share")
    tidy(a1)
    parts = [("popularity", "Popularity", W1C), ("fit (quality + match)", "Fit (quality + demand match)", W3C),
             ("self-supply", "Self-supply", SELFC), ("habit", "Habit", HABC)]
    left = np.zeros(len(types))
    for col_, lab, c in parts:
        v = 100 * X[col_].to_numpy()
        a2.barh(range(len(types)), v, left=left, color=c, height=0.62, label=lab, edgecolor="white", lw=0.8)
        left += v
    share = X.n_train / X.n_train.sum()
    for i, (n, sh) in enumerate(zip(X.n_train, share)):
        a2.text(101.5, i, f"n = {int(n):,} ({100 * sh:.0f}%)" if sh >= 0.005 else f"n = {int(n):,} ({100 * sh:.1f}%)",
                va="center", fontsize=6, color=MUTED)
    a2.set_yticks(range(len(types)))
    a2.set_yticklabels([t[1] for t in types])
    a2.invert_yaxis()
    a2.set_xlim(0, 115)
    a2.set_xticks(range(0, 101, 20))
    a2.spines["bottom"].set_bounds(0, 100)
    a2.set_xlabel("Share of the log-likelihood gain over uniform attachment (%)")
    a2.set_title("(b) By author type (each type estimated separately)")
    a2.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.3), fontsize=6)
    save(fig, "fig_shapley", paper)


# ------------------------------------------------------------------------------------------------ market
def fig_market(paper):
    """(a) quarterly cumulative Gini of every world (world 3 at Q0 / Q2 / Q3) and the real network, (b) zoom on
    worlds 1, 2 and the real network from 2024Q1, (c) effective parents and (d) share to new models at the end."""
    D = closed_loop()
    G = pd.read_csv(T / "v2m_worlds_gini_traj.csv")
    real = G[G.network == "REAL"].set_index("quarter").gini
    q = list(real.index)
    x = np.arange(len(q))
    piv = lambda n: G[G.network == n].pivot_table(index="quarter", columns="seed", values="gini").reindex(q)
    i24 = q.index("2024Q1")

    fig = plt.figure(figsize=(WIDTH, 4.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.85, wspace=0.32)
    ax = fig.add_subplot(gs[0, :2])
    az = fig.add_subplot(gs[0, 2])
    ax.axvspan(-0.5, i24 - 0.5, color="#f0efec", lw=0, zorder=0)
    ax.text(0.0, 0.97, "before 2024: the real market is\nmore concentrated than every world", fontsize=5.8, color=MUTED,
            va="top")
    lines = [("W_POP", "world 1: popularity only", W1C, "-"), ("PF_BASE", "world 2: estimated model", W2C, "-"),
             ("W_FIT", "world 3: fit + quality, Q0 (lower bound)", W3Q[0], "-"),
             ("PWQ2_0.00", "world 3: fit + quality, Q2", W3Q[1], "-"),
             ("PWQ_0.00", "world 3: fit + quality, Q3 (upper bound)", W3Q[2], "-")]
    handles = []
    for n, lab, col, ls in lines:
        P = piv(n)
        for a in (ax, az) if n in ("W_POP", "PF_BASE") else (ax,):
            a.fill_between(x, P.min(axis=1), P.max(axis=1), color=col, alpha=0.16, lw=0)
            a.plot(x, P.mean(axis=1), color=col, lw=1.8, ls=ls)
        handles.append((Line2D([], [], color=col, lw=1.8, ls=ls), f"{lab}: end {P.iloc[-1].mean():.3f}"))
    for a in (ax, az):
        a.plot(x, real, color=INK, lw=1.5, ls="--")
    handles.append((Line2D([], [], color=INK, lw=1.5, ls="--"), f"real network: end {real.iloc[-1]:.3f}"))
    ax.set_xticks(x[::2])
    ax.set_xticklabels(q[::2], rotation=35, ha="right")
    ax.set_xlim(-0.5, len(q) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Gini of first adoptions (cumulative)")
    ax.set_title("(a) Concentration over time, all worlds")
    tidy(ax, "y")
    az.set_xlim(i24 - 0.3, len(q) - 0.7)
    az.set_xticks(x[i24::2])
    az.set_xticklabels(q[i24::2], rotation=35, ha="right")
    az.set_ylim(0.78, 0.885)
    az.set_title("(b) Zoom: from 2024Q1")
    tidy(az, "y")
    ax.legend([h for h, _ in handles], [l for _, l in handles], frameon=False, loc="upper left", ncol=2,
              bbox_to_anchor=(-0.02, -0.24), fontsize=6)

    for k, (m, title, logx) in enumerate([("eff_parents", "(c) Effective parents, end of data (log)", True),
                                          ("share_young90", "(d) Share to models < 90 days old, end", False)]):
        a = fig.add_subplot(gs[1, :2] if k == 0 else gs[1, 2])
        for i, (n, lab, col, src) in enumerate(NETS):
            v = D[src][D[src].network == n][m].dropna()
            a.barh(i, v.mean(), color=col, height=0.62, alpha=0.95 if n != "REAL" else 0.8)
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            if len(v) > 1:
                a.errorbar(v.mean(), i, xerr=sd, fmt="none", ecolor=INK, lw=0.6, capsize=1.5)
            txt = f"{v.mean():,.0f}" if m == "eff_parents" else f"{v.mean():.2f}"
            end = v.mean() + sd  # label starts past the whisker, never on it
            a.text(end * 1.10 if logx else end + 0.01, i, txt, va="center", fontsize=6, color=INK)
        a.set_yticks(range(len(NETS)))
        a.set_yticklabels([r[1] for r in NETS] if k == 0 else [])
        a.invert_yaxis()
        if logx:
            a.set_xscale("log")
            a.set_xlim(300, 2.5e5)
        else:
            a.set_xlim(0, 0.45)
        a.set_title(title)
        tidy(a)
    fig.text(0.02, 0.05, "Closed loop on the real event sequence, 5 seeds; band = range, whisker = SD over seeds. Gini over "
             "adopted parents.\nWorld 3 quality: Q0 = benchmarks only; Q2 = + externally explained hub FE; Q3 = + all "
             "hub FE.\nAt Q2 / Q3 world 3 keeps self-supply and habit; at Q0 it drops both.",
             fontsize=5.8, color=MUTED, va="top")
    save(fig, "fig_worlds_market", paper)


# ------------------------------------------------------------------------------------------------ match
MROWS = [("real", "real choices", GRAY, None),
         ("1 popularity only", "1: popularity only", W1C, None),
         ("2 all features", "2: estimated model", W2C, None),
         ("3 fit only", "3: fit + quality, Q0", W3Q[0], None),
         ("3Q2 fit + external hub FE (c = 0, self / habit kept)", "3: fit + quality, Q2", W3Q[1], None),
         ("3Q fit + hub FE (c = 0, self / habit kept)", "3: fit + quality, Q3", W3Q[2], None),
         ("3x fit x k", "3x: fit \u00d77.18, Q0 (appendix)", W3XC, "////")]
MIDX = [("M0", "(a) M0: model's index"), ("M2_eq", "(b) M2: equal weights"),
        ("M3_m0", "(c) M3: market percentile"), ("M4a", "(d) M4-a: where available"),
        ("M4b", "(e) M4-b: lineage-imputed")]


def fig_match(paper):
    R = pd.read_csv(T / "v2m_match_robust_f50.csv").set_index("world")
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.7))
    for a, (m, title) in zip(axes.ravel()[:5], MIDX):
        for i, (w, lab, col, hatch) in enumerate(MROWS):
            v = R.loc[w, m]
            sd = R.loc[w, f"{m}_std"] if f"{m}_std" in R and w != "real" else np.nan
            a.barh(i, v, color=col if hatch is None else "white", edgecolor=col, hatch=hatch, height=0.62,
                   lw=0.8 if hatch else 0)
            if np.isfinite(sd) and sd > 0:
                a.errorbar(v, i, xerr=sd, fmt="none", ecolor=INK, lw=0.6, capsize=1.5)
        a.axvline(R.loc["2 all features", m], color=W2C, lw=0.8, ls=":")
        a.set_yticks(range(len(MROWS)))
        a.set_yticklabels([r[1] for r in MROWS] if a in axes[:, 0] else [])
        a.invert_yaxis()
        a.set_title(title)
        tidy(a)
    # (f) why popularity coordinates: popular candidates match better
    B = pd.read_csv(T / "v2m_match_by_deg.csv")
    a = axes[1, 2]
    a.bar(range(len(B)), B.match_mean, color=MUTED, width=0.7)
    a.set_xticks(range(len(B)))
    a.set_xticklabels(B["deg"].astype(str), rotation=60, ha="right", fontsize=5.5)
    a.set_xlabel("candidate's adoptions before the choice")
    a.set_title("(f) M0 of candidates by adoptions")
    tidy(a, "y")
    fig.tight_layout(w_pad=0.4, h_pad=0.9)
    fig.text(0.0, -0.015, "(a)-(e): parents chosen in the closed loop, 50% author subsample, whisker = SD over 2 seeds; "
             "dotted = world 2. (f): all candidates of the training first adoptions.", fontsize=6, color=MUTED)
    save(fig, "fig_worlds_match", paper)


# ------------------------------------------------------------------------------------------------ welfare
CELLS = [("all", "all authors"), ("novice individuals", "novice individuals"),
         ("experienced individuals", "experienced individuals"), ("organizations", "organizations"),
         ("pop", "population (type estimates)")]
TIERS = [("Q0", "(a) Q0: benchmark only\n(lower bound)"), ("Q2", "(b) Q2: + explained\nhub FE"),
         ("Q3", "(c) Q3: + all hub FE\n(upper bound)")]


def welfare_rows():
    d = pd.read_csv(T / "v2x_rob_worlds_1.csv")
    p = pd.read_csv(T / "v2x_rob_worlds_pop_1.csv")
    p = p[p.scenario == "type-specific estimates"].assign(cell="pop")
    keep = ["tier", "cell", "d_W1", "d_W3_closed", "d_W3_replay"]
    return pd.concat([d[keep + ["c_e", "rho"]], p[keep]], ignore_index=True)


def fig_welfare(paper):
    D = welfare_rows()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6), sharey=True)
    h = 0.36
    for a, (tier, title) in zip(axes, TIERS):
        for i, (cell, _) in enumerate(CELLS):
            r = D[(D.tier == tier) & (D.cell == cell)].iloc[0]
            a.barh(i - h / 2 - 0.01, r.d_W1, height=h, color=W1C)
            a.barh(i + h / 2 + 0.01, r.d_W3_closed, height=h, color=W3C)
        a.axvline(0, color=W2C, lw=1.4)
        a.set_title(title, fontsize=6.5)
        a.set_xlim(-5.8, 0.9)
        tidy(a)
    axes[0].set_yticks(range(len(CELLS)))
    axes[0].set_yticklabels([c[1] for c in CELLS])
    axes[0].invert_yaxis()
    r = D[(D.tier == "Q2") & (D.cell == "novice individuals")].iloc[0]
    axes[1].annotate("only exception:\nnovices at Q2", xy=(r.d_W1, 1 - h / 2), xytext=(-5.5, 1.0), fontsize=5.8, va="center",
                     color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    fig.legend([Patch(color=W1C), Patch(color=W3C), Line2D([], [], color=W2C, lw=1.4)],
               ["world 1: popularity only", "world 3: fit + quality (quality as in the panel title)",
                "world 2: estimated model (= 0)"], frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.02))
    fig.supxlabel("W(world) \u2212 W(world 2), utils per decision (replay at the real states)", fontsize=6.5, y=0.1)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.6)
    save(fig, "fig_worlds_welfare", paper)


# ------------------------------------------------------------------------------------------------ table
COLS = [("W_POP", "1 popularity only", "1 popularity only"), ("PF_BASE", "2 all features", "2 estimated model"),
        ("W_FIT", "3 fit only", "3 fit + quality Q0"),
        ("PWQ2_0.00", "3Q2 fit + external hub FE (c = 0, self / habit kept)", "3 fit + quality Q2"),
        ("PWQ_0.00", "3Q fit + hub FE (c = 0, self / habit kept)", "3 fit + quality Q3"),
        ("REAL", "real", "real")]
MKT = [("gini", "Gini", "{:.3f}"), ("eff_parents", "Effective parents", "{:,.0f}"),
       ("share_young90", "Share to models < 90 days", "{:.3f}"), ("top10", "Top-10 share", "{:.3f}"),
       ("org_top10", "Top-10 share, lineage owners", "{:.3f}")]


def table(paper):
    D = closed_loop()
    R = pd.read_csv(T / "v2m_match_robust_f50.csv").set_index("world")
    Wf = welfare_rows()
    rows, tex = [], []
    for m, lab, f in MKT:
        r, t = {"panel": "A market", "measure": lab}, [lab]
        for net, _, col in COLS:
            src = D["Q"] if net.startswith("PWQ") else D["W"]
            v = src[src.network == net][m].dropna()
            r[col] = v.mean()
            sd = v.std(ddof=1) if len(v) > 1 else np.nan
            t.append(f.format(v.mean()) + (f" ({f.format(sd)})" if np.isfinite(sd) and m != "eff_parents"
                                          else (f" ({sd:,.0f})" if np.isfinite(sd) else "")))
        rows.append(r)
        tex.append(t)
    for m, lab in []:  # panel B (match) dropped 2026-12-18: the index cannot rank worlds 2 and 3 (app:welfare)
        r, t = {"panel": "B match (50% authors)", "measure": lab}, [lab]
        for _, w, col in COLS:
            v, sd = R.loc[w, m], R.loc[w, f"{m}_std"]
            r[col] = v
            t.append(f"{v:.3f}" + (f" ({sd:.3f})" if np.isfinite(sd) else ""))
        rows.append(r)
        tex.append(t)
    for cell, lab in [("all", "All authors"), ("pop", "Population (type estimates)")]:
        r, t = {"panel": "C developer welfare vs world 2", "measure": lab}, [lab]
        g = Wf[Wf.cell == cell].set_index("tier")
        w1 = " / ".join(f"{g.loc[q, 'd_W1']:+.2f}" for q in ("Q0", "Q2", "Q3"))
        vals = {"1 popularity only": w1, "2 estimated model": "0",
                "3 fit + quality Q0": f"{g.loc['Q0', 'd_W3_closed']:+.2f}",
                "3 fit + quality Q2": f"{g.loc['Q2', 'd_W3_closed']:+.2f}",
                "3 fit + quality Q3": f"{g.loc['Q3', 'd_W3_closed']:+.2f}",
                "real": "--"}
        for _, _, col in COLS:
            r[col] = vals[col]
            t.append(vals[col].replace("+", "$+$").replace("-", "$-$") if vals[col] != "--" else "--")
        rows.append(r)
        tex.append(t)
    out = pd.DataFrame(rows)
    write(out, "tab_worlds_v2", "Three worlds: market (closed loop) and developer welfare (logsum replay)",
          "A: closed loop, full horizon, mean over 5 seeds (SD); world 3 (fit + quality) at Q2 / Q3 keeps self-supply and "
          "habit. Paper table shows A only (welfare is in fig_worlds_welfare). C: utils per decision, W(world) - W(world 2); world 1 at Q0 / Q2 / Q3; "
          "Q0 = benchmark only (lower bound), Q2 = + externally explained hub FE (o_w = 0), Q3 = + all hub FE (upper bound).")
    if paper is None:
        return
    head = ("World 1 & World 2 & \\multicolumn{3}{c}{World 3: fit + quality} & Real \\\\\n"
            "\\cmidrule(lr){4-6}\n"
            "& popularity only & estimated model & Q0 (lower) & Q2 & Q3 (upper) & \\\\\n")
    body = []
    # 2026-12-19: market only; developer welfare moved with sec:worlds-welfare to the welfare section (figure there)
    panels = [("Market at the end of the data (closed loop; mean over 5 seeds, SD in parentheses)", tex[:5])]
    for title, tr in panels:
        body.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\\n")
        for t in tr:
            body.append(" & ".join(s.replace("<", "$<$") for s in t) + " \\\\\n")
        body.append("\\addlinespace\n")
    texs = ("% generated by scripts/paper_worlds_section.py from results/tables/v2 (tab_worlds_v2); do not edit by hand\n"
            "\\begin{table}[t]\n\\centering\n"
            "\\caption{Three worlds. World 3 is choice by fit and quality, with quality at its lower bound (Q0, benchmark "
            "scores only), with the part of the hub fixed effects explained by external quality (Q2) and with all hub fixed "
            "effects (Q3, upper bound); at Q2 and Q3 it keeps self-supply and habit. Markets grown in the closed loop on the "
            "real event sequence (\\cref{sec:worlds-market}).}\n"
            "\\label{tab:worlds-v2}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\begin{tabular}{lrrrrrr}\n\\toprule\n& " + head + "\\midrule\n" + "".join(body).removesuffix("\\addlinespace\n").rstrip("\n")
            + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    (paper / "tables" / "tab_worlds_v2.tex").write_text(texs)
    print("wrote", paper / "tables" / "tab_worlds_v2.tex")


# ------------------------------------------------------------------------------------------------ macros
def neg(v, f="{:.2f}"):
    """signed number in LaTeX ($-$ for the minus sign, + for positive)."""
    s = f.format(abs(v))
    return ("$-$" if v < 0 else "+") + s


def macros(paper):
    """\\newcommand macros for every number quoted in Sections 4.5 and 5 -> <paper>/tables/numbers_worlds.tex."""
    M = {}

    def put(name, val):
        assert name.isalpha(), name  # LaTeX macro names: letters only
        assert name not in M, name
        M[name] = val

    D = closed_loop()
    W, Q = D["W"], D["Q"]
    g = lambda d, n, m: d[d.network == n][m].mean()
    # market: worlds 1, 2, real; world 3 over the quality bounds Q0 / Q2 / Q3
    for nm, n in (("One", "W_POP"), ("Two", "PF_BASE"), ("Real", "REAL")):
        put(f"wd{nm}Top", f"{g(W, n, 'top10'):.3f}")
        put(f"wd{nm}Eff", f"{g(W, n, 'eff_parents'):,.0f}")
        put(f"wd{nm}Gini", f"{g(W, n, 'gini'):.3f}")
        put(f"wd{nm}Young", f"{g(W, n, 'share_young90'):.3f}")
        put(f"wd{nm}Org", f"{g(W, n, 'org_top10'):.2f}")
    put("wdTwoTopSd", f"{W[W.network == 'PF_BASE'].top10.std(ddof=1):.3f}")
    w3 = pd.concat([W[W.network == "W_FIT"], Q[Q.network.isin(["PWQ2_0.00", "PWQ_0.00"])]]).groupby("network").mean(
        numeric_only=True)
    for m, nm, f in (("top10", "Top", "{:.3f}"), ("eff_parents", "Eff", "{:,.0f}"), ("gini", "Gini", "{:.2f}"),
                     ("share_young90", "Young", "{:.2f}"), ("org_top10", "Org", "{:.2f}")):
        put(f"wdThree{nm}Lo", f.format(w3[m].min()))
        put(f"wdThree{nm}Hi", f.format(w3[m].max()))
    put("wdThreeTopQThree", f"{w3.loc['PWQ_0.00', 'top10']:.3f}")
    put("wdThreeXTop", f"{g(W, 'W_FITX', 'top10'):.3f}")
    put("wdThreeXEff", f"{g(W, 'W_FITX', 'eff_parents'):,.0f}")
    put("wdTwoQThreeTop", f"{g(Q, 'PWQ_1.00', 'top10'):.3f}")
    put("wdTwoQThreeEff", f"{g(Q, 'PWQ_1.00', 'eff_parents'):,.0f}")
    put("wdTwoQTwoTop", f"{g(Q, 'PWQ2_1.00', 'top10'):.3f}")
    put("wdTwoQTwoEff", f"{g(Q, 'PWQ2_1.00', 'eff_parents'):,.0f}")
    put("wdThreeScanEff", f"{g(Q, 'PW_F1_0.00', 'eff_parents'):,.0f}")  # Q0 world 3 with self-supply and habit kept
    put("wdThreeQZeroEff", f"{g(W, 'W_FIT', 'eff_parents'):,.0f}")
    # seed spread at the end: Gini is tight, top-10 share and effective parents of worlds 1 / 2 overlap across seeds
    sd = lambda d, n, m: d[d.network == n][m].std(ddof=1)
    rng = lambda d, n, m: (d[d.network == n][m].min(), d[d.network == n][m].max())
    put("wdTwoGiniSd", f"{sd(W, 'PF_BASE', 'gini'):.3f}")
    put("wdOneGiniSd", f"{sd(W, 'W_POP', 'gini'):.3f}")
    lo, hi = rng(W, "PF_BASE", "top10")
    put("wdTwoTopLo", f"{lo:.2f}")
    put("wdTwoTopHi", f"{hi:.2f}")
    for nm, n in (("One", "W_POP"), ("Two", "PF_BASE")):
        lo, hi = rng(W, n, "eff_parents")
        put(f"wd{nm}EffLo", f"{lo:,.0f}")
        put(f"wd{nm}EffHi", f"{hi:,.0f}")
    assert rng(W, "W_POP", "eff_parents")[1] > rng(W, "PF_BASE", "eff_parents")[0]  # overlap: no claim on diversity
    put("wdYoungSd", f"{max(sd(W, 'W_POP', 'share_young90'), sd(W, 'PF_BASE', 'share_young90')):.3f}")
    put("wdTwoOrgSd", f"{sd(W, 'PF_BASE', 'org_top10'):.3f}")
    for t, n, src in (("QZero", "W_FIT", W), ("QTwo", "PWQ2_0.00", Q), ("QThree", "PWQ_0.00", Q)):
        put(f"wdThreeGini{t}", f"{g(src, n, 'gini'):.3f}")
        put(f"wdThreeEff{t}", f"{g(src, n, 'eff_parents'):,.0f}")
        put(f"wdThreeYoung{t}", f"{g(src, n, 'share_young90'):.2f}")
    put("wdThreeEffRatioLo", f"{w3.eff_parents.min() / g(W, 'PF_BASE', 'eff_parents'):.0f}")
    put("wdThreeEffRatioHi", f"{w3.eff_parents.max() / g(W, 'PF_BASE', 'eff_parents'):.0f}")
    # quarterly Gini (v2m_worlds_gini_traj)
    G = pd.read_csv(T / "v2m_worlds_gini_traj.csv")
    gm = G.groupby(["quarter", "network"]).gini.mean().unstack()
    gs = G.groupby(["quarter", "network"]).gini.std().unstack()
    late = gm.index >= "2024Q1"
    put("gtTwoStart", f"{gm.loc['2024Q1', 'PF_BASE']:.3f}")
    put("gtRealStart", f"{gm.loc['2024Q1', 'REAL']:.3f}")
    put("gtMaxDiff", f"{(gm.PF_BASE - gm.REAL)[late].abs().max():.3f}")
    early = (gm.index < "2024Q1") & (gm.index > "2022Q1")
    gap = (gm.REAL - gm.PF_BASE)[early]
    assert (gm.REAL[early] > gm[["W_POP", "PF_BASE", "W_FIT", "PWQ2_0.00", "PWQ_0.00"]][early].max(axis=1)).all()
    put("gtGapQ", gap.idxmax())
    put("gtGapReal", f"{gm.loc[gap.idxmax(), 'REAL']:.2f}")
    put("gtGapTwo", f"{gm.loc[gap.idxmax(), 'PF_BASE']:.2f}")
    d12 = (gm.W_POP - gm.PF_BASE)[late]
    gmin = G.groupby(["quarter", "network"]).gini.min().unstack()
    gmax = G.groupby(["quarter", "network"]).gini.max().unstack()
    assert (gmin.W_POP > gmax.PF_BASE)[late].all()  # every seed of world 1 above every seed of world 2 from 2024Q1
    put("gtOneTwoLo", f"{d12.min():.3f}")
    put("gtOneTwoHi", f"{d12.max():.3f}")
    put("gtSdMax", f"{gs[['W_POP', 'PF_BASE']][late].max().max():.3f}")
    d32 = (gm["PWQ_0.00"] - gm["PWQ2_0.00"])[late]
    assert (d32 > 0.02).all()
    put("gtQThreeQTwoLo", f"{d32.min():.2f}")
    put("gtQThreeQTwoHi", f"{d32.max():.2f}")
    # match: five indices (50% authors)
    R = pd.read_csv(T / "v2m_match_robust_f50.csv").set_index("world")
    w3m = ["3 fit only", "3Q2 fit + external hub FE (c = 0, self / habit kept)",
           "3Q fit + hub FE (c = 0, self / habit kept)"]
    put("mtOne", f"{R.loc['1 popularity only', 'M0']:.2f}")
    put("mtTwo", f"{R.loc['2 all features', 'M0']:.2f}")
    put("mtTwoExact", f"{R.loc['2 all features', 'M0']:.3f}")
    put("mtReal", f"{R.loc['real', 'M0']:.3f}")
    put("mtThreeLo", f"{R.loc[w3m, 'M0'].min():.2f}")
    put("mtThreeHi", f"{R.loc[w3m, 'M0'].max():.2f}")
    put("mtThreeX", f"{R.loc['3x fit x k', 'M0']:.2f}")
    put("mtTwoEq", f"{R.loc['2 all features', 'M2_eq']:.2f}")
    put("mtRealEq", f"{R.loc['real', 'M2_eq']:.3f}")
    put("mtThreeEqLo", f"{R.loc[w3m, 'M2_eq'].min():.2f}")
    put("mtThreeEqHi", f"{R.loc[w3m, 'M2_eq'].max():.2f}")
    dav = R.loc[w3m, "M4a"] - R.loc["2 all features", "M4a"]
    assert (dav > 0).all() and (dav < 2 * R.loc["2 all features", "M4a_std"]).all()
    put("mtThreeAvLo", f"{dav.min():.2f}")
    put("mtThreeAvHi", f"{dav.max():.2f}")
    put("mtTwoAvSd", f"{R.loc['2 all features', 'M4a_std']:.2f}")
    for m in ("M0", "M2_eq", "M3_m0", "M4b"):  # the four indices with world 3 below world 2
        assert (R.loc[w3m, m] < R.loc["2 all features", m]).all(), m
    two = R.loc["2 all features"]
    for m in ("M0", "M2_eq", "M3_m0"):  # ... beyond two seed SDs of world 2, at every quality bound
        assert (two[m] - R.loc[w3m, m] > 2 * two[f"{m}_std"]).all(), m
    assert (two["M4b"] - R.loc[w3m, "M4b"] < 2 * two["M4b_std"]).all()  # M4-b: below, within noise
    g0 = two["M0"] - R.loc[w3m, "M0"]
    put("mtGapLo", f"{g0.min():.2f}")
    put("mtGapHi", f"{g0.max():.2f}")
    put("mtTwoSd", f"{two['M0_std']:.2f}")
    comps = ["task_hist", "lang_hist", "size_dist", "ds_task", "ds_lang", "txt_sim"]
    rl = R.loc["real"]
    put("mtAvRealLo", f"{100 * min(rl[f'av_{c}'] for c in comps):.0f}")
    put("mtAvRealHi", f"{100 * max(rl[f'av_{c}'] for c in comps):.0f}")
    for key, w in (("Two", "2 all features"), ("Three", "3 fit only"), ("Real", "real")):
        put(f"mtLangAv{key}", f"{100 * R.loc[w, 'av_lang_hist']:.0f}")
    db = R.loc[w3m, "M4b"] - two["M4b"]
    put("mtThreeImpLo", f"{-db.max():.2f}")
    put("mtThreeImpHi", f"{-db.min():.2f}")
    put("mtTwoImpSd", f"{two['M4b_std']:.2f}")
    # M0 = sum_m theta_m av_m xa_m exactly (missing components are coded 0); split world 3 (Q0) - world 2
    Cf = pickle.load(open(CDIR / "v2_est" / "clogit.pkl", "rb"))
    th = dict(zip(Cf["feats"], np.asarray(Cf["nofe"]["coef"])))
    r2, r3 = two, R.loc["3 fit only"]
    for r in (r2, r3):
        assert abs(sum(th[c] * r[f"av_{c}"] * r[f"xa_{c}"] for c in comps) - r["M0"]) < 1e-3
    d_av = sum(th[c] * (r3[f"av_{c}"] - r2[f"av_{c}"]) * r2[f"xa_{c}"] for c in comps)
    d_cond = sum(th[c] * r3[f"av_{c}"] * (r3[f"xa_{c}"] - r2[f"xa_{c}"]) for c in comps)
    assert abs(d_av + d_cond - (r3["M0"] - r2["M0"])) < 1e-3 and d_av < 0 < d_cond
    put("mtGapAvail", neg(d_av, "{:.3f}"))
    put("mtGapCond", neg(d_cond, "{:.3f}"))
    put("mtGapTotal", neg(r3["M0"] - r2["M0"], "{:.3f}"))
    for m in ("M0", "M2_eq", "M3_m0", "M4a", "M4b"):  # real choices above world 2 on all five
        assert R.loc["real", m] > R.loc["2 all features", m], m
    # candidate sets: within-set variation, ties, match by degree
    Wi = pd.read_csv(T / "v2x_within.csv").set_index("group")
    put("wsSdQual", f"{Wi.loc['qual', 'sd_median']:.3f}")
    put("wsSdMatch", f"{Wi.loc['match', 'sd_median']:.2f}")
    put("wsSdPop", f"{Wi.loc['pop', 'sd_median']:.2f}")
    Ti = pd.read_csv(T / "v2x_ties.csv").iloc[0]
    put("wsTieShare", f"{100 * Ti.multi_tie:.0f}")
    put("wsTieMean", f"{Ti.ties_mean:.1f}")
    B = pd.read_csv(T / "v2m_match_by_deg.csv").set_index("deg")
    hi = B.loc[["101-300", "301-1000", ">1000"], "match_mean"]
    put("mdZero", f"{B.loc['0', 'match_mean']:.2f}")
    put("mdHiLo", f"{hi.min():.2f}")
    put("mdHiHi", f"{hi.max():.2f}")
    # repeat-decision estimates (Q0, all authors, main specification, all authors' decisions)
    E = pd.read_csv(T / "v2x_est_summary.csv")
    e = E[(E.frac == 1) & (E.spec == "main") & (E.tier == "Q0") & (E.group == "all")].iloc[0]
    put("ceAll", f"{e.c_e:.2f}")
    put("ceAllSe", f"{e.c_e_se:.2f}")
    put("rhoAll", f"{e.rho:.2f}")
    put("rhoAllSe", f"{e.rho_se:.2f}")
    put("repN", f"{e.decisions:,.0f}")
    put("repAuthors", f"{e.authors:,.0f}")
    Cv = pd.read_csv(T / "v2x_repr_coverage.csv")
    put("oneDecShare", f"{100 * Cv[(Cv.dimension == 'act') & (Cv.cell.astype(str) == '1')].planA_share.iloc[0]:.0f}")
    # welfare of the worlds (100% authors)
    Wf = welfare_rows().set_index(["tier", "cell"])
    tn = {"Q0": "QZero", "Q2": "QTwo", "Q3": "QThree"}
    for t in ("Q0", "Q2", "Q3"):
        put(f"wfOne{tn[t]}", f"{-Wf.loc[(t, 'all'), 'd_W1']:.2f}")  # costs relative to world 2 (positive)
        put(f"wfThree{tn[t]}", f"{-Wf.loc[(t, 'all'), 'd_W3_closed']:.2f}")
        put(f"wfPopOne{tn[t]}", f"{-Wf.loc[(t, 'pop'), 'd_W1']:.2f}")
        put(f"wfPopThree{tn[t]}", f"{-Wf.loc[(t, 'pop'), 'd_W3_closed']:.2f}")
    org = [-Wf.loc[(t, "organizations"), "d_W3_closed"] for t in ("Q0", "Q2", "Q3")]
    nov = [-Wf.loc[(t, "novice individuals"), "d_W3_closed"] for t in ("Q0", "Q3")]
    put("wfOrgLo", f"{min(org):.1f}")
    put("wfOrgHi", f"{max(org):.1f}")
    put("wfNovLo", f"{min(nov):.1f}")
    put("wfNovHi", f"{max(nov):.1f}")
    d = pd.read_csv(T / "v2x_rob_worlds_1.csv")
    exc = d[(d.d_W1 >= 0) | (d.d_W3_closed >= 0) | (d.d_W1 <= d.d_W3_closed)]
    assert set(map(tuple, exc[["tier", "cell"]].values)) <= {("Q2", "activity 2-3"), ("Q2", "novice individuals"),
                                                             ("Q2shr", "activity 2-3"), ("Q2shr", "novice individuals")}
    put("wfExcNovOne", neg(Wf.loc[("Q2", "novice individuals"), "d_W1"]))
    put("wfExcActOne", neg(Wf.loc[("Q2", "activity 2-3"), "d_W1"]))
    put("wfExcNovThree", neg(Wf.loc[("Q2", "novice individuals"), "d_W3_closed"]))
    put("wfExcActThree", neg(Wf.loc[("Q2", "activity 2-3"), "d_W3_closed"]))
    O = pd.read_csv(T / "v2x_rob_ow_1.csv").set_index("cell")
    put("owStarNovOne", f"{O.loc['novice individuals', 'o_star_W1']:.2f}")
    put("owStarActThree", f"{O.loc['activity 2-3', 'o_star_W3']:.2f}")
    put("owOwnNov", f"{O.loc['novice individuals', 'o_w_own']:.2f}")
    put("owOwnAct", f"{O.loc['activity 2-3', 'o_w_own']:.2f}")
    put("owInformed", neg(O.loc["novice individuals", "o_w_informed"]))
    S = pd.read_csv(T / "v2x_story_time_summary_1.csv")
    S = S[S.group.str.startswith("period")]
    for t in ("Q0", "Q2", "Q3"):  # ordering world 2 > world 1 > world 3 in every quarter
        assert ((S[f"d_W1_{t}"] < 0) & (S[f"d_W3_{t}"] < S[f"d_W1_{t}"])).all(), t
    q = S.group.str.replace("period ", "")
    put("tqFirst", q.min())
    put("tqLast", q.max())
    txt = ("% generated by scripts/paper_worlds_section.py (macros) from results/tables/v2; do not edit by hand\n"
           "% numbers of Sections 4.5 (developer welfare) and 5 (three worlds)\n"
           + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
    print(txt)
    if paper is not None:
        (paper / "tables" / "numbers_worlds.tex").write_text(txt)
        print("wrote", paper / "tables" / "numbers_worlds.tex")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default="paper/TODO-Foundation Model Race",
                    help="paper draft that receives the PDFs and the .tex table; '' = none")
    ap.add_argument("--only", choices=["traj", "figures", "table", "macros"], help="run one part only")
    a = ap.parse_args()
    paper = (paths.REPO / a.paper) if a.paper else None
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    if a.only == "traj" or (a.only is None and not (T / "v2m_worlds_gini_traj.csv").exists()):
        part_traj()
    if a.only in (None, "figures"):
        fig_shapley(paper)
        fig_market(paper)
        fig_match(paper)
        fig_welfare(paper)
    if a.only in (None, "table"):
        table(paper)
    if a.only in (None, "macros"):
        macros(paper)
