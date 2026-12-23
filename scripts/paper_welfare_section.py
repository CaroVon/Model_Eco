"""Main-text figures, tables and numbers of the welfare section (sec:welfare, 2026-12-22), from saved tables only.

No estimation or simulation: reads results/tables/v2 and writes
  fig_welfare_decomp      why world 3 (fit + quality) is worse: its welfare relative to today split by term, all
                          authors, Q0 / Q2 / Q3, paper vs symmetric valuation (replay)
  fig_welfare_scan        top: developer welfare along the popularity weight c (replay, both valuations; closed loop,
                          paper valuation); bottom: the developer-ecosystem frontier (welfare against effective parents)
  tab_welfare_worlds      welfare relative to today of worlds 1 and 3, c = 0, 0.75, 1.25 (replay paper / closed loop
                          paper / replay symmetric) with the effective parents of the closed loop
  tab_welfare_decomp      (appendix) the split of worlds 1 and 3 by term, both valuations, with the surviving shares
  tab_welfare_tilt        (appendix) the tilt (popularity's relative weight at constant dispersion), both valuations
  numbers_welfare.tex     \\newcommand macros for every number quoted (prefix wl), with the claims asserted
Valuations. paper: V^e = c_e x social + everything else at decision weight (eq:experienced). symmetric: every index of
the repeat-decision model at its own surviving share, (kappa_X + Delta_X) / kappa_X: fit (incl. hub FE) f_old,
visibility incl. the threshold r_old, self-supply + habit a_old, popularity c_e (v2x_est_1.0_full, spec main).
Sources: v2x_welfare_decomp_1 (worlds, replay, by term), v2x_welfare_decomp_grid_replay (c grid, replay, by term),
v2x_welfare_curve_1, v2x_eco_frontier (closed loop, horizon full, 5 seeds), v2x_rob_worlds_1 (c_e, rho),
v2x_welfare_twolever_1, v2x_welfare_closed_tilt, v2x_story_time_summary_1, p26_hub_coef (gating, variant wb).
Usage: PYTHONPATH=src python scripts/paper_welfare_section.py [--paper "paper/TODO-Foundation Model Race"]
"""
import argparse
import os
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hfpa import paths  # noqa: E402

T = paths.TABLES / "v2"
FIG = Path(os.environ.get("ACMEC_FIG", str(paths.FIGURES / "v2")))  # shared disk over quota (2026-12-23)
INK, MUTED, GRID = "#1f1f1d", "#5c5b57", "#e6e6e6"
PAPER_C, SYM_C, CL_C = "#2a78d6", "#eb6834", "#0f4a96"
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.titlesize": 7, "axes.titlelocation": "left", "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
TIERS = ["Q0", "Q2", "Q3"]
TIER_FAM = {"Q0": "Q0", "Q2": "FE", "Q3": "FE"}
TIER_LAB = {"Q0": "Q0 (benchmark scores only)", "Q2": "Q2 (+ externally explained hub FE)",
            "Q3": "Q3 (+ all hub FE)"}
SCAN_C = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
CL_WORLD = {("Q0", 1): "W_POP", ("Q2", 1): "W1FE", ("Q3", 1): "W1FE",
            ("Q0", 3): "W_FIT", ("Q2", 3): "W3Q2", ("Q3", 3): "W3Q3"}
CL_SCAN = {"Q0": "PW_F1_{:.2f}", "Q2": "PWQ_{:.2f}", "Q3": "PWQ_{:.2f}"}


# ---------------------------------------------------------------------------------------------------------- inputs
def load():
    I = {}
    E = pd.read_csv(T / "v2x_est_1.0_full.csv")
    I["shares"] = E[E.spec == "main"].groupby(["tier", "group"])[["c_e", "c_e_se", "rho", "rho_se", "f_old", "r_old",
                                                                 "a_old"]].mean()
    I["rob"] = pd.read_csv(T / "v2x_rob_worlds_1.csv").set_index(["tier", "cell"])
    D = pd.read_csv(T / "v2x_welfare_decomp_1.csv")
    D = D.rename(columns={"social (c_e x Soc)": "soc", "hub FE as quality": "fe", "variety (rho x H)": "var"})
    assert (D.frac == 1).all() and D.seed.nunique() == 1
    I["dec"] = D.set_index(["tier", "cell", "world"])
    F = pd.read_csv(T / "v2x_eco_frontier.csv")
    F = F[F.horizon == "full"]
    assert (F.n_seeds == 5).all()
    I["eco"] = F
    I["curve"] = pd.read_csv(T / "v2x_welfare_curve_1.csv").set_index(["tier", "cell", "valuation"])
    I["two"] = pd.read_csv(T / "v2x_welfare_twolever_1.csv").set_index(["tier", "cell", "valuation"])
    I["ctilt"] = pd.read_csv(T / "v2x_welfare_closed_tilt.csv")
    I["time"] = pd.read_csv(T / "v2x_story_time_summary_1.csv")
    P = pd.read_csv(T / "p26_hub_coef.csv")
    I["gate"] = P[(P.variant == "wb") & (P.feature == "wb_gated")].iloc[0]
    I["grid"] = grid_curve(I)
    CW = pd.read_csv(T / "v2x_welfare_closed_worlds.csv")
    assert (CW.n_seeds == 5).all()
    I["cw"] = CW.set_index(["tier", "cell", "network", "valuation"])
    TY = pd.read_csv(T / "v2x_types_welfare.csv")  # author-type worlds and mixed compositions (v2_types_mix.py)
    assert (TY.n_seeds == 5).all()
    I["types"] = TY
    return I


TYN = {"TF_NOV": "^", "TF_EXP": "D", "TF_ORG": "s"}


def types_resid(I, tier, val):
    """Type worlds and mixed compositions against the Q0-family scan (PW_F1_c) at the same log effective parents."""
    g = I["types"]
    g = g[(g.tier == tier) & (g.cell == "all") & (g.valuation == val)]
    s = g[g.kind == "scan"].sort_values("d_log_eff")
    o = g[g.kind != "scan"].set_index("network")
    return o, o.d_W - np.interp(o.d_log_eff, s.d_log_eff, s.d_W), s


def grid_curve(I):
    """W(c) - W(1) on the replay grid under both valuations, every cell (same formula as v2_welfare_decomp.part_curve,
    which wrote v2x_welfare_curve_1; checked against it below)."""
    D = pd.read_csv(T / "v2x_welfare_decomp_grid_replay.csv")
    D = D[(D.frac == 1.0) & D.scenario.str.startswith("c=")].copy()
    D["c"] = D.scenario.str[2:].astype(float)
    rows = []
    for tier, fam in TIER_FAM.items():
        for g, G in D[D.family == fam].groupby("group"):
            if (tier, g) not in I["rob"].index:
                continue
            G = G.groupby("c").mean(numeric_only=True)
            ce, rho = I["rob"].loc[(tier, g), ["c_e", "rho"]]
            sv = I["shares"].loc[(tier, g)]
            fe = {"Q0": 0.0 * G.E_phi, "Q2": G.E_qx, "Q3": G.E_phi}[tier]
            paper = G.E_B0 + fe + ce * G.E_soc + rho * G.H
            sym = (sv.f_old * (G.E_match + G.E_qual + fe) + sv.r_old * (G.E_thr + G.E_vis + G.E_miss)
                   + sv.a_old * G.E_inert + ce * G.E_soc + rho * G.H)
            for c in G.index:
                rows.append(dict(tier=tier, cell=g, c=c, paper=paper[c] - paper[1.0], symmetric=sym[c] - sym[1.0]))
    C = pd.DataFrame(rows).set_index(["tier", "cell", "c"])
    for tier in TIERS:  # same numbers as the saved curve summary
        for v in ("paper", "symmetric"):
            s = I["curve"].loc[(tier, "all", v)]
            x = C.loc[(tier, "all")][v]
            assert abs(x[0.0] - s.removal) < 1e-6 and abs(x.max() - s.gain) < 1e-6, (tier, v)
            assert abs(x.idxmax() - s.c_star) < 1e-9, (tier, v)
    return C


def closed(I, tier, scen="all authors"):
    """Closed-loop scan (paper valuation) indexed by c, horizon full."""
    F = I["eco"]
    S = F[(F.tier == tier) & (F.scenario == scen) & (F.kind == "scan")].set_index("c").sort_index()
    assert list(S.index) == SCAN_C
    return S


def closed_world(I, tier, w):
    F = I["eco"]
    r = F[(F.tier == tier) & (F.scenario == "all authors") & (F.network == CL_WORLD[(tier, w)])]
    assert len(r) == 1, (tier, w)
    return r.iloc[0]


def cl_sym(I, tier, net, cell="all"):
    """Closed loop, symmetric valuation (v2x_welfare_closed_worlds): (mean, seed SD) of W(net) - W(today)."""
    r = I["cw"].loc[(tier, cell, net, "symmetric")]
    return float(r.d_W), float(r.d_W_sd)


def cl_net(tier, w=None, c=None):
    return CL_WORLD[(tier, w)] if w is not None else CL_SCAN[tier].format(c)


def sym_parts(I, tier, cell, world):
    """Terms of W(world) - W(today) under the paper and the symmetric valuation (replay)."""
    r = I["dec"].loc[(tier, cell, world)]
    sv = I["shares"].loc[(tier, cell)]
    assert abs(sv.f_old - r.f_old) < 1e-9 and abs(sv.r_old - r.r_old) < 1e-9 and abs(sv.a_old - r.a_old) < 1e-9
    paper = {"pop": r.soc, "thr": r.thr, "vis": r.vis + r.miss, "inert": r.inert, "fe": r.fe,
             "fit": r.match + r.qual, "var": r["var"]}
    sym = {"pop": r.soc, "thr": sv.r_old * r.thr, "vis": sv.r_old * (r.vis + r.miss), "inert": sv.a_old * r.inert,
           "fe": sv.f_old * r.fe, "fit": sv.f_old * (r.match + r.qual), "var": r["var"]}
    assert abs(sum(paper.values()) - r.total) < 1e-6, (tier, cell, world)
    assert abs(sum(sym.values()) - r.total_symmetric) < 1e-6, (tier, cell, world)
    return paper, sym, r


# ---------------------------------------------------------------------------------------------------------- figures
def save(fig, name, paper):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    if paper is not None:
        shutil.copy(FIG / f"{name}.pdf", paper / "figures" / f"{name}.pdf")
    print("wrote", FIG / f"{name}.png")


TERMS = [("pop", "Popularity ($c_e\\times$ social)"), ("thr", "Adopted at least once"),
         ("vis", "Other visibility, missing signals"), ("inert", "Self-supply and habit"),
         ("fe", "Hub advantage (Q3)"), ("fit", "Fit (match, quality)"), ("var", "Variety ($\\rho H$)"),
         ("total", "Total")]


def fig_decomp(I, paper):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True, sharex=True)
    y = np.arange(len(TERMS))[::-1]
    for ax, tier in zip(axes, TIERS):
        p, s, r = sym_parts(I, tier, "all", "world 3")
        p["total"], s["total"] = r.total, r.total_symmetric
        vp = np.array([p[k] for k, _ in TERMS])
        vs = np.array([s[k] for k, _ in TERMS])
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.barh(y + 0.19, vp, height=0.36, color=PAPER_C, label="paper valuation (only popularity discounted)")
        ax.barh(y - 0.19, vs, height=0.36, color=SYM_C,
                label="symmetric valuation (every index at its surviving share)")
        ax.axhline(0.5, color=GRID, lw=0.8)
        ax.set_title(TIER_LAB[tier])
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("utils per decision, world 3 $-$ today")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab in TERMS])
    axes[0].tick_params(axis="y", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.08))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig_welfare_decomp", paper)


def fig_scan(I, paper):
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4))
    for j, tier in enumerate(TIERS):
        G = I["grid"].loc[(tier, "all")]
        G = G[G.index <= 4.0]
        S = closed(I, tier)
        ax = axes[0, j]
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.axvline(1, color=MUTED, lw=0.6, ls=":")
        ax.plot(G.index, G.paper, color=PAPER_C, lw=1.5, label="replay, paper valuation")
        ax.plot(G.index, G.symmetric, color=SYM_C, lw=1.5, ls="--", label="replay, symmetric valuation")
        ax.errorbar(S.index, S.d_W_closed, yerr=S.d_W_closed_sd, fmt="o", ms=3.2, color=CL_C, lw=0.8,
                    label="closed loop, paper valuation (mean $\\pm$ seed SD)")
        SC = np.array([cl_sym(I, tier, cl_net(tier, c=c)) for c in SCAN_C])
        ax.errorbar(SCAN_C, SC[:, 0], yerr=SC[:, 1], fmt="s", ms=3.0, color=SYM_C, mfc="white", lw=0.8,
                    label="closed loop, symmetric valuation")
        ax.set_title(f"({'abc'[j]}) {TIER_LAB[tier]}")
        ax.set_xlabel("popularity weight $c$ (1 = today)")
        ax.set_ylim(-4.3, 1.0)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        # frontier
        ax = axes[1, j]
        gs = I["grid"].loc[(tier, "all")].reindex(SCAN_C)
        x = S.eff_parents
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.plot(x, S.d_W_closed, "-o", ms=3.2, color=CL_C, lw=1.2)
        ax.plot(x, gs.paper.to_numpy(), "-", color=PAPER_C, lw=1.5)
        ax.plot(x, gs.symmetric.to_numpy(), "--", color=SYM_C, lw=1.5)
        ax.plot(x, SC[:, 0], "-s", ms=3.0, color=SYM_C, mfc="white", lw=1.0)
        for c in (0.0, 0.75, 1.0, 1.5):
            ax.annotate(f"$c$={c:g}", (x[c], S.d_W_closed[c]), xytext=(3, 4), textcoords="offset points",
                        fontsize=6, color=INK)
        if tier == "Q0":  # who chooses: the type worlds and the real composition (Q0-family networks, as this scan)
            for val, fill in (("paper", INK), ("symmetric", "white")):
                o, _, _ = types_resid(I, tier, val)
                for n, mk in list(TYN.items()) + [("MIX", "o")]:
                    ax.plot(o.at[n, "eff_parents"], o.at[n, "d_W"], mk, ms=4.6 if mk != "o" else 4.2,
                            mfc=(MUTED if fill == INK else "white") if n == "MIX" else fill, mec=INK, mew=0.7,
                            zorder=6)
        ax.set_xscale("log")
        ax.set_title(f"({'def'[j]}) frontier, {tier}")
        ax.set_xlabel("effective parents (closed loop, log scale)")
        ax.set_ylim(-4.3, 1.0)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("welfare $-$ today, utils per decision")
    axes[1, 0].set_ylabel("welfare $-$ today, utils per decision")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig_welfare_scan", paper)


# ---------------------------------------------------------------------------------------------------------- tables
def f2(v, sign=True):
    if abs(v) < 0.005:
        return "0.00"
    s = f"{v:+.2f}" if sign else f"{v:.2f}"
    return s.replace("-", "$-$")


def tab_worlds(I, paper):
    lines = []
    lab = {1: "World 1 (popularity only)", 3: "World 3 (fit + quality)"}
    for w in (1, 3):
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{lab[w]}}}}} \\\\")
        for tier in TIERS:
            r = I["dec"].loc[(tier, "all", f"world {w}")]
            cw = closed_world(I, tier, w)
            assert abs(cw.d_W_static - r.total) < 1e-6, (tier, w)
            sm, ssd = cl_sym(I, tier, cl_net(tier, w=w))
            lines.append(f"\\quad {tier} & {f2(r.total)} & {f2(cw.d_W_closed)} ({cw.d_W_closed_sd:.2f}) & "
                         f"{f2(r.total_symmetric)} & {f2(sm)} ({ssd:.2f}) & {cw.eff_parents:,.0f} \\\\")
    for c, lab_c in ((0.0, "No popularity, $c = 0$"), (0.75, "$c = 0.75$"), (1.25, "$c = 1.25$")):
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{lab_c}}}}} \\\\")
        for tier in TIERS:
            S = closed(I, tier).loc[c]
            G = I["grid"].loc[(tier, "all", c)]
            assert abs(S.d_W_static - G.paper) < 1e-6, (tier, c)
            sm, ssd = cl_sym(I, tier, cl_net(tier, c=c))
            lines.append(f"\\quad {tier} & {f2(G.paper)} & {f2(S.d_W_closed)} ({S.d_W_closed_sd:.2f}) & "
                         f"{f2(G.symmetric)} & {f2(sm)} ({ssd:.2f}) & {S.eff_parents:,.0f} \\\\")
    lines.append("\\multicolumn{6}{l}{\\emph{Today, $c = 1$}} \\\\")
    for tier in TIERS:
        S = closed(I, tier).loc[1.0]
        lines.append(f"\\quad {tier} & 0 & 0 & 0 & 0 & {S.eff_parents:,.0f} \\\\")
    tex = ("% generated by scripts/paper_welfare_section.py; do not edit by hand\n"
           "\\begin{table}[t]\n\\centering\n\\small\n"
           "\\caption{Developer welfare relative to today (\\cref{def:welfare}), all authors, utils per decision. "
           "Replay: real states; closed loop: the market grown under each utility, mean over 5 seeds (SD), popularity "
           "grown in the loop valued at $c_e$. Paper valuation: only popularity discounted, by $c_e$; symmetric: every "
           "index at the share of its weight that survives in repeat decisions. Q0, Q2, Q3: quality bound of world 3 "
           "and of the experienced utility. Effective parents: closed loop, end of the data.}\n"
           "\\label{tab:welfare-worlds}\n"
           "\\begin{tabular}{l r r r r r}\n\\toprule\n"
           " & \\multicolumn{2}{c}{Paper valuation} & \\multicolumn{2}{c}{Symmetric valuation} & Effective \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
           " & Replay & Closed loop & Replay & Closed loop & parents \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    if paper is not None:
        (paper / "tables" / "tab_welfare_worlds.tex").write_text(tex)
        print("wrote", paper / "tables" / "tab_welfare_worlds.tex")
    return tex


def tab_decomp(I, paper):
    cols = [k for k, _ in TERMS if k != "total"]
    short = {"pop": "Popularity", "thr": "Adopted once", "vis": "Other visib.", "inert": "Self-sup., habit",
             "fe": "Hub adv.", "fit": "Fit", "var": "Variety", "total": "Total"}
    head = " & ".join(["", "Valuation"] + [short[k] for k, _ in TERMS])
    lines = []
    for w in (1, 3):
        lines.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{World {w}}}}} \\\\")
        for tier in TIERS:
            p, s, r = sym_parts(I, tier, "all", f"world {w}")
            lines.append(f"\\quad {tier} & paper & " + " & ".join(f2(p[k]) for k in cols) + f" & {f2(r.total)} \\\\")
            lines.append(f"\\quad & symmetric & " + " & ".join(f2(s[k]) for k in cols)
                         + f" & {f2(r.total_symmetric)} \\\\")
    sh = []
    for tier in TIERS:
        sv = I["shares"].loc[(tier, "all")]
        sh.append(f"{tier}: {sv.f_old:.2f}, {sv.r_old:.2f}, {sv.a_old:.2f}".replace("-", "$-$"))
    tex = ("% generated by scripts/paper_welfare_section.py; do not edit by hand\n"
           "\\begin{table*}[t]\n\\centering\n\\scriptsize\n"
           "\\caption{Welfare of worlds 1 and 3 relative to today split by term (replay, all authors, utils per "
           "decision). Paper valuation: every term at decision weight except popularity ($c_e$). Symmetric: fit "
           "(including the hub advantage) at its surviving share in repeat decisions, visibility including the "
           "threshold at its share, self-supply and habit at theirs (" + "; ".join(sh) + "); popularity and variety "
           "as in the paper valuation.}\n\\label{tab:welfare-decomp}\n"
           "\\begin{tabular}{l l " + "r " * len(TERMS) + "}\n\\toprule\n"
           + head + " \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    if paper is not None:
        (paper / "tables" / "tab_welfare_decomp.tex").write_text(tex)
        print("wrote", paper / "tables" / "tab_welfare_decomp.tex")


def tab_tilt(I, paper):
    TW, CT = I["two"], I["ctilt"]
    lines = []
    for tier in TIERS:
        for v in ("paper", "symmetric"):
            t = TW.loc[(tier, "all", v)]
            c = CT[(CT.tier == tier) & (CT.cell == "all") & (CT.valuation == v)].set_index("r")
            lines.append(f"{tier} & {v} & {t.tilt_r_star:.1f} & {f2(t.tilt_gain)} & {f2(t.tilt_at_r05)} & "
                         f"{f2(t.tilt_gain_r0)} & {f2(c.loc[0.3, 'd_W'])} ({c.loc[0.3, 'd_W_sd']:.2f}) & "
                         f"{f2(c.loc[0.0, 'd_W'])} ({c.loc[0.0, 'd_W_sd']:.2f}) \\\\")
    tex = ("% generated by scripts/paper_welfare_section.py; do not edit by hand\n"
           "\\begin{table}[t]\n\\centering\n\\scriptsize\n"
           "\\caption{The tilt: popularity's weight relative to the other terms, $r$, at today's dispersion of "
           "choices (all authors, welfare relative to today, utils per decision). Replay: best $r$ on the grid, its "
           "gain, and the welfare at $r = 0.5$ and $r = 0$. Closed loop: 5 seeds (SD).}\n\\label{tab:welfare-tilt}\n"
           "\\begin{tabular}{l l r r r r r r}\n\\toprule\n"
           " & & \\multicolumn{4}{c}{Replay} & \\multicolumn{2}{c}{Closed loop} \\\\\n"
           "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\n"
           "Quality & Valuation & best $r$ & gain & $r = 0.5$ & $r = 0$ & $r = 0.3$ & $r = 0$ \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    if paper is not None:
        (paper / "tables" / "tab_welfare_tilt.tex").write_text(tex)
        print("wrote", paper / "tables" / "tab_welfare_tilt.tex")


# ---------------------------------------------------------------------------------------------------------- numbers
def lam_range(W, le, grid=np.round(np.arange(0, 5.0001, 0.01), 2)):
    """Weights lambda (utils per nat of effective parents) at which c = 1 maximises W + lambda ln eff on the scan."""
    best = np.array([W.index[np.argmax(W.to_numpy() + l * le.to_numpy())] for l in grid])
    ok = grid[best == 1.0]
    return float(ok.min()), float(ok.max())


def macros(I, paper):
    V = {}

    def put(name, val):
        assert name.isalpha() and name not in V, name
        V[name] = val

    one = lambda v: f"{v:.1f}"
    two = lambda v: f"{v:.2f}"
    neg = lambda v: (f"{v:.2f}" if v >= 0 else f"$-${-v:.2f}")
    sgn = lambda v: (f"+{v:.2f}" if v >= 0 else f"$-${-v:.2f}")
    dec = I["dec"]

    # ---------------- valuation
    s0 = I["shares"].loc[("Q0", "all")]
    put("wlSF", neg(s0.f_old)), put("wlSR", two(s0.r_old)), put("wlSA", two(s0.a_old))
    rb = I["rob"]
    put("wlCeQTwo", two(rb.loc[("Q2", "all"), "c_e"])), put("wlRhoQThree", two(rb.loc[("Q3", "all"), "rho"]))
    gate = -float(I["gate"].coef)
    assert 0.25 < gate < 0.35
    put("wlGate", two(gate)), put("wlGateSe", two(float(I["gate"].se)))

    # ---------------- worlds: world 3 worst everywhere; world 1 at or below today (level at Q0 symmetric)
    rep = {(t, w): dec.loc[(t, "all", f"world {w}")] for t in TIERS for w in (1, 3)}
    cl = {(t, w): closed_world(I, t, w) for t in TIERS for w in (1, 3)}
    for t in TIERS:
        r1, r3 = rep[(t, 1)], rep[(t, 3)]
        assert r3.total < r1.total < 0 and r3.total_symmetric < r1.total_symmetric
        assert cl[(t, 3)].d_W_closed + 2 * cl[(t, 3)].d_W_closed_sd < cl[(t, 1)].d_W_closed < 0
        assert r3.total_symmetric < -1.0
        assert r1.total_symmetric < 0.05
    rng = lambda xs, f=one: (f(min(xs)), f(max(xs)))
    a = [-rep[(t, 3)].total for t in TIERS]; put("wlThreeRepLo", one(min(a))); put("wlThreeRepHi", one(max(a)))
    a = [-cl[(t, 3)].d_W_closed for t in TIERS]; put("wlThreeClLo", one(min(a))); put("wlThreeClHi", one(max(a)))
    a = [-rep[(t, 3)].total_symmetric for t in TIERS]; put("wlThreeSymLo", one(min(a))); put("wlThreeSymHi", one(max(a)))
    a = [-rep[(t, 1)].total for t in TIERS]; put("wlOneRepLo", one(min(a))); put("wlOneRepHi", one(max(a)))
    a = [-cl[(t, 1)].d_W_closed for t in TIERS]; put("wlOneClLo", one(min(a))); put("wlOneClHi", one(max(a)))
    put("wlOneSymQZero", sgn(rep[("Q0", 1)].total_symmetric))
    sc = {(t, w): cl_sym(I, t, cl_net(t, w=w)) for t in TIERS for w in (1, 3)}
    for t in TIERS:  # symmetric closed loop: world 3 worst, world 1 at or below today (Q0: level, within 2 SD)
        assert sc[(t, 3)][0] + 2 * sc[(t, 3)][1] < sc[(t, 1)][0] and sc[(t, 3)][0] < -1.0
        assert sc[(t, 1)][0] < 2 * sc[(t, 1)][1], (t, sc[(t, 1)])
    a = [-sc[(t, 3)][0] for t in TIERS]; put("wlThreeSymClLo", one(min(a))); put("wlThreeSymClHi", one(max(a)))
    put("wlOneSymClQZero", sgn(sc[("Q0", 1)][0]))
    a = [-sc[(t, 1)][0] for t in ("Q2", "Q3")]; put("wlOneSymClLo", two(min(a))); put("wlOneSymClHi", two(max(a)))
    # overall ranges across quality bounds, valuations, replay and closed loop
    w3 = [-rep[(t, 3)].total for t in TIERS] + [-cl[(t, 3)].d_W_closed for t in TIERS] \
        + [-rep[(t, 3)].total_symmetric for t in TIERS] + [-sc[(t, 3)][0] for t in TIERS]
    w1 = [-rep[(t, 1)].total for t in TIERS] + [-cl[(t, 1)].d_W_closed for t in TIERS] \
        + [-rep[(t, 1)].total_symmetric for t in TIERS] + [-sc[(t, 1)][0] for t in TIERS]
    assert min(w3) > 1.0  # world 3 costs more than 1 util in every case (per-case ordering asserted above)
    put("wlThreeAllLo", one(min(w3))), put("wlThreeAllHi", one(max(w3))), put("wlOneAllHi", one(max(w1)))
    a = [-rep[(t, 1)].total_symmetric for t in ("Q2", "Q3")]; put("wlOneSymLo", two(min(a))); put("wlOneSymHi", two(max(a)))
    assert rep[("Q0", 1)].total_symmetric > 0  # level with (slightly above) today at Q0 under the symmetric valuation
    # world 1 at Q0: the loss is mostly self-supply + habit
    w1 = rep[("Q0", 1)]
    assert -w1.inert > 0.7 * -w1.total
    put("wlOneQZero", two(-w1.total)), put("wlOneInert", two(-w1.inert)), put("wlOneMatch", two(-w1.match))
    put("wlOneQZeroNoInert", neg(w1.total - w1.inert))
    put("wlOneFEQThree", two(-rep[("Q3", 1)].fe))

    # ---------------- why world 3 is worse (all authors)
    soc, thr, var, mat, thrs, ine = [], [], [], [], [], []
    for t in TIERS:
        p, s, r = sym_parts(I, t, "all", "world 3")
        neg_p = sorted([(v, k) for k, v in p.items() if v < 0])
        assert {neg_p[0][1], neg_p[1][1]} <= {"pop", "thr", "fe"}, neg_p  # two largest losses (paper)
        assert min(s, key=s.get) == "pop", s  # symmetric: popularity is the largest loss
        assert p["var"] < 0.5 * -p["pop"]  # variety offsets less than half of popularity
        assert abs(p["fit"]) < 0.1 and p["fit"] < 0
        soc.append(-p["pop"]), thr.append(-p["thr"]), var.append(p["var"]), mat.append(-p["fit"])
        thrs.append(-s["thr"]), ine.append(-p["inert"])
    put("wlSocLo", one(min(soc))), put("wlSocHi", one(max(soc)))
    put("wlThrLo", one(min(thr))), put("wlThrHi", one(max(thr)))
    put("wlThrSymLo", two(min(thrs))), put("wlThrSymHi", two(max(thrs)))
    put("wlVarLo", one(min(var))), put("wlVarHi", one(max(var)))
    put("wlMatchLo", two(min(mat))), put("wlMatchHi", two(max(mat)))
    put("wlInert", one(np.mean(ine)))
    put("wlFEQThree", one(-dec.loc[("Q3", "all", "world 3")].fe))
    put("wlVarShareMax", f"{max(v / s for v, s in zip(var, soc)) * 100:.0f}")

    # ---------------- novices
    nv = {t: dec.loc[(t, "novice individuals", "world 3")] for t in TIERS}
    n1 = {t: dec.loc[(t, "novice individuals", "world 1")] for t in TIERS}
    rho_n = [nv[t].rho for t in TIERS]
    put("wlNovRhoLo", two(min(rho_n))), put("wlNovRhoHi", two(max(rho_n)))
    put("wlNovRhoQZero", two(nv["Q0"].rho))
    a = [nv[t]["var"] for t in TIERS]; put("wlNovVarLo", one(min(a))); put("wlNovVarHi", one(max(a)))
    a = [-nv[t].soc for t in TIERS]; put("wlNovSocLo", one(min(a))); put("wlNovSocHi", one(max(a)))
    assert abs(nv["Q2"].total) < 0.1 and nv["Q2"].total_symmetric > 0.5
    NC = I["cw"]
    ncl = {(t, w, v): float(NC.loc[(t, "novice individuals", cl_net(t, w=w), v)].d_W)
           for t in TIERS for w in (1, 3) for v in ("paper", "symmetric")}
    for v in ("paper", "symmetric"):  # closed loop: at Q2 worlds 1 and 3 above today for novices; below at Q0 / Q3
        assert ncl[("Q2", 3, v)] > 0.5 and ncl[("Q2", 1, v)] > 0.5
        for t in ("Q0", "Q3"):
            assert ncl[(t, 3, v)] < -0.4
    a = [ncl[("Q2", 3, v)] for v in ("paper", "symmetric")]
    put("wlNovThreeQTwoClLo", sgn(min(a))), put("wlNovThreeQTwoClHi", sgn(max(a)))
    assert n1["Q2"].total > 0 and n1["Q2"].total_symmetric > 0
    for t in ("Q0", "Q3"):
        assert nv[t].total < -1.5 and nv[t].total_symmetric < -0.5
    put("wlNovThreeQTwo", sgn(nv["Q2"].total)), put("wlNovThreeQTwoSym", sgn(nv["Q2"].total_symmetric))
    put("wlNovOneQTwo", sgn(n1["Q2"].total)), put("wlNovOneQTwoSym", sgn(n1["Q2"].total_symmetric))
    a = [-nv[t].total_symmetric for t in ("Q0", "Q3")] + [-ncl[(t, 3, "symmetric")] for t in ("Q0", "Q3")]
    put("wlNovThreeSymLo", one(min(a))), put("wlNovThreeSymHi", two(max(a)))

    # ---------------- removal (c = 0) and the single lever
    C = I["curve"]
    rem_p = [-C.loc[(t, "all", "paper")].removal for t in TIERS]
    rem_s = [-C.loc[(t, "all", "symmetric")].removal for t in TIERS]
    rem_c = [-closed(I, t).loc[0.0].d_W_closed for t in TIERS]
    rem_z = [-closed(I, t).loc[0.0].d_W_closed_credit0 for t in TIERS]
    rem_sc = [-cl_sym(I, t, cl_net(t, c=0.0))[0] for t in TIERS]
    assert min(rem_sc) > 0.5
    put("wlRemSymClLo", one(min(rem_sc))), put("wlRemSymClHi", one(max(rem_sc)))
    assert min(rem_p + rem_s + rem_c + rem_z) > 0.5
    put("wlRemRepLo", one(min(rem_p))), put("wlRemRepHi", one(max(rem_p)))
    put("wlRemSymLo", one(min(rem_s))), put("wlRemSymHi", one(max(rem_s)))
    put("wlRemClLo", one(min(rem_c))), put("wlRemClHi", one(max(rem_c)))
    put("wlRemZeroLo", one(min(rem_z))), put("wlRemZeroHi", one(max(rem_z)))
    allrem = rem_p + rem_s + rem_c + rem_sc
    put("wlRemAllLo", one(min(allrem))), put("wlRemAllHi", one(max(allrem)))
    put("wlRemGateLo", f"{min(allrem) / gate:.0f}"), put("wlRemGateHi", f"{max(allrem) / gate:.0f}")
    pz = [closed(I, t, "population (type estimates)").loc[0.0].d_W_closed_credit0 for t in TIERS]
    assert pz[0] > 0 and pz[1] > 0  # population, popularity in the loop worth 0: removal pays at Q0 / Q2
    put("wlPopZeroQZero", sgn(pz[0])), put("wlPopZeroQTwo", sgn(pz[1])), put("wlPopZeroQThree", sgn(pz[2]))
    cs = [C.loc[(t, "all", v)] for t in TIERS for v in ("paper", "symmetric")]
    assert all(1.5 < r.c_star <= 3.5 and not r.c_star_at_edge for r in cs)
    assert all(r.gain - r.at_200 < 0.05 for r in cs)  # flat beyond c = 2
    put("wlCstarLo", f"{min(r.c_star for r in cs):.1f}"), put("wlCstarHi", f"{max(r.c_star for r in cs):.1f}")
    put("wlGainLo", two(min(r.gain for r in cs))), put("wlGainHi", two(max(r.gain for r in cs)))
    put("wlGainGateLo", one(min(r.gain for r in cs) / gate)), put("wlGainGateHi", one(max(r.gain for r in cs) / gate))
    put("wlFlat", two(max(r.gain - r.at_200 for r in cs)))
    nov = {(t, v): C.loc[(t, "novice individuals", v)].c_star for t in TIERS for v in ("paper", "symmetric")}
    a = [nov[(t, v)] for t in ("Q0", "Q3") for v in ("paper", "symmetric")]
    assert 0.8 <= min(a) and max(a) <= 1.4
    put("wlNovCLo", f"{min(a):.2f}".rstrip("0").rstrip(".")), put("wlNovCHi", f"{max(a):.2f}".rstrip("0").rstrip("."))
    a = [nov[("Q2", v)] for v in ("paper", "symmetric")]
    assert max(a) < 1
    put("wlNovCQTwoLo", f"{min(a):.1f}"), put("wlNovCQTwoHi", f"{max(a):.1f}")
    org_p = [C.loc[(t, "organizations", "paper")] for t in TIERS]
    org_s = [C.loc[(t, "organizations", "symmetric")] for t in TIERS]
    assert all(r.c_star == 3.5 and not r.c_star_at_edge for r in org_p) and all(r.c_star_at_edge for r in org_s)
    put("wlOrgCPaper", f"{org_p[0].c_star:.1f}"), put("wlOrgCMax", f"{org_s[0].c_max:.0f}")
    ex = [C.loc[(t, "experienced individuals", v)].c_star for t in TIERS for v in ("paper", "symmetric")]
    assert min(ex) > 1
    put("wlExpCLo", f"{min(ex):.1f}"), put("wlExpCHi", f"{max(ex):.1f}")
    # sharpening the whole decision utility helps under both valuations
    TW = I["two"]
    sh = [TW.loc[(t, "all", v)] for t in TIERS for v in ("paper", "symmetric")]
    assert all(r.sharp_gain > 0.1 and r.sharp_f_star > 1 for r in sh)
    put("wlSharpFLo", one(min(r.sharp_f_star for r in sh))), put("wlSharpFHi", one(max(r.sharp_f_star for r in sh)))
    put("wlSharpGainLo", two(min(r.sharp_gain for r in sh))), put("wlSharpGainHi", two(max(r.sharp_gain for r in sh)))

    # ---------------- developers against the ecosystem
    costs_hi, costs_lo, ups, effs = [], [], [], {}
    lam = {}
    for t in TIERS:
        S = closed(I, t)
        le = S.d_log_eff
        G = I["grid"].loc[(t, "all")].reindex(SCAN_C)
        series = {"closed": S.d_W_closed, "replay": S.d_W_static,
                  "sym": pd.Series(G.symmetric.to_numpy(), index=S.index),
                  "symcl": pd.Series([cl_sym(I, t, cl_net(t, c=c))[0] for c in SCAN_C], index=S.index)}
        for k, W in series.items():
            hi = -(W[0.75] - W[1.0]) / (le[0.75] - le[1.0])
            lo = -(W[0.0] - W[0.75]) / (le[0.0] - le[0.75])
            assert 0 < hi < lo, (t, k, hi, lo)  # diversity gets dearer the further c falls
            costs_hi.append(hi), costs_lo.append(lo)
            ups.append(W[1.25])
            assert W[1.25] > 0, (t, k)
            lam[(t, k)] = lam_range(W, le)
        # population and the zero-credit bound: same order wherever lowering costs developers anything
        for scen, col in (("population (type estimates)", "d_W_closed"), ("population (type estimates)", "d_W_static"),
                          ("all authors", "d_W_closed_credit0")):
            P = closed(I, t, scen)
            W = P[col]
            hi = -(W[0.75] - W[1.0]) / (le[0.75] - le[1.0])
            lo = -(W[0.0] - W[0.75]) / (le[0.0] - le[0.75])
            assert 0 < hi < lo, (t, scen, col, hi, lo)
        effs[t] = S.eff_parents[1.25] / S.eff_parents[1.0] - 1
    put("wlCostNearLo", two(min(costs_hi))), put("wlCostNearHi", two(max(costs_hi)))
    put("wlCostFarLo", two(min(costs_lo))), put("wlCostFarHi", two(max(costs_lo)))
    put("wlUpLo", two(min(ups))), put("wlUpHi", two(max(ups)))
    put("wlUpQZeroCl", two(closed(I, "Q0").loc[1.25].d_W_closed))
    put("wlUpEffQZero", f"{-effs['Q0'] * 100:.0f}"), put("wlUpEffQThree", f"{-effs['Q3'] * 100:.0f}")
    put("wlEffOne", f"{closed(I, 'Q0').loc[1.0].eff_parents:,.0f}"),
    put("wlEffOneQ", f"{closed(I, 'Q0').loc[1.25].eff_parents:,.0f}")
    lc = [lam[(t, "closed")] for t in TIERS]
    lr = [lam[(t, "replay")] for t in TIERS]
    ls = [lam[(t, "sym")] for t in TIERS]
    lsc = [lam[(t, "symcl")] for t in TIERS]
    F = I["eco"]
    for t in TIERS:  # same ranges as the saved frontier (closed loop, paper valuation)
        r = F[(F.tier == t) & (F.scenario == "all authors") & (F.kind == "scan") & (F.c == 1.0)].iloc[0]
        assert abs(r.lambda_from - lam[(t, "closed")][0]) < 0.011 and abs(r.lambda_to - lam[(t, "closed")][1]) < 0.011
    put("wlLamClLo", two(min(x[0] for x in lc))), put("wlLamClHi", two(max(x[1] for x in lc)))
    put("wlLamRepLo", two(min(x[0] for x in lr))), put("wlLamRepHi", two(max(x[1] for x in lr)))
    put("wlLamSymLo", two(min(x[0] for x in ls))), put("wlLamSymHi", two(max(x[1] for x in ls)))
    put("wlLamSymClLo", two(min(x[0] for x in lsc))), put("wlLamSymClHi", two(max(x[1] for x in lsc)))
    print("lambda ranges (closed / replay / symmetric / symmetric closed):", lc, lr, ls, lsc)

    # ---------------- appendix: tilt, quarters
    for t in TIERS:
        assert TW.loc[(t, "all", "symmetric")].tilt_at_r05 < 0  # the tilt reverses under the symmetric valuation
    a = [-TW.loc[(t, "all", "symmetric")].tilt_at_r05 for t in TIERS]
    put("wlTiltSymLo", two(min(a))), put("wlTiltSymHi", two(max(a)))
    put("wlTiltQZero", sgn(TW.loc[("Q0", "all", "paper")].tilt_gain))
    put("wlTiltQZeroR", one(TW.loc[("Q0", "all", "paper")].tilt_r_star))
    put("wlTiltQThree", sgn(TW.loc[("Q3", "all", "paper")].tilt_gain))
    put("wlTiltQThreeR", one(TW.loc[("Q3", "all", "paper")].tilt_r_star))
    CT = I["ctilt"]
    ct = lambda t, v, r: CT[(CT.tier == t) & (CT.cell == "all") & (CT.valuation == v) & (CT.r == r)].iloc[0].d_W
    put("wlTiltClQZero", sgn(ct("Q0", "paper", 0.3))), put("wlTiltClQZeroSym", sgn(ct("Q0", "symmetric", 0.3)))
    put("wlTiltRZeroRep", sgn(TW.loc[("Q0", "all", "paper")].tilt_gain_r0))
    put("wlTiltRZeroCl", sgn(ct("Q0", "paper", 0.0)))
    assert TW.loc[("Q0", "all", "paper")].tilt_gain_r0 < 0 < ct("Q0", "paper", 0.0)
    TS = I["time"]
    Q = TS[TS.group.str.startswith("period")]
    for t in TIERS:
        assert (Q[f"d_W3_{t}"] < Q[f"d_W1_{t}"]).all() and (Q[f"d_W1_{t}"] < 0).all()
    put("wlQuarters", f"{len(Q)}")
    put("wlQFirst", Q.group.iloc[0].split()[-1]), put("wlQLast", Q.group.iloc[-1].split()[-1])
    a = Q["d_W3_Q0"]; put("wlQThreeLo", one(-a.max())), put("wlQThreeHi", one(-a.min()))

    # --- who chooses (2026-12-23): author-type worlds and compositions on the developer-vs-ecosystem curve
    TY = I["types"]
    ty = TY[TY.cell == "all"].set_index(["tier", "valuation", "network"])
    nov, org, mix = [], [], []
    above = []
    for t in TIERS:
        for v in ("paper", "symmetric"):
            w = ty.loc[(t, v)]
            # more organization-style choosing: more diverse and worse for developers, every tier and valuation
            assert w.at["TF_NOV", "d_W"] > 0 > w.at["MIX", "d_W"] > w.at["TF_EXP", "d_W"] > w.at["TF_ORG", "d_W"], (t, v)
            assert w.at["TF_NOV", "d_log_eff"] < 0 < w.at["MIX", "d_log_eff"] < w.at["TF_EXP", "d_log_eff"] < w.at["TF_ORG", "d_log_eff"]
            nov.append(w.at["TF_NOV", "d_W"]), org.append(-w.at["TF_ORG", "d_W"]), mix.append(-w.at["MIX", "d_W"])
            o, r, sc = types_resid(I, t, v)
            if t == "Q0":
                assert r.abs().max() < 0.07, (v, r)  # at Q0 every composition lies on the scan's curve
            else:
                assert (r[["TF_ORG", "MIX_N2O"]] > 0.1).all(), (t, v, r)  # organization-heavy: above the curve
                above += list(r[["TF_ORG", "MIX_N2O"]])
    put("wlTyNovLo", two(min(nov))), put("wlTyNovHi", two(max(nov)))
    put("wlTyOrgLo", two(min(org))), put("wlTyOrgHi", two(max(org)))
    put("wlTyMixLo", two(min(mix))), put("wlTyMixHi", two(max(mix)))
    rq0 = max(types_resid(I, "Q0", v)[1].abs().max() for v in ("paper", "symmetric"))
    put("wlTyResid", two(np.ceil(rq0 * 100) / 100))
    put("wlTyAboveLo", two(min(above))), put("wlTyAboveHi", two(max(above)))
    wo = ty.loc[("Q0", "paper", "TF_ORG")]
    wk = ty.loc[("Q0", "paper", "PW_F1_0.75")]
    assert abs(wo.d_W - wk.d_W) < 0.05 and abs(wo.d_log_eff - wk.d_log_eff) < 0.05
    put("wlTyOrgW", two(-wo.d_W)), put("wlTyOrgNat", two(wo.d_log_eff))
    put("wlTyKneeW", two(-wk.d_W)), put("wlTyKneeNat", two(wk.d_log_eff))
    pp = TY[(TY.cell == "population (type estimates)") & (TY.tier == "Q2") & (TY.network == "TF_ORG")].set_index("valuation")
    assert (pp.d_W > 0.1).all(), pp.d_W  # valued with each type's own c_e and rho, Q2 reverses
    put("wlTyPopOrgPaper", two(pp.at["paper", "d_W"])), put("wlTyPopOrgSym", two(pp.at["symmetric", "d_W"]))
    pq = TY[(TY.cell == "population (type estimates)") & (TY.network == "TF_ORG")].set_index(["tier", "valuation"]).d_W
    assert pq.loc[("Q0", "paper")] < 0 and pq.loc[("Q0", "symmetric")] < 0 and pq.loc[("Q3", "symmetric")] > 0
    put("wlTyPopOrgQZero", two(-pq.loc[("Q0", "paper")])), put("wlTyPopOrgQZeroSym", two(-pq.loc[("Q0", "symmetric")]))
    put("wlTyPopOrgQThreeSym", two(pq.loc[("Q3", "symmetric")]))

    old = set()
    if paper is not None:
        for f in ("numbers.tex", "numbers_worlds.tex", "numbers_weights.tex"):
            p = paper / "tables" / f
            if p.exists():
                old |= set(re.findall(r"\\newcommand\{\\(\w+)\}", p.read_text()))
    assert not (old & set(V)), old & set(V)
    txt = ("% generated by scripts/paper_welfare_section.py from results/tables/v2; do not edit by hand\n"
           "% numbers of the welfare section (sec:welfare); all authors unless the name says otherwise\n"
           + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(V.items())))
    print(txt)
    if paper is not None:
        (paper / "tables" / "numbers_welfare.tex").write_text(txt)
        print("wrote", paper / "tables" / "numbers_welfare.tex")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default="paper/TODO-Foundation Model Race")
    a = ap.parse_args()
    paper = (paths.REPO / a.paper) if a.paper else None
    I = load()
    macros(I, paper)
    tab_worlds(I, paper)
    tab_decomp(I, paper)
    tab_tilt(I, paper)
    fig_decomp(I, paper)
    fig_scan(I, paper)
