"""Main-text figure, table and numbers of the section on the weight on popularity (2026-12-19), from saved tables only.

No estimation or simulation: reads results/tables/v2 and writes
  fig_weights_scan     market measures of the closed loop against the popularity weight c (Definition def:popweight):
                       one line per fit scale at quality Q0 (blue ramp) and the Q3 scan (hub FE kept as quality, orange
                       dashed); band = range over seeds; today = c = 1
  tab_weights_scan     the same measures at c = 0, 0.5, 0.75, 1, 1.25, 1.5, fit x 1, Q0 and Q3 (mean, seed SD)
  numbers_weights.tex  \\newcommand macros for every number quoted in the section (prefix sk), with the claims asserted
2026-12-23 rewrite (who chooses, how the weight works; fig_weights_scan and tab_weights_scan move to app:weights):
  fig_types_scan       the Q0 scan with the author-type worlds (everyone chooses with one type's model, placed at its
                       c) and the mixed-type closed loops (placed at the share-weighted c); the Q3 scan for reference
  tab_types            placement of the type models on (c, f) and the type / mixed markets against the scan at their c
  fig_mech_chain       the weight acts twice: each choice at the real states (replay) and through the grown market
                       (closed loop), Q0 and Q3
  macros ty* (types), mc* (mechanism), with the claims asserted
  Sources: v2x_types_closed, v2m_types_fit_full, v2x_mech_replay_1, v2m_popweight, v2m_novice (scripts/v2_types_mix.py,
  v2_mech.py --part novice).
Source: v2m_popweight (closed loop, 5 seeds, full horizon; networks PW_<fit>_<c> at Q0 and PWQ_<c> at Q3), checked
against the closed-loop reruns of 2026-12-15 (v2x_eco_closed, same networks and seeds). A Q2 scan exists only at
c = 0 and 1 (v2r_q2_closed), so the section shows Q0 and Q3. The match index is not used to rank weights (paper
app:welfare); the only claim made about it here is checked on the simple index M0 (chosen_imatch).
Usage: python scripts/paper_weights_section.py [--paper "paper/TODO-Foundation Model Race"]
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
from hfpa.v2data import write  # noqa: E402

T = paths.TABLES / "v2"
# the shared disk can be over quota (2026-12-23): ACMEC_FIG overrides the figure folder; table mirrors are skipped then
FIG = Path(os.environ.get("ACMEC_FIG", str(paths.FIGURES / "v2")))
BLUE, ORANGE = "#257de0", "#eb6834"


def write_safe(df, name, title, note=""):
    try:
        write(df, name, title, note)
    except OSError as e:
        print("skipped table mirror", name, e)
INK, MUTED, GRID = "#1f1f1d", "#5c5b57", "#e6e6e6"
WIDTH = 5.4
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.titlesize": 7, "axes.titlelocation": "left", "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
# fit scale is ordinal -> one-hue ramp (as paper_figures_kernel.PW_FIT_STYLE); Q3 scan orange dashed
FITS = [("F05", "#84b9f3", "Q0, fit $\\times$ 0.5"), ("F1", "#519ced", "Q0, fit $\\times$ 1"),
        ("F2", "#257de0", "Q0, fit $\\times$ 2"), ("F4", "#1b64be", "Q0, fit $\\times$ 4"),
        ("FK", "#0f4a96", "Q0, fit $\\times\\,k$")]
Q3 = ("Q", "#eb6834", "Q3 (hub FE as quality), fit $\\times$ 1")
MEAS = [("gini", "Gini coefficient", "{:.3f}"), ("eff_parents", "Effective parents", "{:,.0f}"),
        ("share_young90", "Share to models $<$ 90 days", "{:.3f}"),
        ("org_top10", "Top-10 lineage owners' share", "{:.3f}"), ("turnover", "Top-10 turnover per quarter", "{:.3f}")]
CS = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5]


def scan():
    D = pd.read_csv(T / "v2m_popweight.csv")
    D = D[D.until == "full"].copy()
    n = D.groupby(["fit_scale", "c"]).seed.nunique()
    assert (n == 5).all(), n[n != 5]
    # same networks and seeds as the closed-loop reruns of 2026-12-15
    E = pd.read_csv(T / "v2x_eco_closed.csv")
    E = E[(E.horizon == "full") & (E.group == "all")].groupby("network").eff_parents.mean()
    for (fs, c), g in D.groupby(["fit_scale", "c"]):
        net = f"PWQ_{c:.2f}" if fs == "Q" else f"PW_{fs}_{c:.2f}"
        if net in E.index:
            assert abs(g.eff_parents.mean() / E[net] - 1) < 1e-9, (net, g.eff_parents.mean(), E[net])
    return D


def stats(D):
    M = D.groupby(["fit_scale", "c"]).agg(**{f"{m}": (m, "mean") for m, _, _ in MEAS},
                                          **{f"{m}_sd": (m, "std") for m, _, _ in MEAS},
                                          **{f"{m}_lo": (m, "min") for m, _, _ in MEAS},
                                          **{f"{m}_hi": (m, "max") for m, _, _ in MEAS},
                                          imatch=("chosen_imatch", "mean"), top10=("top10", "mean"),
                                          top10_lo=("top10", "min"), top10_hi=("top10", "max"),
                                          share_young90_lo2=("share_young90", "min"))
    return M


def save(fig, name, paper):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    if paper is not None:
        shutil.copy(FIG / f"{name}.pdf", paper / "figures" / f"{name}.pdf")
    print("wrote", FIG / f"{name}.png")


def fig_scan(M, paper):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.5), sharex=True)
    for ax, (m, lab, _), tag in zip(axes.ravel(), MEAS, "abcde"):
        ax.axvspan(0.75, 1.0, color=GRID, lw=0, zorder=0)
        ax.axvline(1.0, color=MUTED, lw=0.7, zorder=1)
        for fs, col, flab in FITS + [Q3]:
            g = M.loc[fs]
            ax.fill_between(g.index, g[f"{m}_lo"], g[f"{m}_hi"], color=col, alpha=0.15, lw=0, zorder=2)
            ax.plot(g.index, g[m], "--" if fs == "Q" else "-", color=col, lw=1.3, marker="o", ms=2.2, label=flab,
                    zorder=3)
        if m == "eff_parents":
            ax.set_yscale("log")
        ax.set_title(f"({tag}) {lab}".replace("$<$", "<"))
        ax.grid(axis="y", color=GRID, lw=0.6)
    for ax in axes[1]:
        ax.set_xlabel("popularity weight $c$ (1 = today)")
    axes[0, 2].set_xlabel("popularity weight $c$ (1 = today)")
    axes[0, 2].tick_params(labelbottom=True)
    leg = axes[1, 2]
    leg.axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color=GRID))
    l.append("$c$ = 0.75 to 1")
    leg.legend(h, l, loc="center", frameon=False, fontsize=6.3)
    fig.tight_layout(w_pad=0.8, h_pad=0.9)
    save(fig, "fig_weights_scan", paper)


def table(M, paper):
    rows, body = [], []
    for fs, title in (("F1", "Q0: benchmark quality only"), ("Q", "Q3: all hub fixed effects counted as quality")):
        body.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\\n")
        for m, lab, f in MEAS:
            cells = []
            for c in CS:
                r = M.loc[(fs, c)]
                sd = r[f"{m}_sd"]
                cells.append(f.format(r[m]) + f" ({f.format(sd) if m != 'eff_parents' else f'{sd:,.0f}'})")
                rows.append(dict(tier="Q0" if fs == "F1" else "Q3", measure=lab.replace("$<$", "<"), c=c, mean=r[m],
                                 sd=sd))
            body.append(lab + " & " + " & ".join(cells) + " \\\\\n")
        body.append("\\addlinespace\n")
    write_safe(pd.DataFrame(rows), "tab_weights_scan", "Popularity-weight scan in the closed loop, fit x 1, Q0 and Q3",
          "v2m_popweight, full horizon, mean and SD over 5 seeds; PW_F1_<c> (Q0) and PWQ_<c> (Q3).")
    if paper is None:
        return
    head = " & " + " & ".join(f"$c = {c:g}$" for c in CS) + " \\\\\n"
    tex = ("% generated by scripts/paper_weights_section.py from results/tables/v2 (v2m_popweight); do not edit by hand\n"
           "\\begin{table}[t]\n\\centering\n"
           "\\caption{The market grown in the closed loop under popularity weight $c$ (\\cref{def:popweight}), fit "
           "$\\times$ 1, at the end of the data: mean over 5 seeds, SD in parentheses. $c = 1$ is today's weight; "
           "$c = 0$ is world 3 (fit + quality) with self-supply and habit kept. Turnover is the share of a quarter's ten "
           "most adopted parents that is replaced in the next quarter, averaged over quarters.}\n"
           "\\label{tab:weights-scan}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n"
           "\\begin{tabular}{lrrrrrr}\n\\toprule\n" + head + "\\midrule\n"
           + "".join(body).removesuffix("\\addlinespace\n") + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    (paper / "tables" / "tab_weights_scan.tex").write_text(tex)
    print("wrote", paper / "tables" / "tab_weights_scan.tex")


# ----------------------------------------------------------------------------------- who chooses (2026-12-23)
TF = {"TF_NOV": "novices", "TF_EXP": "experienced individuals", "TF_ORG": "organizations"}
TMK = {"novices": "^", "experienced individuals": "D", "organizations": "s"}
MIXLAB = {"MIX": "real composition", "MIX_N2E50": "half of the novices choose as experienced individuals",
          "MIX_N2E": "novices choose as experienced individuals", "MIX_N2O": "novices choose as organizations",
          "MIX_E2N": "experienced individuals choose as novices"}
TYPE_MEAS = [("gini", "(a) Gini coefficient"), ("eff_parents", "(b) Effective parents (log scale)"),
             ("young90", "(c) Share to models < 90 days old")]


def types_data(M):
    S = pd.read_csv(T / "v2x_types_closed.csv")
    P = pd.read_csv(T / "v2m_types_fit_full.csv")
    P = P[P.scenario.isin(TF)].set_index("scenario")
    F = S[S.until == "full"].copy()
    sc = F[F.kind == "scan"].copy()
    sc["c"] = sc.network.str[6:].astype(float)
    sc = sc.set_index("c").sort_index()
    for c, r in sc.iterrows():  # the scan rows are the Q0 fit x 1 scan of the section
        assert abs(r.eff_parents / M.loc[("F1", c), "eff_parents"] - 1) < 1e-6, c
        assert abs(r.gini - M.loc[("F1", c), "gini"]) < 1e-6, c
    for n in TF:  # placement in the table = placement used for the type worlds
        assert abs(F.set_index("network").at[n, "c_mix"] - P.at[n, "c_ols"]) < 1e-9, n
    return S, F, sc, P


def fig_types(M, F, sc, paper):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.05))
    q3 = M.loc["Q"]
    real = F[F.kind == "real"].iloc[0]
    for ax, (m, title) in zip(axes, TYPE_MEAS):
        ax.axvspan(0.75, 1.0, color=GRID, lw=0, zorder=0)
        ax.axvline(1.0, color=MUTED, lw=0.7, zorder=1)
        ax.fill_between(sc.index, sc[m] - sc[f"{m}_sd"], sc[m] + sc[f"{m}_sd"], color=BLUE, alpha=0.18, lw=0, zorder=2)
        ax.plot(sc.index, sc[m], color=BLUE, lw=1.3, zorder=3)
        qm = "share_young90" if m == "young90" else m
        ax.plot(q3.index, q3[qm], "--", color=ORANGE, lw=1.0, zorder=2)
        ax.axhline(real[m], color=MUTED, lw=0.8, ls=(0, (1.5, 1.5)), zorder=1)
        for _, r in F[F.kind == "mix"].iterrows():
            filled = r.network == "MIX"
            ax.plot(r.c_mix, r[m], "o", ms=4.2, mfc=MUTED if filled else "white", mec=INK, mew=0.8, zorder=5)
        for n, lab in TF.items():
            r = F[F.network == n].iloc[0]
            ax.plot(r.c_mix, r[m], TMK[lab], ms=5, color=INK, mec="white", mew=0.6, zorder=6)
        if m == "eff_parents":
            ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlim(-0.05, 1.55)
        ax.set_xticks([0, 0.5, 1, 1.5])
        ax.set_xlabel("popularity weight $c$ (1 = today)")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=BLUE, lw=1.3), Line2D([], [], color=ORANGE, lw=1.0, ls="--"),
         Line2D([], [], color=MUTED, lw=0.8, ls=(0, (1.5, 1.5)))]
    l = ["scan, Q0", "scan, Q3", "real market"]
    for lab in TF.values():
        h.append(Line2D([], [], marker=TMK[lab], ls="", color=INK, mec="white", ms=5))
        l.append(f"everyone as {lab}")
    h += [Line2D([], [], marker="o", ls="", mfc=MUTED, mec=INK, ms=4.2),
          Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=4.2)]
    l += ["mixed types, real composition", "mixed types, other compositions"]
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.17), fontsize=6.2,
               columnspacing=1.0, handlelength=1.8)
    fig.tight_layout(w_pad=0.9)
    save(fig, "fig_types_scan", paper)


def tab_types(F, P, paper):
    real = F[F.kind == "real"].iloc[0]
    share = {"novices": real.share_novice, "experienced individuals": real.share_experienced,
             "organizations": real.share_organizations}
    A = []
    for n, lab in TF.items():
        A.append(f"\\quad {lab.capitalize()} & {100 * share[lab]:.0f} & {P.at[n, 'c_ols']:.2f} & "
                 f"{P.at[n, 'f_ols']:.2f} & {P.at[n, 'r2']:.3f} & & & \\\\")
    order = ["TF_ORG", "MIX_N2O", "MIX_N2E", "TF_EXP", "MIX_N2E50", "MIX", "MIX_E2N", "TF_NOV"]
    B = []
    for n in order:
        r = F[F.network == n].iloc[0]
        lab = f"Everyone as {TF[n]}" if n in TF else MIXLAB[n].capitalize()
        B.append(f"\\quad {lab} & {r.c_mix:.2f} & {r.gini:.3f} & ({r.gini_scan_at_cmix:.3f}) & "
                 f"{r.eff_parents:,.0f} & ({r.eff_parents_scan_at_cmix:,.0f}) & {r.young90:.3f} & "
                 f"({r.young90_scan_at_cmix:.3f}) \\\\")
    if paper is None:
        return
    tex = ("% generated by scripts/paper_weights_section.py from results/tables/v2 (v2x_types_closed, v2m_types_fit_full); "
           "do not edit by hand\n\\begin{table}[t]\n\\centering\n"
           "\\caption{Who chooses, read as a popularity weight. Top: each author type's decision utility projected on "
           "the pooled popularity and fit indices within candidate sets (quality Q0); share = share of real first "
           "adoptions. Bottom: markets grown in the closed loop (5 seeds, end of the data) when everyone chooses with "
           "one type's model, or when every choice uses its author's type model and a share of one type's choices is "
           "moved to another type's model; $c$ = share-weighted $c$ of the type models. In parentheses: the uniform "
           "scan at the same $c$ (effective parents interpolated in logs). New = share of first adoptions to models "
           "younger than 90 days.}\n\\label{tab:types}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n"
           "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
           "\\multicolumn{8}{l}{\\emph{Author types}} \\\\\n & Share (\\%) & $c$ & $f$ & $R^2$ & & & \\\\\n\\midrule\n"
           + "\n".join(A) + "\n\\midrule\n"
           "\\multicolumn{8}{l}{\\emph{Markets}} \\\\\n & $c$ & Gini & (scan) & Eff.\\ parents & (scan) & New & (scan) \\\\\n"
           "\\midrule\n" + "\n".join(B) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    (paper / "tables" / "tab_types.tex").write_text(tex)
    print("wrote", paper / "tables" / "tab_types.tex")


def mech_data():
    R = pd.read_csv(T / "v2x_mech_replay_1.csv").groupby(["family", "c"]).mean(numeric_only=True)
    assert (pd.read_csv(T / "v2x_mech_replay_1.csv").groupby(["family", "c"]).choices.first() > 130000).all()
    R["lt10"] = R["mass_d0"] + R["mass_d1-9"]
    R["ge100"] = R["mass_d100-999"] + R["mass_d1000+"]
    return R


def fig_mech(M, R, paper):
    fams = [("Q0", "F1", BLUE), ("Q3", "Q", ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.05))
    ax = axes[0]
    for fam, _, col in fams:
        r = R.loc[fam]
        ax.plot(r.index, r.ge100, color=col, lw=1.3)
        ax.plot(r.index, r.lt10, color=col, lw=1.3, ls=(0, (1, 1.2)))
    ax.set_title("(a) Probability by adoptions")
    for ax, (key, rkey, title) in zip(axes[1:], [("top10", "top10_replay", "(b) Top-10 share"),
                                                  ("share_young90", "young90_replay", "(c) Share to models < 90 days old")]):
        for fam, fs, col in fams:
            r = R.loc[fam]
            ax.plot(r.index, r[rkey], color=col, lw=1.0, ls="--")
            g = M.loc[fs]
            ax.fill_between(g.index, g[f"{key}_lo"], g[f"{key}_hi"], color=col, alpha=0.15, lw=0)
            ax.plot(g.index, g[key], color=col, lw=1.4)
        ax.set_title(title)
    for ax in axes:
        ax.axvspan(0.75, 1.0, color=GRID, lw=0, zorder=0)
        ax.axvline(1.0, color=MUTED, lw=0.7, zorder=1)
        ax.set_xticks([0, 0.5, 1, 1.5])
        ax.set_xlabel("popularity weight $c$ (1 = today)")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=BLUE, lw=1.4), Line2D([], [], color=INK, lw=1.3),
                Line2D([], [], color=INK, lw=1.3, ls=(0, (1, 1.2))),
                Line2D([], [], color=ORANGE, lw=1.4), Line2D([], [], color=INK, lw=1.0, ls="--")],
               ["quality Q0 (benchmark scores only)", "(a) $\\geq$ 100 adoptions; (b, c) closed loop",
                "(a) $<$ 10 adoptions", "quality Q3 (all hub fixed effects as quality)",
                "(b, c) fixed real states, no feedback"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.14), fontsize=6.2,
               columnspacing=1.2, handlelength=2.0)
    fig.tight_layout(w_pad=0.9)
    save(fig, "fig_mech_chain", paper)


def cross(r):
    """c at which the probability on models with >= 100 adoptions overtakes that on models with < 10 (linear)."""
    d = (r.ge100 - r.lt10).to_numpy()
    cs = r.index.to_numpy()
    i = int(np.where((d[:-1] < 0) & (d[1:] >= 0))[0][0])
    return cs[i] + (cs[i + 1] - cs[i]) * (-d[i]) / (d[i + 1] - d[i])


def types_macros(M, F, sc, P, R):
    V = {}
    tf = F.set_index("network")
    # --- who chooses: claims
    c = {n: float(P.at[n, "c_ols"]) for n in TF}
    assert c["TF_ORG"] < 0.75 < 1.0 < c["TF_NOV"] and 0.75 < c["TF_EXP"] < 1.0, c
    assert P.loc[list(TF), "f_ols"].idxmax() == "TF_ORG"  # organizations weigh fit most
    r2 = float(P.loc[list(TF), "r2"].min())
    assert r2 >= 0.975, r2
    cmix = float(tf.at["MIX", "c_mix"])
    assert abs(cmix - 1) < 0.05, cmix
    full = F[F.kind.isin(["type", "mix"])]
    err = (full.gini - full.gini_scan_at_cmix).abs()
    assert err.max() <= 0.02, err.max()
    test = full.copy()
    S0 = pd.read_csv(T / "v2x_types_closed.csv")
    t3 = S0[(S0.until == "2024-03") & S0.kind.isin(["type", "mix"])]
    err3 = (t3.gini - t3.gini_scan_at_cmix).abs().max()
    assert err3 <= 0.035, err3
    o = full.sort_values("c_mix")
    assert np.all(np.diff(o.eff_parents.to_numpy()) < 0)  # effective parents fall with the composition's c
    assert o.c_mix.rank().corr(o.gini.rank()) > 0.95  # one near-tie (TF_EXP vs MIX_N2E50, within seed SD)
    assert abs(tf.at["MIX", "share_novice"] - 0.5245) < 0.01 and tf.at["MIX", "share_novice"] > 0.5
    ratio = tf.at["MIX_N2E", "eff_parents"] / tf.at["MIX", "eff_parents"]
    assert 1.8 < ratio < 2.2, ratio  # novices choosing as experienced individuals: effective parents double
    # organization-heavy markets: new models and owners above the scan at their c
    for n in ("TF_ORG", "MIX_N2O"):
        assert tf.at[n, "young90"] > tf.at[n, "young90_scan_at_cmix"] + 0.05, n
        assert tf.at[n, "org_top10"] > tf.at[n, "org_top10_scan_at_cmix"] + 0.1, n
    mix = F[F.kind == "mix"]
    dev = mix.eff_parents / mix.eff_parents_scan_at_cmix - 1
    assert dev.min() > -0.05 and dev.max() < 0.65, dev
    real = F[F.kind == "real"].iloc[0]
    assert tf.at["MIX", "young90"] - sc.loc[1.0, "young90"] < 0.03 and real.young90 - tf.at["MIX", "young90"] > 0.08
    # real data: cells with more novices are more concentrated (correlation)
    N = pd.read_csv(T / "v2m_novice.csv").set_index(["period", "outcome"])
    for per in ("quarter", "month"):
        for y in ("hhi", "top1"):
            assert N.at[(per, y), "coef_novice"] > 0 and N.at[(per, y), "p"] < 0.001, (per, y)
    # --- mechanism: claims
    cr = {fam: cross(R.loc[fam]) for fam in ("Q0", "Q3")}
    assert 0.6 < cr["Q3"] < cr["Q0"] <= 0.85, cr
    fb = {}
    for fam, fs in (("Q0", "F1"), ("Q3", "Q")):
        # below today the grown market is flatter than at fixed states; above it, steeper
        assert M.loc[(fs, 0.75), "top10"] < R.loc[(fam, 0.75), "top10_replay"], fam
        assert M.loc[(fs, 1.25), "top10"] > R.loc[(fam, 1.25), "top10_replay"], fam
        for a, b in ((0.75, 1.0), (1.0, 1.25)):
            lv = (M.loc[(fs, b), "top10"] - M.loc[(fs, a), "top10"]) / (R.loc[(fam, b), "top10_replay"] - R.loc[(fam, a), "top10_replay"])
            lg = np.log(M.loc[(fs, b), "top10"] / M.loc[(fs, a), "top10"]) / np.log(R.loc[(fam, b), "top10_replay"] / R.loc[(fam, a), "top10_replay"])
            assert 1.8 < lg < 2.6 and 2.0 < lv < 3.2, (fam, a, b, lv, lg)  # "about twice" in both metrics
            fb[(fam, a, "lv")], fb[(fam, a, "lg")] = lv, lg
        yc = M.loc[(fs, 0.75), "share_young90"] - M.loc[(fs, 1.0), "share_young90"]
        yr = R.loc[(fam, 0.75), "young90_replay"] - R.loc[(fam, 1.0), "young90_replay"]
        assert 1.3 < yc / yr < 1.8, (fam, yc / yr)  # feedback adds a third to three quarters
        fb[(fam, "young")] = yc / yr - 1
        x = M.loc[fs].turnover.to_numpy()
        assert np.all(np.diff(x) <= 1e-9)
    # --- numbers
    two = lambda v: f"{v:.2f}"
    V["tyCOrg"], V["tyCExp"], V["tyCNov"] = two(c["TF_ORG"]), two(c["TF_EXP"]), two(c["TF_NOV"])
    V["tyFOrg"] = two(P.at["TF_ORG", "f_ols"])
    V["tyRtwoMin"] = f"{r2:.3f}"
    V["tyCMix"] = two(cmix)
    V["tyGiniErr"] = f"{np.ceil(err.max() * 200) / 200:.3g}"
    V["tyGiniErrTest"] = f"{np.ceil(err3 * 200) / 200:.3g}"
    V["tyShareNov"] = f"{100 * real.share_novice:.0f}"
    V["tyEffMix"] = f"{tf.at['MIX', 'eff_parents']:,.0f}"
    V["tyEffNtoE"] = f"{tf.at['MIX_N2E', 'eff_parents']:,.0f}"
    V["tyEffOrg"] = f"{tf.at['TF_ORG', 'eff_parents']:,.0f}"
    V["tyEffNov"] = f"{tf.at['TF_NOV', 'eff_parents']:,.0f}"
    V["tyYoungOrg"] = two(tf.at["TF_ORG", "young90"])
    V["tyYoungOrgScan"] = two(tf.at["TF_ORG", "young90_scan_at_cmix"])
    V["tyOwnOrg"] = two(tf.at["TF_ORG", "org_top10"])
    V["tyOwnOrgScan"] = two(tf.at["TF_ORG", "org_top10_scan_at_cmix"])
    V["tyMixDevLo"] = f"{100 * max(dev.min(), 0):.0f}"
    V["tyMixDevHi"] = f"{100 * dev.max():.0f}"
    V["tyYoungMix"] = two(tf.at["MIX", "young90"])
    V["tyYoungToday"] = two(sc.loc[1.0, "young90"])
    V["tyYoungReal"] = two(real.young90)
    for per, P_ in (("quarter", "Q"), ("month", "M")):
        for y, Y in (("hhi", "Hhi"), ("top1", "Top"), ("distinct_per_choice", "Dist")):
            V[f"tyCell{Y}{P_}"] = two(N.at[(per, y), "coef_novice"])
            V[f"tyCell{Y}{P_}Se"] = two(N.at[(per, y), "se"])
        V[f"tyCells{P_}"] = f"{int(N.at[(per, 'hhi'), 'cells'])}"
    V["tyCellDistQP"] = f"{N.at[('quarter', 'distinct_per_choice'), 'p']:.3f}"
    V["tyCellDistMP"] = two(N.at[("month", "distinct_per_choice"), "p"])
    V["mcCrossLo"], V["mcCrossHi"] = two(cr["Q3"]), two(cr["Q0"])
    lvs = [v for k, v in fb.items() if k[-1] == "lv"]
    lgs = [v for k, v in fb.items() if k[-1] == "lg"]
    V["mcFbLevelLo"], V["mcFbLevelHi"] = f"{min(lvs):.1f}", f"{max(lvs):.1f}"
    V["mcFbLogLo"], V["mcFbLogHi"] = f"{min(lgs):.1f}", f"{max(lgs):.1f}"
    V["mcYoungFbLo"] = f"{100 * min(fb[('Q0', 'young')], fb[('Q3', 'young')]):.0f}"
    V["mcYoungFbHi"] = f"{100 * max(fb[('Q0', 'young')], fb[('Q3', 'young')]):.0f}"
    for fam, F_ in (("Q0", "A"), ("Q3", "B")):
        fs = "F1" if fam == "Q0" else "Q"
        V[f"mc{F_}TopCl"] = f"{M.loc[(fs, 0.75), 'top10']:.3f}"
        V[f"mc{F_}TopRe"] = f"{R.loc[(fam, 0.75), 'top10_replay']:.3f}"
        V[f"mc{F_}TopClUp"] = f"{M.loc[(fs, 1.25), 'top10']:.3f}"
        V[f"mc{F_}TopReUp"] = f"{R.loc[(fam, 1.25), 'top10_replay']:.3f}"
    for k in V:
        assert k.isalpha(), k
    return V


def macros(M, paper, extra=None):
    V = {}

    def put(name, val):
        assert name.isalpha() and name not in V, name
        V[name] = val

    g = lambda fs, c, m: float(M.loc[(fs, c), m])
    KS = {}
    # --- claims
    for fs in ("F1", "Q"):
        le = np.log(M.loc[fs].eff_parents)
        steps = -np.diff(le.to_numpy())
        cs = le.index.to_numpy()
        assert cs[int(np.argmax(steps))] == 0.75, (fs, steps)  # steepest fall in log diversity: c = 0.75 -> 1
        gs = np.diff(M.loc[fs].gini.to_numpy())
        assert 0.5 <= cs[int(np.argmax(gs))] <= 0.75, (fs, gs)  # steepest Gini rise within c = 0.5 -> 1
        for m, up in (("gini", True), ("eff_parents", False), ("share_young90", False), ("org_top10", True),
                      ("turnover", False)):
            x = M.loc[fs][m].to_numpy()
            assert np.all(np.diff(x) >= -1e-9) if up else np.all(np.diff(x) <= 1e-9), (fs, m, x)  # monotone in c
            sd = max(g(fs, 0.75, f"{m}_sd"), g(fs, 1.0, f"{m}_sd"))
            assert abs(g(fs, 1.0, m) - g(fs, 0.75, m)) > 2 * sd, (fs, m)  # knee change beyond seed noise
        # where the fall in log diversity from c = 0 to 1 happens: the quarter 0.75 -> 1 carries more than its
        # proportional share, the half 0 -> 0.5 much less than its half (Gini at Q3 rises fastest at 0.5 -> 0.75)
        tot = le[0.0] - le[1.0]
        knee, low = (le[0.75] - le[1.0]) / tot, (le[0.0] - le[0.5]) / tot
        assert knee > 0.25 * 1.5 and low < 0.3 and low < knee, (fs, knee, low)
        KS[fs] = (knee, low)
    fit4 = M.loc[[("F05", 1.0), ("F1", 1.0), ("F2", 1.0), ("F4", 1.0)]]
    assert fit4.gini.max() - fit4.gini.min() < 0.01 and fit4.share_young90.max() - fit4.share_young90.min() < 0.012
    assert g("FK", 1.0, "eff_parents") + 2 * g("FK", 1.0, "eff_parents_sd") < g("F1", 1.0, "eff_parents") - 2 * g(
        "F1", 1.0, "eff_parents_sd")  # stronger fit + today's popularity: more concentrated
    assert g("FK", 0.75, "eff_parents") < g("F1", 0.75, "eff_parents") / 3  # the knee moves to lower c
    assert g("FK", 0.0, "eff_parents") > 40000  # without popularity still scattered
    for fs in ("F05", "F1", "F2", "F4", "FK", "Q"):  # simple match index M0 falls as c falls from 1 to 0
        x = M.loc[fs].imatch
        assert x[1.0] > x[0.0], (fs, x)  # endpoints only (not monotone in between at fit x 0.5)
    # --- numbers
    two = lambda v: f"{v:.2f}"
    for fs, fam in (("F1", "A"), ("Q", "B")):
        for c, cn in ((0.0, "Zero"), (0.5, "Half"), (0.75, "Knee"), (1.0, "One"), (1.5, "OneHalf")):
            put(f"sk{fam}Gini{cn}", two(g(fs, c, "gini")))
            put(f"sk{fam}Eff{cn}", f"{g(fs, c, 'eff_parents'):,.0f}")
            put(f"sk{fam}Young{cn}", two(g(fs, c, "share_young90")))
            put(f"sk{fam}Own{cn}", two(g(fs, c, "org_top10")))
            put(f"sk{fam}Turn{cn}", two(g(fs, c, "turnover")))
        put(f"sk{fam}EffRatio", f"{g(fs, 0.75, 'eff_parents') / g(fs, 1.0, 'eff_parents'):.1f}")
        put(f"sk{fam}EffRatioLow", f"{g(fs, 0.0, 'eff_parents') / g(fs, 0.5, 'eff_parents'):.1f}")
        put(f"sk{fam}KneeShare", f"{100 * KS[fs][0]:.0f}")
        put(f"sk{fam}LowShare", f"{100 * KS[fs][1]:.0f}")
    put("skFitGiniLo", f"{fit4.gini.min():.3f}")
    put("skFitGiniHi", f"{fit4.gini.max():.3f}")
    put("skFitYoungLo", two(fit4.share_young90.min()))
    put("skFitYoungHi", two(fit4.share_young90.max()))
    put("skFitEffLo", f"{fit4.eff_parents.min():,.0f}")
    put("skFitEffHi", f"{fit4.eff_parents.max():,.0f}")
    put("skAEffOneSd", f"{g('F1', 1.0, 'eff_parents_sd'):,.0f}")
    put("skKEffZero", f"{g('FK', 0.0, 'eff_parents'):,.0f}")
    put("skKEffKnee", f"{g('FK', 0.75, 'eff_parents'):,.0f}")
    put("skKEffOne", f"{g('FK', 1.0, 'eff_parents'):,.0f}")
    put("skKGiniOne", two(g("FK", 1.0, "gini")))
    for k, v in (extra or {}).items():
        put(k, v)
    # no collision with the other generated macro files
    old = set()
    if paper is not None:
        for f in ("numbers.tex", "numbers_worlds.tex", "numbers_welfare.tex"):
            p = paper / "tables" / f
            if p.exists():
                old |= set(re.findall(r"\\newcommand\{\\(\w+)\}", p.read_text()))
    assert not (old & set(V)), old & set(V)
    txt = ("% generated by scripts/paper_weights_section.py from results/tables/v2 (v2m_popweight); do not edit by hand\n"
           "% numbers of the section on the weight on popularity (sec:weights); A = Q0 fit x 1, B = Q3, K = Q0 fit x k;\n"
           "% ty = author types and compositions, mc = mechanism (replay vs closed loop)\n"
           + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(V.items())))
    print(txt)
    if paper is not None:
        (paper / "tables" / "numbers_weights.tex").write_text(txt)
        print("wrote", paper / "tables" / "numbers_weights.tex")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default="paper/TODO-Foundation Model Race")
    a = ap.parse_args()
    paper = (paths.REPO / a.paper) if a.paper else None
    M = stats(scan())
    fig_scan(M, paper)
    table(M, paper)
    S, F, sc, P = types_data(M)
    R = mech_data()
    fig_types(M, F, sc, paper)
    tab_types(F, P, paper)
    fig_mech(M, R, paper)
    macros(M, paper, types_macros(M, F, sc, P, R))
