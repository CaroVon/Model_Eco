"""Main-text figure, table and numbers of the section on the weight on popularity (2026-12-19), from saved tables only.

No estimation or simulation: reads results/tables/v2 and writes
  fig_weights_scan     market measures of the closed loop against the popularity weight c (Definition def:popweight):
                       one line per fit scale at quality Q0 (blue ramp) and the Q3 scan (hub FE kept as quality, orange
                       dashed); band = range over seeds; today = c = 1
  tab_weights_scan     the same measures at c = 0, 0.5, 0.75, 1, 1.25, 1.5, fit x 1, Q0 and Q3 (mean, seed SD)
  numbers_weights.tex  \\newcommand macros for every number quoted in the section (prefix sk), with the claims asserted
Source: v2m_popweight (closed loop, 5 seeds, full horizon; networks PW_<fit>_<c> at Q0 and PWQ_<c> at Q3), checked
against the closed-loop reruns of 2026-12-15 (v2x_eco_closed, same networks and seeds). A Q2 scan exists only at
c = 0 and 1 (v2r_q2_closed), so the section shows Q0 and Q3. The match index is not used to rank weights (paper
app:welfare); the only claim made about it here is checked on the simple index M0 (chosen_imatch).
Usage: python scripts/paper_weights_section.py [--paper "paper/TODO-Foundation Model Race"]
"""
import argparse
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hfpa import paths  # noqa: E402
from hfpa.v2data import write  # noqa: E402

T = paths.TABLES / "v2"
FIG = paths.FIGURES / "v2"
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
                                          imatch=("chosen_imatch", "mean"))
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
    write(pd.DataFrame(rows), "tab_weights_scan", "Popularity-weight scan in the closed loop, fit x 1, Q0 and Q3",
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


def macros(M, paper):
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
    # no collision with the other generated macro files
    old = set()
    if paper is not None:
        for f in ("numbers.tex", "numbers_worlds.tex"):
            p = paper / "tables" / f
            if p.exists():
                old |= set(re.findall(r"\\newcommand\{\\(\w+)\}", p.read_text()))
    assert not (old & set(V)), old & set(V)
    txt = ("% generated by scripts/paper_weights_section.py from results/tables/v2 (v2m_popweight); do not edit by hand\n"
           "% numbers of the section on the weight on popularity (sec:weights); A = Q0 fit x 1, B = Q3, K = Q0 fit x k\n"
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
    macros(M, paper)
