"""Summary tables of the 2026-12-04 revision of the story (results_story CLAIMS R1, R2), from existing tables only.

R1  v2r_world3_tiers: world 3 reported with quality from the lower to the upper bound (Q0 bench_z, Q2 externally
    explained hub FE, Q3 all hub FE); world 2 stays the estimated model without hub FE (its FE version is an
    appendix row). Closed loop, full horizon, mean and SD over seeds (v2m_worlds, v2m_popweight).
R2  v2r_match_tiers: five match indices of the chosen parents for worlds 1 / 2 / 3 (Q0, Q3) / 3x and the appendix
    row world 2 + FE (v2m_match_robust_f{10,25,50}); the claim uses only what all five indices share.
Q2 rows come from v2r_q2_closed (until = full, logs/risk/q2c.py); marked pending until those runs exist.
Usage: python scripts/v2_tiers_tables.py
"""
import numpy as np
import pandas as pd

from hfpa import paths
from hfpa.v2data import write

T = paths.TABLES / "v2"
MEAS = ["top10", "eff_parents", "gini", "share_young90", "d_stay_real_pp"]


def world3_tiers():
    W = pd.read_csv(T / "v2m_worlds.csv")
    W = W[W.until == "full"]
    P = pd.read_csv(T / "v2m_popweight.csv")
    P = P[P.until == "full"]
    q2f = T / "v2r_q2_closed.csv"
    Q2 = pd.read_csv(q2f) if q2f.exists() else pd.DataFrame(columns=["network", "until"])
    Q2 = Q2[Q2.until == "full"]
    q2 = lambda n: Q2[Q2.network == n] if len(Q2[Q2.network == n]) else None
    src = [  # (row, role, quality tier, frame)
        ("world 1: popularity only", "main", "none", W[W.network == "W_POP"]),
        ("world 2: estimated model (PF_BASE)", "main", "Q0 bench_z", W[W.network == "PF_BASE"]),
        ("world 3: fit only (W_FIT)", "main", "Q0 bench_z", W[W.network == "W_FIT"]),
        ("world 3, c = 0 scan point (self / habit kept)", "main", "Q0 bench_z", P[(P.fit_scale == "F1") & (P.c == 0.0)]),
        ("world 3 + externally explained hub FE (PWQ2_0.00)", "main", "Q2 external", q2("PWQ2_0.00")),
        ("world 3 + all hub FE (PWQ_0.00)", "main", "Q3 hub FE", P[(P.fit_scale == "Q") & (P.c == 0.0)]),
        ("world 3x: fit x 7.18 (W_FITX)", "main", "Q0 bench_z", W[W.network == "W_FITX"]),
        ("world 2 + externally explained hub FE (PWQ2_1.00)", "appendix", "Q2 external", q2("PWQ2_1.00")),
        ("world 2 + all hub FE (PWQ_1.00)", "appendix", "Q3 hub FE", P[(P.fit_scale == "Q") & (P.c == 1.0)]),
        ("real network", "reference", "-", W[W.network == "REAL"]),
    ]
    rows = []
    for name, role, tier, d in src:
        r = dict(world=name, role=role, quality=tier)
        if d is None or not len(d):
            r["status"] = "pending (closed loop running)"
        else:
            r["seeds"] = len(d)
            for m in MEAS:
                v = d[m].dropna()
                r[m] = v.mean() if len(v) else np.nan
                r[f"{m}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
        rows.append(r)
    D = pd.DataFrame(rows)
    write(D, "v2r_world3_tiers", "R1: world 3 with quality tiers (lower to upper bound); world 2 = estimated model",
          "Closed loop, full horizon, mean and SD over seeds. Q0 = bench_z (the paper's model), Q2 = part of the K_HINGE_FE "
          "hub FE explained by the Open LLM Leaderboard v2 average, Q3 = all 500 hub FE counted as quality. The Q2 / Q3 "
          "worlds are the c = 0 point of the popularity-weight scan (self-supply and habit kept); the Q0 scan point next "
          "to W_FIT shows that this construction difference is small. World 2 + FE is an appendix row: it overshoots the "
          "real head (top-10 share, effective parents). d_stay_real_pp = parent real stay rate vs world 2.")
    return D


IDX = [("M4a", "M4-a availability-conditioned"), ("M4b", "M4-b lineage-imputed"), ("M0", "M0 current"),
       ("M3_m0", "M3 within-market percentile"), ("M2_eq", "M2 equal-weight components")]
WORLDS = [("1 popularity only", "world 1"), ("2 all features", "world 2"), ("3 fit only", "world 3 (Q0)"),
          ("3Q2 fit + external hub FE (c = 0, self / habit kept)", "world 3 (Q2)"),
          ("3Q fit + hub FE (c = 0, self / habit kept)", "world 3 (Q3)"), ("3x fit x k", "world 3x"),
          ("2Q2 all features + external hub FE", "world 2 + Q2 (appendix)"),
          ("2Q all features + hub FE", "world 2 + FE (appendix)")]


def match_tiers():
    R = {f: pd.read_csv(T / f"v2m_match_robust_f{f}.csv").set_index("world") for f in (10, 25, 50)}
    rows = []
    have = [(w, wl) for w, wl in WORLDS if all(w in R[f].index for f in R)]  # Q2 rows only once computed
    for m, lab in IDX:
        r = dict(index=lab)
        for w, wl in have:
            r[wl] = R[50].loc[w, m]
        r["world 2 seed SD"] = R[50].loc["2 all features", f"{m}_std"] if f"{m}_std" in R[50] else np.nan
        tiers = [("Q0", "3 fit only"), ("Q2", "3Q2 fit + external hub FE (c = 0, self / habit kept)"),
                 ("Q3", "3Q fit + hub FE (c = 0, self / habit kept)")]
        for tier, w3 in [(t, w) for t, w in tiers if w in dict(have)]:
            d = {f: R[f].loc[w3, m] - R[f].loc["2 all features", m] for f in R}
            r[f"w3-w2 {tier}"] = d[50]
            r[f"w3 above w2 beyond 2 SD {tier}"] = bool(d[50] > 2 * r["world 2 seed SD"])
            r[f"same sign 10/25/50 {tier}"] = bool(len({np.sign(v) for v in d.values()}) == 1)
        r["world 1 lowest"] = bool(all(R[50].loc["1 popularity only", m] < R[50].loc[w, m] for w, _ in have[1:]))
        r["world 3x highest"] = bool(all(R[50].loc["3x fit x k", m] > R[50].loc[w, m] for w, _ in have if w != "3x fit x k"))
        rows.append(r)
    D = pd.DataFrame(rows)
    write(D, "v2r_match_tiers", "R2: five match indices of the chosen parents, worlds x quality tier",
          "Author subsample 50% (2 seeds; signs checked at 10 / 25 / 50%). Claim = what all five indices share: world 1 "
          "lowest, world 3 never above world 2 beyond 2 seed SD of world 2 (Q0, Q2, Q3), world 3x highest. Index "
          "definitions in v2m_match_robust; world 3 (Q3) keeps self-supply and habit (c = 0 scan point).")
    return D



def q2_figure(until="2024-09"):
    """fig_q2_tiers: worlds x quality tier at a horizon (v2r_q2_closed; 2 seeds truncated, 5 at full): top-10 share, effective
    parents, Gini, match index of the chosen parents; Q0 / Q2 / Q3 for world 3 and (appendix) world 2."""
    import sys
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(paths.REPO / "scripts"))
    from paper_figures_kernel import C, MUTED, W as FW
    d = pd.read_csv(T / "v2r_q2_closed.csv")
    d = d[d.until == until]
    rows = [("W_POP", "1 popularity", C[1]), ("PF_BASE", "2 Q0", C[0]), ("PWQ2_1.00", "2 Q2 (app.)", C[0]),
            ("PWQ_1.00", "2 Q3 (app.)", C[0]), ("W_FIT", "3 Q0", C[2]), ("PWQ2_0.00", "3 Q2", C[2]),
            ("PWQ_0.00", "3 Q3", C[2]), ("REAL", "real", "#8a8984")]
    meas = [("top10", "Top-10 share", False), ("eff_parents", "Effective parents (log)", True),
            ("gini", "Gini", False), ("chosen_imatch", "Match index M0", False)]
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 4, figsize=(FW * 1.45, 2.4), sharey=True)
    for a, (m, t, lg) in zip(ax, meas):
        for i, (n, lab, col) in enumerate(rows):
            v = d[d.network == n][m].dropna()
            if not len(v):
                continue
            alpha = 0.45 if "app." in lab else 0.9
            a.barh(i, v.mean(), color=col, alpha=alpha, height=0.65)
            if len(v) > 1:
                a.errorbar(v.mean(), i, xerr=v.std(ddof=1), fmt="none", ecolor="#1f1f1d", lw=0.6, capsize=1.5)
        if lg:
            a.set_xscale("log")
        a.set_title(t, fontsize=7, loc="left")
        a.grid(axis="x", color="#e6e6e6", lw=0.5)
        a.set_axisbelow(True)
    ax[0].set_yticks(range(len(rows)))
    ax[0].set_yticklabels([r[1] for r in rows])
    ax[0].invert_yaxis()
    ns = d[d.network != "REAL"].groupby("network").seed.nunique().min()
    hz = "the full horizon" if until == "full" else until
    fig.suptitle(f"Quality tiers in the closed loop, grown to {hz} ({ns}+ seeds; whisker = SD; app. = appendix rows)",
                 fontsize=7.5, x=0.01, ha="left")
    fig.tight_layout(w_pad=0.6)
    out = paths.FIGURES / "v2"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_q2_tiers_{until}.{ext}", dpi=220)
    print("wrote", out / f"fig_q2_tiers_{until}.png")



if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(world3_tiers().round(3).to_string())
    print(match_tiers().round(3).to_string())
    if (T / "v2r_q2_closed.csv").exists():
        for u in ("2024-03", "2024-09", "full"):
            q2_figure(u)
