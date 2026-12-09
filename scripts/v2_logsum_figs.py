"""Tables and figure of the logsum welfare tiers (scripts/v2_logsum_welfare.py output v2w_logsum[_bytype]).
-> results/tables/v2/v2w_logsum_summary(.csv/.md), v2w_logsum_tiers.md, results/figures/v2/fig_logsum_welfare.png
usage: python scripts/v2_logsum_figs.py [--full]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hfpa import paths  # noqa: E402
from hfpa.v2data import write  # noqa: E402

T = paths.TABLES / "v2"
FIG = paths.FIGURES / "v2" if hasattr(paths, "FIGURES") else paths.TABLES.parent / "figures" / "v2"
MAIN = [("pure information", "pure information, c_e = 0"), ("retention-implied, all", "retention-implied, c_e = 0.28"),
        ("organizations (c only)", "organizations, c_e = 0.70"), ("experienced (c only)", "experienced, c_e = 0.94"),
        ("network benefit (standard logsum)", "standard logsum, c_e = 1")]
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # dataviz reference palette, slots 1-5, fixed order
INK, MUTED = "#191919", "#666666"
SHOW_C = [0.0, 0.5, 0.7, 0.9, 1.25, 1.5]


def summary(D):
    rows = []
    for (fr, an), G in D.groupby(["frac", "anchor"]):
        M = G.groupby("c")[["d_W_sdfit", "d_E_Ve", "d_entropy", "sd_fit", "eff_replay"]].mean()
        sdv = G.groupby("c").d_W_sdfit.std()
        r = dict(frac=fr, anchor=an, c_e=G.c_e.iat[0], f_e=G.f_e.iat[0], c_best=float(M.d_W_sdfit.idxmax()),
                 seeds=G.seed.nunique())
        for c in SHOW_C:
            r[f"dW_c{c:g}"] = float(M.d_W_sdfit.get(c, np.nan))
        r["seed_sd_max"] = float(sdv.max()) if G.seed.nunique() > 1 else np.nan
        # share of the welfare change from 1 -> c_best that is the entropy term (taste shocks), in utils
        cb = r["c_best"]
        dW = M.d_E_Ve.get(cb, 0) + M.d_entropy.get(cb, 0)
        r["entropy_share_at_best"] = float(M.d_entropy.get(cb, np.nan) / dW) if abs(dW) > 1e-12 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def figure(D, out):
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    top = D.frac.max()
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3), constrained_layout=True)
    # (a) welfare vs c, one line per anchor, band = range over all tiers and seeds
    for (an, lab), col in zip(MAIN, COL):
        G = D[D.anchor == an]
        M = G[G.frac == top].groupby("c").d_W_sdfit.mean()
        rng = G.groupby("c").d_W_sdfit.agg(["min", "max"])
        ax[0].fill_between(rng.index, rng["min"], rng["max"], color=col, alpha=0.18, lw=0)
        ax[0].plot(M.index, M.values, color=col, lw=2, label=lab)
        cb = M.idxmax()
        ax[0].scatter([cb], [M[cb]], s=28, color=col, edgecolor="white", linewidth=1.5, zorder=4)
    ax[0].axvline(1, color=MUTED, lw=0.7, ls=":")
    ax[0].axhline(0, color=MUTED, lw=0.5)
    ax[0].text(1.01, ax[0].get_ylim()[0], "estimated\nweight", color=MUTED, fontsize=6, va="bottom")
    ax[0].set_xlabel("decision weight on social signals, c (fit x 1)")
    ax[0].set_ylabel("welfare vs c = 1 (within-set SD of fit index)")
    ax[0].set_title("(a) Logsum welfare by welfare-relevant weight c_e", loc="left", fontsize=7.5)
    ax[0].legend(frameon=False, fontsize=6, loc="lower center")
    # (b) decomposition for the organizations anchor
    G = D[(D.anchor == "organizations (c only)") & (D.frac == top)].groupby("c").mean(numeric_only=True)
    sdf = G.sd_fit.mean()
    for y, lab, col, ls in (("d_W", "total welfare", INK, "-"), ("d_E_Ve", "value of chosen attributes E_p[V^e]",
                                                                  COL[0], "-"), ("d_entropy", "taste-shock (entropy) term",
                                                                                 COL[1], "--")):
        ax[1].plot(G.index, G[y] / sdf, color=col, lw=2, ls=ls, label=lab)
    ax[1].axvline(1, color=MUTED, lw=0.7, ls=":")
    ax[1].axhline(0, color=MUTED, lw=0.5)
    ax[1].set_xlabel("decision weight c")
    ax[1].set_ylabel("change vs c = 1 (SD of fit index)")
    ax[1].set_title("(b) Decomposition, organizations anchor (c_e = 0.70)", loc="left", fontsize=7.5)
    ax[1].legend(frameon=False, fontsize=6)
    # (c) frontier: replay diversity vs welfare
    for (an, lab), col in zip(MAIN, COL):
        G = D[(D.anchor == an) & (D.frac == top)].groupby("c").mean(numeric_only=True)
        ax[2].plot(G.eff_replay, G.d_W_sdfit, color=col, lw=2)
        ax[2].scatter([G.eff_replay[1.0]], [G.d_W_sdfit[1.0]], s=24, color=INK, zorder=4)
        ax[2].annotate(lab.split(",")[1].strip(), (G.eff_replay.iloc[0], G.d_W_sdfit.iloc[0]), fontsize=5.5,
                       color=INK, xytext=(3, 0), textcoords="offset points")
    ax[2].set_xscale("log")
    ax[2].axhline(0, color=MUTED, lw=0.5)
    ax[2].set_xlabel("effective parents of the replay choice probability (log)")
    ax[2].set_ylabel("welfare vs c = 1 (SD of fit index)")
    ax[2].set_title("(c) Frontier; black dot = estimated weight c = 1", loc="left", fontsize=7.5)
    fig.savefig(out, dpi=220)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    sfx = "_full" if a.full else ""
    D = pd.read_csv(T / f"v2w_logsum{sfx}.csv")
    S = summary(D)
    write(S, f"v2w_logsum_summary{sfx}", "Logsum welfare: welfare-maximising c and welfare at selected c, by tier and "
          "anchor", "dW_c* = welfare vs c = 1 in units of the within-set SD of the pooled fit index, mean over seeds; "
          "c_best on the 0.05 grid (= c_e by construction when f_e = 1); seed_sd_max = largest SD over seeds; "
          "entropy_share_at_best = share of the 1 -> c_best gain that is the taste-shock term.")
    B = pd.read_csv(T / f"v2w_logsum_bytype{sfx}.csv")
    B = B[B.anchor.isin([m[0] for m in MAIN])]
    sdf = D.groupby("frac").sd_fit.mean()
    B["d_W_sdfit"] = B.d_W / B.frac.map(sdf)
    BT = B[B.c.isin([0.0, 0.7, 1.5])].groupby(["frac", "anchor", "group", "c"]).d_W_sdfit.mean().unstack("c").reset_index()
    write(BT, f"v2w_logsum_bytype_summary{sfx}", "Logsum welfare by author type of the chooser (vs c = 1, SD of fit index)",
          "Pooled preferences; columns = decision weight c.")
    FIG.mkdir(parents=True, exist_ok=True)
    figure(D, FIG / f"fig_logsum_welfare{sfx}.png")
