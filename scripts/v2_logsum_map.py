"""Verdict map of the logsum welfare (saved outputs of v2_logsum_welfare.py, no new estimation; 2026-12-06).

W(c; c_e, rho) = E_p(c)[V^e(c_e)] + rho * H(p(c)), the generalised Train (2015) welfare in which only a share rho of
the logit taste shock is experienced utility (rho = 1: random utility, the full logsum; rho = 0: optimisation error /
pure characteristics). V^e = c_e S + F + R is linear in c_e, so E_p[V^e] for any c_e follows from the two saved
anchors c_e = 0 ("pure information") and c_e = 1 ("standard logsum"), both with f_e = 1.
For each (c_e, rho): c* = welfare-maximising decision weight on the 0.05 grid (0-1.5), and the welfare change from
the estimated weight c = 1 to c*, in units of the within-set SD of the fit index.
-> results/tables/v2/v2w_logsum_map(.csv/.md), results/figures/v2/fig_logsum_map.png
usage: python scripts/v2_logsum_map.py [--frac 0.5]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from hfpa import paths  # noqa: E402
from hfpa.v2data import write  # noqa: E402

T = paths.TABLES / "v2"
CE = np.round(np.arange(0, 1.2001, 0.05), 2)
RHO = np.round(np.arange(0, 1.0001, 0.05), 2)
INK, MUTED = "#191919", "#666666"
# diverging pair of the dataviz reference palette: blue <-> red, neutral gray midpoint at c* = 1
CMAP = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f18a59", "#c2291f"])
MARK = [("retention-implied", 0.28), ("organizations", 0.70), ("experienced", 0.94)]


def verdict(D, frac):
    D = D[D.frac == frac]
    g = lambda an: D[D.anchor == an].groupby("c")[["E_Ve", "entropy", "sd_fit"]].mean()  # noqa: E731
    A0, A1 = g("pure information"), g("network benefit (standard logsum)")
    assert np.allclose(A0.entropy, A1.entropy)
    sd = float(A0.sd_fit.mean())
    c = A0.index.to_numpy()
    rows = []
    for ce in CE:
        Ee = A0.E_Ve.to_numpy() + ce * (A1.E_Ve.to_numpy() - A0.E_Ve.to_numpy())
        for rho in RHO:
            W = (Ee + rho * A0.entropy.to_numpy()) / sd
            i1 = int(np.argmin(np.abs(c - 1.0)))
            k = int(np.argmax(W))
            rows.append(dict(frac=frac, c_e=ce, rho=rho, c_star=float(c[k]), gain_vs_c1=float(W[k] - W[i1]),
                             corner=bool(k in (0, len(c) - 1)), d_W_c09=float(W[np.argmin(np.abs(c - 0.9))] - W[i1]),
                             d_W_c0=float(W[0] - W[i1])))
    return pd.DataFrame(rows)


def figure(M, out):
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK})
    P = M.pivot(index="rho", columns="c_e", values="c_star")
    fig, ax = plt.subplots(figsize=(5.6, 3.9), constrained_layout=True)
    im = ax.imshow(P.to_numpy(), origin="lower", aspect="auto", cmap=CMAP, norm=TwoSlopeNorm(1.0, 0.0, 1.5),
                   extent=[CE[0] - 0.025, CE[-1] + 0.025, RHO[0] - 0.025, RHO[-1] + 0.025])
    cs = ax.contour(P.columns, P.index, P.to_numpy(), levels=[0.95, 1.05], colors=INK, linewidths=0.8)
    ax.clabel(cs, fmt={0.95: "c* = 0.95", 1.05: "c* = 1.05"}, fontsize=5.5)
    for lab, x in MARK:
        ax.axvline(x, color=MUTED, lw=0.6, ls=":")
        ax.text(x + 0.01, 1.005, lab, fontsize=5.5, color=MUTED, rotation=90, va="top")
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    cb.set_label("welfare-maximising decision weight c* (estimated weight = 1)")
    ax.set_xlabel("welfare-relevant weight on social signals, c_e")
    ax.set_ylabel("experienced share of the logit taste shock, rho")
    ax.set_title("Where the welfare verdict flips: blue = less popularity is better,\nred = more is better "
                 "(replay, 50% authors, fit x 1)", loc="left", fontsize=7.5)
    fig.savefig(out, dpi=220)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.5)
    a = ap.parse_args()
    D = pd.read_csv(T / "v2w_logsum.csv")
    M = pd.concat([verdict(D, f) for f in sorted(D.frac.unique())], ignore_index=True)
    write(M, "v2w_logsum_map", "Verdict map: welfare-maximising decision weight c* by welfare-relevant weight c_e and "
          "experienced share rho of the logit taste shock", "W = E_p[V^e] + rho H(p), saved replay outputs "
          "(v2w_logsum), f = f_e = 1; c on the 0.05 grid 0-1.5 (corner = c* at the grid end); gain_vs_c1, d_W_c09, "
          "d_W_c0 = welfare at c*, 0.9, 0 minus welfare at c = 1, SD of the fit index.")
    figure(M[M.frac == a.frac], paths.FIGURES / "v2" / "fig_logsum_map.png")
    S = M[(M.frac == a.frac) & M.c_e.isin([0.0, 0.3, 0.7, 0.95, 1.0]) & M.rho.isin([0.0, 0.25, 0.5, 0.75, 1.0])]
    print(S.pivot(index="rho", columns="c_e", values="c_star").to_string())
    print(M.groupby(["frac"]).apply(lambda x: x.pivot(index="rho", columns="c_e", values="c_star")
                                    .loc[[0.0, 0.5, 1.0], [0.0, 0.3, 0.7, 1.0]]).to_string())
