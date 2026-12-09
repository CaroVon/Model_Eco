"""Welfare at the estimated (c_e, rho) (2026-12-07): logsum replay by quality tier, verdict maps with the repeat-
decision estimates (scripts/v2_experience.py) and welfare curves by author type.

Replay (as v2_logsum_welfare.py, on the real plan-A PPS sets and states): decision utility V^d(c) = B + c Soc and
welfare-relevant utility V^e(c_e) = B + c_e Soc, with Soc = the social-signal index (social features and hinge terms of
the tier's kernel model) and B = everything else at the estimated weights (fit x 1). Hence for every c on the grid only
three per-choice numbers are needed: E_p[B], E_p[Soc] and the taste-shock (entropy) term
H = ln sum exp(V^d - ln pi) - E_p[V^d], and
    W(c; c_e, rho) = E_p(c)[B] + c_e E_p(c)[Soc] + rho H(p(c))          (utils per decision, Gumbel scale 1)
Tiers: Q0 = K_HINGE (no hub FE); Q3 = K_HINGE_FE (hub FE in B). In the replay Q2 = Q3 (the hub FE is not scaled by
c in either; Q2 differs only in how c_e is normalised in the repeat-decision model). --thin r keeps each non-chosen
candidate with probability r (candidate-set check; ln pi shifts by ln r for every row).
Units: utils (main); gating-equivalents (/ 0.31 utils, the utility penalty of a gated hub, P26 Wayback model);
share of the swing |W(0) - W(1)|; SD of the within-set fit index (appendix).
--part replay  -> v2x_replay[_thin]          --part figs  -> v2x_welfare, fig_exp_map.png, fig_exp_welfare.png
usage: sbatch slurm/cpu_exp.sbatch ... (this script via EXP_SCRIPT) ; python scripts/v2_experience_welfare.py --part figs
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hfpa import paths  # noqa: E402
from hfpa.v2data import cdir, load_rows, write, write_merge  # noqa: E402

SPEC = "v2_pps"
CDIR = cdir(SPEC)
T = paths.TABLES / "v2"
C_GRID = np.round(np.arange(0.0, 2.0001, 0.05), 2)
GN = ["novice individuals", "experienced individuals", "organizations"]
GATED = 0.31  # utils: |coef| of wb_gated in the P26 hub market (p26_hub_coef, variant wb)
INK, MUTED = "#191919", "#666666"
GCOL = {"all": "#191919", "novice individuals": "#257de0", "experienced individuals": "#f47230",
        "organizations": "#00b894"}


def replay_tier(R, starts, lens, tier, K, qx):
    import v2_mech as VM
    M = K["K_HINGE_FE" if tier == "Q3" else "K_HINGE"]
    feats = list(M["feats"])
    coef = dict(zip(feats, M["coef"]))
    X = R[feats].to_numpy(np.float64)
    fe_id = R.fe.to_numpy()
    fe = np.asarray(M["fe"], np.float64)[fe_id]  # K_HINGE: no hub FE (zeros), as v2_mech.part_replay_welfare
    w0 = VM.replay_weights(feats, coef, 0.0, 1.0)
    soc = X @ (VM.replay_weights(feats, coef, 1.0, 1.0) - w0)
    B = X @ w0 + fe
    fit = X @ (w0 - VM.replay_weights(feats, coef, 0.0, 0.0))
    fits = {"Q0": fit} if tier == "Q0" else {"Q3": fit + fe, "Q2": fit + qx[fe_id]}
    sd = {}
    for k, f in fits.items():
        m_ = np.add.reduceat(f, starts) / lens
        sd[k] = np.sqrt(np.add.reduceat((f - np.repeat(m_, lens)) ** 2, starts) / lens)
    return B, soc, sd


def part_replay(fracs, seeds, thin):
    from v2_explore import subsample
    import v2_mech as VM
    rows, ch = load_rows(SPEC, "planA")
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(VM.HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))
    qx = np.load(CDIR / "v2_mech" / "q_ext_hinge.npy")
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(VM.AT_GROUPS)
    out = []
    tiers = ["Q0"] if thin < 1 else ["Q0", "Q3"]
    for fr in fracs:
        for sd in seeds:
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            if thin < 1:
                rng = np.random.default_rng(500 + sd)
                keep = (R.chosen.to_numpy() == 1) | (rng.random(len(R)) < thin)
                R = R[keep].reset_index(drop=True)
                R["log_q"] = R.log_q + np.float32(np.log(thin))
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            grp = ch.author.reindex(cid[starts]).map(AT).to_numpy()
            gsel = {"all": np.ones(len(starts), bool)} | {g: grp == g for g in GN}
            lq = R.log_q.to_numpy(np.float64)
            for tier in tiers:
                B, soc, sdf = replay_tier(R, starts, lens, tier, K, qx)
                for c in C_GRID:
                    v = B + c * soc - lq
                    mx = np.maximum.reduceat(v, starts)
                    e = np.exp(v - np.repeat(mx, lens))
                    s = np.add.reduceat(e, starts)
                    p = e / np.repeat(s, lens)
                    L = mx + np.log(s)
                    EB = np.add.reduceat(p * B, starts)
                    ES = np.add.reduceat(p * soc, starts)
                    Hh = L - EB - c * ES
                    for g, m in gsel.items():
                        rec = dict(frac=fr, seed=sd, thin=thin, tier=tier, group=g, c=c, choices=int(m.sum()),
                                   E_B=float(EB[m].mean()), E_S=float(ES[m].mean()), H=float(Hh[m].mean()))
                        for k, x in sdf.items():
                            rec[f"sd_fit_{k}"] = float(x[m].mean())
                        out.append(rec)
                print(fr, sd, tier, "done", flush=True)
            del R
    D = pd.DataFrame(out)
    sfx = "" if thin >= 1 else f"_thin{thin}"
    write_merge(D, f"v2x_replay{sfx}", "Logsum replay by quality tier: E_p[B], E_p[Soc] and the taste-shock term H at each "
          "decision weight c", "W(c; c_e, rho) = E_B + c_e E_S + rho H (utils per decision). Q0 = K_HINGE, Q3 = "
          "K_HINGE_FE (= Q2 in the replay). sd_fit_* = mean within-set SD of the tier's fit index.", keys=("frac", "thin"))


# ---------------------------------------------------------------- welfare at estimates
def curve(Dg, ce, rho):
    """W(c) - W(1) in utils for a (frac, tier, group) slice averaged over seeds."""
    W = Dg.E_B.to_numpy() + ce * Dg.E_S.to_numpy() + rho * Dg.H.to_numpy()
    c = Dg.c.to_numpy()
    return c, W - W[np.argmin(np.abs(c - 1.0))]


def at_estimate(Dg, ce, rho, cov, n=4000, seed=0):
    """c*, gain(c*) and the swing W(0) - W(1) at (c_e, rho), with percentile CIs from N((c_e, rho), cov) draws."""
    c, dW = curve(Dg, ce, rho)
    k = int(np.argmax(dW))
    rng = np.random.default_rng(seed)
    dr = rng.multivariate_normal([ce, rho], cov, size=n)
    EB, ES, H = Dg.E_B.to_numpy(), Dg.E_S.to_numpy(), Dg.H.to_numpy()
    i1 = int(np.argmin(np.abs(c - 1.0)))
    Wd = EB[None, :] + dr[:, :1] * ES[None, :] + dr[:, 1:2] * H[None, :]
    Wd = Wd - Wd[:, i1:i1 + 1]
    cs = c[Wd.argmax(1)]
    gs = Wd.max(1)
    q = lambda x: np.percentile(x, [2.5, 97.5])  # noqa: E731
    return dict(c_star=float(c[k]), c_star_lo=q(cs)[0], c_star_hi=q(cs)[1], corner=bool(k in (0, len(c) - 1)),
                gain=float(dW[k]), gain_lo=q(gs)[0], gain_hi=q(gs)[1], swing_c0=float(dW[0]),
                p_cstar_below1=float((cs < 1).mean()), p_cstar_above1=float((cs > 1).mean()))


def estimates(frac):
    E = pd.concat([pd.read_csv(f) for f in sorted(T.glob("v2x_est_*_full.csv"))], ignore_index=True)
    E = E[(E.frac == frac) & (E.spec == "main")]
    g = E.groupby(["tier", "group"])
    A = g[["c_e", "rho", "decisions"]].mean()
    # covariance: mean over seeds of the per-seed delta-method covariance
    A["v_ce"] = g.c_e_se.apply(lambda s: float(np.mean(s ** 2)))
    A["v_rho"] = g.rho_se.apply(lambda s: float(np.mean(s ** 2)))
    A["c_ce_rho"] = g.cov_ce_rho.mean()
    A["seeds"] = g.size()
    return A.reset_index()


def part_figs(frac):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Ellipse
    D = pd.read_csv(T / "v2x_replay.csv")
    D = D[D.frac == frac]
    D = pd.concat([D, D[D.tier == "Q3"].assign(tier="Q2")], ignore_index=True)
    D = D.groupby(["tier", "group", "c"], as_index=False)[["E_B", "E_S", "H", "sd_fit_Q0", "sd_fit_Q3",
                                                           "sd_fit_Q2"]].mean()
    A = estimates(frac)
    rows = []
    for _, a in A.iterrows():
        Dg = D[(D.tier == a.tier) & (D.group == a.group)].sort_values("c")
        if Dg.empty:
            continue
        cov = np.array([[a.v_ce, a.c_ce_rho], [a.c_ce_rho, a.v_rho]])
        r = at_estimate(Dg, a.c_e, a.rho, cov)
        sdf = float(Dg[f"sd_fit_{a.tier}"].mean())
        rows.append(dict(frac=frac, tier=a.tier, group=a.group, decisions=a.decisions, c_e=a.c_e,
                         c_e_lo=a.c_e - 1.96 * np.sqrt(a.v_ce), c_e_hi=a.c_e + 1.96 * np.sqrt(a.v_ce), rho=a.rho,
                         rho_lo=a.rho - 1.96 * np.sqrt(a.v_rho), rho_hi=a.rho + 1.96 * np.sqrt(a.v_rho), **r,
                         gain_gated_eq=r["gain"] / GATED, gain_share_of_swing=r["gain"] / abs(r["swing_c0"])
                         if r["swing_c0"] != 0 else np.nan, gain_sdfit=r["gain"] / sdf, sd_fit=sdf))
    Wt = pd.DataFrame(rows)
    write_merge(Wt, "v2x_welfare", f"Welfare at the estimated (c_e, rho): welfare-maximising weight c* and the gain from c = 1 "
          f"({frac:.0%} author tier, mean over seeds)",
          "gain = W(c*) - W(1) in utils per decision (main); gain_gated_eq = gain / 0.31 (utility penalty of a gated hub); "
          "gain_share_of_swing = gain / |W(0) - W(1)|; gain_sdfit = gain / within-set SD of the tier's fit index "
          "(appendix). CIs: 2.5-97.5 percentiles over draws of (c_e, rho) from the delta-method normal; p_cstar_* = "
          "share of draws with c* below / above 1. c grid 0-2 step 0.05 (corner = c* at the grid end).", keys=("frac",))
    # ---- figure 1: verdict maps with the estimates
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK})
    CMAP = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f18a59", "#c2291f"])
    CE, RHO = np.round(np.arange(0, 1.5001, 0.05), 2), np.round(np.arange(0, 1.2001, 0.05), 2)
    tiers = ["Q0", "Q2", "Q3"]
    act = {}
    if (T / "v2x_repr_hetero.csv").exists():
        Hh = pd.read_csv(T / "v2x_repr_hetero.csv")
        Hh = Hh[(Hh.frac == frac) & Hh.cell.str.startswith("activity")]
        for tier, d in Hh.groupby("tier"):
            g = d.groupby("cell")
            act[tier] = pd.DataFrame({"c_e": g.c_e.mean(), "rho": g.rho.mean(),
                                      "c_e_se": g.c_e_se.apply(lambda s: float(np.sqrt(np.mean(s ** 2)))),
                                      "rho_se": g.rho_se.apply(lambda s: float(np.sqrt(np.mean(s ** 2))))}).reset_index()
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.6), constrained_layout=True, sharey=True)
    for ax, tier in zip(axs, tiers):
        Dg = D[(D.tier == tier) & (D.group == "all")].sort_values("c")
        Mx = np.array([[curve(Dg, ce, rho)[0][np.argmax(curve(Dg, ce, rho)[1])] for ce in CE] for rho in RHO])
        im = ax.imshow(Mx, origin="lower", aspect="auto", cmap=CMAP, norm=TwoSlopeNorm(1.0, 0.0, 2.0),
                       extent=[CE[0] - 0.025, CE[-1] + 0.025, RHO[0] - 0.025, RHO[-1] + 0.025])
        cs = ax.contour(CE, RHO, Mx, levels=[0.95, 1.05], colors=INK, linewidths=0.7)
        ax.clabel(cs, fmt={0.95: "0.95", 1.05: "1.05"}, fontsize=5.5)
        for _, a in Wt[Wt.tier == tier].iterrows():
            col = GCOL[a.group]
            r_ = A[(A.tier == tier) & (A.group == a.group)].iloc[0]
            cov = np.array([[r_.v_ce, r_.c_ce_rho], [r_.c_ce_rho, r_.v_rho]])
            ev, evec = np.linalg.eigh(cov)
            ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
            k2 = 5.991  # chi2(2) 95%
            ax.add_patch(Ellipse((a.c_e, a.rho), 2 * np.sqrt(k2 * max(ev[1], 0)), 2 * np.sqrt(k2 * max(ev[0], 0)),
                                 angle=ang, fill=False, ec=col, lw=1.0))
            ax.plot(a.c_e, a.rho, "o", ms=3.5, color=col, mec="white", mew=0.5)
        # 2026-12-08: estimates by author activity (v2x_repr_hetero; the pooled estimate over-weights very active authors)
        for _, h in act.get(tier, pd.DataFrame()).iterrows():
            ax.errorbar(h.c_e, h.rho, xerr=1.96 * h.c_e_se, yerr=1.96 * h.rho_se, fmt="s", ms=3, color="#7a4fbf",
                        mec="white", mew=0.4, lw=0.6)
            ax.annotate(h.cell.replace("activity ", ""), (h.c_e, h.rho), xytext=(3, 2), textcoords="offset points",
                        fontsize=5, color="#7a4fbf")
        ax.set_xlim(CE[0] - 0.025, CE[-1] + 0.025)
        ax.set_ylim(RHO[0] - 0.025, RHO[-1] + 0.025)
        ax.set_title(f"{tier}: " + {"Q0": "no hub FE", "Q2": "hub FE, externally explained part = quality",
                                    "Q3": "hub FE = quality"}[tier], loc="left", fontsize=7)
        ax.set_xlabel("welfare-relevant weight on social signals, c_e")
    axs[0].set_ylabel("experienced share of the logit taste shock, rho")
    hs = [plt.Line2D([], [], marker="o", ls="", color=GCOL[g], label=g) for g in GCOL]
    if act:
        hs.append(plt.Line2D([], [], marker="s", ls="", color="#7a4fbf", label="by activity (decisions per author)"))
    axs[0].legend(handles=hs, loc="upper left", fontsize=5.5, frameon=False)
    cb = fig.colorbar(im, ax=axs, shrink=0.9)
    cb.set_label("welfare-maximising decision weight c* (estimated weight = 1)")
    fig.suptitle(f"Estimated (c_e, rho) with 95% confidence ellipses on the verdict map ({frac:.0%} authors, mean over "
                 "seeds): blue = less popularity is better, red = more", x=0.01, ha="left", fontsize=7.5)
    out = paths.FIGURES / "v2" / "fig_exp_map.png"
    fig.savefig(out, dpi=220)
    print("saved", out)
    # ---- figure 2: welfare curves by author type and tier
    fig, axs = plt.subplots(1, 4, figsize=(10.2, 2.9), constrained_layout=True, sharey=False)
    TCOL = {"Q0": "#257de0", "Q2": "#f2a600", "Q3": "#ee7fac"}
    for ax, g in zip(axs, ["all"] + GN):
        for tier in tiers:
            r_ = A[(A.tier == tier) & (A.group == g)]
            Dg = D[(D.tier == tier) & (D.group == g)].sort_values("c")
            if r_.empty or Dg.empty:
                continue
            r_ = r_.iloc[0]
            c, dW = curve(Dg, r_.c_e, r_.rho)
            rng = np.random.default_rng(1)
            cov = np.array([[r_.v_ce, r_.c_ce_rho], [r_.c_ce_rho, r_.v_rho]])
            dr = rng.multivariate_normal([r_.c_e, r_.rho], cov, size=1000)
            band = np.array([curve(Dg, x, y)[1] for x, y in dr])
            lo, hi = np.percentile(band, [2.5, 97.5], axis=0)
            ax.fill_between(c, lo, hi, color=TCOL[tier], alpha=0.15, lw=0)
            ax.plot(c, dW, color=TCOL[tier], lw=1.2, label=tier)
            k = int(np.argmax(dW))
            ax.plot(c[k], dW[k], "o", ms=3, color=TCOL[tier])
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.axvline(1, color=MUTED, lw=0.5, ls=":")
        ax.set_title(g, loc="left", fontsize=7)
        ax.set_xlabel("decision weight on social signals, c")
    axs[0].set_ylabel("welfare change vs c = 1 (utils per decision)")
    axs[0].legend(fontsize=6, frameon=False)
    fig.suptitle("Welfare curves at the estimated (c_e, rho) of each author type, by quality tier (band: 95% from the "
                 "(c_e, rho) uncertainty; dot = c*)", x=0.01, ha="left", fontsize=7.5)
    out = paths.FIGURES / "v2" / "fig_exp_welfare.png"
    fig.savefig(out, dpi=220)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["replay", "figs"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--thin", type=float, default=1.0)
    ap.add_argument("--frac", type=float, default=0.5)
    a = ap.parse_args()
    if a.part == "replay":
        part_replay(a.fracs, a.seeds, a.thin)
    else:
        part_figs(a.frac)
