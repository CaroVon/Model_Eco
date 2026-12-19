"""Story figures for the three-part narrative (2026-12-11).

World 3 is always "fit + quality", with quality at one of three values: Q0 = benchmark score only (lower bound, no hub
FE), Q2 = + the externally explained part of the hub FE (Open LLM Leaderboard v2), Q3 = + all hub FE (upper bound).
Developer welfare = logsum W = E_p[V^e] + rho H at the all-authors (c_e, rho) of the tier (v2_experience_worlds); Q2
values the unexplained FE at 0 (all-authors surviving share 0.07, so Q2 ~ Q2s here).
--part time   replay by decision quarter (25% first): world 2 (c = 1), world 1, world 3 (closed-loop definition, Q0 /
              Q2 / Q3 quality), the replay's c = 0, and the tilt (popularity's relative weight lowered to the best r at
              today's dispersion, from the two-lever replay) -> v2x_story_time
--part figs   fig_story_welfare_<frac>: (a) the worlds by quarter, (b) popularity's relative weight at today's
              dispersion (full two-lever replay); fig_story_frontier: developer welfare (replay) against ecosystem
              diversity (closed loop) -> v2x_story_time_summary_<frac>, v2x_story_tilt, v2x_story_frontier
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_experience as VX  # noqa: E402
import v2_experience_worlds as VW  # noqa: E402
from hfpa import paths  # noqa: E402
from hfpa.v2data import load_rows, write, write_merge  # noqa: E402

T = paths.TABLES / "v2"
FIG = paths.FIGURES / "v2"
GATED = 0.31  # utils: deterrent of a gated model (P26 hub market), unit for plain-language statements
INK, MUTED = "#191919", "#666666"
QLAB = {"Q0": "quality Q0: benchmark only (lower bound)", "Q2": "quality Q2: + externally explained hub FE",
        "Q3": "quality Q3: + all hub FE (upper bound)"}
FAM = {"Q0": "Q0", "Q2": "FE", "Q3": "FE"}
W3 = {"Q0": "W3", "Q2": "W3_Q2", "Q3": "W3_Q3"}


def tag(frac):
    return f"{frac:g}"


def tilt_curve(tier, group, ce, rho, frac=1.0):
    """Two-lever replay (v2x_rob_twolever): W(r) - W(today) at today's dispersion H0 (f adjusted for every r), and the
    f that keeps H0 -> (rs, gain, f_r). rho H0 is constant, so the gain depends on c_e only."""
    D = pd.read_csv(T / "v2x_rob_twolever.csv")
    D = D[(D.frac == frac) & (D.tier == tier) & (D.group == group)]
    D = D.groupby(["f", "r"], as_index=False)[["E_B", "E_S", "H"]].mean()
    P = {k: D.pivot(index="f", columns="r", values=k) for k in ("E_B", "E_S", "H")}
    fs, rs = P["H"].index.to_numpy(), P["H"].columns.to_numpy()
    i1, j1 = int(np.argmin(np.abs(fs - 1))), int(np.argmin(np.abs(rs - 1)))
    Hm = P["H"].to_numpy()
    H0 = Hm[i1, j1]
    W0 = P["E_B"].to_numpy()[i1, j1] + ce * P["E_S"].to_numpy()[i1, j1] + rho * H0
    gain, f_r = np.full(len(rs), np.nan), np.full(len(rs), np.nan)
    for j in range(len(rs)):
        h = Hm[:, j]
        if not (h.min() <= H0 <= h.max()):
            continue
        lf = np.interp(H0, h[::-1], np.log(fs)[::-1])
        f_r[j] = np.exp(lf)
        eb = np.interp(lf, np.log(fs), P["E_B"].to_numpy()[:, j])
        es = np.interp(lf, np.log(fs), P["E_S"].to_numpy()[:, j])
        gain[j] = eb + ce * es + rho * H0 - W0
    return rs, gain, f_r


# ---------------------------------------------------------------- replay by quarter
def part_time(fracs, seeds):
    import v2_mech as VM
    from v2_explore import subsample
    A = VW.estimates(1.0)
    tp = {}
    for t in ("Q0", "Q3"):
        rs, g, fr_ = tilt_curve(t, "all", A[(t, "all")]["c_e"], A[(t, "all")]["rho"])
        k = int(np.nanargmax(g))
        tp[t] = (float(fr_[k]), float(rs[k]))
        VX.log(f"tilt {t}: r* = {rs[k]:.2f}, f = {fr_[k]:.3f}, gain {g[k]:.3f} (full, all)")
    rows, ch = load_rows(VX.SPEC, "planA")
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(VM.HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(VX.CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))
    qx_all = np.load(VX.CDIR / "v2_mech" / "q_ext_hinge.npy")
    fe_all = np.asarray(K["K_HINGE_FE"]["fe"], np.float64)
    for fr in fracs:
        out = []
        for sd in seeds:
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            per = pd.to_datetime(ch.t.reindex(cid[starts]).to_numpy(), unit="s").to_period("Q").astype(str).to_numpy()
            gsel = {"all": np.ones(len(starts), bool)} | {f"period {p}": per == p for p in np.unique(per)}
            lq = R.log_q.to_numpy(np.float64)
            fid = R.fe.to_numpy()
            qx = qx_all[fid]
            for fam in ("Q0", "FE"):
                M = K["K_HINGE" if fam == "Q0" else "K_HINGE_FE"]
                B0, soc, d1, d3 = VW.kernel_arrays(R, M, fam != "Q0")
                phi = np.zeros(len(R)) if fam == "Q0" else fe_all[fid]
                parts = {"E_B0": B0, "E_soc": soc, "E_phi": phi, "E_qx": qx}
                f_, r_ = tp["Q0" if fam == "Q0" else "Q3"]
                scen = [("c=1.00", B0 + phi + soc), ("c=0.00", B0 + phi), ("W1", d1),
                        ("tilt", f_ * (B0 + phi + r_ * soc))]
                scen += [("W3", d3)] if fam == "Q0" else [("W3_Q3", d3 + phi), ("W3_Q2", d3 + qx)]
                for name, vd in scen:
                    st = VW.stats(vd, starts, lens, lq, parts)
                    for g, m in gsel.items():
                        if m.sum():
                            out.append(dict(frac=fr, seed=sd, family=fam, scenario=name, group=g, choices=int(m.sum()),
                                            tilt_f=f_, tilt_r=r_, **{k: float(x[m].mean()) for k, x in st.items()}))
                VX.log(f"time {fr} {sd} {fam} done")
            del R
        write_merge(pd.DataFrame(out), "v2x_story_time", "Logsum replay by decision quarter: world 2, world 1, world 3 "
                    "(fit + quality), the replay's c = 0 and the tilt", "Per quarter of the decision: E_p[B0], E_p[Soc], "
                    "E_p[phi], E_p[q_ext], H. Q0 family = K_HINGE (world 3 quality Q0); FE family = K_HINGE_FE (world 3 "
                    "quality Q2: W3_Q2, Q3: W3_Q3). tilt = V^d = f (B + r Soc) with the best r at today's dispersion "
                    "(two-lever replay, full sample, all authors; tilt_f, tilt_r).", keys=("frac",))


# ---------------------------------------------------------------- figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def time_table(frac, min_choices):
    D = pd.read_csv(T / "v2x_story_time.csv")
    D = D[D.frac == frac]
    D = D.groupby(["family", "scenario", "group"], as_index=False)[
        ["E_B0", "E_soc", "E_phi", "E_qx", "H", "choices"]].mean()
    idx = D.set_index(["family", "scenario", "group"])
    A = VW.estimates(1.0)
    groups = ["all"] + sorted(g for g in D.group.unique() if g.startswith("period"))
    out = []
    for g in groups:
        n = idx.loc[("Q0", "c=1.00", g)].choices
        if g != "all" and n < min_choices:
            continue
        rec = dict(frac=frac, group=g, choices=n)
        for tier in ("Q0", "Q2", "Q3"):
            a = A[(tier, "all")]
            w2 = VW.welfare(idx.loc[(FAM[tier], "c=1.00", g)], tier, a["c_e"], a["rho"], 0.0)
            for lab, sc in (("W1", "W1"), ("W3", W3[tier]), ("c0", "c=0.00"), ("tilt", "tilt")):
                rec[f"d_{lab}_{tier}"] = VW.welfare(idx.loc[(FAM[tier], sc, g)], tier, a["c_e"], a["rho"], 0.0) - w2
        out.append(rec)
    S = pd.DataFrame(out)
    write(S, f"v2x_story_time_summary_{tag(frac)}", f"Developer welfare of the worlds by decision quarter, relative to "
          f"world 2 ({frac:.0%} authors)", "d_<world>_<tier> = W(world) - W(world 2), utils per decision, all-authors "
          "(c_e, rho) of the tier. W1 = world 1 (popularity only); W3 = world 3, fit + quality of the tier (Q0 benchmark "
          "only, Q2 + externally explained hub FE, Q3 + all hub FE), closed-loop definition; c0 = the replay's c = 0 "
          "(self-supply and habit kept); tilt = popularity's relative weight lowered to the best r at today's "
          f"dispersion. Quarters with fewer than {min_choices} decisions dropped.")
    return S


def tilt_table():
    A = VW.estimates(1.0)
    out, curves = [], {}
    for tier in ("Q0", "Q3"):
        tot, n = None, 0
        for g in ["all"] + VX.GN:
            a = A[(tier, g)]
            rs, gain, f_r = tilt_curve(tier, g, a["c_e"], a["rho"])
            curves[(tier, g)] = (rs, gain)
            k = int(np.nanargmax(gain))
            out.append(dict(tier=tier, group=g, c_e=a["c_e"], rho=a["rho"], r_star=rs[k], gain_star=gain[k],
                            gain_r0=gain[0], f_at_r_star=f_r[k]))
            if g != "all":
                D = pd.read_csv(T / "v2x_rob_twolever.csv")
                ng = float(D[(D.frac == 1.0) & (D.tier == tier) & (D.group == g)].choices.iloc[0])
                tot = gain * ng if tot is None else tot + gain * ng
                n += ng
        curves[(tier, "population")] = (rs, tot / n)
        k = int(np.nanargmax(tot / n))
        out.append(dict(tier=tier, group="population (type estimates)", r_star=rs[k], gain_star=(tot / n)[k],
                        gain_r0=(tot / n)[0]))
    S = pd.DataFrame(out)
    write(S, "v2x_story_tilt", "Popularity's relative weight at today's dispersion: best r and gains (full sample)",
          "Two-lever replay V^d = f (B + r Soc), f adjusted so that the dispersion H equals today's (r = 1, f = 1). "
          "gain = W(r) - W(today), utils per decision; r_star = best r on the grid (step 0.1); gain_r0 = removing "
          "popularity at today's dispersion. Q0 = quality benchmark only, Q3 = + all hub FE (Q2 not in this replay). "
          "Population = choice-weighted over author types, each at its own estimates and dispersion.")
    return S, curves


def frontier_table():
    R = pd.read_csv(T / "v2x_rob_worlds_replay.csv")
    R = R[R.frac == 1.0].groupby(["family", "scenario", "group"])[["E_B0", "E_soc", "E_phi", "E_qx", "H",
                                                                    "choices"]].mean()
    A = VW.estimates(1.0)
    P = pd.read_csv(T / "v2m_popweight.csv")
    P = P[P.until == "full"].groupby(["fit_scale", "c"]).eff_parents.mean()
    Wc = pd.read_csv(T / "v2r_q2_closed.csv")
    Wc = Wc[Wc.until == "full"].groupby("network").eff_parents.mean()
    cs = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    out = []
    for tier, fs in (("Q0", "F1"), ("Q3", "Q")):
        fam = FAM[tier]
        scen = {"all authors": {"all": (A[(tier, "all")]["c_e"], A[(tier, "all")]["rho"], 0.0)},
                "population (type estimates)": VW.pop_params(A, tier)["type-specific estimates"]}
        for sn, pp in scen.items():
            def W(sc):
                tot = n = 0.0
                for g, (ce, rho, ow) in pp.items():
                    r = R.loc[(fam, sc, g)]
                    tot += r.choices * VW.welfare(r, tier, ce, rho, ow)
                    n += r.choices
                return tot / n
            w1 = W("c=1.00")
            pts = [(f"c = {c:g}", c, P[(fs, c)], W(f"c={c:.2f}") - w1) for c in cs]
            pts.append(("world 1", np.nan, Wc["W_POP"], W("W1") - w1))
            if tier == "Q0":
                pts.append(("world 3 (fit + quality Q0)", np.nan, Wc["W_FIT"], W("W3") - w1))
            else:  # the closed loop has world 3 with Q3 quality only as the c = 0 point (self-supply and habit kept)
                pts.append(("world 3 (fit + quality Q3; self-supply, habit kept)", np.nan, P[(fs, 0.0)], W("c=0.00") - w1))
            for name, c, eff, dw in pts:
                out.append(dict(tier=tier, scenario=sn, point=name, c=c, eff_parents=eff, d_log_eff=np.log(eff / P[(fs, 1.0)]),
                                d_W_dev=dw, d_W_gated=dw / GATED))
    F = pd.DataFrame(out)
    # break-even weight on diversity against today and the lambda range in which each c is the ecosystem optimum
    lam = np.round(np.arange(0, 3.0001, 0.01), 2)
    F["lambda_star_vs_today"] = np.where(F.d_log_eff.abs() > 1e-9, -F.d_W_dev / F.d_log_eff.replace(0, np.nan), np.nan)
    F["lambda_from"], F["lambda_to"] = np.nan, np.nan
    for (tier, sn), d in F[F.c.notna()].groupby(["tier", "scenario"]):
        obj = d.d_W_dev.to_numpy()[None, :] + lam[:, None] * d.d_log_eff.to_numpy()[None, :]
        best = d.index.to_numpy()[np.argmax(obj, axis=1)]
        for i in np.unique(best):
            F.loc[i, ["lambda_from", "lambda_to"]] = lam[best == i].min(), lam[best == i].max()
    write(F, "v2x_story_frontier", "Developer welfare against ecosystem diversity: the popularity-weight frontier and the "
          "worlds", "d_W_dev = developer welfare (logsum replay, full sample) relative to today (c = 1), utils per decision "
          "(d_W_gated = in gated-model equivalents, 0.31 utils); eff_parents = effective number of parents grown in the "
          "closed loop (end of data, 5 seeds), d_log_eff = ln(eff / today's). Q0 = quality benchmark only (world 2 = the "
          "estimated model), Q3 = + all hub FE (the c-curve then passes through world 2 + FE). lambda = weight on one "
          "nat of market diversity in utils (same unit as rho); lambda_star_vs_today = weight at which the point ties "
          "with today; [lambda_from, lambda_to] = weights for which the point is the best c on the grid (0-3). "
          "Preliminary: developer welfare is static (real states), diversity is dynamic (closed loop).")
    return F


def part_figs(frac, min_choices):
    plt = style()
    S = time_table(frac, min_choices) if (T / "v2x_story_time.csv").exists() else None
    Ts, curves = tilt_table()
    F = frontier_table()
    # ---- figure 1: welfare of the worlds over time + popularity's relative weight
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.5), constrained_layout=True,
                            gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axs[0]
    if S is not None:
        P_ = S[S.group != "all"].reset_index(drop=True)
        x = np.arange(len(P_))
        for lab, col, name in (("W3", "#257de0", "world 3: fit + quality (band Q0 - Q3, line Q2)"),
                               ("W1", "#f47230", "world 1: popularity only (band Q0 - Q3, line Q2)"),
                               ("tilt", "#00a37a", "today, popularity's relative weight lowered to r* (band Q0 - Q3)")):
            lo = P_[[f"d_{lab}_Q0", f"d_{lab}_Q3"]].min(axis=1)
            hi = P_[[f"d_{lab}_Q0", f"d_{lab}_Q3"]].max(axis=1)
            ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(x, P_[f"d_{lab}_Q2"] if lab != "tilt" else (lo + hi) / 2, color=col, lw=1.4, marker="o", ms=2.5,
                    label=name)
        ax.axhline(0, color=INK, lw=0.8)
        ax.text(x[-1], 0.08, "world 2 (today)", ha="right", va="bottom", fontsize=6, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([g.replace("period ", "") for g in P_.group], rotation=60, fontsize=6)
        ax.set_ylabel("W(world) - W(world 2), utils per decision")
        ax.set_title(f"(a) Developer welfare of the worlds by decision quarter ({frac:.0%} authors)", loc="left",
                     fontsize=7)
        ax.legend(loc="lower left", frameon=False, fontsize=6)
    ax = axs[1]
    for (tier, g), col, ls in ((("Q0", "all"), "#257de0", "-"), (("Q3", "all"), "#0b3d91", "-"),
                               (("Q0", "population"), "#257de0", "--"), (("Q3", "population"), "#0b3d91", "--")):
        rs, gain = curves[(tier, g)]
        ax.plot(rs, gain, color=col, ls=ls, lw=1.3, label=f"{QLAB[tier].split(':')[0]} ({'all authors' if g == 'all' else 'population'})")
        k = int(np.nanargmax(gain))
        ax.plot(rs[k], gain[k], "o", color=col, ms=4)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(1, color=MUTED, lw=0.6, ls=":")
    ax.text(1.02, 0.02, "today", transform=ax.get_xaxis_transform(), fontsize=6, color=MUTED)
    ax.set_xlabel("popularity's weight relative to the rest of the decision (r), dispersion held at today's")
    ax.set_ylabel("W(r) - W(today), utils per decision")
    ax.set_title("(b) Popularity's relative weight: best near c_e, removal (r = 0) no better than today", loc="left",
                 fontsize=7)
    ax.legend(loc="lower right", frameon=False, fontsize=6)
    fig.savefig(FIG / f"fig_story_welfare_{tag(frac)}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    # ---- figure 2: developer vs ecosystem frontier
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.8), constrained_layout=True, sharey=True)
    for ax, sn in zip(axs, ["all authors", "population (type estimates)"]):
        for tier, col in (("Q0", "#257de0"), ("Q3", "#0b3d91")):
            d = F[(F.tier == tier) & (F.scenario == sn)]
            c_ = d[d.c.notna()].sort_values("c")
            ax.plot(c_.eff_parents, c_.d_W_dev, "-o", color=col, ms=3, lw=1.2,
                    label=f"popularity weight c = 0 ... 1.5, {QLAB[tier].split(' (')[0]}")
            for _, r in c_.iterrows():
                if r.c in (0, 0.75, 1, 1.25, 1.5):
                    ax.annotate(f"c={r.c:g}", (r.eff_parents, r.d_W_dev), textcoords="offset points", xytext=(3, 3),
                                fontsize=5.5, color=col)
            for _, r in d[d.c.isna()].iterrows():
                mk, cc = ("s", "#f47230") if r.point == "world 1" else ("D", "#00a37a")
                ax.plot(r.eff_parents, r.d_W_dev, mk, mfc=cc, mec=col, mew=1.2, ms=5.5)
                lab = (f"world 1 ({tier})" if r.point == "world 1" else
                       ("world 3: fit + quality Q0" if tier == "Q0" else "world 3: fit + quality Q3\n(self-supply, habit kept)"))
                ax.annotate(lab, (r.eff_parents, r.d_W_dev), textcoords="offset points", fontsize=5.5, color=cc,
                            xytext=(-6, 7) if (tier == "Q0" and r.point != "world 1") else (5, -10), ha="right" if (tier == "Q0" and r.point != "world 1") else "left")
        d0 = F[(F.tier == "Q0") & (F.scenario == sn) & (F.c == 1.0)].iloc[0]
        xs = np.logspace(np.log10(50), np.log10(60000), 50)
        for lam_, ls in ((0.13, ":"), (0.5, "--"), (1.0, "-.")):
            ax.plot(xs, -lam_ * np.log(xs / d0.eff_parents), color=MUTED, lw=0.7, ls=ls,
                    label=f"equal ecosystem welfare through today, lambda = {lam_:g}" + (" (= developers' rho)" if lam_ == 0.13 else ""))
        ax.axvline(837, color="#999999", lw=0.6)
        ax.text(837, 0.55, " real network", fontsize=5.5, color="#777777")
        ax.set_xscale("log")
        ax.set_ylim(-4.6, 0.8)
        ax.set_xlabel("ecosystem diversity: effective number of parents (closed loop, end of data, log scale)")
        ax.set_title(f"{sn}", loc="left", fontsize=7)
        ax.axhline(0, color=INK, lw=0.6)
    axs[0].set_ylabel("developer welfare vs today, utils per decision (replay)")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.13))
    fig.suptitle("Developers against the ecosystem: every popularity weight is on the frontier; today sits at the knee "
                 "(preliminary: static developer welfare, closed-loop diversity)", x=0.01, ha="left", fontsize=7.5)
    fig.savefig(FIG / "fig_story_frontier.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIG / f"fig_story_welfare_{tag(frac)}.png", FIG / "fig_story_frontier.png")
    return S, Ts, F


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["time", "figs"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.25])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--min-choices", type=int, default=400)
    a = ap.parse_args()
    if a.part == "time":
        part_time(a.fracs, a.seeds)
    else:
        part_figs(a.fracs[0], a.min_choices)
