"""Developer welfare inside the closed loop and ecosystem welfare (2026-12-14). Small-scale tier first; full scale only
after the user approves.

World 3 is always "fit + quality", with quality Q0 (benchmark only, lower bound), Q2 (+ externally explained hub FE)
or Q3 (+ all hub FE, upper bound).

Closed-loop logsum (v2_grow.py --welfare): at every simulated first choice, the logsum parts under the network's own
choice probabilities on the simulated state (candidate sets drawn on simulated degrees, popularity = simulated
adoptions): E_p[B0], E_p[Soc] (K_HINGE = q0 and K_HINGE_FE = fe models), E_p[phi], E_p[q_ext], H. Welfare as the
replay (v2_experience_worlds.lin): W = B + c_e E_p[Soc] + rho H with B = E_p[B0] (Q0), + E_p[q_ext] (Q2, o_w = 0),
+ E_p[phi] (Q3). Popularity grown inside the loop is credited at c_e (main) or 0 (bound: popularity has no experienced
value). Ecosystem = effective number of parents of the simulated first choices up to the horizon;
W_eco = W + lambda ln(effective parents), lambda in utils per nat of diversity (same unit as rho), reported as the range
over which each popularity weight is best and as the break-even weight against today.

Networks: Q0 tier = PW_F1_<c>, W_POP (world 1), W_FIT (world 3, fit + quality Q0), TL_Q0_<r>; Q2 / Q3 tiers = PWQ_<c>,
W1FE (world 1), W3Q2 / W3Q3 (world 3, fit + quality Q2 / Q3), TL_Q3_<r>. Today = c = 1 of the tier's scan.
TL = tilt: popularity's weight relative to the rest lowered to r with today's dispersion (f from the replay).

--part tiltf    f that keeps today's dispersion at r (two-lever replay, all authors) -> v2_mech/tilt_f.json
--part q2tilt   two-lever replay on the FE family with E_B0, E_phi, E_qx kept apart -> v2x_eco_q2tilt; Q2's own tilt
                curve (o_w = 0, own surviving share, 1 = Q3) -> v2x_eco_q2tilt_summary
--part collect  grow/wel/*.parquet -> v2x_eco_closed (network x horizon x seed), v2x_eco_frontier, fig_eco_frontier
"""
import argparse
import glob
import json
import os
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
WELD = VX.CDIR / "v2_est" / "grow" / "wel"
GATED = 0.31  # utils: deterrent of a gated model, unit for plain-language statements
INK, MUTED = "#191919", "#666666"
CS = ["0.00", "0.25", "0.50", "0.75", "1.00", "1.25", "1.50"]
RS = ["0.00", "0.30", "0.50", "0.70"]
HORIZONS = {"2024-03": "2024-04-01", "2024-09": "2024-10-01", "full": None}
QLAB = {"Q0": "quality Q0: benchmark only (lower bound)", "Q2": "quality Q2: + explained hub FE",
        "Q3": "quality Q3: + all hub FE (upper bound)"}
# tier -> (scan prefix, world 1, world 3, tilt prefix, replay family, replay world 3)
TIER_NETS = {"Q0": ("PW_F1_", "W_POP", "W_FIT", "TL_Q0_", "Q0", "W3"),
             "Q2": ("PWQ_", "W1FE", "W3Q2", "TL_Q3_", "FE", "W3_Q2"),
             "Q3": ("PWQ_", "W1FE", "W3Q3", "TL_Q3_", "FE", "W3_Q3")}


def tag(frac):
    return f"{frac:g}"


# ---------------------------------------------------------------- tilt f
def part_tiltf():
    import v2_experience_story as ST
    out = {}
    for q in ("Q0", "Q3"):
        rs, _, f_r = ST.tilt_curve(q, "all", 0.0, 0.0, 1.0)
        for r in RS:
            out[f"{q}_{r}"] = float(f_r[int(np.argmin(np.abs(rs - float(r))))])
    p = VX.CDIR / "v2_mech" / "tilt_f.json"
    json.dump(out, open(p, "w"), indent=1)
    print(out, "->", p)


# ---------------------------------------------------------------- Q2's own tilt
def part_q2tilt(fracs, seeds):
    import v2_experience_welfare as VWel
    import v2_experience_robust as VRob
    import v2_mech as VM
    from v2_explore import subsample
    rows, ch = load_rows(VX.SPEC, "planA")
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(VM.HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(VX.CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))
    qx_all = np.load(VX.CDIR / "v2_mech" / "q_ext_hinge.npy")
    fe_all = np.asarray(K["K_HINGE_FE"]["fe"], np.float64)
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(VM.AT_GROUPS)
    for fr in fracs:
        out = []
        for sd in seeds:
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            grp = ch.author.reindex(cid[starts]).map(AT).to_numpy()
            gsel = {"all": np.ones(len(starts), bool)} | {g: grp == g for g in VX.GN}
            lq = R.log_q.to_numpy(np.float64)
            B, soc, _ = VWel.replay_tier(R, starts, lens, "Q3", K, qx_all)  # B = B0 + phi (K_HINGE_FE)
            fid = R.fe.to_numpy()
            phi, qx = fe_all[fid], qx_all[fid]
            B0 = B - phi
            for f in VRob.F_GRID:
                for r in VRob.R_GRID:
                    v = f * (B + r * soc) - lq
                    mx = np.maximum.reduceat(v, starts)
                    e = np.exp(v - np.repeat(mx, lens))
                    s = np.add.reduceat(e, starts)
                    p = e / np.repeat(s, lens)
                    E = {k: np.add.reduceat(p * x, starts) for k, x in (("E_B0", B0), ("E_phi", phi), ("E_qx", qx),
                                                                         ("E_S", soc))}
                    Hh = mx + np.log(s) - f * (E["E_B0"] + E["E_phi"] + r * E["E_S"])
                    for g, m in gsel.items():
                        out.append(dict(frac=fr, seed=sd, group=g, f=float(f), r=float(r), choices=int(m.sum()),
                                        **{k: float(x[m].mean()) for k, x in E.items()}, H=float(Hh[m].mean())))
            VX.log(f"q2tilt {fr} {sd} done")
            del R
        write_merge(pd.DataFrame(out), "v2x_eco_q2tilt", "Two-lever replay on the FE family, quality parts kept apart",
                    "V^d = f (B0 + phi + r Soc) on K_HINGE_FE (developers decide with the hub FE, as today). Per group: "
                    "E_p[B0], E_p[phi], E_p[q_ext], E_p[Soc], H. Welfare of tier Q2 = E_B0 + E_qx + o_w (E_phi - E_qx) "
                    "+ c_e E_S + rho H; o_w = 1 is Q3.", keys=("frac",))
    for fr in fracs:
        q2tilt_summary(fr)


def tilt_at_h0(d, ce, rho, ow):
    """Tilt curve at today's dispersion for one group -> (rs, gain, f_r)."""
    d = d.groupby(["f", "r"], as_index=False)[["E_B0", "E_phi", "E_qx", "E_S", "H"]].mean()
    P = {k: d.pivot(index="f", columns="r", values=k).to_numpy() for k in ("E_B0", "E_phi", "E_qx", "E_S", "H")}
    fs = np.sort(d.f.unique())
    rs = np.sort(d.r.unique())
    Wb = P["E_B0"] + P["E_qx"] + ow * (P["E_phi"] - P["E_qx"]) + ce * P["E_S"]
    i1, j1 = int(np.argmin(np.abs(fs - 1))), int(np.argmin(np.abs(rs - 1)))
    H0 = P["H"][i1, j1]
    W0 = Wb[i1, j1] + rho * H0
    gain, f_r = np.full(len(rs), np.nan), np.full(len(rs), np.nan)
    for j in range(len(rs)):
        h = P["H"][:, j]
        if not (h.min() <= H0 <= h.max()):
            continue
        lf = np.interp(H0, h[::-1], np.log(fs)[::-1])
        f_r[j] = np.exp(lf)
        gain[j] = np.interp(lf, np.log(fs), Wb[:, j]) + rho * H0 - W0
    return rs, gain, f_r


def q2tilt_summary(frac):
    D = pd.read_csv(T / "v2x_eco_q2tilt.csv")
    D = D[D.frac == frac]
    A = VW.estimates(1.0)
    out = []
    for ow_name in ("0 (Q2)", "own surviving share (Q2s)", "1 (= Q3)"):
        curves = {}
        for g in ["all"] + VX.GN:
            a = A[("Q2", g)]
            ow = 0.0 if ow_name.startswith("0") else 1.0 if ow_name.startswith("1") else A[("Q2s", g)]["ow"]
            ce, rho = (A[("Q3", g)]["c_e"], A[("Q3", g)]["rho"]) if ow_name.startswith("1") else (a["c_e"], a["rho"])
            rs, gain, f_r = tilt_at_h0(D[D.group == g], ce, rho, ow)
            curves[g] = (rs, gain, D[D.group == g].choices.iloc[0])
            k = int(np.nanargmax(gain))
            out.append(dict(frac=frac, o_w=ow_name, group=g, c_e=ce, rho=rho, o_w_value=ow, r_star=rs[k],
                            gain_star=gain[k], gain_r0=gain[0], gain_r05=gain[int(np.argmin(np.abs(rs - 0.5)))],
                            f_at_r_star=f_r[k]))
        n = np.array([curves[g][2] for g in VX.GN], float)
        G = np.vstack([curves[g][1] for g in VX.GN])
        gp = (n[:, None] * G).sum(0) / n.sum()
        rs = curves["all"][0]
        k = int(np.nanargmax(gp))
        out.append(dict(frac=frac, o_w=ow_name, group="population (type estimates)", r_star=rs[k], gain_star=gp[k],
                        gain_r0=gp[0], gain_r05=gp[int(np.argmin(np.abs(rs - 0.5)))]))
    S = pd.DataFrame(out)
    write(S, f"v2x_eco_q2tilt_summary_{tag(frac)}", f"Tilt at today's dispersion under quality Q2 ({frac:.0%} authors)",
          "Popularity's weight relative to the rest lowered to r, f adjusted to keep today's dispersion H (each group "
          "at its own). Decisions on K_HINGE_FE with the hub FE (as today); welfare values the unexplained FE at o_w "
          "(0 = Q2, the group's own surviving share = Q2s, 1 = Q3 with Q3's c_e and rho). gain = W(r) - W(today), utils "
          "per decision; gain_r0 = removing popularity at today's dispersion. Population = choice-weighted over author "
          "types, each at its own estimates.")
    print(S.round(3).to_string())
    return S


# ---------------------------------------------------------------- closed loop
def closed_rows():
    """One row per (network, horizon, seed, group): effective parents (all groups pooled) and the mean logsum parts."""
    import v2_mech as VM
    from v2_networks import metrics
    ch = pd.read_parquet(VX.CDIR / "decisions.parquet", columns=["choice_id", "t", "author"]).set_index("choice_id")
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(VM.AT_GROUPS)
    cols = ["E_B0_q0", "E_soc_q0", "E_B0_fe", "E_soc_fe", "E_phi", "E_qx", "H"]
    out = []
    for f in sorted(glob.glob(str(WELD / "*__full__*.parquet"))):
        net, _, sd = os.path.basename(f)[:-8].split("__")
        r = pd.read_parquet(f)
        t = ch.t.reindex(r.choice_id).to_numpy()
        grp = ch.author.reindex(r.choice_id).map(AT).to_numpy()
        for h, end in HORIZONS.items():
            m = np.ones(len(r), bool) if end is None else t < pd.Timestamp(end, tz="UTC").timestamp()
            par = r.sim_parent.to_numpy()[m]
            mt = metrics(par, t[m])
            for g in ["all"] + VX.GN:
                mg = m & ((grp == g) if g != "all" else True)
                out.append(dict(network=net, horizon=h, seed=int(sd), group=g, choices=int(mg.sum()),
                                eff_parents=mt["eff_parents"], top10=mt["top10"],
                                **{c: float(r[c].to_numpy()[mg].mean()) for c in cols}))
    return pd.DataFrame(out)


def wel(r, tier, ce, rho, credit=1.0, ow=0.0):
    if tier == "Q0":
        b, s = r.E_B0_q0, r.E_soc_q0
    elif tier == "Q3":
        b, s = r.E_B0_fe + r.E_phi, r.E_soc_fe
    else:
        b, s = r.E_B0_fe + r.E_qx + ow * (r.E_phi - r.E_qx), r.E_soc_fe
    return b + credit * ce * s + rho * r.H


def static_dw(tier, scen_params):
    """Replay (real states, full sample) welfare against today for the scan, the worlds and the tilt points."""
    import v2_experience_story as ST
    R = pd.read_csv(T / "v2x_rob_worlds_replay.csv")
    R = R[R.frac == 1.0].groupby(["family", "scenario", "group"])[["E_B0", "E_soc", "E_phi", "E_qx", "H",
                                                                    "choices"]].mean()
    pre, w1n, w3n, tl, fam, w3r = TIER_NETS[tier]

    def W(sc):
        tot = n = 0.0
        for g, (ce, rho) in scen_params.items():
            r = R.loc[(fam, sc, g)]
            tot += r.choices * VW.welfare(r, tier, ce, rho, 0.0)
            n += r.choices
        return tot / n
    w2 = W("c=1.00")
    out = {pre + c: W(f"c={c}") - w2 for c in CS} | {w1n: W("W1") - w2, w3n: W(w3r) - w2}
    # tilt: the two-lever replay has Q0 and Q3 (Q2 from v2x_eco_q2tilt when available)
    ttier = "Q0" if tier == "Q0" else "Q3"
    n_tot, gains = 0.0, np.zeros(len(RS))
    for g, (ce, rho) in scen_params.items():
        if tier == "Q2":
            if not (T / "v2x_eco_q2tilt.csv").exists():
                gains[:] = np.nan
                break
            D = pd.read_csv(T / "v2x_eco_q2tilt.csv")
            D = D[(D.frac == D.frac.max()) & (D.group == g)]
            rs, gain, _ = tilt_at_h0(D, ce, rho, 0.0)
        else:
            rs, gain, _ = ST.tilt_curve(ttier, g, ce, rho, 1.0)
        nc = R.loc[(fam, "c=1.00", g)].choices
        gains += nc * np.array([gain[int(np.argmin(np.abs(rs - float(x))))] for x in RS])
        n_tot += nc
    for x, gv in zip(RS, gains / n_tot):
        out[tl + x] = gv
    return out


def part_collect():
    D = closed_rows()
    ns = D.seed.nunique()
    write(D, "v2x_eco_closed", f"Closed-loop logsum parts per network, horizon, seed and author type ({ns} seeds)",
          "Means over the simulated first choices up to the horizon (cumulative) of E_p[B0], E_p[Soc] (q0 = K_HINGE, "
          "fe = K_HINGE_FE), E_p[phi], E_p[q_ext] and H under the network's own choice probabilities on the simulated "
          "state; eff_parents / top10 = market of the simulated first choices up to the horizon (all authors).")
    A = VW.estimates(1.0)
    M = D.groupby(["network", "horizon", "group"], as_index=False).mean(numeric_only=True)
    S = D.groupby(["network", "horizon", "group", "seed"], as_index=False).mean(numeric_only=True)
    idx, sidx = M.set_index(["network", "horizon", "group"]), S.set_index(["network", "horizon", "group", "seed"])
    seeds = sorted(D.seed.unique())
    out = []
    for tier, (pre, w1n, w3n, tl, fam, w3r) in TIER_NETS.items():
        scens = {"all authors": {"all": (A[(tier, "all")]["c_e"], A[(tier, "all")]["rho"])},
                 "population (type estimates)": {g: (A[(tier, g)]["c_e"], A[(tier, g)]["rho"]) for g in VX.GN}}
        nets = [pre + c for c in CS] + [w1n, w3n] + [tl + x for x in RS]
        for sn, pp in scens.items():
            stat = static_dw(tier, pp)
            for h in HORIZONS:
                today = pre + "1.00"
                if (today, h, "all") not in idx.index:
                    continue

                def W(net, credit, src=idx, key=()):
                    tot = n = 0.0
                    for g, (ce, rho) in pp.items():
                        r = src.loc[(net, h, g) + key]
                        tot += r.choices * wel(r, tier, ce, rho, credit)
                        n += r.choices
                    return tot / n
                e0 = idx.loc[(today, h, "all")].eff_parents
                for net in nets:
                    if (net, h, "all") not in idx.index:
                        continue
                    sd_dw = [W(net, 1.0, sidx, (s,)) - W(today, 1.0, sidx, (s,)) for s in seeds
                             if (net, h, "all", s) in sidx.index and (today, h, "all", s) in sidx.index]
                    kind = ("scan" if net.startswith(pre) else "tilt" if net.startswith(tl) else
                            "world 1" if net == w1n else f"world 3: fit + quality {tier}")
                    out.append(dict(tier=tier, scenario=sn, horizon=h, network=net, kind=kind,
                                    c=float(net[len(pre):]) if kind == "scan" else np.nan,
                                    r=float(net[len(tl):]) if kind == "tilt" else np.nan,
                                    eff_parents=idx.loc[(net, h, "all")].eff_parents,
                                    d_log_eff=np.log(idx.loc[(net, h, "all")].eff_parents / e0),
                                    d_W_closed=W(net, 1.0) - W(today, 1.0),
                                    d_W_closed_sd=float(np.std(sd_dw, ddof=1)) if len(sd_dw) > 1 else np.nan,
                                    d_W_closed_credit0=W(net, 0.0) - W(today, 0.0),
                                    d_W_static=stat.get(net, np.nan), n_seeds=len(sd_dw)))
    F = pd.DataFrame(out)
    F["d_W_gated"] = F.d_W_closed / GATED
    F["pareto_vs_today"] = (F.d_W_closed > 0) & (F.d_log_eff > 0)
    F["lambda_star_vs_today"] = np.where(F.d_log_eff.abs() > 1e-9, -F.d_W_closed / F.d_log_eff.replace(0, np.nan),
                                         np.nan)
    lam = np.round(np.arange(0, 5.0001, 0.01), 2)
    F["lambda_from"], F["lambda_to"] = np.nan, np.nan
    for _, d in F[F.kind == "scan"].groupby(["tier", "scenario", "horizon"]):
        obj = d.d_W_closed.to_numpy()[None, :] + lam[:, None] * d.d_log_eff.to_numpy()[None, :]
        best = d.index.to_numpy()[np.argmax(obj, axis=1)]
        for i in np.unique(best):
            F.loc[i, ["lambda_from", "lambda_to"]] = lam[best == i].min(), lam[best == i].max()
    write(F, "v2x_eco_frontier", f"Developer welfare inside the closed loop against ecosystem diversity ({ns} seeds)",
          "d_W_closed = closed-loop logsum relative to today (c = 1 of the tier's scan), utils per "
          "decision, popularity grown in the loop credited at c_e (d_W_closed_credit0: credited at 0); d_W_closed_sd = "
          "SD over seeds; d_W_static = the replay on real states (full sample); eff_parents = effective number of "
          "parents of the simulated first choices up to the horizon; d_log_eff = ln(eff / today's). Q0 = benchmark "
          "quality only; Q2 = + externally explained hub FE (unexplained FE worth 0); Q3 = + all hub FE. World 3 = fit "
          "+ quality of the tier. tilt = popularity's relative weight r at today's dispersion (f from the replay). "
          "lambda = utils per nat of diversity; [lambda_from, lambda_to] = weights at which the c is best on the scan "
          "(0-5); pareto_vs_today = higher developer welfare and more diversity than today.")
    show = ["tier", "scenario", "horizon", "network", "eff_parents", "d_log_eff", "d_W_closed", "d_W_closed_sd",
            "d_W_closed_credit0", "d_W_static", "lambda_from", "lambda_to"]
    print(F[show].round(3).to_string())
    figs(F)
    return F


def figs(F):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    SCAN = "#257de0"  # one tier per panel (named in the title); palette validated with the marker colors
    real = {}  # horizon -> effective parents of the real network (first adoptions)
    if (T / "v2r_q2_closed.csv").exists():
        Wc = pd.read_csv(T / "v2r_q2_closed.csv")
        real = Wc[Wc.network == "REAL"].groupby("until").eff_parents.mean().to_dict()
    for h in sorted(F.horizon.unique()):
        fig, axs = plt.subplots(2, 3, figsize=(10.4, 6.4), constrained_layout=True, sharex=True)
        for i, sn in enumerate(["all authors", "population (type estimates)"]):
            for j, tier in enumerate(["Q0", "Q2", "Q3"]):
                ax = axs[i, j]
                d = F[(F.tier == tier) & (F.scenario == sn) & (F.horizon == h)]
                if d.empty:
                    ax.set_visible(False)
                    continue
                col = SCAN
                c_ = d[d.kind == "scan"].sort_values("c")
                ax.plot(c_.eff_parents, c_.d_W_closed, "-o", color=col, ms=3, lw=1.3,
                        label="popularity weight c = 0 ... 1.5, closed loop")
                ax.plot(c_.eff_parents, c_.d_W_closed_credit0, ":", color=col, lw=1.0,
                        label="same, popularity grown in the loop worth 0 (bound)")
                ax.plot(c_.eff_parents, c_.d_W_static, "--", color="#9a9a9a", lw=1.0,
                        label="same c, developer welfare from the replay on real states")
                for _, r in c_.iterrows():
                    if r.c in (0, 0.5, 1, 1.5):
                        ax.annotate(f"c={r.c:g}", (r.eff_parents, r.d_W_closed), textcoords="offset points",
                                    xytext=(3, 4), fontsize=5.5, color=MUTED)
                for _, r in d[d.kind != "scan"].iterrows():
                    if r.kind == "tilt":
                        ax.plot(r.eff_parents, r.d_W_closed, "^", color="#00a37a", ms=4.5)
                    else:
                        mk, cc = ("s", "#f47230") if r.kind == "world 1" else ("D", "#c0392b")
                        ax.plot(r.eff_parents, r.d_W_closed, mk, mfc=cc, mec=INK, mew=0.5, ms=5)
                        ax.annotate(r.kind, (r.eff_parents, r.d_W_closed), textcoords="offset points",
                                    xytext=(4, -9), fontsize=5.5, color=INK)
                tl_ = d[d.kind == "tilt"]
                if len(tl_):  # one label for the cluster (values in v2x_eco_frontier)
                    top = tl_.loc[tl_.d_W_closed.idxmin() if tl_.d_W_closed.max() < 0 else tl_.d_W_closed.idxmax()]
                    ax.annotate(f"tilt, r = {tl_.r.min():g} ... {tl_.r.max():g}", (tl_.eff_parents.max(), top.d_W_closed),
                                textcoords="offset points", xytext=(7, 0), ha="left", va="center", fontsize=5.5,
                                color=MUTED)
                ax.axhline(0, color=INK, lw=0.6)
                if h in real:
                    ax.axvline(real[h], color="#b0b0b0", lw=0.6, zorder=0)
                    ax.text(real[h], 1.0, " real network", transform=ax.get_xaxis_transform(), fontsize=5.5,
                            color=MUTED, va="top")
                ax.set_xscale("log")
                ax.set_title(f"{QLAB[tier]}\n{sn}", loc="left", fontsize=7)
                if j == 0:
                    ax.set_ylabel("developer welfare vs today, utils per decision")
        hs, ls = [], []
        for ax in axs.flat:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in ls:
                    hs.append(hh)
                    ls.append(ll)
        hs += [plt.Line2D([], [], marker="^", ls="", color="#00a37a"),
               plt.Line2D([], [], marker="s", ls="", mfc="#f47230", mec=INK),
               plt.Line2D([], [], marker="D", ls="", mfc="#c0392b", mec=INK)]
        ls += ["popularity's relative weight lowered to r, today's dispersion (tilt)", "world 1: popularity only",
               "world 3: fit + quality of the panel"]
        fig.supxlabel("ecosystem diversity: effective number of parents (closed loop, log scale)", fontsize=7)
        fig.legend(hs, ls, loc="lower center", ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.08))
        fig.suptitle(f"Developer welfare measured inside the closed loop against ecosystem diversity (horizon {h}; "
                     f"{int(F.n_seeds.max())} seeds)", x=0.01, ha="left", fontsize=7.5)
        p = FIG / f"fig_eco_frontier_{h}.png"
        fig.savefig(p, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print("saved", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["tiltf", "q2tilt", "q2sum", "collect", "figs"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.25])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    if a.part == "tiltf":
        part_tiltf()
    elif a.part == "q2tilt":
        part_q2tilt(a.fracs, a.seeds)
    elif a.part == "q2sum":
        for fr in a.fracs:
            q2tilt_summary(fr)
    elif a.part == "figs":
        figs(pd.read_csv(T / "v2x_eco_frontier.csv"))
    else:
        part_collect()
