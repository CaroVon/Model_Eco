"""Robustness of the repeat-decision estimates (c_e, rho) and of the welfare verdict (2026-12-08).

--part nested     two-nest logit (hfpa.models.nested2: nest 1 = parents the author used before, nest 0 = new
                  candidates) instead of the conditional logit, same design (main specification). It relaxes the
                  logit's IIA between old and new parents: shocks inside a nest may be correlated (1 - lambda^2). c_e and
                  rho are the same ratios of utility coefficients. What it does not relax: the first-choice CF and the
                  logsum replay stay logit (a first decision has one nest). The conditional logit on the same sample is
                  refitted for a paired comparison -> v2x_rob_nested_<frac>
--part oot        out-of-time: the same model (main) on the holdout-period repeat decisions. Kernel indices and CF come
                  from the plan-A kernel model estimated on the train period -> v2x_rob_oot_<frac>
--part reweight   welfare-population weights: every repeat decision weighted by plan-A share / estimation share of its
                  author's (type x activity) cell, so the mix equals the plan-A choices of authors who can be measured
                  (activity >= 2; one-decision authors are 34% of plan-A choices and have no repeat decision)
                  -> v2x_rob_reweight_<frac>
--part twolever   logsum replay over two levers, V^d = f (B + r Soc): f = sharpness of the whole decision utility, r =
                  popularity weight relative to the rest (f = 1 is the single lever c = r) -> v2x_rob_twolever
--part threshold  every measured cell: the rho above which removing popularity (c = 0) would raise welfare,
                  thr = (-dB - c_e dS) / dH, dX = X(c = 0) - X(c = 1) from the replay, against the estimated rho; and
                  ce_any = the c_e above which no rho <= 1 can make removal pay -> v2x_rob_threshold
--part returner   welfare verdict for the population of returning authors only (type-specific estimates)
                  -> v2x_rob_returner
--part figs       fig_exp_robust_<frac>.png, fig_exp_threshold_<frac>.png, fig_exp_twolever_<frac>.png,
                  v2x_rob_twolever_summary
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_experience as VX  # noqa: E402
from hfpa import paths  # noqa: E402
from hfpa.v2data import load_rows, write, write_merge  # noqa: E402

T = paths.TABLES / "v2"
FIG = paths.FIGURES / "v2"
GROUPS = ["all"] + VX.GN
F_GRID = 2.0 ** np.arange(-2, 4.001, 0.25)  # 0.25 .. 16, includes 1
R_GRID = np.round(np.arange(0.0, 2.0001, 0.1), 2)
INK, MUTED = "#191919", "#666666"


def tag(frac):
    return f"{frac:g}"


def prep(R, C, tiers=VX.TIERS):
    allc = list(dict.fromkeys(c for t in tiers for c in VX.design_cols(t, "main")))
    D = VX.to_data(R, allc)
    author = C.author.reindex(D.choice_ids).to_numpy()
    grp = C.group.reindex(D.choice_ids).to_numpy()
    return D, author, grp


def gweights(grp, g, base=None):
    w = np.ones(len(grp)) if base is None else np.asarray(base, np.float64).copy()
    if g != "all":
        w = w * (grp == g)
    return None if (base is None and g == "all") else w


def clogit_rec(D, cols, author, w, tier):
    r = VX.fit_one(D, cols, author, w=w)
    s = VX.summarise(r, cols, tier)
    return r, s


# ---------------------------------------------------------------- nested logit
def part_nested(fracs, seeds):
    from hfpa.models.nested2 import Nested2
    RA, CA = VX.load_all()
    out = []
    for fr in fracs:
        for sd in seeds:
            R, C = VX.subsample(RA, CA, fr, sd)
            D, author, grp = prep(R, C)
            for tier in VX.TIERS:
                cols = VX.design_cols(tier, "main")
                nx = len(cols)
                fn = VX.targets(cols, tier)
                for g in GROUPS:
                    w = gweights(grp, g)
                    if w is not None and w.sum() < 200:
                        continue
                    r0, s0 = clogit_rec(D, cols, author, w, tier)
                    Ds = D.subset_feats(cols)
                    if w is not None:
                        Ds.set_weights(w)
                    m = Nested2(nx, device=D.device)
                    m.init(beta=r0["coef"], lam=[0.9, 0.9])
                    rn = m.fit(Ds, cluster=author, se=True)
                    del Ds

                    def gfun(b):
                        v = fn(b[:nx])
                        return np.r_[v[0], v[1], v[4], 1 / (1 + np.exp(-b[nx:]))]
                    val, cov = VX.delta(gfun, rn["coef"], rn["cov_cl"])
                    se = np.sqrt(np.clip(np.diag(cov), 0, None))
                    sel = np.ones(D.n, bool) if w is None else w > 0
                    rec = dict(frac=fr, seed=sd, tier=tier, group=g, decisions=int(sel.sum()),
                               authors=int(pd.Series(author[sel]).nunique()),
                               cl_c_e=s0["c_e"], cl_c_e_se=s0["c_e_se"], cl_rho=s0["rho"], cl_rho_se=s0["rho_se"],
                               cl_ll=s0["ll"], c_e=val[0], c_e_se=se[0], rho=val[1], rho_se=se[1], cov_ce_rho=cov[0, 1],
                               f_old=val[2], f_old_se=se[2], lam_new=val[3], lam_new_se=se[3], lam_old=val[4],
                               lam_old_se=se[4], ll=rn["ll"], lr_vs_clogit=2 * (rn["ll"] - s0["ll"]),
                               boundary=bool(min(val[3], val[4]) < 0.01))  # lambda -> 0: degenerate, not used
                    out.append(rec)
                    VX.log(f"nested {fr} {sd} {tier} {g[:12]:12s}: c_e {val[0]:.3f} ({se[0]:.3f}) vs cl {s0['c_e']:.3f}; "
                           f"rho {val[1]:.3f} ({se[1]:.3f}) vs cl {s0['rho']:.3f}; lam new {val[3]:.3f} old {val[4]:.3f}")
            del D
        write(pd.DataFrame([o for o in out if o["frac"] == fr]), f"v2x_rob_nested_{tag(fr)}",
              f"Nested logit (old vs new parents) vs conditional logit: c_e and rho ({fr:.0%} authors)",
              "Two-nest logit (nest 1 = parents used before, nest 0 = new candidates; PPS correction inside the new "
              "nest), main specification; cl_* = conditional logit on the same sample. lam = nest dissimilarity (1 = "
              "conditional logit). lr_vs_clogit = 2 x log-likelihood gain (2 extra parameters). Delta-method SE from the "
              "author-clustered covariance. The first-choice CF and the welfare replay remain logit. boundary = a lambda at "
              "its lower bound (< 0.01: deterministic choice inside the nest, the fit is degenerate and not used).")


# ---------------------------------------------------------------- out of time
def part_oot(fracs, seeds):
    RA, CA = VX.load_all(train=False)
    CA = CA[CA.holdout]
    RA = RA[RA.choice_id.isin(CA.index)].reset_index(drop=True)
    VX.log(f"holdout repeat decisions {len(CA):,}, authors {CA.author.nunique():,}")
    out = []
    for fr in fracs:
        for sd in seeds:
            R, C = VX.subsample(RA, CA, fr, sd)
            D, author, grp = prep(R, C)
            chold = C.chosen_old.reindex(D.choice_ids).to_numpy()
            for tier in VX.TIERS:
                cols = VX.design_cols(tier, "main")
                for g in GROUPS:
                    w = gweights(grp, g)
                    if w is not None and w.sum() < 200:
                        continue
                    _, s = clogit_rec(D, cols, author, w, tier)
                    sel = np.ones(D.n, bool) if w is None else w > 0
                    out.append(dict(frac=fr, seed=sd, tier=tier, group=g, decisions=int(sel.sum()),
                                    authors=int(pd.Series(author[sel]).nunique()), share_old=float(chold[sel].mean()),
                                    **{k: s[k] for k in ("c_e", "c_e_se", "rho", "rho_se", "f_old", "f_old_se",
                                                         "cov_ce_rho")},
                                    **{k: v for k, v in s.items() if k.startswith(("b_", "se_"))}))
                    VX.log(f"oot {fr} {sd} {tier} {g[:12]:12s}: c_e {s['c_e']:.3f} ({s['c_e_se']:.3f}) rho "
                           f"{s['rho']:.3f} ({s['rho_se']:.3f}) n {int(sel.sum())}")
            del D
        write(pd.DataFrame([o for o in out if o["frac"] == fr]), f"v2x_rob_oot_{tag(fr)}",
              f"Out-of-time: c_e and rho on the holdout-period repeat decisions ({fr:.0%} of holdout authors)",
              "Same model and specification (main) as v2x_est, estimated on the repeat decisions after the train / "
              "holdout cut. Kernel indices and the CF come from the train-period plan-A kernel model.")


# ---------------------------------------------------------------- welfare-population weights
def planA_cells():
    import v2_experience_repr as VR
    ch, ndec, AT, Cx, ret = VR.author_tables()
    P = pd.read_parquet(VX.OUTX / "cf.parquet")[["author"]]
    P["act"] = P.author.map(ndec).fillna(1).astype(int).map(VR.act_label)
    P["group"] = P.author.map(AT).fillna("unknown")
    P = P[(P.act != "1") & P.group.isin(VX.GN)]
    return (P.group + "|" + P.act).value_counts(normalize=True), ndec, VR.act_label


def part_reweight(fracs, seeds):
    shareA, ndec, act_label = planA_cells()
    RA, CA = VX.load_all()
    out = []
    for fr in fracs:
        for sd in seeds:
            R, C = VX.subsample(RA, CA, fr, sd)
            D, author, grp = prep(R, C)
            act = pd.Series(author).map(ndec).fillna(1).astype(int).map(act_label).to_numpy()
            cell = pd.Series(grp).astype(str).to_numpy() + "|" + act
            shareE = pd.Series(cell).value_counts(normalize=True)
            w0 = pd.Series(cell).map(shareA / shareE).fillna(0.0).to_numpy()
            ess = w0.sum() ** 2 / (w0 ** 2).sum()
            for tier in VX.TIERS:
                cols = VX.design_cols(tier, "main")
                for g in GROUPS:
                    w = w0 * (1 if g == "all" else (grp == g))
                    w = w * (w > 0).sum() / w.sum()
                    _, s = clogit_rec(D, cols, author, w, tier)
                    sel = w > 0
                    out.append(dict(frac=fr, seed=sd, tier=tier, group=g, decisions=int(sel.sum()),
                                    authors=int(pd.Series(author[sel]).nunique()),
                                    eff_n=float(w[sel].sum() ** 2 / (w[sel] ** 2).sum()), eff_n_all=float(ess),
                                    **{k: s[k] for k in ("c_e", "c_e_se", "rho", "rho_se", "f_old", "cov_ce_rho")},
                                    **{k: v for k, v in s.items() if k.startswith(("b_", "se_"))}))
                    VX.log(f"reweight {fr} {sd} {tier} {g[:12]:12s}: c_e {s['c_e']:.3f} ({s['c_e_se']:.3f}) rho "
                           f"{s['rho']:.3f} ({s['rho_se']:.3f})")
            del D
        write(pd.DataFrame([o for o in out if o["frac"] == fr]), f"v2x_rob_reweight_{tag(fr)}",
              f"Welfare-population weights: c_e and rho with the repeat decisions reweighted to the plan-A mix "
              f"({fr:.0%} authors)",
              "Weight of a repeat decision = plan-A share / estimation share of its author's (type x activity) cell; "
              "activity = 24h decisions of the author (2-3, 4-10, 11-50, 51+). One-decision authors (no repeat "
              "decision) are outside both. eff_n = effective number of decisions under the weights. Main specification, "
              "author-clustered SE.")


# ---------------------------------------------------------------- two levers
def part_twolever(fracs, seeds):
    import v2_experience_welfare as VW
    import v2_mech as VM
    from v2_explore import subsample
    rows, ch = load_rows(VX.SPEC, "planA")
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(VM.HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(VX.CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))
    qx = np.load(VX.CDIR / "v2_mech" / "q_ext_hinge.npy")
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(VM.AT_GROUPS)
    out = []
    for fr in fracs:
        for sd in seeds:
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            grp = ch.author.reindex(cid[starts]).map(AT).to_numpy()
            gsel = {"all": np.ones(len(starts), bool)} | {g: grp == g for g in VX.GN}
            lq = R.log_q.to_numpy(np.float64)
            for tier in ("Q0", "Q3"):
                B, soc, _ = VW.replay_tier(R, starts, lens, tier, K, qx)
                for f in F_GRID:
                    for r in R_GRID:
                        v = f * (B + r * soc) - lq
                        mx = np.maximum.reduceat(v, starts)
                        e = np.exp(v - np.repeat(mx, lens))
                        s = np.add.reduceat(e, starts)
                        p = e / np.repeat(s, lens)
                        L = mx + np.log(s)
                        EB, ES = np.add.reduceat(p * B, starts), np.add.reduceat(p * soc, starts)
                        Hh = L - f * (EB + r * ES)
                        for g, m in gsel.items():
                            out.append(dict(frac=fr, seed=sd, tier=tier, group=g, f=float(f), r=float(r),
                                            choices=int(m.sum()), E_B=float(EB[m].mean()), E_S=float(ES[m].mean()),
                                            H=float(Hh[m].mean())))
                VX.log(f"twolever {fr} {sd} {tier} done")
            del R
    write_merge(pd.DataFrame(out), "v2x_rob_twolever", "Logsum replay over two levers: V^d = f (B + r Soc)",
                "f = sharpness of the whole decision utility, r = popularity weight relative to the rest; f = 1 is the "
                "single lever c = r. W(f, r; c_e, rho) = E_B + c_e E_S + rho H (utils per decision). Q2 = Q3 in the "
                "replay.", keys=("frac",))


def twolever_summary(frac):
    """At each (tier, group) estimate: single lever, sharpness only, tilt at constant dispersion, both."""
    import v2_experience_welfare as VW
    D = pd.read_csv(T / "v2x_rob_twolever.csv")
    D = D[D.frac == frac]
    D = pd.concat([D, D[D.tier == "Q3"].assign(tier="Q2")], ignore_index=True)
    D = D.groupby(["tier", "group", "f", "r"], as_index=False)[["E_B", "E_S", "H"]].mean()
    A = VW.estimates(frac)
    out, curves = [], {}
    for _, a in A.iterrows():
        d = D[(D.tier == a.tier) & (D.group == a.group)]
        if d.empty:
            continue
        P = {k: d.pivot(index="f", columns="r", values=k) for k in ("E_B", "E_S", "H")}
        fs, rs = P["H"].index.to_numpy(), P["H"].columns.to_numpy()
        W = P["E_B"].to_numpy() + a.c_e * P["E_S"].to_numpy() + a.rho * P["H"].to_numpy()
        i1, j1 = int(np.argmin(np.abs(fs - 1))), int(np.argmin(np.abs(rs - 1)))
        W0 = W[i1, j1]
        H0 = P["H"].to_numpy()[i1, j1]
        single = W[i1] - W0
        sharp = W[:, j1] - W0
        # tilt at constant dispersion: for each r the f with H(f, r) = H0 (H falls in f; interpolation in log f)
        tilt, f_r = np.full(len(rs), np.nan), np.full(len(rs), np.nan)
        for j in range(len(rs)):
            h = P["H"].to_numpy()[:, j]
            if not (h.min() <= H0 <= h.max()):
                continue
            lf = np.interp(H0, h[::-1], np.log(fs)[::-1])
            f_r[j] = np.exp(lf)
            eb = np.interp(lf, np.log(fs), P["E_B"].to_numpy()[:, j])
            es = np.interp(lf, np.log(fs), P["E_S"].to_numpy()[:, j])
            tilt[j] = eb + a.c_e * es + a.rho * H0 - W0
        ks, kf, kt = int(np.argmax(single)), int(np.argmax(sharp)), int(np.nanargmax(tilt))
        ib, jb = np.unravel_index(int(np.argmax(W)), W.shape)
        tilt_at_single = tilt[ks]
        out.append(dict(frac=frac, tier=a.tier, group=a.group, c_e=a.c_e, rho=a.rho,
                        single_c_star=rs[ks], single_gain=single[ks],
                        single_tilt_part=tilt_at_single, single_sharp_part=single[ks] - tilt_at_single,
                        sharp_f_star=fs[kf], sharp_gain=sharp[kf], sharp_corner=bool(kf in (0, len(fs) - 1)),
                        tilt_r_star=rs[kt], tilt_gain=tilt[kt], tilt_gain_r0=tilt[0] if np.isfinite(tilt[0]) else np.nan,
                        both_f_star=fs[ib], both_r_star=rs[jb], both_gain=W[ib, jb] - W0,
                        gibbs_f=1 / a.rho if a.rho > 0 else np.inf, gibbs_r=a.c_e))
        curves[(a.tier, a.group)] = dict(rs=rs, fs=fs, single=single, tilt=tilt, sharp=sharp, c_e=a.c_e, rho=a.rho)
    S = pd.DataFrame(out)
    write_merge(S, "v2x_rob_twolever_summary", f"Two levers at the estimated (c_e, rho) ({frac:.0%} authors)",
                "Gains in utils per decision relative to today (f = 1, r = 1). single = the one lever c (f = 1); "
                "single_tilt_part = what the same r gives at today's dispersion H (f adjusted), single_sharp_part = the "
                "rest (sharper or flatter choices). sharp = f only (r = 1). tilt = r at today's dispersion: the rho term "
                "is constant, so tilt_gain depends on c_e only. both = best (f, r) on the grid. Theory (Gibbs): the "
                "best (f, r) is (1/rho, c_e) and the best tilt at fixed dispersion is r = c_e; the grid replay gives the "
                "sizes. Grids: f 0.25-16 (log2 step 0.25), r 0-2 step 0.1.", keys=("frac",))
    return S, curves


# ---------------------------------------------------------------- thresholds
def replay_deltas(frac):
    """{(tier, group): (dB, dS, dH)} = X(c = 0) - X(c = 1), mean over seeds; groups of v2x_replay and v2x_replay_ret."""
    out = {}
    for fn in ("v2x_replay.csv", "v2x_replay_ret.csv"):
        D = pd.read_csv(T / fn)
        if "thin" in D:
            D = D[D.thin == 1]
        fr = frac if (D.frac == frac).any() else 0.5
        D = D[(D.frac == fr) & D.c.isin([0.0, 1.0])]
        D = pd.concat([D, D[D.tier == "Q3"].assign(tier="Q2")], ignore_index=True)
        M = D.groupby(["tier", "group", "c"])[["E_B", "E_S", "H"]].mean()
        for (tier, g), x in M.groupby(level=[0, 1]):
            x = x.droplevel([0, 1])
            if 0.0 in x.index and 1.0 in x.index:
                out.setdefault((tier, g), tuple((x.loc[0.0] - x.loc[1.0]).to_numpy()))
    return out


def seed_mean(E, keys):
    g = E.groupby(keys)
    A = g[["c_e", "rho"]].mean()
    A["v_ce"] = g.c_e_se.apply(lambda s: float(np.mean(s ** 2)))
    A["v_rho"] = g.rho_se.apply(lambda s: float(np.mean(s ** 2)))
    A["cov"] = g.cov_ce_rho.mean()
    return A.reset_index()


def ruler_range(E):
    """rho = m / k_x for x in S, F, R, A (new-candidate coefficients), seed means: min and max."""
    out = {}
    for (tier, g), d in E.groupby(["tier", "group"]):
        vals = []
        for _, r in d.iterrows():
            m = r.get(f"b_{tier}_oCF")
            vals.append([m / r.get(f"b_{tier}_{x}") for x in "SFRA"])
        v = np.nanmean(np.array(vals, float), 0)
        out[(tier, g)] = (float(np.nanmin(v)), float(np.nanmax(v)))
    return out


def estimate_cells(frac):
    """All measured cells: source, tier, cell, replay group, c_e, rho, (co)variances, ruler range."""
    rows = []
    E = pd.read_csv(T / f"v2x_est_{frac}_full.csv")
    E = E[E.spec == "main"]
    rr = ruler_range(E)
    for _, a in seed_mean(E, ["tier", "group"]).iterrows():
        rows.append(dict(source="main", tier=a.tier, cell=a.group, rgroup=a.group, **a[["c_e", "rho", "v_ce", "v_rho",
                                                                                         "cov"]].to_dict(),
                         rho_ruler_min=rr[(a.tier, a.group)][0], rho_ruler_max=rr[(a.tier, a.group)][1]))
    Hh = pd.read_csv(T / "v2x_repr_hetero.csv")
    Hh = Hh[Hh.frac == frac]
    if len(Hh):
        for _, a in seed_mean(Hh, ["tier", "cell"]).iterrows():
            rows.append(dict(source="activity" if a.cell.startswith("activity") else "author-weighted", tier=a.tier,
                             cell=a.cell, rgroup=a.cell if a.cell.startswith("activity") else "all",
                             **a[["c_e", "rho", "v_ce", "v_rho", "cov"]].to_dict()))
    for src, fn in (("nested", f"v2x_rob_nested_{tag(frac)}.csv"), ("out-of-time", f"v2x_rob_oot_{tag(frac)}.csv"),
                    ("plan-A reweighted", f"v2x_rob_reweight_{tag(frac)}.csv")):
        if (T / fn).exists():
            E_ = pd.read_csv(T / fn)
            if "lam_old" in E_:  # nested: drop degenerate fits (a lambda at its lower bound)
                E_ = E_[np.minimum(E_.lam_old, E_.lam_new) >= 0.01]
            for _, a in seed_mean(E_, ["tier", "group"]).iterrows():
                rows.append(dict(source=src, tier=a.tier, cell=a.group, rgroup=a.group,
                                 **a[["c_e", "rho", "v_ce", "v_rho", "cov"]].to_dict()))
    return pd.DataFrame(rows)


def part_threshold(frac):
    dl = replay_deltas(frac)
    Cl = estimate_cells(frac)
    rng = np.random.default_rng(0)
    out = []
    for _, a in Cl.iterrows():
        if (a.tier, a.rgroup) not in dl:
            continue
        dB, dS, dH = dl[(a.tier, a.rgroup)]
        thr = (-dB - a.c_e * dS) / dH
        cov = np.array([[a.v_ce, a["cov"]], [a["cov"], a.v_rho]])
        dr = rng.multivariate_normal([a.c_e, a.rho], cov, size=4000)
        p_ex = float((dr[:, 1] > (-dB - dr[:, 0] * dS) / dH).mean())
        rec = dict(frac=frac, source=a.source, tier=a.tier, cell=a.cell, c_e=a.c_e, c_e_se=np.sqrt(a.v_ce), rho=a.rho,
                   rho_se=np.sqrt(a.v_rho), rho_hi=a.rho + 1.96 * np.sqrt(a.v_rho), rho_threshold=thr,
                   margin=thr - (a.rho + 1.96 * np.sqrt(a.v_rho)), p_rho_above_threshold=p_ex,
                   ce_any=(dB + dH) / (-dS), dB=dB, dS=dS, dH=dH, d_W_c0=dB + a.c_e * dS + a.rho * dH)
        if a.source == "main":
            rec.update(rho_ruler_min=a.rho_ruler_min, rho_ruler_max=a.rho_ruler_max,
                       margin_ruler=thr - a.rho_ruler_max)
        out.append(rec)
    write_merge(pd.DataFrame(out), "v2x_rob_threshold", f"Does removing popularity ever pay? rho threshold per measured "
                f"cell ({frac:.0%} authors)",
                "W(0) - W(1) = dB + c_e dS + rho dH with dX = X(c = 0) - X(c = 1) from the logsum replay (seed means; Q2 = "
                "Q3 replay). Removing popularity raises welfare only if rho > rho_threshold = (-dB - c_e dS) / dH. margin "
                "= threshold - upper 95% bound of rho; p_rho_above_threshold over 4000 draws of (c_e, rho). ce_any = c_e "
                "above which no rho <= 1 makes removal pay. rho_ruler_* = rho = m / k_x over the four new-candidate "
                "coefficients (S, F, R, A). d_W_c0 = W(0) - W(1) at the estimate.", keys=("frac",))


# ---------------------------------------------------------------- returners only
def part_returner(frac):
    import v2_experience_welfare as VW
    D = pd.read_csv(T / "v2x_replay_ret.csv")
    fr = frac if (D.frac == frac).any() else 0.5
    D = D[D.frac == fr]
    D = pd.concat([D, D[D.tier == "Q3"].assign(tier="Q2")], ignore_index=True)
    D = D.groupby(["tier", "group", "c"], as_index=False)[["E_B", "E_S", "H", "choices"]].mean()
    srcs = {"main": VW.estimates(frac).set_index(["tier", "group"])}
    fn = T / f"v2x_rob_reweight_{tag(frac)}.csv"
    if fn.exists():
        srcs["plan-A reweighted"] = seed_mean(pd.read_csv(fn), ["tier", "group"]).rename(
            columns={"cov": "c_ce_rho"}).set_index(["tier", "group"])
    rng = np.random.default_rng(0)
    out = []
    for src, A in srcs.items():
        for tier in ("Q0", "Q2", "Q3"):
            Dt = D[D.tier == tier]
            cg = np.sort(Dt.c.unique())
            i1 = int(np.argmin(np.abs(cg - 1)))

            def W(P):
                tot, n = np.zeros(len(cg)), 0
                for g, (ce, rho) in P.items():
                    d = Dt[Dt.group == f"{g} | returner"].sort_values("c")
                    tot += d.choices.iloc[0] * (d.E_B.to_numpy() + ce * d.E_S.to_numpy() + rho * d.H.to_numpy())
                    n += d.choices.iloc[0]
                w = tot / n
                return w - w[i1]
            P = {g: (A.loc[(tier, g)].c_e, A.loc[(tier, g)].rho) for g in VX.GN}
            dW = W(P)
            k = int(np.argmax(dW))
            cs = []
            for _ in range(500):
                Pd = {}
                for g in VX.GN:
                    a = A.loc[(tier, g)]
                    Pd[g] = tuple(rng.multivariate_normal([a.c_e, a.rho], [[a.v_ce, a.c_ce_rho], [a.c_ce_rho, a.v_rho]]))
                cs.append(cg[int(np.argmax(W(Pd)))])
            cs = np.array(cs)
            out.append(dict(frac=frac, replay_frac=fr, source=src, tier=tier, c_star=float(cg[k]), gain=float(dW[k]),
                            d_W_c0=float(dW[0]), c_star_lo=float(np.percentile(cs, 2.5)),
                            c_star_hi=float(np.percentile(cs, 97.5)), p_cstar_below1=float((cs < 1).mean())))
    write_merge(pd.DataFrame(out), "v2x_rob_returner", f"Welfare verdict for returning authors only ({frac:.0%} authors)",
                "Population = plan-A choices of authors with at least one repeat decision (their (c_e, rho) is measured "
                "on their own behaviour); type-specific estimates (main, or plan-A reweighted), choice-weighted. c* range "
                "over 500 draws of the type estimates.", keys=("frac",))


# ---------------------------------------------------------------- figures
def part_figs(frac):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    # ---- robustness forest
    Cl = estimate_cells(frac)
    SRC = {"main": ("conditional logit (main)", INK), "nested": ("nested logit, old vs new", "#257de0"),
           "plan-A reweighted": ("reweighted to the plan-A mix", "#f2a600"),
           "out-of-time": ("holdout period", "#ee7fac")}
    fig, axs = plt.subplots(2, 3, figsize=(10.2, 4.8), constrained_layout=True, sharey=True)
    for j, tier in enumerate(VX.TIERS):
        for i, (par, ref) in enumerate((("c_e", 1.0), ("rho", 1.0))):
            ax = axs[i, j]
            for k, (src, (lab, col)) in enumerate(SRC.items()):
                d = Cl[(Cl.source == src) & (Cl.tier == tier)].set_index("cell").reindex(GROUPS)
                y = np.arange(len(GROUPS)) - 0.27 + 0.18 * k
                v = d[par].to_numpy(float)
                se = np.sqrt(d["v_ce" if par == "c_e" else "v_rho"].to_numpy(float))
                ax.errorbar(v, y, xerr=1.96 * se, fmt="o", ms=3, color=col, lw=0.8, label=lab)
            ax.axvline(0, color=MUTED, lw=0.5)
            ax.axvline(ref, color=MUTED, lw=0.5, ls=":")
            ax.set_yticks(range(len(GROUPS)))
            ax.set_yticklabels(GROUPS)
            ax.invert_yaxis()
            ax.set_title(f"{tier}: {'c_e (popularity weight surviving use)' if par == 'c_e' else 'rho'}", loc="left",
                         fontsize=7)
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Robustness of c_e and rho: model, weights and period ({frac:.0%} authors; seed means, 95% CI)",
                 x=0.01, ha="left", fontsize=7.5)
    fig.savefig(FIG / f"fig_exp_robust_{tag(frac)}.png", dpi=220, bbox_inches="tight")
    print("saved", FIG / f"fig_exp_robust_{tag(frac)}.png")
    plt.close(fig)
    # ---- threshold figure
    Th = pd.read_csv(T / "v2x_rob_threshold.csv")
    Th = Th[Th.frac == frac]
    order = [("main", g) for g in GROUPS] + [("activity", f"activity {a}") for a in ["2-3", "4-10", "11-50", "51+"]] + \
        [("author-weighted", "author-weighted")] + [("plan-A reweighted", g) for g in GROUPS] + \
        [("nested", "all"), ("out-of-time", "all")]
    have = set(zip(Th.source, Th.cell))
    order = [k for k in order if k in have]
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 0.6 + 0.24 * len(order)), constrained_layout=True, sharey=True)
    for ax, tier in zip(axs, VX.TIERS):
        d = Th[Th.tier == tier].set_index(["source", "cell"])
        labs = []
        for y, key in enumerate(order):
            labs.append(f"{key[1]}" if key[0] in ("main", "activity", "author-weighted") else f"{key[1]} [{key[0]}]")
            if key not in d.index:
                continue
            r = d.loc[key]
            ax.errorbar(r.rho, y, xerr=1.96 * r.rho_se, fmt="o", ms=3, color="#257de0", lw=0.8)
            ax.plot(r.rho_threshold, y, "|", ms=9, mew=1.6, color="#c2291f")
            if key[0] == "main" and np.isfinite(r.get("rho_ruler_max", np.nan)):
                lo_, hi_ = max(r.rho_ruler_min, -0.45), min(r.rho_ruler_max, 1.45)
                ax.plot([lo_, hi_], [y + 0.25, y + 0.25], color="#257de0", lw=0.6, alpha=0.6)
                if r.rho_ruler_max > 1.45 or r.rho_ruler_min < -0.45:
                    ax.annotate(f"rulers {r.rho_ruler_min:.1f} to {r.rho_ruler_max:.1f}", (hi_, y + 0.25),
                                xytext=(2, -2), textcoords="offset points", fontsize=5, color="#257de0")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(labs, fontsize=6)
        ax.invert_yaxis()
        ax.axvline(0, color=MUTED, lw=0.5)
        ax.axvline(1, color=MUTED, lw=0.5, ls=":")
        ax.set_xlim(-0.5, 1.5)
        ax.set_xticks([-0.5, 0, 0.5, 1, 1.5])
        ax.set_xlabel("rho")
        ax.set_title(tier, loc="left", fontsize=7)
    axs[0].plot([], [], "o", color="#257de0", label="estimated rho (95% CI; thin line = range over the four rulers)")
    axs[0].plot([], [], "|", ms=9, mew=1.6, color="#c2291f", label="threshold: above it, removing popularity pays")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(f"Removing popularity (c = 0) lowers welfare wherever the estimate lies left of the red mark "
                 f"({frac:.0%} authors)", x=0.01, ha="left", fontsize=7.5)
    fig.savefig(FIG / f"fig_exp_threshold_{tag(frac)}.png", dpi=220, bbox_inches="tight")
    print("saved", FIG / f"fig_exp_threshold_{tag(frac)}.png")
    plt.close(fig)
    # ---- two levers
    if not (T / "v2x_rob_twolever.csv").exists():
        return
    S, curves = twolever_summary(frac)
    if not curves:
        return
    TCOL = {"Q0": "#257de0", "Q2": "#f2a600", "Q3": "#ee7fac"}
    fig, axs = plt.subplots(1, 4, figsize=(10.2, 2.9), constrained_layout=True)
    for ax, g in zip(axs, GROUPS):
        for tier in VX.TIERS:
            c = curves.get((tier, g))
            if c is None:
                continue
            ax.plot(c["rs"], c["single"], color=TCOL[tier], lw=1.0, ls="--")
            ax.plot(c["rs"], c["tilt"], color=TCOL[tier], lw=1.3, label=tier)
            ax.axvline(c["c_e"], color=TCOL[tier], lw=0.5, ls=":")
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.axvline(1, color=MUTED, lw=0.5)
        ax.set_title(g, loc="left", fontsize=7)
        ax.set_xlabel("popularity weight relative to the rest, r")
    axs[0].set_ylabel("welfare change vs today (utils per decision)")
    axs[0].plot([], [], color=MUTED, ls="--", label="one lever (c = r): dispersion moves too")
    axs[0].plot([], [], color=MUTED, label="tilt at today's dispersion (rho-free)")
    axs[0].plot([], [], color=MUTED, ls=":", label="estimated c_e")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=6, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Two levers at the estimated (c_e, rho) ({frac:.0%} authors). Dashed: the one lever c, which also changes "
                 f"how dispersed choices are. Solid: popularity weight at today's dispersion", x=0.01, ha="left",
                 fontsize=7.5)
    fig.savefig(FIG / f"fig_exp_twolever_{tag(frac)}.png", dpi=220, bbox_inches="tight")
    print("saved", FIG / f"fig_exp_twolever_{tag(frac)}.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=["nested", "oot", "reweight", "twolever", "threshold", "returner", "figs"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    if a.part == "nested":
        part_nested(a.fracs, a.seeds)
    elif a.part == "oot":
        part_oot(a.fracs, a.seeds)
    elif a.part == "reweight":
        part_reweight(a.fracs, a.seeds)
    elif a.part == "twolever":
        part_twolever(a.fracs, a.seeds)
    elif a.part == "threshold":
        part_threshold(a.fracs[0])
    elif a.part == "returner":
        part_returner(a.fracs[0])
    else:
        part_figs(a.fracs[0])
