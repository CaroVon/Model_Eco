"""Logsum welfare of the three worlds and the FE bounds on the welfare side (2026-12-09, extended 2026-12-10).

Worlds as in the closed loop (v2_grow.world_weights): world 1 = the popularity group only (with the hinge terms), world
3 = quality + demand match + the threshold and visibility terms (W_FIT_KEEP); everything else (social signals, self-
supply, habit) is zero. World 2 = the estimated model (c = 1). The replay's own c = 0 point keeps self-supply and
habit ("world 3, replay definition"); both are reported.
Welfare-relevant utility (fixed across worlds), B0 = every non-social term at the estimated weights, O = phi - q_ext:
    Q0    V^e = B0 + c_e Soc                       K_HINGE, no hub FE
    Q2    V^e = B0 + q_ext + o_w O + c_e Soc        K_HINGE_FE; o_w = 0 (only the externally explained FE is quality)
    Q2s   as Q2 with o_w = the cell's surviving share of O in repeat decisions, (k_O + D_O)/k_O
    Q2p   V^e = B0 + q_ext + c_e (Soc + O)          O counted as popularity (scaled by c in decisions, valued at c_e;
                                                    c_e, rho re-estimated with O inside the S index, tier Q2p)
    Q3    V^e = B0 + phi + c_e Soc                  hub FE = quality
    Q3p   V^e = B0 + c_e (Soc + phi)                hub FE = popularity (tier Q3p)
    Q2shr, Q3shr  as Q2, Q3 with the hub FE shrunk toward q_ext by its reliability, in decisions and welfare (appendix)
    W = E_p[V^e] + rho H,  H = ln sum exp(V^d - ln pi) - E_p[V^d]
Decision utility V^d by family: c grid (Q0: B0 + c Soc; FE / FEshr: B0 + phi + c Soc; Q3p: B0 + c (Soc + phi); Q2p:
B0 + q_ext + c (Soc + O)); world 1 = the popularity group (+ phi in Q3p, + O in Q2p); world 3 = fit + visibility (+ phi
for Q3, + q_ext for Q2 / Q2p, no FE in Q3p).
Break-even o_w*: W is linear in o_w, so for every cell the value of o_w below which removing popularity pays (Q2).
Evidence on o_w: the cell's own surviving share (Q2s), the informed developers' share (experienced individuals +
organizations, after Bronnenberg et al. 2015) and the outcome-based share b_O / b_qext from the parents' real outcomes.
--part est      repeat-decision estimates for --tiers (Q2p, Q2 with o_w, Q3p) -> v2x_rob_tiers_<frac>
                (Q3p of 2026-12-09 is in v2x_rob_q3p_<frac>)
--part outcome  hub-level regressions of the parents' real outcomes on q_ext and O -> v2x_rob_ow_outcome
--part replay   E_B0, E_Soc, E_phi, E_qext, H per family x scenario x group -> v2x_rob_worlds_replay (--families)
--part summary  -> v2x_rob_worlds_<frac>, v2x_rob_worlds_pop_<frac>, v2x_rob_ow_<frac>,
                fig_exp_worlds_<frac>, fig_exp_fe_bounds_<frac>, fig_exp_ow_<frac>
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
C_GRID = np.round(np.arange(0.0, 2.0001, 0.05), 2)
GROUPS = ["all"] + VX.GN
ACTS = ["2-3", "4-10", "11-50", "51+"]
INF = "informed (experienced + organizations)"
FAMILIES = ["Q0", "FE", "Q3p", "Q2p", "FEshr"]
TIERS_W = ["Q0", "Q2", "Q2s", "Q2p", "Q3", "Q3p", "Q2shr", "Q3shr"]
FAMILY = {"Q0": "Q0", "Q2": "FE", "Q2s": "FE", "Q3": "FE", "Q3p": "Q3p", "Q2p": "Q2p", "Q2shr": "FEshr", "Q3shr": "FEshr"}
W3 = {"Q0": "W3", "Q2": "W3_Q2", "Q2s": "W3_Q2", "Q3": "W3_Q3", "Q3p": "W3", "Q2p": "W3", "Q2shr": "W3_Q2",
      "Q3shr": "W3_Q3"}
TITLE = {"Q0": "Q0: world 3 quality = benchmark only\n(lower bound)",
         "Q2": "Q2: world 3 quality = benchmark\n+ explained hub FE",
         "Q2s": "Q2s: quality Q2, rest of FE\nat its own surviving share",
         "Q2p": "Q2p: quality Q2,\nrest of FE = popularity",
         "Q3": "Q3: world 3 quality = benchmark\n+ all hub FE (upper bound)",
         "Q3p": "Q3p: hub FE = popularity\n(world 3 quality Q0)",
         "Q2shr": "Q2shr: Q2, FE shrunk\n(appendix)", "Q3shr": "Q3shr: Q3, FE shrunk\n(appendix)"}
INK, MUTED = "#191919", "#666666"


def tag(frac):
    return f"{frac:g}"


# ---------------------------------------------------------------- estimates for the new tiers
def part_est(fracs, seeds, tiers):
    import v2_experience_repr as VR
    ch, ndec, AT, Cx, ret = VR.author_tables()
    RA, CA = VX.load_all()
    allc = list(dict.fromkeys(c for t in tiers for c in VX.design_cols(t, "main")))
    for fr in fracs:
        out = []
        for sd in seeds:
            R, C = VX.subsample(RA, CA, fr, sd)
            D = VX.to_data(R, allc)
            author = C.author.reindex(D.choice_ids).to_numpy()
            grp = C.group.reindex(D.choice_ids).to_numpy()
            act = pd.Series(author).map(ndec).fillna(1).astype(int).map(VR.act_label).to_numpy()
            cells = [(g, None if g == "all" else (grp == g)) for g in GROUPS] + \
                [(INF, np.isin(grp, VX.GN[1:]))] + [(f"activity {a}", act == a) for a in ACTS]
            for tier in tiers:
                cols = VX.design_cols(tier, "main")
                for name, m in cells:
                    w = None if m is None else m.astype(np.float64)
                    if w is not None and w.sum() < 200:
                        continue
                    r = VX.fit_one(D, cols, author, w=w)
                    s = VX.summarise(r, cols, tier)
                    rec = dict(frac=fr, seed=sd, tier=tier, group=name,
                               decisions=int(D.n if m is None else m.sum()),
                               **{k: s[k] for k in ("c_e", "c_e_se", "rho", "rho_se", "f_old", "f_old_se", "cov_ce_rho")})
                    if tier == "Q2":  # surviving share of the unexplained FE O in repeat decisions
                        iO, ioO = cols.index("Q2_O"), cols.index("Q2_oO")
                        v, cv = VX.delta(lambda b: (b[iO] + b[ioO]) / b[iO], r["coef"], r["cov_cl"])
                        rec.update(o_w=float(v[0]), o_w_se=float(np.sqrt(max(cv[0, 0], 0))), k_O=r["coef"][iO])
                    out.append(rec | {k: v for k, v in s.items() if k.startswith(("b_", "se_"))})
                    VX.log(f"{tier} {fr} {sd} {name[:20]:20s}: c_e {s['c_e']:.3f} ({s['c_e_se']:.3f}) rho "
                           f"{s['rho']:.3f} ({s['rho_se']:.3f})" + (f" o_w {rec['o_w']:.3f} ({rec['o_w_se']:.3f})"
                                                                     if tier == "Q2" else ""))
            del D
        write_merge(pd.DataFrame(out), f"v2x_rob_tiers_{tag(fr)}", f"Repeat-decision estimates for the FE welfare tiers "
                    f"({fr:.0%} authors)", "Main specification. Q2p: the externally explained hub FE in the fit index, "
                    "the unexplained part O = phi - q_ext in the S index. Q2: O as its own index; o_w = (k_O + D_O)/k_O "
                    "= surviving share of O in repeat decisions (delta-method SE, author-clustered). informed = "
                    "experienced individuals + organizations pooled.", keys=("tier",))


# ---------------------------------------------------------------- outcome-based o_w
def part_outcome(nboot=2000):
    import v2_bounds as VB
    K = pickle.load(open(VX.CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))["K_HINGE_FE"]
    fe = np.asarray(K["fe"], np.float64)
    qx = np.load(VX.CDIR / "v2_mech" / "q_ext_hinge.npy")
    Tb = VB.fe_table()
    Tb["phi"], Tb["qx"] = fe[Tb.fe.to_numpy()], qx[Tb.fe.to_numpy()]
    Tb["O"] = Tb.phi - Tb.qx
    PO = pd.read_parquet(VX.CDIR / "v2_mech" / "parent_outcomes.parquet").set_index("parent")
    prior = pickle.load(open(VX.CDIR / "v2_mech" / "parent_outcomes_prior.pkl", "rb"))
    rng = np.random.default_rng(0)
    out = []
    for name in ("stay", "child"):
        d = Tb.join(PO[[f"{name}_sum", f"{name}_n"]], on="node")
        d = d.dropna(subset=["v2_avg", "redistributor", "lparams", f"{name}_n"])
        d = d[d[f"{name}_n"] > 0]
        y = (d[f"{name}_sum"] / d[f"{name}_n"]).to_numpy()
        pr = prior[name]
        w = 1.0 / (pr["sig2"] / d[f"{name}_n"].to_numpy() + pr["tau2"])  # efficient weight for a parent's mean outcome
        for spec, extra in (("q_ext + O", []), ("q_ext + O + size, redistributor", ["lparams", "redistributor"])):
            X = np.column_stack([np.ones(len(d)), d.qx, d.O] + [d[c] for c in extra])

            def fit(ix):
                sw = np.sqrt(w[ix])
                b, *_ = np.linalg.lstsq(X[ix] * sw[:, None], y[ix] * sw, rcond=None)
                return b[1], b[2]
            bq, bo = fit(np.arange(len(d)))
            B = np.array([fit(rng.integers(0, len(d), len(d))) for _ in range(nboot)])
            ratio = B[:, 1] / B[:, 0]
            out.append(dict(outcome=name, spec=spec, hubs=len(d), adoptions=int(d[f"{name}_n"].sum()), b_qext=bq,
                            b_qext_lo=np.percentile(B[:, 0], 2.5), b_qext_hi=np.percentile(B[:, 0], 97.5), b_O=bo,
                            b_O_lo=np.percentile(B[:, 1], 2.5), b_O_hi=np.percentile(B[:, 1], 97.5), o_w=bo / bq,
                            o_w_lo=np.percentile(ratio, 2.5), o_w_hi=np.percentile(ratio, 97.5),
                            p_bqext_pos=float(np.mean(B[:, 0] > 0)), sd_qext=float(d.qx.std()), sd_O=float(d.O.std())))
            print(out[-1], flush=True)
    write(pd.DataFrame(out), "v2x_rob_ow_outcome", "Outcome-based value of the unexplained hub FE: parents' real "
          "outcomes on the externally explained (q_ext) and the unexplained (O) part of the K_HINGE_FE hub FE",
          "Hubs covered by the Open LLM Leaderboard v2. Outcome = the parent's mean real outcome over its plan-A first "
          "adoptions (stay: the author's next decision reuses the parent; child: log(1 + children within 180 days)), "
          "WLS with weight 1/(sig2/n + tau2). o_w = b_O / b_qext = value of a decision util of O relative to a "
          "decision util of q_ext. 95% percentile CIs from a hub bootstrap; uninformative when b_qext's CI covers 0.")


# ---------------------------------------------------------------- replay
def shrink_phi(phi, qx):
    """Hub FE shrunk toward q_ext by its reliability tau2 / (tau2 + var_h), var_h = sampling variance of the hub FE
    (clogit hub FE of v2_est, the K_HINGE_FE FE has no stored SE; the hubs are the same) -> (phi_s, mean reliability)."""
    import v2_bounds as VB
    Tb = VB.fe_table()
    v = Tb["var"].to_numpy(np.float64)
    tau2 = max(float(np.var(Tb.phi.to_numpy()) - np.mean(v)), 1e-6)
    lam = np.zeros(len(phi))
    lam[Tb.fe.to_numpy()] = tau2 / (tau2 + v)
    return qx + lam * (phi - qx), float(lam[1:].mean())


def kernel_arrays(R, M, fe_on):
    import v2_mech as VM
    from v2_grow import W_FIT_KEEP
    from hfpa.features.groups import GROUPS5
    feats = list(M["feats"])
    coef = dict(zip(feats, M["coef"]))
    X = R[feats].to_numpy(np.float64)
    w0 = VM.replay_weights(feats, coef, 0.0, 1.0)
    ws = VM.replay_weights(feats, coef, 1.0, 1.0) - w0
    pop = set(GROUPS5["pop"]) | set(VM.HINGE)
    keep3 = set(GROUPS5["qual"]) | set(GROUPS5["match"]) | set(W_FIT_KEEP)
    w1 = np.array([coef[f] if f in pop else 0.0 for f in feats])
    w3 = np.array([coef[f] if f in keep3 else 0.0 for f in feats])
    return X @ w0, X @ ws, X @ w1, X @ w3


def stats(vd, starts, lens, lq, parts):
    v = vd - lq
    mx = np.maximum.reduceat(v, starts)
    e = np.exp(v - np.repeat(mx, lens))
    s = np.add.reduceat(e, starts)
    p = e / np.repeat(s, lens)
    L = mx + np.log(s)
    out = {k: np.add.reduceat(p * x, starts) for k, x in parts.items()}
    out["H"] = L - np.add.reduceat(p * vd, starts)
    return out


def scenarios(fam, B0, soc, d1, d3, phi, qx):
    """(scenario, c, V^d) for a decision family."""
    O = phi - qx
    if fam == "Q0":
        return [(f"c={c:.2f}", c, B0 + c * soc) for c in C_GRID] + [("W1", np.nan, d1), ("W3", np.nan, d3)]
    if fam in ("FE", "FEshr"):
        return [(f"c={c:.2f}", c, B0 + phi + c * soc) for c in C_GRID] + \
            [("W1", np.nan, d1), ("W3_Q3", np.nan, d3 + phi), ("W3_Q2", np.nan, d3 + qx)]
    if fam == "Q3p":
        return [(f"c={c:.2f}", c, B0 + c * (soc + phi)) for c in C_GRID] + [("W1", np.nan, d1 + phi), ("W3", np.nan, d3)]
    if fam == "Q2p":
        return [(f"c={c:.2f}", c, B0 + qx + c * (soc + O)) for c in C_GRID] + \
            [("W1", np.nan, d1 + O), ("W3", np.nan, d3 + qx)]
    raise ValueError(fam)


def part_replay(fracs, seeds, families):
    import v2_experience_repr as VR
    import v2_mech as VM
    from v2_explore import subsample
    ch_, ndec, AT, Cx, ret = VR.author_tables()
    rows, ch = load_rows(VX.SPEC, "planA")
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(VM.HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(VX.CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))
    qx_all = np.load(VX.CDIR / "v2_mech" / "q_ext_hinge.npy")
    fe_all = np.asarray(K["K_HINGE_FE"]["fe"], np.float64)
    if "FEshr" in families:
        fes_all, rel = shrink_phi(fe_all, qx_all)
        VX.log(f"FE shrinkage: mean reliability {rel:.3f}")
    for fr in fracs:
        out = []
        for sd in seeds:
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            au = ch.author.reindex(cid[starts])
            grp, isr = au.map(AT).to_numpy(), au.isin(ret).to_numpy()
            act = au.map(ndec).fillna(1).astype(int).map(VR.act_label).to_numpy()
            gsel = {"all": np.ones(len(starts), bool)} | {g: grp == g for g in VX.GN} | {INF: np.isin(grp, VX.GN[1:])}
            for g in VX.GN:
                gsel[f"{g} | returner"] = (grp == g) & isr
                gsel[f"{g} | never returns"] = (grp == g) & ~isr
            for a in ["1"] + ACTS:
                gsel[f"activity {a}"] = act == a
            lq = R.log_q.to_numpy(np.float64)
            fid = R.fe.to_numpy()
            qx = qx_all[fid]
            for fam in families:
                M = K["K_HINGE" if fam == "Q0" else "K_HINGE_FE"]
                B0, soc, d1, d3 = kernel_arrays(R, M, fam != "Q0")
                phi = np.zeros(len(R)) if fam == "Q0" else (fes_all if fam == "FEshr" else fe_all)[fid]
                parts = {"E_B0": B0, "E_soc": soc, "E_phi": phi, "E_qx": qx}
                for name, c, vd in scenarios(fam, B0, soc, d1, d3, phi, qx):
                    st = stats(vd, starts, lens, lq, parts)
                    for g, m in gsel.items():
                        if m.sum():
                            out.append(dict(frac=fr, seed=sd, family=fam, scenario=name, c=c, group=g,
                                            choices=int(m.sum()), **{k: float(x[m].mean()) for k, x in st.items()}))
                VX.log(f"replay {fr} {sd} {fam} done")
            del R
        write_merge(pd.DataFrame(out), "v2x_rob_worlds_replay", "Logsum replay of the worlds and the c grid by decision "
                    "family (Q0 = K_HINGE; FE = K_HINGE_FE; Q3p = hub FE as popularity; Q2p = unexplained FE as "
                    "popularity; FEshr = FE shrunk toward q_ext)", "Per choice-group means of E_p[B0], E_p[Soc], "
                    "E_p[phi] (FEshr: shrunk phi), E_p[q_ext] and H. W1 / W3 = worlds 1 / 3 as in the closed loop "
                    "(W3_Q3: + hub FE, W3_Q2: + externally explained FE).", keys=("frac", "family"))


# ---------------------------------------------------------------- summary
def lin(r, tier, ow):
    """W = base + c_e * s + rho * H for one replay row."""
    O = r.E_phi - r.E_qx
    if tier == "Q0":
        return r.E_B0, r.E_soc
    if tier in ("Q2", "Q2s", "Q2shr"):
        return r.E_B0 + r.E_qx + ow * O, r.E_soc
    if tier in ("Q3", "Q3shr"):
        return r.E_B0 + r.E_phi, r.E_soc
    if tier == "Q3p":
        return r.E_B0, r.E_soc + r.E_phi
    if tier == "Q2p":
        return r.E_B0 + r.E_qx, r.E_soc + O
    raise ValueError(tier)


def welfare(r, tier, ce, rho, ow=0.0):
    b, s = lin(r, tier, ow)
    return b + ce * s + rho * r.H


def read_opt(name):
    f = T / f"{name}.csv"
    return pd.read_csv(f) if f.exists() else None


def estimates(frac):
    """{(tier, cell): dict(c_e, rho, v_ce, v_rho, cov, ow, ow_se)}."""
    E = pd.read_csv(T / f"v2x_est_{frac}_full.csv")
    E = E[E.spec == "main"]
    Hh = pd.read_csv(T / "v2x_repr_hetero.csv")
    Hh = Hh[(Hh.frac == frac) & Hh.cell.str.startswith("activity")].rename(columns={"cell": "group"})
    P3 = read_opt(f"v2x_rob_q3p_{tag(frac)}")
    TT = read_opt(f"v2x_rob_tiers_{tag(frac)}")
    out = {}

    def add(tier, df, ow_col=False):
        for g, d in df.groupby("group"):
            out[(tier, g)] = dict(c_e=d.c_e.mean(), rho=d.rho.mean(), v_ce=float(np.mean(d.c_e_se ** 2)),
                                  v_rho=float(np.mean(d.rho_se ** 2)), cov=d.cov_ce_rho.mean(),
                                  ow=float(d.o_w.mean()) if ow_col else 0.0,
                                  ow_se=float(np.sqrt(np.mean(d.o_w_se ** 2))) if ow_col else np.nan)
    for tier in ("Q0", "Q2", "Q3"):
        add(tier, pd.concat([E[E.tier == tier], Hh[Hh.tier == tier]], ignore_index=True))
    add("Q2shr", pd.concat([E[E.tier == "Q2"], Hh[Hh.tier == "Q2"]], ignore_index=True))
    add("Q3shr", pd.concat([E[E.tier == "Q3"], Hh[Hh.tier == "Q3"]], ignore_index=True))
    if TT is not None and (TT.tier == "Q3p").any():
        add("Q3p", TT[TT.tier == "Q3p"])
    elif P3 is not None:  # 2026-12-09 run (25%)
        add("Q3p", P3)
    if TT is not None:
        if (TT.tier == "Q2").any():
            add("Q2s", TT[TT.tier == "Q2"], ow_col=True)
        if (TT.tier == "Q2p").any():
            add("Q2p", TT[TT.tier == "Q2p"])
    return out


def pop_params(A, tier):
    """Population scenarios: name -> {replay group: (c_e, rho, o_w)}."""
    sc = {}
    if all((tier, g) in A for g in VX.GN):
        sc["type-specific estimates"] = {f"{g} | {s}": (A[(tier, g)]["c_e"], A[(tier, g)]["rho"], A[(tier, g)]["ow"])
                                         for g in VX.GN for s in ("returner", "never returns")}
    if all((tier, f"activity {a}") in A for a in ACTS):
        acts = {f"activity {a}": (A[(tier, f"activity {a}")]["c_e"], A[(tier, f"activity {a}")]["rho"],
                                  A[(tier, f"activity {a}")]["ow"]) for a in ACTS}
        ow23 = acts["activity 2-3"][2]
        sc["activity-specific; one-decision authors as 2-3"] = acts | {"activity 1": acts["activity 2-3"]}
        for ce0, r0 in ((0.0, 1.0), (1.0, 0.0)):
            sc[f"activity-specific; one-decision authors at ({ce0:g}, {r0:g})"] = acts | {"activity 1": (ce0, r0, ow23)}
    return sc


def part_summary(frac):
    D = pd.read_csv(T / "v2x_rob_worlds_replay.csv")
    D = D[D.frac == frac]
    num = ["E_B0", "E_soc", "E_phi", "E_qx", "H", "choices"]
    D = D.groupby(["family", "scenario", "group"], as_index=False)[num].mean()
    idx = D.set_index(["family", "scenario", "group"])
    have = set(D.family)
    A = estimates(frac)
    rng = np.random.default_rng(0)
    cells_rows, pop_rows = [], []
    tiers = [t for t in TIERS_W if FAMILY[t] in have and any(k[0] == t for k in A)]
    for tier in tiers:
        fam = FAMILY[tier]
        for (t, cell), a in A.items():
            if t != tier or (fam, "c=1.00", cell) not in idx.index:
                continue
            ce, rho, ow = a["c_e"], a["rho"], a["ow"]
            r1, r0 = idx.loc[(fam, "c=1.00", cell)], idx.loc[(fam, "c=0.00", cell)]
            (b1, s1), (b0, s0) = lin(r1, tier, ow), lin(r0, tier, ow)
            w2 = b1 + ce * s1 + rho * r1.H
            thr = -((b0 + ce * s0) - (b1 + ce * s1)) / (r0.H - r1.H)
            dr = rng.multivariate_normal([ce, rho], [[a["v_ce"], a["cov"]], [a["cov"], a["v_rho"]]], 4000)
            p_ex = float(np.mean((b0 - b1) + dr[:, 0] * (s0 - s1) + dr[:, 1] * (r0.H - r1.H) > 0))
            cg = [welfare(idx.loc[(fam, f"c={c:.2f}", cell)], tier, ce, rho, ow) for c in C_GRID]
            rho_hi = rho + 1.96 * np.sqrt(a["v_rho"])
            cells_rows.append(dict(frac=frac, tier=tier, cell=cell, c_e=ce, rho=rho, rho_hi=rho_hi, o_w=ow,
                                   d_W1=welfare(idx.loc[(fam, "W1", cell)], tier, ce, rho, ow) - w2,
                                   d_W3_closed=welfare(idx.loc[(fam, W3[tier], cell)], tier, ce, rho, ow) - w2,
                                   d_W3_replay=welfare(r0, tier, ce, rho, ow) - w2, rho_threshold=thr,
                                   margin=thr - rho_hi, p_removal_pays=p_ex,
                                   c_star=float(C_GRID[int(np.argmax(cg))]), gain=float(max(cg) - w2)))

        def pop(P_, scen, ow_override=None):
            tot, n = 0.0, 0
            for g, (ce, rho, ow) in P_.items():
                r = idx.loc[(fam, scen, g)]
                tot += r.choices * welfare(r, tier, ce, rho, ow if ow_override is None else ow_override)
                n += r.choices
            return tot / n
        for name, P_ in pop_params(A, tier).items():
            w2 = pop(P_, "c=1.00")
            cg = [pop(P_, f"c={c:.2f}") for c in C_GRID]
            pop_rows.append(dict(frac=frac, tier=tier, scenario=name, d_W1=pop(P_, "W1") - w2,
                                 d_W3_closed=pop(P_, W3[tier]) - w2, d_W3_replay=pop(P_, "c=0.00") - w2,
                                 c_star=float(C_GRID[int(np.argmax(cg))]), gain=float(max(cg) - w2)))
    Cw, Pw = pd.DataFrame(cells_rows), pd.DataFrame(pop_rows)
    write(Cw, f"v2x_rob_worlds_{tag(frac)}", f"Welfare of worlds 1 and 3 relative to world 2, and the rho threshold, for "
          f"every measured cell and welfare tier ({frac:.0%} authors)",
          "d_W1 / d_W3_closed = W(world) - W(world 2) in utils per decision, worlds as in the closed loop; d_W3_replay = "
          "the replay's c = 0 (self-supply and habit kept). Tiers: see the module docstring of "
          "scripts/v2_experience_worlds.py (Q0, Q2 [o_w = 0], Q2s [own o_w], Q2p, Q3, Q3p; Q2shr, Q3shr appendix). "
          "margin = threshold - upper 95% bound of rho; p_removal_pays = share of (c_e, rho) draws with W(c = 0) > W(c = 1).")
    write(Pw, f"v2x_rob_worlds_pop_{tag(frac)}", f"Welfare of the worlds for the whole plan-A population ({frac:.0%} "
          "authors)", "Choice-weighted over plan-A choices; type-specific estimates (never-returners take their type's "
          "estimate) or activity-specific estimates (one-decision authors as activity 2-3, or at a corner (c_e, rho)).")
    Ow = break_even(idx, A, frac)
    figs(Cw, Pw, Ow, frac, [t for t in TIERS_W if t in set(Cw.tier)])


def break_even(idx, A, frac):
    """o_w* for Q2 (FE family, Q2 estimates): removing popularity / world 3 / world 1 beats world 2 iff o_w < o_w*,
    for cells and population scenarios; with the evidence on o_w."""
    fam = "FE"
    TT = read_opt(f"v2x_rob_tiers_{tag(frac)}")
    OC = read_opt("v2x_rob_ow_outcome")
    own = {} if TT is None else TT[TT.tier == "Q2"].groupby("group").agg(o_w=("o_w", "mean"), o_w_se=(
        "o_w_se", lambda s: float(np.sqrt(np.mean(s ** 2))))).to_dict("index")
    rows = []

    def solve(d0, d1_):  # d(o) = d0 + o (d1_ - d0); returns o* (removal pays iff o < o* when slope < 0)
        return d0 / (d0 - d1_) if d0 != d1_ else np.nan
    for (t, cell), a in A.items():
        if t != "Q2" or (fam, "c=1.00", cell) not in idx.index:
            continue
        rec = dict(frac=frac, cell=cell, c_e=a["c_e"], rho=a["rho"])
        for col, scen in (("c0", "c=0.00"), ("W3", "W3_Q2"), ("W1", "W1")):
            d = [welfare(idx.loc[(fam, scen, cell)], "Q2", a["c_e"], a["rho"], o) -
                 welfare(idx.loc[(fam, "c=1.00", cell)], "Q2", a["c_e"], a["rho"], o) for o in (0.0, 1.0)]
            rec[f"o_star_{col}"], rec[f"slope_{col}"] = solve(*d), d[1] - d[0]
        rec |= {"o_w_own": own.get(cell, {}).get("o_w", np.nan), "o_w_own_se": own.get(cell, {}).get("o_w_se", np.nan)}
        rows.append(rec)
    for name, P_ in pop_params(A, "Q2").items():
        rec = dict(frac=frac, cell=f"population: {name}")
        for col, scen in (("c0", "c=0.00"), ("W3", "W3_Q2"), ("W1", "W1")):
            d = []
            for o in (0.0, 1.0):
                tot, n = 0.0, 0
                for g, (ce, rho, _) in P_.items():
                    tot += idx.loc[(fam, scen, g)].choices * (welfare(idx.loc[(fam, scen, g)], "Q2", ce, rho, o) -
                                                              welfare(idx.loc[(fam, "c=1.00", g)], "Q2", ce, rho, o))
                    n += idx.loc[(fam, scen, g)].choices
                d.append(tot / n)
            rec[f"o_star_{col}"], rec[f"slope_{col}"] = solve(*d), d[1] - d[0]
        rows.append(rec)
    Ow = pd.DataFrame(rows)
    inf = own.get(INF, {})
    Ow["o_w_informed"], Ow["o_w_informed_se"] = inf.get("o_w", np.nan), inf.get("o_w_se", np.nan)
    if OC is not None:
        for _, r in OC[OC.spec == "q_ext + O"].iterrows():
            if r.p_bqext_pos < 0.975:  # the outcome does not rank the explained FE positively: no yardstick, no o_w
                r = r.copy()
                r[["o_w", "o_w_lo", "o_w_hi"]] = np.nan
            Ow[f"o_w_outcome_{r.outcome}"] = r.o_w
            Ow[f"o_w_outcome_{r.outcome}_lo"], Ow[f"o_w_outcome_{r.outcome}_hi"] = r.o_w_lo, r.o_w_hi
    write(Ow, f"v2x_rob_ow_{tag(frac)}", f"Break-even value of the unexplained hub FE (Q2) and the evidence on it "
          f"({frac:.0%} authors)", "o_star_<x> = value o_w of a decision util of O = phi - q_ext below which world <x> "
          "(c0 = the replay's c = 0, W3 / W1 = closed-loop worlds) beats world 2 (when slope_<x> < 0; slope > 0 "
          "reverses the inequality; o_star < 0 with slope < 0 = world 2 wins for every o_w >= 0). Evidence: o_w_own = the "
          "cell's surviving share of O in repeat decisions; o_w_informed = pooled experienced individuals + "
          "organizations; o_w_outcome_<y> = b_O / b_qext from the parents' real outcomes (v2x_rob_ow_outcome), "
          "NaN unless b_qext > 0 in at least 97.5% of the hub bootstrap draws.")
    return Ow


def figs(Cw, Pw, Ow, frac, tiers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    COL = {"d_W1": "#f47230", "d_W3_closed": "#257de0", "d_W3_replay": "#84b9f3"}
    LAB = {"d_W1": "world 1: popularity only",
           "d_W3_closed": "world 3: fit + quality (quality per panel title; closed-loop definition)",
           "d_W3_replay": "world 3, replay definition: fit + quality, c = 0, self-supply and habit kept"}
    nc = 4
    nr = int(np.ceil(len(tiers) / nc))
    # 1. worlds
    rows = ["type-specific estimates", "activity-specific; one-decision authors as 2-3"] + GROUPS
    fig, axs = plt.subplots(nr, nc, figsize=(10.4, 3.0 * nr), constrained_layout=True, sharey=True, squeeze=False)
    for ax in axs.flat[len(tiers):]:
        ax.set_visible(False)
    for ax, tier in zip(axs.flat, tiers):
        P_ = Pw[Pw.tier == tier].set_index("scenario")
        C_ = Cw[Cw.tier == tier].set_index("cell")
        for y, r in enumerate(rows):
            src = P_ if r in P_.index else (C_ if r in C_.index else None)
            if src is None:
                continue
            for k, (col, c) in enumerate(COL.items()):
                ax.barh(y - 0.27 + 0.27 * k, src.loc[r, col], height=0.25, color=c, label=LAB[col] if y == 2 else None)
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(["population (type estimates)", "population (activity estimates)"] + GROUPS, fontsize=6)
        if ax is axs.flat[0]:  # shared y axis: invert once
            ax.invert_yaxis()
        ax.set_title(TITLE[tier], loc="left", fontsize=7)
        ax.set_xlabel("W(world) - W(world 2), utils")
    h_, l_ = axs.flat[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(f"Developer welfare (logsum) of worlds 1 and 3 relative to world 2, by welfare tier ({frac:.0%} authors)",
                 x=0.01, ha="left", fontsize=7.5)
    fig.savefig(FIG / f"fig_exp_worlds_{tag(frac)}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    # 2. rho against the threshold
    cells = GROUPS + [f"activity {a}" for a in ACTS]
    fig, axs = plt.subplots(nr, nc, figsize=(10.4, 3.1 * nr), constrained_layout=True, sharey=True, squeeze=False)
    for ax in axs.flat[len(tiers):]:
        ax.set_visible(False)
    for ax, tier in zip(axs.flat, tiers):
        C_ = Cw[Cw.tier == tier].set_index("cell")
        for y, cell in enumerate(cells):
            if cell not in C_.index:
                continue
            r = C_.loc[cell]
            ax.errorbar(r.rho, y, xerr=r.rho_hi - r.rho, fmt="o", ms=3, color="#257de0", lw=0.8)
            ax.plot(np.clip(r.rho_threshold, -0.5, 1.6), y, "|", ms=8, mew=1.5, color="#c2291f")
        ax.set_yticks(range(len(cells)))
        ax.set_yticklabels(cells, fontsize=6)
        if ax is axs.flat[0]:  # shared y axis: invert once
            ax.invert_yaxis()
        ax.axvline(0, color=MUTED, lw=0.5)
        ax.axvline(1, color=MUTED, lw=0.5, ls=":")
        ax.set_xlim(-0.5, 1.6)
        ax.set_title(TITLE[tier], loc="left", fontsize=7)
        ax.set_xlabel("rho")
    axs.flat[0].plot([], [], "o", color="#257de0", label="estimated rho (95% CI)")
    axs.flat[0].plot([], [], "|", ms=8, mew=1.5, color="#c2291f", label="threshold: above it, removing popularity pays")
    h_, l_ = axs.flat[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Removing popularity across the FE tiers: estimated rho against the threshold ({frac:.0%} authors)",
                 x=0.01, ha="left", fontsize=7.5)
    fig.savefig(FIG / f"fig_exp_fe_bounds_{tag(frac)}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    # 3. break-even o_w* against the evidence
    O_ = Ow.set_index("cell")
    cl = [c for c in cells + [INF] if c in O_.index] + [c for c in O_.index if c.startswith("population")]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(cl) + 1.2), constrained_layout=True)
    for y, cell in enumerate(cl):
        r = O_.loc[cell]
        for col, mk, c in (("o_star_c0", "|", "#c2291f"), ("o_star_W3", "|", "#257de0"), ("o_star_W1", "|", "#f47230")):
            if r[f"slope_{col[7:]}"] < 0:
                ax.plot(np.clip(r[col], -1.05, 1.6), y, mk, ms=9, mew=1.6, color=c)
        if np.isfinite(r.get("o_w_own", np.nan)):
            ax.errorbar(r.o_w_own, y, xerr=1.96 * r.o_w_own_se, fmt="o", ms=3, color=INK, lw=0.8)
    for k, (col, c, lab) in enumerate((("o_w_informed", "#00b894", "informed developers' surviving share"),
                                        ("o_w_outcome_stay", "#8e5cd9", "outcome-based (stay)"),
                                        ("o_w_outcome_child", "#c98a00", "outcome-based (children)"))):
        if col in Ow and np.isfinite(Ow[col].iloc[0]):
            ax.axvline(Ow[col].iloc[0], color=c, lw=1.0, ls="--", label=lab)
            lo = Ow.get(f"{col}_lo", Ow[col] - 1.96 * Ow.get(f"{col}_se", 0))
            hi = Ow.get(f"{col}_hi", Ow[col] + 1.96 * Ow.get(f"{col}_se", 0))
            ax.axvspan(max(lo.iloc[0], -1.05), min(hi.iloc[0], 1.6), color=c, alpha=0.08, lw=0)
    ax.plot([], [], "|", ms=9, mew=1.6, color="#c2291f", label="break-even: c = 0 vs world 2")
    ax.plot([], [], "|", ms=9, mew=1.6, color="#257de0", label="break-even: world 3 vs world 2")
    ax.plot([], [], "|", ms=9, mew=1.6, color="#f47230", label="break-even: world 1 vs world 2")
    ax.errorbar([], [], xerr=[], fmt="o", ms=3, color=INK, lw=0.8, label="cell's own surviving share (95% CI)")
    ax.set_yticks(range(len(cl)))
    ax.set_yticklabels([c.replace("activity-specific; ", "").replace("population: ", "pop.: ") for c in cl], fontsize=6)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=0.5)
    ax.axvline(1, color=MUTED, lw=0.5, ls=":")
    ax.set_xlim(-1.1, 1.65)
    ax.set_xlabel("value of a decision util of the unexplained hub FE (o_w); world beats world 2 left of its mark")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=6)
    ax.set_title(f"Q2: break-even value of the unexplained hub FE against the evidence ({frac:.0%} authors; marks at "
                 f"-1 = world 2 wins for any o_w >= 0)", loc="left", fontsize=7)
    fig.savefig(FIG / f"fig_exp_ow_{tag(frac)}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("saved", *(FIG / f"fig_exp_{k}_{tag(frac)}.png" for k in ("worlds", "fe_bounds", "ow")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["est", "outcome", "replay", "summary"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.25])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--tiers", nargs="+", default=["Q2p", "Q2"])
    ap.add_argument("--families", nargs="+", default=FAMILIES)
    a = ap.parse_args()
    if a.part == "est":
        part_est(a.fracs, a.seeds, a.tiers)
    elif a.part == "outcome":
        part_outcome()
    elif a.part == "replay":
        part_replay(a.fracs, a.seeds, a.families)
    else:
        part_summary(a.fracs[0])
