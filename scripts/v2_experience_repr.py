"""Does the repeat-decision estimate of (c_e, rho) speak for the whole sample? (2026-12-07)

The welfare population is every plan-A choice (first adoption of a parent). (c_e, rho) can only be measured on authors
who come back (a repeat decision with a parent used before). This script measures how far the two populations differ and
what the welfare verdict is for the whole plan-A population.

--part coverage  who is in the welfare population vs the estimation sample: by author type and by activity
                 (number of 24h decisions); share of plan-A choices by authors who never return -> v2x_repr_coverage
--part binned    descriptive figure for rho: the repeat model with the CF term replaced by 10 CF-decile dummies (old
                 parents); reuse propensity by how surprising the first choice was, against the lines rho = 1 and the
                 estimate -> v2x_rho_binned, fig_exp_rho_binned.png
--part hetero    (c_e, rho) by author activity (decisions per author) and author-weighted -> v2x_repr_hetero
--part firstc    first plan-A choice of every author: decision coefficients of authors who later return vs never return
                 (same stage, both inexperienced) -> v2x_repr_firstc
--part replay    logsum replay (Q0, Q3) with groups type x returner -> v2x_replay_ret
--part pop       welfare verdict for the whole plan-A population: type-specific estimates weighted by plan-A shares; and
                 bounds that give the never-returning authors any (c_e, rho) in {0, 1}^2 -> v2x_repr_pop
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_experience as VX  # noqa: E402
from hfpa import paths  # noqa: E402
from hfpa.v2data import load_choices, load_rows, split, write, write_merge  # noqa: E402

T = paths.TABLES / "v2"
FIG = paths.FIGURES / "v2"
GROUPS = ["all"] + VX.GN
ACT_BINS = [(1, 1), (2, 3), (4, 10), (11, 50), (51, 10**9)]


def act_label(n):
    for lo, hi in ACT_BINS:
        if lo <= n <= hi:
            return f"{lo}" if lo == hi else (f"{lo}+" if hi > 10**8 else f"{lo}-{hi}")
    return "?"


def author_tables():
    import v2_mech as VM
    ch = load_choices(VX.SPEC)
    ndec = ch[ch.dfirst24].groupby("author").size()
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(VM.AT_GROUPS)
    Cx = pd.read_parquet(VX.OUTX / "choices.parquet")
    returners = set(Cx.author.unique())
    return ch, ndec, AT, Cx, returners


# ---------------------------------------------------------------- coverage
def part_coverage():
    ch, ndec, AT, Cx, ret = author_tables()
    P = pd.read_parquet(VX.OUTX / "cf.parquet")[["choice_id", "author"]]
    P["group"] = P.author.map(AT).fillna("unknown")
    P["returner"] = P.author.isin(ret)
    P["act"] = P.author.map(ndec).fillna(1).astype(int).map(act_label)
    E = Cx[~Cx.holdout].copy()
    E["act"] = E.author.map(ndec).fillna(1).astype(int).map(act_label)
    out = []
    for dim in ("group", "act"):
        keys = sorted(set(P[dim]) | set(E[dim]))
        for k in keys:
            p, e = P[P[dim] == k], E[E[dim] == k]
            out.append(dict(dimension=dim, cell=k, planA_choices=len(p), planA_share=len(p) / len(P),
                            planA_authors=p.author.nunique(),
                            share_choices_by_returners=float(p.returner.mean()) if len(p) else np.nan,
                            share_authors_returning=float(p.groupby("author").returner.first().mean()) if len(p) else np.nan,
                            est_decisions=len(e), est_share=len(e) / len(E), est_authors=e.author.nunique()))
    out.append(dict(dimension="total", cell="all", planA_choices=len(P), planA_share=1.0, planA_authors=P.author.nunique(),
                    share_choices_by_returners=float(P.returner.mean()),
                    share_authors_returning=float(P.groupby("author").returner.first().mean()),
                    est_decisions=len(E), est_share=1.0, est_authors=E.author.nunique()))
    write(pd.DataFrame(out), "v2x_repr_coverage", "Welfare population (plan-A choices) vs estimation sample (repeat "
          "decisions, train): composition by author type and by activity",
          "planA_*: every first adoption of a parent (the replay's welfare population). share_choices_by_returners = "
          "share of these choices made by authors who have at least one repeat decision (so their (c_e, rho) is "
          "measured on their own behaviour). act = number of 24h decisions of the author (all periods). est_* = repeat "
          "decisions of the train period, the sample of v2_experience.py.")


# ---------------------------------------------------------------- binned rho figure
def part_binned(frac, seed, nb=10):
    from hfpa.models.clogit import to_buckets
    RA, CA = VX.load_all()
    R, C = VX.subsample(RA, CA, frac, seed)
    Dd = VX.build_design(R)
    has = (R.old.to_numpy() == 1) & (R.cf_miss.to_numpy() == 0)
    cf = R.CF0.to_numpy(np.float64)
    edges = np.quantile(cf[has], np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(edges, cf, side="right") - 1, 0, nb - 1)
    for j in range(1, nb):
        Dd[f"oB{j}"] = ((b == j) & has).astype(np.float32)
    Dd["choice_id"], Dd["chosen"], Dd["log_q"] = R.choice_id.to_numpy(), R.chosen.to_numpy(), R.log_q.to_numpy()
    cols_bin = VX.design_cols("Q0", "nocf") + [f"oB{j}" for j in range(1, nb)]
    cols_main = VX.design_cols("Q0", "main")
    D = to_buckets(Dd, list(dict.fromkeys(cols_bin + cols_main)))
    author = C.author.reindex(D.choice_ids).to_numpy()
    grp = C.group.reindex(D.choice_ids).to_numpy()
    rgrp = C.group.reindex(R.choice_id).to_numpy()
    chosen = R.chosen.to_numpy() == 1
    out = []
    for g in GROUPS:
        w = None if g == "all" else (grp == g).astype(np.float64)
        rb = VX.fit_one(D, cols_bin, author, w=w)
        rm = VX.fit_one(D, cols_main, author, w=w)
        ib = {c: k for k, c in enumerate(cols_bin)}
        im = {c: k for k, c in enumerate(cols_main)}
        k_, m_ = rm["coef"][im["Q0_F"]], rm["coef"][im["Q0_oCF"]]
        rs = np.ones(len(R), bool) if g == "all" else rgrp == g
        for j in range(nb):
            sel = has & (b == j) & rs
            out.append(dict(group=g, bin=j, mean_cf=float(cf[sel].mean()), p1=float(np.exp(VX.EULER - cf[sel].mean())),
                            old_rows=int(sel.sum()), reuse_rate=float(chosen[sel].mean()),
                            coef=0.0 if j == 0 else float(rb["coef"][ib[f"oB{j}"]]),
                            se=0.0 if j == 0 else float(rb["se_cl"][ib[f"oB{j}"]]), k=float(k_), m=float(m_),
                            rho=float(m_ / k_)))
        VX.log(f"binned {g}: k {k_:.3f} m {m_:.3f}")
    B = pd.DataFrame(out)
    write(B, "v2x_rho_binned", f"Reuse propensity of an old parent by how surprising its first choice was ({frac:.0%} "
          f"authors, seed {seed}, Q0)",
          "Repeat model (Q0, controls of the main specification) with CF replaced by decile dummies of CF among old "
          "parents; coef = extra reuse utility relative to the least surprising decile. p1 = the first-choice probability "
          "the kernel model gave the parent (CF = 0.577 - ln p1). k = fit coefficient on new parents, m = CF coefficient "
          "of the main specification; rho = m / k. reuse_rate = raw share of old-parent rows chosen (not controlled).")
    fig_binned(B, frac)


def part_binfig():
    B = pd.read_csv(T / "v2x_rho_binned.csv")
    import re
    t = (T / "v2x_rho_binned.md").read_text().splitlines()[0]
    m = re.search(r"\((\d+)% authors", t)
    fig_binned(B, int(m.group(1)) / 100 if m else 0.5)


def fig_binned(B, frac):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED = "#191919", "#666666"
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 4, figsize=(10.4, 3.0), constrained_layout=True, sharey=True)
    for ax, g in zip(axs, GROUPS):
        d = B[B.group == g].sort_values("bin")
        x, y = d.mean_cf.to_numpy(), d.coef.to_numpy()
        x0 = x[0]
        xs = np.linspace(x.min(), x.max(), 50)
        k_, m_ = d.k.iloc[0], d.m.iloc[0]
        ax.plot(xs, k_ * (xs - x0), color=MUTED, lw=1.0, ls="--", label="rho = 1: the first-choice reason fully persists")
        ax.plot(xs, 0 * xs, color=MUTED, lw=0.8, ls=":", label="rho = 0: it was noise")
        ax.plot(xs, m_ * (xs - x0), color="#257de0", lw=1.2, label=f"estimate (rho = {m_ / k_:.2f})")
        ax.errorbar(x, y, yerr=1.96 * d.se.to_numpy(), fmt="o", ms=3, color="#191919", lw=0.7,
                    label="data: CF deciles (95% CI)")
        ax.set_ylim(-1.0, max(2.5, float(np.nanmax(y + 1.96 * d.se.to_numpy())) + 0.5))
        ax.set_title(f"{g}  (rho = {m_ / k_:.2f})", loc="left", fontsize=7)
        top = ax.secondary_xaxis("top", functions=(lambda c: c, lambda c: c))
        ps = [0.03, 0.0003, 0.000003]
        top.set_xticks([VX.EULER - np.log(p) for p in ps])
        top.set_xticklabels([f"P1={p:g}" for p in ps], fontsize=5.5)
    fig.supxlabel("how surprising the first choice was, CF = 0.58 - ln P1 (top axis: the first-choice probability P1)",
                  fontsize=7)
    axs[0].set_ylabel("extra reuse propensity of the old parent\n(utility units, vs least surprising tenth)")
    axs[0].legend(frameon=False, fontsize=5.5, loc="upper left")
    fig.suptitle(f"Do authors stick with first choices the model could not explain? Same current popularity, fit and "
                 f"habit ({frac:.0%} authors, Q0)", x=0.01, ha="left", fontsize=7.5)
    fig.savefig(FIG / "fig_exp_rho_binned.png", dpi=220)
    print("saved", FIG / "fig_exp_rho_binned.png")


# ---------------------------------------------------------------- heterogeneity by activity
def part_hetero(fracs, seeds):
    ch, ndec, AT, Cx, ret = author_tables()
    RA, CA = VX.load_all()
    allc = list(dict.fromkeys(c for t in VX.TIERS for c in VX.design_cols(t, "main")))
    out = []
    for fr in fracs:
        for sd in seeds:
            R, C = VX.subsample(RA, CA, fr, sd)
            D = VX.to_data(R, allc)
            author = C.author.reindex(D.choice_ids).to_numpy()
            act = pd.Series(author).map(ndec).fillna(1).astype(int).map(act_label).to_numpy()
            nd = pd.Series(author).map(pd.Series(author).value_counts()).to_numpy(np.float64)
            cells = [("author-weighted", None)] + [(f"activity {a}", a) for a in ["2-3", "4-10", "11-50", "51+"]]
            for tier in VX.TIERS:
                cols = VX.design_cols(tier, "main")
                for name, a in cells:
                    if a is None:
                        w = 1 / nd
                        w = w * len(w) / w.sum()
                    else:
                        w = (act == a).astype(np.float64)
                        if w.sum() < 300:
                            continue
                    s = VX.summarise(VX.fit_one(D, cols, author, w=w), cols, tier)
                    sel = w > 0
                    out.append(dict(frac=fr, seed=sd, tier=tier, cell=name, decisions=int(sel.sum()),
                                    authors=int(pd.Series(author[sel]).nunique()), c_e=s["c_e"], c_e_se=s["c_e_se"],
                                    rho=s["rho"], rho_se=s["rho_se"], cov_ce_rho=s["cov_ce_rho"]))
                    VX.log(f"hetero {fr} {sd} {tier} {name}: c_e {s['c_e']:.3f} ({s['c_e_se']:.3f}) rho {s['rho']:.3f}")
    write_merge(pd.DataFrame(out), "v2x_repr_hetero", "Repeat-decision estimates by author activity and author-weighted (Q0, "
          "main)", "activity = number of 24h decisions of the author (all periods); author-weighted = every author's "
          "decisions get the same total weight (the main estimate weights every decision equally).", keys=("frac",))


# ---------------------------------------------------------------- first choice: future returners vs never
def part_firstc(frac, seed):
    import v2_experience_checks as VK
    import v2_mech as VM
    from v2_explore import author_subset
    from hfpa.models.clogit import to_buckets
    ch, ndec, AT, Cx, ret = author_tables()
    KH, _, _ = VX.kernels()
    base = [f for f in KH["feats"] if f not in VM.HINGE]
    cf = pd.read_parquet(VX.OUTX / "cf.parquet")
    first = cf.drop_duplicates("author", keep="first")  # cf is sorted by time: the author's first plan-A choice
    A = author_subset(ch, frac, seed)
    first = first[first.author.isin(A)] if A is not None else first
    rows, _ = load_rows(VX.SPEC, "planA", cols=base)
    R = rows[rows.choice_id.isin(first.choice_id)].reset_index(drop=True)
    del rows
    VX.add_hinge(R)
    ix = VK.kernel_indices(R)
    r_ = R.choice_id.map(first.set_index("choice_id").author).isin(ret).to_numpy().astype(np.float32)
    Dd = pd.DataFrame({k: ix[k].astype(np.float32) for k in ("S", "F", "R", "A")})
    for k in ("S", "F", "R", "A"):
        Dd[f"{k}_ret"] = Dd[k] * r_
    Dd["choice_id"], Dd["chosen"], Dd["log_q"] = R.choice_id.to_numpy(), R.chosen.to_numpy(), R.log_q.to_numpy()
    cols = ["S", "F", "R", "A", "S_ret", "F_ret", "R_ret", "A_ret"]
    D = to_buckets(Dd, cols)
    fa = first.set_index("choice_id").author
    author = fa.reindex(D.choice_ids).to_numpy()
    grp = pd.Series(author).map(AT).to_numpy()
    isret = pd.Series(author).isin(ret).to_numpy()
    i = {c: k for k, c in enumerate(cols)}
    out = []
    for g in GROUPS:
        w = None if g == "all" else (grp == g).astype(np.float64)
        r = VX.fit_one(D, cols, author, w=w)

        def fn(b):
            v = [(b[i[k]] + b[i[f"{k}_ret"]]) / b[i[k]] for k in ("S", "F", "R", "A")]
            tilt_ret = (b[i["S"]] + b[i["S_ret"]]) / (b[i["F"]] + b[i["F_ret"]])
            return np.array(v + [tilt_ret / (b[i["S"]] / b[i["F"]])])
        v, cov = VX.delta(fn, r["coef"], r["cov_cl"])
        se = np.sqrt(np.diag(cov))
        sel = np.ones(D.n, bool) if w is None else w > 0
        rec = dict(group=g, first_choices=int(sel.sum()), share_returning=float(isret[sel].mean()))
        for j, k in enumerate(["S", "F", "R", "A", "S_over_F"]):
            rec[f"ratio_{k}"], rec[f"ratio_{k}_se"] = v[j], se[j]
        for c, b_, s_ in zip(cols, r["coef"], r["se_cl"]):
            rec[f"b_{c}"], rec[f"se_{c}"] = b_, s_
        out.append(rec)
        VX.log(f"firstc {g}: S {v[0]:.3f} ({se[0]:.3f}) F {v[1]:.3f} ({se[1]:.3f}) S/F {v[4]:.3f} ({se[4]:.3f})")
    write(pd.DataFrame(out), "v2x_repr_firstc", f"First plan-A choice of every author: authors who later return vs "
          f"never return ({frac:.0%} authors, seed {seed})",
          "ratio_k = coefficient of index k for future returners / for never-returners (1 = same decision behaviour); "
          "ratio_S_over_F = their popularity-to-fit ratio relative to never-returners. Plan-A kernel indices (K_HINGE); "
          "author-clustered delta-method SE.")


# ---------------------------------------------------------------- replay with returner groups
def part_replay(frac, seeds):
    import pickle
    import v2_experience_welfare as VW
    import v2_mech as VM
    from v2_explore import subsample
    ch_, ndec, AT, Cx, ret = author_tables()
    rows, ch = load_rows(VX.SPEC, "planA")
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(VM.HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(VX.CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))
    qx = np.load(VX.CDIR / "v2_mech" / "q_ext_hinge.npy")
    out = []
    for sd in seeds:
        R = subsample(rows, ch, frac, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
        cid = R.choice_id.to_numpy()
        starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
        lens = np.diff(np.r_[starts, len(cid)])
        au = ch.author.reindex(cid[starts])
        grp = au.map(AT).to_numpy()
        isr = au.isin(ret).to_numpy()
        act = au.map(ndec).fillna(1).astype(int).map(act_label).to_numpy()
        gsel = {"all": np.ones(len(starts), bool)}
        for a in ["1", "2-3", "4-10", "11-50", "51+"]:
            gsel[f"activity {a}"] = act == a
        for g in VX.GN:
            gsel[f"{g} | returner"] = (grp == g) & isr
            gsel[f"{g} | never returns"] = (grp == g) & ~isr
        lq = R.log_q.to_numpy(np.float64)
        for tier in ("Q0", "Q3"):
            B, soc, _ = VW.replay_tier(R, starts, lens, tier, K, qx)
            for c in VW.C_GRID:
                v = B + c * soc - lq
                mx = np.maximum.reduceat(v, starts)
                e = np.exp(v - np.repeat(mx, lens))
                s = np.add.reduceat(e, starts)
                p = e / np.repeat(s, lens)
                L = mx + np.log(s)
                EB, ES = np.add.reduceat(p * B, starts), np.add.reduceat(p * soc, starts)
                Hh = L - EB - c * ES
                for g, m in gsel.items():
                    if m.sum():
                        out.append(dict(frac=frac, seed=sd, tier=tier, group=g, c=c, choices=int(m.sum()),
                                        E_B=float(EB[m].mean()), E_S=float(ES[m].mean()), H=float(Hh[m].mean())))
            print(sd, tier, "done", flush=True)
    write_merge(pd.DataFrame(out), "v2x_replay_ret", "Logsum replay by author type x whether the author ever returns "
          "(repeat decision)", "As v2x_replay; groups split by returner status.", keys=("frac",))


# ---------------------------------------------------------------- population welfare verdict
def part_pop(frac=0.5):
    import v2_experience_welfare as VW
    D = pd.read_csv(T / "v2x_replay_ret.csv")
    D = D[D.frac == frac]
    D = pd.concat([D, D[D.tier == "Q3"].assign(tier="Q2")], ignore_index=True)
    D = D.groupby(["tier", "group", "c"], as_index=False)[["E_B", "E_S", "H", "choices"]].mean()
    A = VW.estimates(frac).set_index(["tier", "group"])
    rng = np.random.default_rng(0)
    out = []
    for tier in ("Q0", "Q2", "Q3"):
        Dt = D[D.tier == tier]
        cgrid = np.sort(Dt.c.unique())
        i1 = int(np.argmin(np.abs(cgrid - 1)))
        cells = {g: Dt[Dt.group == g].sort_values("c") for g in Dt.group.unique()}

        def W(params):
            """params: {cell: (c_e, rho)} -> population W(c) - W(1), choice-weighted."""
            tot, n = np.zeros(len(cgrid)), 0
            for cell, (ce, rho) in params.items():  # cells must partition the plan-A choices
                d = cells[cell]
                n_ = d.choices.iloc[0]
                tot += n_ * (d.E_B.to_numpy() + ce * d.E_S.to_numpy() + rho * d.H.to_numpy())
                n += n_
            w = tot / n
            return w - w[i1]

        def est_params(draw=False):
            P = {}
            for g in VX.GN:
                a = A.loc[(tier, g)]
                ce, rho = a.c_e, a.rho
                if draw:
                    ce, rho = rng.multivariate_normal([a.c_e, a.rho], [[a.v_ce, a.c_ce_rho], [a.c_ce_rho, a.v_rho]])
                P[f"{g} | returner"] = P[f"{g} | never returns"] = (ce, rho)
            return P

        def report(name, P, draws=None):
            dW = W(P)
            k = int(np.argmax(dW))
            rec = dict(tier=tier, scenario=name, c_star=float(cgrid[k]), gain=float(dW[k]), d_W_c0=float(dW[0]),
                       corner=bool(k in (0, len(cgrid) - 1)))
            if draws is not None:
                cs = np.array([cgrid[int(np.argmax(W(est_params(True))))] for _ in range(draws)])
                rec.update(c_star_lo=float(np.percentile(cs, 2.5)), c_star_hi=float(np.percentile(cs, 97.5)),
                           p_cstar_below1=float((cs < 1).mean()))
            out.append(rec)

        # activity cells (main representativeness check): estimates by activity (v2x_repr_hetero, mean over seeds)
        Hh = pd.read_csv(T / "v2x_repr_hetero.csv")
        Hh = Hh[(Hh.frac == frac) & (Hh.tier == tier)]
        Ha = Hh.groupby("cell").agg(c_e=("c_e", "mean"), rho=("rho", "mean"),
                                    v_ce=("c_e_se", lambda x: float(np.mean(x ** 2))),
                                    v_rho=("rho_se", lambda x: float(np.mean(x ** 2))), cov=("cov_ce_rho", "mean"))
        acts = ["2-3", "4-10", "11-50", "51+"]

        def act_params(one, draw=False):
            P = {}
            for a_ in acts:
                r_ = Ha.loc[f"activity {a_}"]
                ce, rho = r_.c_e, r_.rho
                if draw:
                    ce, rho = rng.multivariate_normal([ce, rho], [[r_.v_ce, r_["cov"]], [r_["cov"], r_.v_rho]])
                P[f"activity {a_}"] = (ce, rho)
            P["activity 1"] = P["activity 2-3"] if one is None else one
            return P

        def report_act(name, one):
            dW = W(act_params(one))
            k = int(np.argmax(dW))
            cs = np.array([cgrid[int(np.argmax(W(act_params(one, True))))] for _ in range(300)])
            out.append(dict(tier=tier, scenario=name, c_star=float(cgrid[k]), gain=float(dW[k]), d_W_c0=float(dW[0]),
                            corner=bool(k in (0, len(cgrid) - 1)), c_star_lo=float(np.percentile(cs, 2.5)),
                            c_star_hi=float(np.percentile(cs, 97.5)), p_cstar_below1=float((cs < 1).mean())))
        report_act("activity-specific estimates, plan-A shares; one-decision authors as activity 2-3", None)
        for ce0 in (0.0, 1.0):
            for r0 in (0.0, 1.0):
                report_act(f"activity-specific; one-decision authors at (c_e, rho) = ({ce0:g}, {r0:g})", (ce0, r0))
        # (1) the pooled ("all") estimate applied to everyone (what v2x_welfare reports for "all")
        a = A.loc[(tier, "all")]
        report("pooled estimate for everyone", {c: (a.c_e, a.rho) for c in cells if " | " in c})
        # (2) type-specific estimates, plan-A composition (main representative verdict)
        report("type-specific estimates, plan-A shares", est_params(), draws=500)
        # (3) never-returning authors unmeasured: any corner (c_e, rho) in {0, 1}^2 for them
        for ce0 in (0.0, 1.0):
            for r0 in (0.0, 1.0):
                P = est_params()
                for g in VX.GN:
                    P[f"{g} | never returns"] = (ce0, r0)
                report(f"never-returners at (c_e, rho) = ({ce0:g}, {r0:g})", P)
    sh = D[(D.tier == "Q0") & (D.c == 1.0) & (D.group != "all")][["group", "choices"]]
    sh["share"] = sh.choices / sh.choices.sum()
    print(sh.to_string())
    out = [dict(frac=frac, **o) for o in out]
    write_merge(pd.DataFrame(out), "v2x_repr_pop", f"Welfare verdict for the whole plan-A population ({frac:.0%} authors)",
          "W(c) - W(1) averaged over all plan-A choices (utils per decision) with (c_e, rho) by author type (same "
          "author tier, main); never-returning authors are extrapolated from their type in (2) and set to each corner of "
          "{0, 1}^2 in (3). c grid 0-2 (corner = c* at the grid end). (2): 95% range of c* over 500 draws of the type "
          "estimates.", keys=("frac",))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["coverage", "binned", "binfig", "hetero", "firstc", "replay", "pop"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    if a.part == "coverage":
        part_coverage()
    elif a.part == "binned":
        part_binned(a.fracs[0], a.seeds[0])
    elif a.part == "binfig":
        part_binfig()
    elif a.part == "hetero":
        part_hetero(a.fracs, a.seeds)
    elif a.part == "firstc":
        part_firstc(a.fracs[0], a.seeds[0])
    elif a.part == "replay":
        part_replay(a.fracs[0], a.seeds)
    else:
        part_pop(a.fracs[0])
