"""Low-cost cross-checks of the repeat-decision estimates (scripts/v2_experience.py), 2026-12-07. Small tiers.

--part copies    identical-weight copies both in a plan-A set, one chosen (P12 pairs, as v2_robust --pairs): two-
                 alternative logit of the choice on the difference in the popularity index S_pop (degree, heat, hinge
                 terms, co-use; plan-A weights, so 1 = the plan-A weight), adding the fit / visibility / self indices
                 and then publisher (redistributor, major org) and gating (Wayback, hubs only) controls; by author type.
                 Weights are identical, so a positive S_pop weight is popularity without a quality difference.
--part gradient  same authors, first vs later first adoptions (plan-A, authors with >= 2 plan-A choices): the
                 surviving share of each index weight at later choices, (k + g)/k. General platform experience; the
                 repeat design measures experience with the parent itself.
--part info      repeat decisions (Q0 main) + S x {benchmark shown, card shown, log age, major org} on new rows and
                 their old-row shifts. Information reading: these gradients exist for new parents and fade for old ones.
--part thin      repeat decisions (Q0 main) with each non-chosen new candidate kept with probability r (ln pi + ln r).
--part thinmap   logsum replay on thinned sets (v2x_replay_thin*, v2_experience_welfare.py --thin): c* and the gain
                 at a grid of (c_e, rho), against the full sets.
-> v2x_copies, v2x_gradient_<fracs>, v2x_info_<fracs>, v2x_thin_<fracs>, v2x_thinmap
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_experience as VX  # noqa: E402
from hfpa import paths  # noqa: E402
from hfpa.v2data import load_rows, split, write  # noqa: E402

T = paths.TABLES / "v2"
GROUPS = ["all"] + VX.GN


def kernel_indices(rows):
    """S (with S_pop = S without redistributor / major org), F, R, A of K_HINGE on plan-A rows."""
    KH, _, _ = VX.kernels()
    feats = KH["feats"]
    X = rows[feats].to_numpy(np.float64)
    W = VX.index_weights(feats, KH["coef"])
    out = {k: X @ w for k, w in W.items()}
    c = dict(zip(feats, KH["coef"]))
    out["S_pop"] = out["S"] - c["redistributor"] * rows.redistributor.to_numpy() - c["major_org"] * rows.major_org.to_numpy()
    return out


def author_group(ch, ids):
    import v2_mech as VM
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(VM.AT_GROUPS)
    return ch.author.reindex(ids).map(AT).to_numpy()


# ---------------------------------------------------------------- identical copies
def part_copies():
    import statsmodels.api as sm
    import v2_mech as VM
    P = pd.read_csv(paths.TABLES / "p12_mirror_pairs.csv")
    H = pd.read_csv(paths.TABLES / "p12_hash_pairs.csv")
    pairs = set(map(tuple, P.loc[P.hash_match == "identical", ["orig", "cpy"]].to_numpy()))
    pairs |= set(map(tuple, H.loc[H["match"] == "identical", ["parent_idx", "child_idx"]].to_numpy()))
    other = {}
    for a, b in pairs:
        other.setdefault(int(a), set()).add(int(b))
        other.setdefault(int(b), set()).add(int(a))
    KH, _, _ = VX.kernels()
    base = [f for f in KH["feats"] if f not in VM.HINGE]
    rows, ch = load_rows(VX.SPEC, "planA", cols=base)
    tr, _ = split(rows, ch)
    del rows
    R = tr[tr.cand_id.isin(list(other))].reset_index(drop=True)
    VX.add_hinge(R)
    ix = kernel_indices(R)
    for k, v in ix.items():
        R[k] = v
    # gating as of t (Wayback panel; hubs only)
    nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet", columns=["model_id"])
    Wp = pd.read_parquet(paths.INTERIM / "wb_panel.parquet")
    Wp = Wp[Wp.http == 200].copy()
    Wp["t"] = (pd.to_datetime(Wp.ts, format="%Y%m%d%H%M%S", utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1s")
    Wp["gated_b"] = Wp.gated.map({"false": 0.0, "manual": 1.0, "auto": 1.0, "true": 1.0})
    import p26_hub as P26
    gt = P26.asof(nodes.model_id.to_numpy()[R.cand_id.to_numpy()], ch.t.reindex(R.choice_id).to_numpy(np.int64), Wp,
                  "gated_b")
    R["gated"], R["gated_na"] = np.nan_to_num(gt), np.isnan(gt).astype(float)
    rec = []
    for k, g in R.groupby("choice_id"):
        if g.chosen.sum() != 1:
            continue
        c = g[g.chosen == 1].iloc[0]
        mates = g[g.cand_id.isin(other.get(int(c.cand_id), set()))]
        if len(mates) == 0:
            continue
        o = mates.iloc[0]
        r = dict(choice_id=k, d_lq=c.log_q - o.log_q)
        for v in ("S_pop", "F", "R", "A", "redistributor", "major_org", "gated", "gated_na", "log_deg"):
            r[f"d_{v}"] = c[v] - o[v]
        rec.append(r)
    D = pd.DataFrame(rec)
    D["group"] = author_group(ch, D.choice_id.to_numpy())
    D["author"] = ch.author.reindex(D.choice_id).to_numpy()
    specs = {"popularity only": ["d_S_pop"], "+ fit, visibility, self indices": ["d_S_pop", "d_F", "d_R", "d_A"],
             "+ publisher and gating": ["d_S_pop", "d_F", "d_R", "d_A", "d_redistributor", "d_major_org", "d_gated",
                                        "d_gated_na"]}
    out = []
    for gname in GROUPS:
        Dg = D if gname == "all" else D[D.group == gname]
        for sname, X in specs.items():
            rec = dict(group=gname, spec=sname, choices=len(Dg), share_gated_known=float(1 - Dg.d_gated_na.eq(0).mean())
                       if len(Dg) else np.nan)
            if len(Dg) < 100:  # 2026-12-08: organizations (49 pairs) -> not estimated (clustered SE undefined)
                rec["error"] = "fewer than 100 pairs"
                out.append(rec)
                continue
            y = np.r_[np.ones(len(Dg)), np.zeros(len(Dg))]
            Xm = np.r_[Dg[X].to_numpy(float), -Dg[X].to_numpy(float)]
            off = np.r_[-Dg.d_lq.to_numpy(), Dg.d_lq.to_numpy()]
            # 2026-12-08: drop constant and linearly dependent columns (greedy, in the listed order; recorded), which
            # made "+ publisher and gating" singular for all authors
            keep = []
            for i in range(Xm.shape[1]):
                if Xm[:, i].std() > 0 and np.linalg.matrix_rank(Xm[:, keep + [i]], tol=1e-8) == len(keep) + 1:
                    keep.append(i)
            rec["dropped"] = ",".join(np.array(X)[[i for i in range(len(X)) if i not in keep]]) or ""
            grp = np.r_[pd.factorize(Dg.author)[0], pd.factorize(Dg.author)[0]]
            try:
                r = sm.GLM(y, Xm[:, keep], family=sm.families.Binomial(), offset=off).fit(
                    cov_type="cluster", cov_kwds={"groups": grp})
            except Exception as e:  # noqa: BLE001  (separation in tiny cells)
                rec["error"] = str(e)[:60]
                out.append(rec)
                continue
            names = np.array(X)[keep]
            for nm, b, s in zip(names, r.params, r.bse):
                rec[f"b_{nm}"], rec[f"se_{nm}"] = b, s
            rec["share_chosen_more_popular"] = float((Dg.d_S_pop > 0)[Dg.d_S_pop != 0].mean())
            out.append(rec)
    T_ = pd.DataFrame(out)
    write(T_, "v2x_copies", "Identical-weight copies: popularity weight without a quality difference, with controls, by "
          "author type (plan-A train choices)",
          "Two-alternative logit (symmetric design, log q offset), SE clustered by author. b_d_S_pop = weight on the "
          "plan-A popularity index (degree, heat, hinge terms, co-use, at plan-A weights): 1 = the plan-A weight, 0 = "
          "no popularity premium. d_gated from Wayback captures (hubs only; d_gated_na = capture missing).")


# ---------------------------------------------------------------- within-author experience gradient
def part_gradient(fracs, seeds):
    import v2_mech as VM
    from v2_explore import author_subset
    KH, _, _ = VX.kernels()
    base = [f for f in KH["feats"] if f not in VM.HINGE]
    rows, ch = load_rows(VX.SPEC, "planA", cols=base)
    tr, _ = split(rows, ch)
    del rows
    c = ch.loc[np.unique(tr.choice_id.to_numpy()), ["author", "t"]].sort_values(["author", "t"], kind="stable")
    c["k"] = c.groupby("author").cumcount()
    c["n"] = c.groupby("author").k.transform("size")
    out = []
    for fr in fracs:
        for sd in seeds:
            A = author_subset(c, fr, sd)
            cs = c[c.author.isin(A) & (c.n >= 2)]
            R = tr[tr.choice_id.isin(cs.index)].reset_index(drop=True)
            VX.add_hinge(R)
            ix = kernel_indices(R)
            L = (cs.k.reindex(R.choice_id).to_numpy() >= 1).astype(np.float32)
            Dd = pd.DataFrame({k: ix[k].astype(np.float32) for k in ("S", "F", "R", "A")})
            for k in ("S", "F", "R", "A"):
                Dd[f"{k}_L"] = Dd[k] * L
            Dd["choice_id"], Dd["chosen"], Dd["log_q"] = R.choice_id.to_numpy(), R.chosen.to_numpy(), R.log_q.to_numpy()
            from hfpa.models.clogit import to_buckets
            cols = ["S", "F", "R", "A", "S_L", "F_L", "R_L", "A_L"]
            D = to_buckets(Dd, cols)
            author = cs.author.reindex(D.choice_ids).to_numpy()
            grp = author_group(ch, D.choice_ids)
            later = cs.k.reindex(D.choice_ids).to_numpy() >= 1
            for gname in GROUPS:
                w = None if gname == "all" else (grp == gname).astype(np.float64)
                if w is not None and w.sum() < 300:
                    continue
                r = VX.fit_one(D, cols, author, w=w)
                i = {x: j for j, x in enumerate(cols)}
                fn = lambda b: np.array([(b[i[k]] + b[i[f"{k}_L"]]) / b[i[k]] for k in ("S", "F", "R", "A")])  # noqa
                v, cov = VX.delta(fn, r["coef"], r["cov_cl"])
                se = np.sqrt(np.diag(cov))
                sel = np.ones(D.n, bool) if w is None else w > 0
                rec = dict(frac=fr, seed=sd, group=gname, choices=int(sel.sum()), later_share=float(later[sel].mean()),
                           authors=int(pd.Series(author[sel]).nunique()))
                for j, k in enumerate(("S", "F", "R", "A")):
                    rec[f"keep_{k}"], rec[f"keep_{k}_se"] = v[j], se[j]
                for x, b, s in zip(cols, r["coef"], r["se_cl"]):
                    rec[f"b_{x}"], rec[f"se_{x}"] = b, s
                out.append(rec)
                VX.log(f"gradient {fr} {sd} {gname}: keep_S {v[0]:.3f} ({se[0]:.3f}) keep_F {v[1]:.3f} ({se[1]:.3f})")
    tag = "_".join(str(f) for f in fracs)
    write(pd.DataFrame(out), f"v2x_gradient_{tag}", "Same authors, first vs later first adoptions: surviving share of "
          "each index weight at later plan-A choices", "keep_k = (k + g_k)/k, k = weight at the author's first plan-A "
          "choice, g_k = shift at later ones (authors with >= 2 plan-A train choices); delta-method SE, author-clustered.")


# ---------------------------------------------------------------- information interactions (repeat decisions)
def info_cols(R):
    old = R.old.to_numpy().astype(np.float32)
    S = R.S0.to_numpy(np.float32)
    I = {"bench": 1 - R.bench_na.to_numpy(np.float32), "card": 1 - R.txt_na.to_numpy(np.float32),
         "age": (R.log_age - R.log_age.mean()).to_numpy(np.float32), "major": R.major_org.to_numpy(np.float32)}
    out = {}
    for k, v in I.items():
        out[f"S_{k}"] = S * v
        out[f"oS_{k}"] = S * v * old
    return pd.DataFrame(out)


def part_info(fracs, seeds):
    from hfpa.models.clogit import to_buckets
    RA, CA = VX.load_all()
    base = VX.design_cols("Q0", "main")
    out = []
    for fr in fracs:
        for sd in seeds:
            R, C = VX.subsample(RA, CA, fr, sd)
            Dd = pd.concat([VX.build_design(R), info_cols(R)], axis=1)
            Dd["choice_id"], Dd["chosen"], Dd["log_q"] = R.choice_id.to_numpy(), R.chosen.to_numpy(), R.log_q.to_numpy()
            extra = [c for c in info_cols(R.iloc[:1]).columns]
            cols = base + extra
            D = to_buckets(Dd, cols)
            author = C.author.reindex(D.choice_ids).to_numpy()
            r = VX.fit_one(D, cols, author)
            i = {x: j for j, x in enumerate(cols)}

            def fn(b):
                kS, tS = b[i["Q0_S"]], b[i["Q0_S"]] + b[i["Q0_oS"]]
                v = []
                for k in ("bench", "card", "age", "major"):
                    v += [b[i[f"S_{k}"]] / kS, (b[i[f"S_{k}"]] + b[i[f"oS_{k}"]]) / tS]
                return np.array(v)
            v, cov = VX.delta(fn, r["coef"], r["cov_cl"])
            se = np.sqrt(np.diag(cov))
            for j, k in enumerate(("bench", "card", "age", "major")):
                out.append(dict(frac=fr, seed=sd, info=k, new_rel=v[2 * j], new_rel_se=se[2 * j], old_rel=v[2 * j + 1],
                                old_rel_se=se[2 * j + 1], share_new_rows=float(Dd[f"S_{k}"].ne(0)[R.old == 0].mean())))
                VX.log(f"info {fr} {sd} {k}: new {v[2 * j]:.3f} ({se[2 * j]:.3f}) old {v[2 * j + 1]:.3f} "
                       f"({se[2 * j + 1]:.3f})")
    tag = "_".join(str(f) for f in fracs)
    write(pd.DataFrame(out), f"v2x_info_{tag}", "Repeat decisions: does other information lower the popularity weight, "
          "for new parents and for parents used before?",
          "new_rel = g_k / k_S: relative change of the popularity weight on new parents when the parent shows the "
          "information (benchmark, card; age: per log day, centred; major org); old_rel = the same for old parents, "
          "relative to their popularity weight. Q0 main specification + the interactions; author-clustered SE.")


# ---------------------------------------------------------------- thinning (repeat decisions)
def part_thin(fracs, seeds, rs=(1.0, 0.5, 0.25)):
    RA, CA = VX.load_all()
    cols = VX.design_cols("Q0", "main")
    out = []
    for fr in fracs:
        for sd in seeds:
            R0, C = VX.subsample(RA, CA, fr, sd)
            for r_ in rs:
                R = R0
                if r_ < 1:
                    rng = np.random.default_rng(700 + sd)
                    keep = (R0.chosen.to_numpy() == 1) | (R0.old.to_numpy() == 1) | (rng.random(len(R0)) < r_)
                    R = R0[keep].reset_index(drop=True)
                    R["log_q"] = np.where(R.old.to_numpy() == 1, 0.0, R.log_q.to_numpy() + np.log(r_)).astype(np.float32)
                D = VX.to_data(R, cols)
                author = C.author.reindex(D.choice_ids).to_numpy()
                s = VX.summarise(VX.fit_one(D, cols, author), cols, "Q0")
                out.append(dict(frac=fr, seed=sd, keep_prob=r_, rows=len(R), c_e=s["c_e"], c_e_se=s["c_e_se"],
                                rho=s["rho"], rho_se=s["rho_se"], f_old=s["f_old"], f_old_se=s["f_old_se"]))
                VX.log(f"thin {fr} {sd} r={r_}: c_e {s['c_e']:.3f} ({s['c_e_se']:.3f}) rho {s['rho']:.3f}")
    tag = "_".join(str(f) for f in fracs)
    write(pd.DataFrame(out), f"v2x_thin_{tag}", "Repeat decisions on thinned candidate sets (Q0 main)",
          "Each non-chosen new candidate kept with probability keep_prob, ln pi + ln keep_prob; old parents kept.")


def part_thinmap():
    import v2_experience_welfare as VW
    base = pd.read_csv(T / "v2x_replay.csv")
    cells = [(ce, rho) for ce in (0.0, 0.2, 0.4, 0.7, 1.0) for rho in (0.0, 0.1, 0.25, 0.5, 1.0)]
    out = []
    for thin, D in [(1.0, base[base.tier == "Q0"])] + [(r, pd.read_csv(T / f"v2x_replay_thin{r}.csv")) for r in (0.5, 0.25)]:
        for fr in (0.1, 0.25):
            Dg = D[(D.frac == fr) & (D.group == "all")].groupby("c", as_index=False)[["E_B", "E_S", "H"]].mean()
            for ce, rho in cells:
                c, dW = VW.curve(Dg, ce, rho)
                k = int(np.argmax(dW))
                out.append(dict(frac=fr, thin=thin, c_e=ce, rho=rho, c_star=c[k], gain=dW[k], d_W_c0=dW[0]))
    M = pd.DataFrame(out)
    ref = M[M.thin == 1.0].set_index(["frac", "c_e", "rho"])
    k = list(zip(M.frac, M.c_e, M.rho))
    M["c_star_full"] = ref.c_star.reindex(k).to_numpy()
    M["gain_full"] = ref.gain.reindex(k).to_numpy()
    write(M, "v2x_thinmap", "Logsum replay on thinned candidate sets: c* and the gain at a grid of (c_e, rho), Q0",
          "thin = probability of keeping each non-chosen candidate (ln pi + ln thin); *_full = full sets. Mean over "
          "seeds 0, 1.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["copies", "gradient", "info", "thin", "thinmap"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.1, 0.25])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    {"copies": lambda: part_copies(), "gradient": lambda: part_gradient(a.fracs, a.seeds),
     "info": lambda: part_info(a.fracs, a.seeds), "thin": lambda: part_thin(a.fracs, a.seeds),
     "thinmap": lambda: part_thinmap()}[a.part]()
