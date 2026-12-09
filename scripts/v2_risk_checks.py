"""Risk checks of the research story (2026-12-04): results that could move for reasons other than the mechanism.

--part seeds   (1) world 1 vs world 2 at the full horizon: per-seed values, mean / SD / range, Welch t and the exact
               permutation p over the 5 + 5 seeds; next to the popularity-weight scan (closed loop, 5 seeds)
               -> v2r_seeds
--part b1      (2) B1 (author-FE retention conversion) split into its popularity-index and match-index parts, from
               v2m_replay_welfare_b_full -> v2r_b1
--part replay  one replay pass per author subsample (--fracs x --seeds, the subsamples of v2m_replay_welfare_b) for
               (2) the match part of B1 split into availability and conditional match (per component: E[x] =
                   E[a] x E[x | a], a = demand and supply side observed, pooled over choices)
               (3) coverage bounds: candidates without a real record (EB / B2 undefined) filled with the prior mean,
                   the mean of rarely adopted parents (1-9 observations), and the 10th / 90th percentile of parents
                   with a record, instead of renormalising over candidates with a record
               (4) within-set variation of the popularity and match indices and ties at the best match: all choices
                   vs choices with a demand signal (SIGNAL, as v2x_ties) vs, in addition, candidates
                   whose task is known
               (5) cold-start exposure sensitivity: +shift (0.25 / 0.5 / 1.0) under four rules (PFB_RULES of
                   v2_grow), DEMOTE and CAP as in the paper, and a finer popularity-weight grid near c = 1
               -> v2r_replay[_full] (one row per subsample x scenario), v2r_within[_full]
--part frontier (5) gaps to the c-frontier per tier on the fine and on the coarse (0.25) grid -> v2r_frontier
--part q1      (6) quality measured by the Open LLM Leaderboard v2 average (exact repo id, z-scored over the matched
               models; lb_na = no score): K_HINGE re-estimated with lb added, with lb replacing bench_z, and without
               quality, on author subsamples -> v2r_q1
--part pfb     (5, closed loop) collect PFB_* runs with PF_BASE at the same horizons (part_worlds) -> v2r_pfb_closed
usage: sbatch slurm/cpu_risk.sbatch --part replay --fracs 0.1 0.25 0.5 --seeds 0 1
"""
import argparse
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_mech as VM  # noqa: E402
from hfpa import paths  # noqa: E402
from hfpa.v2data import load_rows, split, write  # noqa: E402

T = paths.TABLES / "v2"
COMPS = ["task_hist", "lang_hist", "size_dist", "ds_task", "ds_lang", "txt_sim"]
C_FINE = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5]
C_COARSE = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
SHIFTS = [0.25, 0.5, 1.0]


# ------------------------------------------------------------------ (1) seeds
def perm_p(a, b):
    """Exact two-sided permutation p of the difference in means (all splits of the pooled seeds)."""
    x = np.r_[a, b]
    obs = abs(a.mean() - b.mean())
    n, cnt, tot = len(a), 0, 0
    for idx in combinations(range(len(x)), n):
        m = np.zeros(len(x), bool)
        m[list(idx)] = True
        cnt += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12
        tot += 1
    return cnt / tot


def part_seeds():
    from scipy.stats import ttest_ind
    W = pd.read_csv(T / "v2m_worlds.csv")
    W = W[W.until == "full"]
    meas = ["top10", "eff_parents", "gini", "org_top10", "share_young90", "turnover", "chosen_imatch", "d_stay_real_pp"]
    rows = []
    for net in ["W_POP", "PF_BASE", "W_FIT", "W_FITX", "REAL"]:
        x = W[W.network == net]
        for m in meas:
            v = x[m].dropna().to_numpy()
            if not len(v):
                continue
            rows.append(dict(comparison="world", network=net, measure=m, seeds=len(v), mean=v.mean(),
                             sd=v.std(ddof=1) if len(v) > 1 else np.nan, min=v.min(), max=v.max(),
                             values=" ".join(f"{z:.4g}" for z in v)))
    for na, nb in [("W_POP", "PF_BASE"), ("W_FITX", "PF_BASE"), ("W_FITX", "W_FIT")]:
        for m in meas:
            a = W[W.network == na][m].dropna().to_numpy()
            b = W[W.network == nb][m].dropna().to_numpy()
            if len(a) < 2 or len(b) < 2:
                continue
            t = ttest_ind(a, b, equal_var=False)
            rows.append(dict(comparison=f"{na} - {nb}", network="", measure=m, seeds=f"{len(a)}+{len(b)}",
                             mean=a.mean() - b.mean(), sd=np.nan, min=np.nan, max=np.nan,
                             welch_t=t.statistic, welch_p=t.pvalue, perm_p=perm_p(a, b),
                             overlap=bool(max(a.min(), b.min()) <= min(a.max(), b.max()))))
    P = pd.read_csv(T / "v2m_popweight.csv")
    P = P[(P.fit_scale == "F1") & (P.until == "full")]
    for m in ["top10", "eff_parents", "share_young90", "org_top10"]:
        for c, g in P.groupby("c"):
            v = g[m].to_numpy()
            rows.append(dict(comparison="popularity weight scan", network=f"PW_F1 c={c:.2f}", measure=m, seeds=len(v),
                             mean=v.mean(), sd=v.std(ddof=1), min=v.min(), max=v.max()))
    D = pd.DataFrame(rows)
    write(D, "v2r_seeds", "Risk check 1: world 1 vs world 2 across seeds (closed loop, full horizon)",
          "Per world and measure: mean, SD, range and the seed values; W_POP - PF_BASE, W_FITX - PF_BASE, W_FITX - W_FIT: "
          "difference in means, Welch t, "
          "exact permutation p over all splits of the pooled seeds, overlap = the seed ranges overlap. Popularity-"
          "weight scan (PW_F1, 5 seeds) for the same measures.")
    return D


# ------------------------------------------------------------------ (2) B1 decomposition from the full replay
def part_b1():
    D = pd.read_csv(T / "v2m_replay_welfare_b_full.csv")
    wc = VM.welfare_coefs()
    pp = wc["p"] * (1 - wc["p"])
    base = D[(D.scenario == "F1") & (D.c == 1.0)].iloc[0]
    dI, dM = D.e_ipop - base.e_ipop, D.e_imatch - base.e_imatch
    R = D[["scenario", "c"]].copy()
    R["dE_ipop"], R["dE_imatch"] = dI, dM
    R["stay_b1_pp"] = D.d_stay_b1_pp
    R["stay_b1_pop_pp"] = 100 * pp * wc["b_pop"] * dI
    R["stay_b1_match_pp"] = 100 * pp * wc["b_match"] * dM
    R["child_b1_pct"] = D.d_child_b1_pct
    R["child_b1_pop_pct"] = 100 * wc["g_pop"] * dI
    R["child_b1_match_pct"] = 100 * wc["g_match"] * dM
    R["match_share_of_stay_b1"] = R.stay_b1_match_pp / R.stay_b1_pp
    write(R, "v2r_b1", "Risk check 2: B1 split into the popularity-index and match-index parts (replay, full sample)",
          f"B1 = 100 p(1-p) (b_pop dE[I_pop] + b_match dE[I_match]) for the stay rate and 100 (g_pop dE[I_pop] + "
          f"g_match dE[I_match]) for the child outcome, against (F1, c = 1); b_pop = {wc['b_pop']:.4f}, b_match = "
          f"{wc['b_match']:.4f}, p = {wc['p']:.3f}, g_pop = {wc['g_pop']:.4f}, g_match = {wc['g_match']:.4f}.")
    return R


# ------------------------------------------------------------------ (2-5) one replay pass
def part_replay(fracs, seeds):
    from v2_explore import author_subset, subsample
    from v2_grow import PFB_RULES, PF_SHIFT
    from hfpa.features.groups import GROUPS
    rows, ch = load_rows(VM.SPEC, "planA")
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(VM.HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(VM.OUT / "kernel_fit.pkl", "rb"))["K_HINGE"]
    feats = list(K["feats"])
    coef = dict(zip(feats, K["coef"]))
    fe_u = np.asarray(K["fe"], np.float64)
    Cf = pickle.load(open(VM.CDIR / "v2_est" / "clogit.pkl", "rb"))
    bI = dict(zip(Cf["feats"], Cf["nofe"]["coef"]))
    w_ipop = np.array([bI.get(f, 0.0) if f in GROUPS["pop"] else 0.0 for f in feats])
    w_imatch = np.array([bI.get(f, 0.0) if f in GROUPS["match"] else 0.0 for f in feats])
    theta = np.array([bI[c] for c in COMPS])
    PO = pd.read_parquet(VM.OUT / "parent_outcomes.parquet").set_index("parent")
    prior = pickle.load(open(VM.OUT / "parent_outcomes_prior.pkl", "rb"))
    OS = VM.outcome_samples()
    A = pickle.load(open(paths.INTERIM / "v2_idx" / "A.pkl", "rb"))
    ild, ilr, ihd, iag = (feats.index(x) for x in ("log_deg", "lrec30", "has_deg", "log_age"))
    ih = [feats.index(x) for x in VM.HINGE]
    wb = VM.replay_weights(feats, coef, 1.0, 1.0)
    scen = [("F1", c, VM.replay_weights(feats, coef, c, 1.0), None) for c in C_FINE]
    scen += [(f"PFB_{s:.2f}_{r}", 1.0, wb, ("boost", s, *PFB_RULES[r])) for s in SHIFTS for r in PFB_RULES]
    scen += [("PF_DEMOTE", 1.0, wb, ("demote",)), ("PF_CAP", 1.0, wb, ("cap",))]
    out, within = [], []
    for fr in fracs:
        for sd in (seeds if fr < 1 else [0]):
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            keep = author_subset(ch, fr, sd)
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            cand = R.cand_id.to_numpy()
            chosen = R.chosen.to_numpy() == 1

            def rs(x):
                return np.add.reduceat(x, starts)

            def loo_eb(sm_s, n_s, own_d, pr):
                sm_ = sm_s.reindex(cand).fillna(0).to_numpy()
                n = n_s.reindex(cand).fillna(0).to_numpy()
                own = pd.Series(own_d).reindex(cid).to_numpy()
                lo = chosen & ~np.isnan(own)
                sm_ = np.where(lo, sm_ - np.nan_to_num(own), sm_)
                n = np.where(lo, n - 1, n)
                return VM.eb_shrink(sm_, n, *pr), n > 0

            # yardsticks: y per candidate row, coverage, fill values from the parent-level distribution
            Y, FILL = {}, {}
            for name in ("stay", "child"):
                pr = prior[name]
                Y[f"{name}_eb"] = loo_eb(PO[f"{name}_sum"], PO[f"{name}_n"], prior[f"{name}_own"],
                                         (pr["mu"], pr["sig2"], pr["tau2"]))
                npar = PO[f"{name}_n"].fillna(0).to_numpy()
                ebp = PO[f"{name}_eb"].to_numpy()
                FILL[f"{name}_eb"] = dict(mu=pr["mu"], low=float(np.nanmean(ebp[(npar >= 1) & (npar < 10)])),
                                          p10=float(np.nanpercentile(ebp[npar >= 1], 10)),
                                          p90=float(np.nanpercentile(ebp[npar >= 1], 90)))
                X_, y = OS[name]
                X_ = X_ if keep is None else X_[X_.author.isin(keep)]
                Z = X_[["parent", "author"]].copy()
                Z["z"], _ = VM.net_of_author(X_, y)
                smz, nz, muz, s2z, t2z = VM.eb_prior(Z, "z")
                Y[f"{name}_net"] = loo_eb(smz, nz, Z.z.to_dict(), (muz, s2z, t2z))
                netp = VM.eb_shrink(smz.to_numpy(), nz.to_numpy(), muz, s2z, t2z)
                nn = nz.to_numpy()
                FILL[f"{name}_net"] = dict(mu=muz, low=float(netp[(nn >= 1) & (nn < 10)].mean()),
                                           p10=float(np.percentile(netp, 10)), p90=float(np.percentile(netp, 90)))
            lq = R.log_q.to_numpy(np.float64)
            fe_id = R.fe.to_numpy()
            X = R[feats].to_numpy(np.float64)
            dd = np.where(X[:, ihd] > 0, np.exp(X[:, ild]), 0)
            age = np.expm1(X[:, iag])
            young = (age < 90).astype(np.float64)
            Ipop, Imatch = X @ w_ipop, X @ w_imatch
            # availability of the match components (demand: author history / dataset demand; supply: the candidate)
            hh, dh = R.hist_has.to_numpy() > 0, R.ds_has.to_numpy() > 0
            th = R.txt_has.to_numpy() > 0
            t_ok, l_ok = A["task"][cand] >= 0, A["lang"][cand] != 0
            AV = np.column_stack([t_ok & hh, l_ok & hh, R.size_na.to_numpy() == 0, t_ok & dh, l_ok & dh,
                                  R.txt_na.to_numpy() == 0]).astype(np.float64)
            XC = R[COMPS].to_numpy(np.float64)
            # (4) within-set variation, once per subsample
            sig = rs((hh | dh | th).astype(np.float64)) > 0  # SIGNAL as v2x_ties

            def wsd(v, m=None):
                m = np.ones(len(v), bool) if m is None else m
                n = rs(m.astype(np.float64))
                s1, s2 = rs(np.where(m, v, 0.0)), rs(np.where(m, v * v, 0.0))
                var = np.where(n > 1, s2 / np.maximum(n, 1) - (s1 / np.maximum(n, 1)) ** 2, np.nan)
                return np.sqrt(np.maximum(var, 0)), n

            for lab, csel, rsel in [("all choices", np.ones(len(starts), bool), None),
                                    ("choices with a demand signal", sig, None),
                                    ("demand signal, candidates with a known task", sig, t_ok)]:
                sp_, _ = wsd(Ipop, rsel)
                sm_, n_ = wsd(Imatch, rsel)
                ok = csel & (n_ > 1)
                # ties at the best match among candidates with d > 0 (and the chosen parent), as v2x_ties
                tm = (dd > 0) | chosen
                if rsel is not None:
                    tm = tm & (rsel | chosen)
                mx = np.maximum.reduceat(np.where(tm, Imatch, -np.inf), starts)
                at = tm & (np.abs(Imatch - np.repeat(mx, lens)) < 1e-9)
                nt = rs(at.astype(np.float64))
                okt = csel & (rs(tm.astype(np.float64)) > 1)
                within.append(dict(frac=fr, seed=sd, subset=lab, choices=int(ok.sum()),
                                   share_of_choices=float(csel.mean()), sd_pop_median=float(np.nanmedian(sp_[ok])),
                                   sd_match_median=float(np.nanmedian(sm_[ok])), sd_match_mean=float(np.nanmean(sm_[ok])),
                                   ratio_median=float(np.nanmedian(sp_[ok]) / np.nanmedian(sm_[ok])),
                                   share_constant_match=float(np.mean(sm_[ok] < 1e-9)),
                                   multi_tie=float(np.mean(nt[okt] > 1)), ties_mean=float(nt[okt].mean())))
            print(pd.DataFrame(within[-3:]).round(3).to_string(), flush=True)
            # scenarios
            for name, c, w, kind in scen:
                Xs = X
                if kind is not None and kind[0] == "cap":
                    Xs = X.copy()
                    Xs[:, ild] = np.minimum(Xs[:, ild], np.log(100))
                    Xs[:, ilr] = np.minimum(Xs[:, ilr], np.log1p(30))
                    Xs[:, ih] = VM.hinge(Xs[:, ild], Xs[:, ilr])
                v = Xs @ w + fe_u[fe_id] - lq
                if kind is not None and kind[0] == "boost":
                    v = v + kind[1] * ((dd < kind[2]) & (age < kind[3]))
                elif kind is not None and kind[0] == "demote":
                    v = v - PF_SHIFT * (dd >= 1000)
                del Xs
                v = v - np.repeat(np.maximum.reduceat(v, starts), lens)
                e = np.exp(v)
                p = e / np.repeat(rs(e), lens)
                agg = pd.Series(p).groupby(cand).sum().to_numpy()
                agg = agg / agg.sum()
                rec = dict(frac=fr, seed=sd, scenario=name, c=c, choices=len(starts),
                           eff_replay=float(np.exp(-(agg[agg > 0] * np.log(agg[agg > 0])).sum())),
                           top10_replay=float(np.sort(agg)[::-1][:10].sum()), young90_replay=float(rs(p * young).mean()),
                           e_ipop=float(rs(p * Ipop).mean()), e_imatch=float(rs(p * Imatch).mean()))
                for nm, (y, cov) in Y.items():
                    mass, num = rs(p * cov), rs(p * cov * y)
                    ok = mass > 0
                    rec[f"w_{nm}"] = float((num[ok] / mass[ok]).mean())  # renormalised (the paper's yardstick)
                    rec[f"mass_{nm}"] = float(mass.mean())
                    for fl, val in FILL[nm].items():
                        rec[f"w_{nm}_{fl}"] = float((num + (1 - mass) * val).mean())
                for j, comp in enumerate(COMPS):
                    rec[f"ex_{comp}"] = float(rs(p * XC[:, j]).mean())
                    rec[f"ea_{comp}"] = float(rs(p * AV[:, j]).mean())
                out.append(rec)
            print(fr, sd, "done", flush=True)
            del R, X
    sfx = "_full" if all(f >= 1 for f in fracs) else ""
    D = pd.DataFrame(out)
    base = D[(D.scenario == "F1") & (D.c == 1.0)].set_index(["frac", "seed"])
    key = list(zip(D.frac, D.seed))
    for col in [x for x in D.columns if x.startswith("w_")]:
        D["d" + col[1:] + ("_pp" if "stay" in col else "_pct")] = 100 * (D[col] - base[col].reindex(key).to_numpy())
    # B1 and its match part split into availability and conditional match (pooled E[x] = E[a] E[x | a])
    wc = VM.welfare_coefs()
    pp = wc["p"] * (1 - wc["p"])
    dI = D.e_ipop - base.e_ipop.reindex(key).to_numpy()
    dM = D.e_imatch - base.e_imatch.reindex(key).to_numpy()
    D["d_stay_b1_pp"] = 100 * pp * (wc["b_pop"] * dI + wc["b_match"] * dM)
    D["d_stay_b1_pop_pp"] = 100 * pp * wc["b_pop"] * dI
    D["d_stay_b1_match_pp"] = 100 * pp * wc["b_match"] * dM
    av_part = np.zeros(len(D))
    for j, comp in enumerate(COMPS):
        ea, ex = D[f"ea_{comp}"], D[f"ex_{comp}"]
        ea0, ex0 = base[f"ea_{comp}"].reindex(key).to_numpy(), base[f"ex_{comp}"].reindex(key).to_numpy()
        xc, xc0 = ex / ea, ex0 / ea0
        av_part += theta[j] * (ea - ea0) * (xc + xc0) / 2
    D["dE_imatch"] = dM
    D["dE_imatch_avail"] = av_part
    D["d_stay_b1_match_avail_pp"] = 100 * pp * wc["b_match"] * av_part
    D["d_stay_b1_match_cond_pp"] = D.d_stay_b1_match_pp - D.d_stay_b1_match_avail_pp
    write(D, f"v2r_replay{sfx}", "Risk checks 2, 3, 5 in the replay: B1 split, coverage bounds, cold-start sensitivity",
          "Replay at the real states (K_HINGE), author subsamples of v2m_replay_welfare_b. w_<y> = renormalised over "
          "candidates with a record (the paper's yardstick), w_<y>_<fill> = candidates without a record set to mu (prior "
          "mean), low (mean of parents with 1-9 observations), p10 / p90 (percentiles of parents with a record); y = "
          "stay_eb / child_eb (EB) or stay_net / child_net (B2). d_* against (F1, c = 1) of the same subsample. B1 = "
          "100 p(1-p)(b_pop dE[I_pop] + b_match dE[I_match]); its match part split into availability (change in the "
          "share of probability on candidates where a component is observable) and conditional match. PFB_<shift>_<rule>"
          " = cold-start exposure (rules of v2_grow.PFB_RULES; PFB_0.50_d10a90 = PF_BOOST).")
    write(pd.DataFrame(within), f"v2r_within{sfx}", "Risk check 4: within-set variation of the popularity and match "
          "indices and ties at the best match, by demand signal", "Same subsamples. sd_* = within-set SD of the plan-A "
          "no-FE group indices (median over choices); share_constant_match = sets with a constant match index; "
          "multi_tie / ties_mean = several candidates at the best match (candidates with d > 0 and the chosen parent). "
          "Demand signal = SIGNAL (author history, dataset demand or child card text), as v2x_ties.")
    return D


def part_frontier(table="v2r_replay"):
    D = pd.read_csv(T / f"{table}.csv")
    ms = ["d_stay_eb_pp", "d_child_eb_pct", "d_stay_net_pp", "d_child_net_pct", "d_stay_b1_pp"]
    rows = []
    for (fr, sd), g in D.groupby(["frac", "seed"]):
        F = g[g.scenario == "F1"].sort_values("c")
        for grid, cs in (("fine", C_FINE), ("coarse", C_COARSE)):
            Fg = F[F.c.round(4).isin([round(x, 4) for x in cs])]
            xs = np.log(Fg.eff_replay.to_numpy())[::-1]
            for _, r in g[g.scenario != "F1"].iterrows():
                rec = dict(frac=fr, seed=sd, grid=grid, scenario=r.scenario,
                           d_eff_pct=100 * (r.eff_replay / float(F[F.c == 1.0].eff_replay.iloc[0]) - 1))
                for m in ms:
                    rec[m] = r[m]
                    rec[f"gap_{m}"] = r[m] - float(np.interp(np.log(r.eff_replay), xs, Fg[m].to_numpy()[::-1]))
                rec["above_all"] = all(rec[f"gap_{m}"] >= -0.02 for m in ms)
                rows.append(rec)
    P = pd.DataFrame(rows)
    write(P, "v2r_frontier", "Risk check 5: cold-start variants and platform levers against the popularity-weight "
          "frontier, fine vs coarse grid (replay, author subsamples)", "gap_* = scenario minus the c-frontier at the "
          "same first-order diversity (linear interpolation in log effective parents); fine grid c = 0, ..., 0.9, 0.95, "
          "1, 1.05, 1.1, 1.25, 1.5; coarse grid step 0.25 as in v2m_pareto. above_all = every gap >= -0.02.")
    return P


# ------------------------------------------------------------------ (6) leaderboard quality
def leaderboard_z():
    v2 = pd.read_parquet(paths.EXTERNAL / "quality" / "open_llm_leaderboard_v2_contents.parquet")
    v2 = v2.sort_values("Submission Date").drop_duplicates("fullname", keep="last").set_index("fullname")
    nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet", columns=["model_id"])
    s = v2["Average ⬆️"].reindex(nodes.model_id).to_numpy(np.float64)
    z = (s - np.nanmean(s)) / np.nanstd(s)
    print(f"leaderboard: {np.isfinite(z).sum():,} nodes with a score", flush=True)
    return z


def part_q1(fracs, seeds):
    from v2_explore import subsample
    from hfpa.features.groups import GROUPS5
    from hfpa.models.clogit import CLogit, to_buckets, uniform_ll
    from hfpa.v2data import drop_constant
    rows, ch = load_rows(VM.SPEC, "planA")
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(VM.HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    z = leaderboard_z()
    zc = z[rows.cand_id.to_numpy()]
    rows["lb_na"] = (~np.isfinite(zc)).astype(np.float32)
    rows["lb_z"] = np.nan_to_num(zc).astype(np.float32)
    base = sum(GROUPS5.values(), []) + VM.HINGE
    specs = {"K_HINGE (bench_z)": base,
             "+ leaderboard": base + ["lb_z", "lb_na"],
             "leaderboard replaces bench_z": [f for f in base if f not in ("bench_z", "bench_na")] + ["lb_z", "lb_na"],
             "no quality": [f for f in base if f not in ("bench_z",)]}
    out = []
    for fr in fracs:
        for sd in (seeds if fr < 1 else [0]):
            R = subsample(rows, ch, fr, sd)
            tr, ho = split(R, ch)
            chs = tr[tr.chosen == 1]
            cov = dict(lb_cov_chosen=float((chs.lb_na == 0).mean()), lb_cov_rows=float((tr.lb_na == 0).mean()),
                       bench_cov_chosen=float((chs.bench_na == 0).mean()))
            fits = {}
            for name, fl in specs.items():
                feats = drop_constant(tr, fl)
                D, Dh = to_buckets(tr, feats), to_buckets(ho, feats)
                m = CLogit(len(feats))
                res = m.fit(D, cluster=ch.author.reindex(D.choice_ids).to_numpy())
                u = float(uniform_ll(D).sum())
                hold = float(m.ll_per_choice(Dh).mean() - uniform_ll(Dh).mean())
                cf, se = dict(zip(feats, res["coef"])), dict(zip(feats, res["se_cl"]))
                fits[name] = res["ll"]
                out.append(dict(frac=fr, seed=sd, spec=name, n=D.n, ll=res["ll"], ll_uniform=u, hold_gain=hold,
                                **{f"coef_{x}": cf.get(x, np.nan) for x in ("lb_z", "lb_na", "bench_z", "bench_na")},
                                **{f"se_{x}": se.get(x, np.nan) for x in ("lb_z", "lb_na", "bench_z", "bench_na")},
                                **cov))
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[-1].items()}, flush=True)
                del D, Dh
            # quality's drop-one share of the likelihood gain over uniform attachment
            for r in out[-len(specs):]:
                r["quality_drop_one_share"] = (r["ll"] - fits["no quality"]) / (r["ll"] - r["ll_uniform"])
            del R, tr, ho
    write(pd.DataFrame(out), "v2r_q1", "Risk check 6: quality measured by the Open LLM Leaderboard v2 (Q1), K_HINGE "
          "re-estimated on author subsamples", "lb_z = Leaderboard v2 average (exact repo id), z-scored over the scored "
          "models; lb_na = no score. Specs: the paper's K_HINGE (quality = bench_z), with lb added, with lb replacing "
          "bench_z, and without bench_z. quality_drop_one_share = (ll - ll without bench_z) / (ll - ll uniform). SE "
          "clustered by author; hold_gain = holdout log-likelihood gain per choice over uniform.")


def part_pfb():
    from v2_grow import PFB_NETS
    worlds = {"PF_BASE": "2 all features"} | {n: n for n in PFB_NETS}
    VM.part_worlds(worlds=worlds, table="v2r_pfb_closed")


# ------------------------------------------------------------------ Q2: externally explained part of the hinge hub FE
def part_q2ext():
    """Quality tier Q2 for the closed loops: the part of the K_HINGE_FE hub FE (kernel_fit.pkl, the FE of the Q3 nets
    PWQ_*) explained by the Open LLM Leaderboard v2 average, with the main specification of v2_bounds --ext
    (+ redistributor dummy, log parameters; OLS among covered hubs, centred, 0 for hubs not covered)
    -> v2_mech/q_ext_hinge.npy (index = FE id, 0 = no hub) and v2r_q2_ext."""
    import v2_bounds as VB
    R = pickle.load(open(VM.CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))["K_HINGE_FE"]
    fe = np.asarray(R["fe"], np.float64)
    assert len(fe) == VB.N_FE + 1 and fe[0] == 0, len(fe)
    Tb = VB.fe_table()
    Tb["phi"] = fe[Tb.fe.to_numpy()]
    rows, q = [], np.zeros(VB.N_FE + 1)
    for name, cols in (("v2 average", ["v2_avg"]), ("arena rating", ["arena"])):
        s = Tb.dropna(subset=cols + ["redistributor", "lparams"])
        X = s[cols + ["redistributor", "lparams"]].to_numpy(float)
        A = np.column_stack([np.ones(len(s)), X])
        b, *_ = np.linalg.lstsq(A, s.phi.to_numpy(), rcond=None)
        qpart = X[:, :len(cols)] @ b[1:1 + len(cols)]
        rows.append(dict(source=name, hubs=len(s), share_of_hubs=len(s) / VB.N_FE, coef=b[1],
                         var_phi_all=Tb.phi.var(), var_phi_cov=s.phi.var(), var_qpart=qpart.var(),
                         quality_part_share=qpart.var() / s.phi.var(),
                         qpart_sd_vs_fe_sd_all=np.sqrt(qpart.var() / Tb.phi.var())))
        if name == "v2 average":
            q[s.fe.to_numpy()] = qpart - qpart.mean()
    np.save(VM.CDIR / "v2_mech" / "q_ext_hinge.npy", q)
    D = pd.DataFrame(rows)
    write(D, "v2r_q2_ext", "Quality tier Q2: part of the K_HINGE_FE hub FE explained by external quality",
          "OLS of the hub FE on the source + redistributor + log parameters among covered hubs; quality_part_share = "
          "Var(source part) / Var(FE) among covered hubs. The v2-average part (centred, 0 elsewhere) is the FE term "
          "of the Q2 closed loops PWQ2_<c> (v2_grow.py).")
    print(D.to_string())


# ------------------------------------------------------------------ core figure of the seven checks
def part_figure(frac=0.5):
    """fig_risk_checks: (a) seed spread of worlds 1 / 2 / 3x vs world 2 (closed loop), (b) coverage bounds of the c = 0
    and c = 1.5 stay change, (c) B1 split, (d) within-set SD ratio by demand signal, (e) cold start against the
    c-frontier, (f) Q1 coefficients by tier. Replay panels at author subsample frac (mean over seeds)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from paper_figures_kernel import C, INK, MUTED, GRAY, W as FW
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42})
    fig, ax = plt.subplots(2, 3, figsize=(FW * 1.5, 4.6))
    ax = ax.ravel()

    # (a) seeds, each measure relative to the world-2 seed mean
    Wd = pd.read_csv(T / "v2m_worlds.csv")
    Wd = Wd[Wd.until == "full"]
    meas = [("top10", "Top-10 share"), ("eff_parents", "Effective parents"), ("gini", "Gini"),
            ("share_young90", "Share < 90 d"), ("chosen_imatch", "Match index")]
    nets = [("W_POP", "1 popularity", C[1]), ("PF_BASE", "2 all features", C[0]), ("W_FITX", "3x fit ×7.18", C[2])]
    S = pd.read_csv(T / "v2r_seeds.csv")
    for j, (m, lab) in enumerate(meas):
        ref = Wd[Wd.network == "PF_BASE"][m].mean()
        for k, (n, nl, col) in enumerate(nets):
            v = Wd[Wd.network == n][m].dropna().to_numpy() / ref
            ax[0].scatter(v, np.full(len(v), j + (k - 1) * 0.22), s=9, color=col, label=nl if j == 0 else None,
                          edgecolor="white", linewidth=0.3, zorder=3)
        pp = S[(S.comparison == "W_POP - PF_BASE") & (S.measure == m)].perm_p
        if len(pp):
            ax[0].text(1.0, j - 0.42, f"perm p (1 vs 2) = {pp.iloc[0]:.3f}", fontsize=5.5, color=MUTED, ha="center")
    ax[0].axvline(1, color=MUTED, lw=0.7, ls=":")
    ax[0].set_xscale("log")
    ax[0].set_yticks(range(len(meas)))
    ax[0].set_yticklabels([l for _, l in meas])
    ax[0].invert_yaxis()
    ax[0].set_xlabel("relative to the world-2 seed mean (log)")
    ax[0].legend(fontsize=5.5, frameon=False, loc="lower left")
    ax[0].set_title("(a) Seed spread, closed loop, 5 seeds", loc="left", fontsize=7)
    ax[0].grid(axis="x")

    R = pd.read_csv(T / "v2r_replay.csv")
    R = R[R.frac == frac]
    F = R[R.scenario == "F1"].groupby("c").mean(numeric_only=True)

    # (b) coverage bounds
    fills = [("", "renormalised"), ("_mu", "prior mean"), ("_low", "rare parents"), ("_p10", "10th pct"), ("_p90", "90th pct")]
    for k, (yard, yl, col) in enumerate([("eb", "raw average", C[1]), ("net", "net of adopter", C[0])]):
        for j, (f, fl) in enumerate(fills):
            for c, mk in [(0.0, "o"), (1.5, "s")]:
                ax[1].scatter(F.loc[c, f"d_stay_{yard}{f}_pp"], j + (k - 0.5) * 0.3, marker=mk, s=12, color=col,
                              label=(f"{yl}, c = {c:g}" if j == 0 else None), edgecolor="white", linewidth=0.3)
    ax[1].axvline(0, color=MUTED, lw=0.7, ls=":")
    ax[1].set_yticks(range(len(fills)))
    ax[1].set_yticklabels([fl for _, fl in fills])
    ax[1].invert_yaxis()
    ax[1].set_xlabel("stay change vs c = 1 (pp)")
    ax[1].text(0.99, 0.02, f"mass with a record, c = 0: {F.loc[0.0, 'mass_stay_eb']:.0%} (raw) / "
               f"{F.loc[0.0, 'mass_stay_net']:.0%} (net)", transform=ax[1].transAxes, fontsize=5.5, color=MUTED,
               ha="right")
    ax[1].legend(fontsize=5.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    ax[1].set_title("(b) Unrecorded candidates filled with ...", loc="left", fontsize=7)
    ax[1].grid(axis="x")

    # (c) B1 split
    cs = [c for c in F.index if c != 1.0]
    parts = [("d_stay_b1_pop_pp", "popularity index", C[1]), ("d_stay_b1_match_avail_pp", "match: availability", C[2]),
             ("d_stay_b1_match_cond_pp", "match: conditional", C[3])]
    x = np.arange(len(cs))
    pos, neg = np.zeros(len(cs)), np.zeros(len(cs))
    for col_, lab, col in parts:
        v = F.loc[cs, col_].to_numpy()
        base = np.where(v >= 0, pos, neg)
        ax[2].bar(x, v, bottom=base, color=col, width=0.7, label=lab)
        pos += np.where(v >= 0, v, 0)
        neg += np.where(v < 0, v, 0)
    ax[2].axhline(0, color=MUTED, lw=0.6)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([f"{c:g}" for c in cs], fontsize=5.5)
    ax[2].set_xlabel("popularity weight c")
    ax[2].set_ylabel("B1 stay change vs c = 1 (pp)")
    ax[2].legend(fontsize=5.5, frameon=False, loc="lower right")
    ax[2].set_title("(c) Same-developer yardstick B1 split", loc="left", fontsize=7)
    ax[2].grid(axis="y")

    # (d) within-set SD
    Wi = pd.read_csv(T / "v2r_within.csv")
    Wi = Wi[Wi.frac == frac].groupby("subset", sort=False).mean(numeric_only=True)
    lab = {"all choices": "all choices", "choices with a demand signal": "with demand signal",
           "demand signal, candidates with a known task": "+ candidate task known"}
    y = np.arange(len(Wi))
    ax[3].barh(y, Wi.ratio_median, color=C[0], height=0.6)
    for i, (r, t) in enumerate(zip(Wi.ratio_median, Wi.multi_tie)):
        ax[3].text(r + 0.3, i, f"{r:.1f}×   ties at best match {t:.0%}", va="center", fontsize=5.5, color=INK)
    ax[3].set_yticks(y)
    ax[3].set_yticklabels([lab.get(s, s) for s in Wi.index])
    ax[3].invert_yaxis()
    ax[3].set_xlim(0, Wi.ratio_median.max() * 1.9)
    ax[3].set_xlabel("within-set SD: popularity / match (median)")
    ax[3].set_title("(d) Popularity vs match variation in a set", loc="left", fontsize=7)
    ax[3].grid(axis="x")

    # (e) frontier, net-of-adopter stay
    e0 = F.loc[1.0, "eff_replay"]
    fc = F.sort_index()
    ax[4].plot(100 * (fc.eff_replay / e0 - 1), fc.d_stay_net_pp, color=GRAY, lw=1, marker="o", ms=2.2,
               label="lower / raise c (fine grid)")
    sc = R[R.scenario != "F1"].groupby("scenario").mean(numeric_only=True)
    for n, r in sc.iterrows():
        col = C[2] if n.startswith("PFB") else C[1]
        ax[4].scatter(100 * (r.eff_replay / e0 - 1), r.d_stay_net_pp, s=10, color=col, zorder=3,
                      edgecolor="white", linewidth=0.3)
        if not n.startswith("PFB") or n in ("PFB_1.00_d10", "PFB_1.00_a90"):
            ax[4].annotate(n.replace("PF_", "").replace("PFB_", "start "), (100 * (r.eff_replay / e0 - 1), r.d_stay_net_pp),
                           fontsize=5, color=MUTED, xytext=(3, 2), textcoords="offset points")
    ax[4].scatter([], [], s=10, color=C[2], label="cold start, 12 variants")
    ax[4].scatter([], [], s=10, color=C[1], label="demote / cap")
    ax[4].set_xscale("symlog", linthresh=10)
    ax[4].set_xlim(-100, 400)
    ax[4].set_ylim(-4, 1)
    ax[4].axhline(0, color=MUTED, lw=0.6, ls=":")
    ax[4].set_xlabel("effective parents vs c = 1 (%)")
    ax[4].set_ylabel("stay, net of adopter (pp)")
    ax[4].legend(fontsize=5.5, frameon=False, loc="lower left")
    ax[4].set_title("(e) Cold start against the c-frontier", loc="left", fontsize=7)
    ax[4].grid()

    # (f) Q1
    Q = pd.read_csv(T / "v2r_q1.csv")
    specs = [("+ leaderboard", "coef_lb_z", "se_lb_z", "leaderboard z (with bench_z)", C[0]),
             ("leaderboard replaces bench_z", "coef_lb_z", "se_lb_z", "leaderboard z (alone)", C[2]),
             ("K_HINGE (bench_z)", "coef_bench_z", "se_bench_z", "bench_z (paper)", C[1])]
    tiers = sorted(Q.frac.unique())
    for k, (sp, cc, ss, lab_, col) in enumerate(specs):
        for i, fr in enumerate(tiers):
            g = Q[(Q.spec == sp) & (Q.frac == fr)]
            for sd, (_, r) in enumerate(g.iterrows()):
                xx = i + (k - 1) * 0.22 + (sd - 0.5) * 0.08
                ax[5].errorbar(xx, r[cc], yerr=1.96 * r[ss], fmt="o", ms=2.5, color=col, lw=0.7,
                               label=lab_ if (i == 0 and sd == 0) else None)
    ax[5].axhline(0, color=MUTED, lw=0.6, ls=":")
    ax[5].set_xticks(range(len(tiers)))
    ax[5].set_xticklabels([f"{t:.0%}" for t in tiers])
    ax[5].set_xlabel("author subsample (2 seeds each)")
    ax[5].set_ylabel("coefficient (95% CI, author-clustered)")
    sh = Q[Q.spec == "+ leaderboard"].quality_drop_one_share.mean()
    cov = Q.lb_cov_chosen.mean()
    ax[5].text(0.99, 0.02, f"chosen parents with a score {cov:.0%}; quality share of fit {sh:.2%}",
               transform=ax[5].transAxes, fontsize=5.5, color=MUTED, ha="right")
    ax[5].legend(fontsize=5.5, frameon=False, loc="upper right")
    ax[5].set_title("(f) Quality via Open LLM Leaderboard (Q1)", loc="left", fontsize=7)
    ax[5].grid(axis="y")

    fig.suptitle(f"Risk checks of the story (replay panels: author subsample {frac:.0%}, mean of 2 seeds)",
                 fontsize=7.5, x=0.01, ha="left")
    fig.tight_layout(w_pad=1.0, h_pad=1.2)
    out = paths.FIGURES / "v2"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_f{int(round(frac * 100))}"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_risk_checks{tag}.{ext}", dpi=220)
    plt.close(fig)
    print("wrote", out / f"fig_risk_checks{tag}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["seeds", "b1", "replay", "frontier", "q1", "pfb", "figure", "q2ext"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    {"seeds": part_seeds, "b1": part_b1, "frontier": part_frontier, "pfb": part_pfb,
     "replay": lambda: part_replay(a.fracs, a.seeds), "q1": lambda: part_q1(a.fracs, a.seeds),
     "figure": lambda: [part_figure(f) for f in a.fracs], "q2ext": part_q2ext}[a.part]()
