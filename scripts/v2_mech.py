"""Concentration mechanisms (plan: note5). Small-scale first; full runs only after the user approves.

--part p0   Phase 0, from saved outputs only (no new model runs):
  networks  one table of the growth / SIR networks (v2_networks, v2_grow) -> v2m_networks; degree CCDF data
            (first adoptions per parent, seed 0 of each growth network and REAL) -> v2_mech/ccdf.parquet
  rerun     "rerun history" (Salganik et al. 2006): with the same event sequence and choice model, do the same
            parents win in every simulated world? Per network: overlap of each world's top-10 with the real top-10,
            mean pairwise overlap of top-10 sets across worlds, share of the real top-10 parents' adoptions kept,
            unpredictability U = mean over parents of the across-world variance of the market share (only parents
            with a positive share in some world), and Spearman correlation of parent counts with the real counts
  levels    concentration at three levels of aggregation: parent model, lineage root (nodes.root: the topmost
            ancestor) and the root's author (the releasing organization) -> v2m_levels
  corr      within-set correlation of the match and popularity indices (P5 coefficients, training first
            adoptions): is the popular candidate also the better-fitting one? All candidates and d > 0 only;
            mean match index by degree bin -> v2m_corr, v2m_match_by_deg
--part p2   Phase 2 small-scale tier (author subsamples --fracs x --seeds): candidate "brake" features computed from
            node metadata and the real edges, added to the five-group model one at a time and together:
  org_eco     log(1 + first-adoption-relevant adoptions, before t, of OTHER models whose lineage root has the same
              author as the candidate's root): the installed base of the releasing organization
  superseded  1 if the candidate's uploader released, between the candidate's birth and t, another model of the same
              modality, the same root status (base vs derived) and the same size class (round(log2 params); unknown
              = its own class); log_newer = log(1 + number of such models)
            Reported: coefficient (SE clustered by author), likelihood-ratio statistic, holdout gain per choice
            -> v2m_brake_fit
--part s5   network-level Shapley (Phase 1): networks grown by the five-group model re-estimated on each subset of
            the groups (v2_grow.py --s5-task, grow/mech/S5_<bits>__<until>__<seed>.parquet). Value of a subset =
            concentration of its network minus that of the empty subset (uniform attachment); concentration measured
            as -log(effective number of parents), top-10 share and the root-organization top-10 share. Shapley values
            per horizon, mean over seeds, next to the likelihood Shapley shares -> v2m_s5_nets, v2m_s5_shapley
usage: sbatch --exclude=<ds nodes> slurm/cpu.sbatch scripts/v2_mech.py --part p0
       sbatch --exclude=<ds nodes> slurm/gpu.sbatch scripts/v2_mech.py --part p2 --fracs 0.1 0.25 0.5 --seeds 0 1
"""
import argparse
import glob
import os
import pickle
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from hfpa import paths
from hfpa.v2data import cdir, load_rows, split, write

SPEC = "v2_pps"
CDIR = cdir(SPEC)
OUTD = CDIR / "v2_est" / "grow"
OUT = CDIR / "v2_mech"
T = paths.TABLES / "v2"
sys.path.insert(0, str(paths.REPO / "scripts"))


def grown():
    """{network: [DataFrame(choice_id, sim_parent, real_parent)] over seeds}."""
    G = {}
    for f in sorted(glob.glob(str(OUTD / "*_[0-9].parquet"))):
        net, _ = os.path.basename(f)[:-8].rsplit("_", 1)
        G.setdefault(net, []).append(pd.read_parquet(f, columns=["choice_id", "sim_parent", "real_parent"]))
    return G


def part_networks(G):
    A = pd.read_csv(T / "v2_networks.csv").assign(simulator="replay, no feedback (SIR) / simplified growth")
    B = pd.read_csv(T / "v2_grow.csv").assign(simulator="growth with feedback (v2_grow)")
    cols = ["simulator", "network", "top10_mean", "top10_std", "eff_parents_mean", "eff_parents_std", "gini_mean",
            "tail_alpha_mean", "turnover_mean", "n_parents_mean"]
    write(pd.concat([A, B], ignore_index=True)[cols], "v2m_networks", "Phase 0: all simulated networks in one table",
          "v2_networks: SF = simplified full-market growth (popularity terms, degree from first adoptions); SF-SIR / "
          "FULL / QF = importance resampling on the real candidate sets, no feedback. v2_grow: PPS sets drawn on "
          "simulated degrees, all features recomputed, all main choices counted.")
    rows = []
    r0 = next(iter(G.values()))[0]
    rows.append(pd.DataFrame({"network": "REAL", "count": r0.real_parent.value_counts().to_numpy()}))
    for net, L in G.items():
        rows.append(pd.DataFrame({"network": net, "count": L[0].sim_parent.value_counts().to_numpy()}))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_parquet(OUT / "ccdf.parquet", index=False)


def top(s, k=10):
    return set(s.value_counts().index[:k])


def part_rerun(G):
    r0 = next(iter(G.values()))[0]
    real = r0.real_parent.value_counts()
    real_top = set(real.index[:10])
    out = []
    for net, L in G.items():
        counts = [l.sim_parent.value_counts() for l in L]
        tops = [set(c.index[:10]) for c in counts]
        S = pd.concat([c / c.sum() for c in counts], axis=1).fillna(0)
        rt = real.reindex(S.index).fillna(0)
        out.append(dict(network=net, worlds=len(L),
                        overlap_real_top10=np.mean([len(t & real_top) / 10 for t in tops]),
                        overlap_between_worlds=np.mean([len(a & b) / 10 for a, b in combinations(tops, 2)])
                        if len(tops) > 1 else np.nan,
                        real_top10_share_kept=np.mean([c.reindex(list(real_top)).fillna(0).sum() / c.sum()
                                                       for c in counts]) / (real.iloc[:10].sum() / real.sum()),
                        unpredictability_U=float(S.var(axis=1, ddof=1).mean()) if len(L) > 1 else np.nan,
                        U_top100=float(S.loc[S.mean(axis=1).nlargest(100).index].var(axis=1, ddof=1).mean())
                        if len(L) > 1 else np.nan,
                        spearman_real=float(np.mean([pd.concat([c, real], axis=1).fillna(0).corr("spearman").iloc[0, 1]
                                                     for c in counts])),
                        same_parent_as_real=float(np.mean([(l.sim_parent == l.real_parent).mean() for l in L]))))
    write(pd.DataFrame(out), "v2m_rerun", "Phase 0: rerun history - do the same parents win in every simulated world?",
          "Worlds = seeds of v2_grow (same event sequence and model). real_top10_share_kept = adoptions of the real "
          "top-10 parents in a world relative to their real share. U = mean over parents of the across-world variance "
          "of the market share; U_top100 = the same over the 100 parents with the largest mean share.")


def part_levels(G):
    from v2_networks import metrics
    nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet", columns=["root", "author"])
    root = nodes.root.to_numpy()
    org = pd.factorize(nodes.author)[0][root]  # author of the lineage root
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    r0 = next(iter(G.values()))[0]
    t = ch.loc[r0.choice_id].to_numpy()
    out = []
    for net, par in [("REAL", [r0.real_parent.to_numpy()])] + [(n, [l.sim_parent.to_numpy() for l in L])
                                                               for n, L in G.items()]:
        for lev, f in (("parent model", lambda p: p), ("lineage root", lambda p: root[p]),
                       ("root organization", lambda p: org[p])):
            M = pd.DataFrame([metrics(f(p), t) for p in par]).mean()
            out.append(dict(network=net, level=lev, worlds=len(par), **M.to_dict()))
    write(pd.DataFrame(out), "v2m_levels", "Phase 0: concentration at three levels of aggregation (first adoptions)",
          "lineage root = topmost ancestor of the parent (nodes.root); root organization = author of that root. "
          "Turnover = mean quarterly share of the top-10 replaced. Simulated networks: mean over worlds.")


def part_corr():
    P = pickle.load(open(CDIR / "v2_samples" / "P5" / "fit.pkl", "rb"))
    feats, b, groups = P["feats"], P["nofe"]["coef"], P["groups"]
    rows, ch = load_rows(SPEC, "planA")
    tr, _ = split(rows, ch)
    del rows
    tr = tr.sort_values("choice_id", kind="stable").reset_index(drop=True)
    I = {}
    for g in ("pop", "match"):
        idx = [feats.index(f) for f in groups[g]]
        I[g] = tr[[feats[i] for i in idx]].to_numpy(np.float64) @ b[idx]
    used = tr.has_deg.to_numpy() > 0
    out = []
    for lab, keep in (("all candidates", np.ones(len(tr), bool)), ("candidates with d > 0", used)):
        cid = tr.choice_id.to_numpy()[keep]
        x, y = I["pop"][keep], I["match"][keep]
        D = pd.DataFrame({"c": cid, "x": x, "y": y, "xx": x * x, "yy": y * y, "xy": x * y, "n": 1})
        S = D.groupby("c").sum()
        n = S.n
        cov = S.xy / n - S.x * S.y / n ** 2
        vx, vy = S.xx / n - (S.x / n) ** 2, S.yy / n - (S.y / n) ** 2
        ok = (vx > 1e-12) & (vy > 1e-12) & (n >= 3)
        r = (cov / np.sqrt(vx * vy))[ok]
        pooled = np.corrcoef(x - np.repeat((S.x / n).to_numpy(), n.to_numpy()),
                             y - np.repeat((S.y / n).to_numpy(), n.to_numpy()))[0, 1]
        out.append(dict(sample=lab, choices=int(ok.sum()), share_choices_defined=float(ok.mean()),
                        corr_median=float(r.median()), corr_mean=float(r.mean()), share_positive=float((r > 0).mean()),
                        corr_pooled_within=float(pooled)))
    write(pd.DataFrame(out), "v2m_corr", "Phase 0: within-set correlation of the popularity and match indices "
          "(P5 coefficients, training first adoptions)",
          "Per choice: Pearson correlation across the candidates of its PPS set (sets with variation in both "
          "indices); pooled = correlation of the within-set deviations over all rows.")
    d = np.where(used, np.exp(tr.log_deg.to_numpy()), 0)
    bins = [-1, 0, 1, 3, 10, 30, 100, 300, 1000, 1e9]
    lab = ["0", "1", "2-3", "4-10", "11-30", "31-100", "101-300", "301-1000", ">1000"]
    B = pd.DataFrame({"deg": pd.cut(d, bins, labels=lab), "match": I["match"], "chosen": tr.chosen.to_numpy()})
    M = B.groupby("deg", observed=True).agg(rows=("match", "size"), match_mean=("match", "mean"),
                                            chosen_rate=("chosen", "mean")).reset_index()
    write(M, "v2m_match_by_deg", "Phase 0: mean match index of candidates by degree bin (training first adoptions)")


# ---------------------------------------------------------------- Phase 2: brake features (estimation tier)
BIG = 10 ** 10  # > any unix time


def count_before(keys_sorted, key, t):
    """number of events with the same key and time < t; keys_sorted = sorted(key * BIG + time)."""
    q = key.astype(np.int64) * BIG
    return np.searchsorted(keys_sorted, q + t, "left") - np.searchsorted(keys_sorted, q, "left")


class SuccIndex:
    """Succession features from node metadata only (shared by the estimation here and the growth simulator):
    n_newer(l, t) = models of the candidate's uploader born in (birth_l, t) with the same modality, root status and
    size class (round(log2 params_b); unknown = its own class)."""
    def __init__(self, nodes=None):
        if nodes is None:
            nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet",
                                    columns=["birth", "author_code", "is_root", "modality_code", "params_b"])
        self.birth = nodes.birth.to_numpy(np.int64)
        pb = nodes.params_b.to_numpy(np.float64)
        size = np.where(np.isfinite(pb) & (pb > 0), np.round(np.log2(np.where(pb > 0, pb, 1))), -99).astype(np.int64)
        self.grp = pd.factorize(pd.MultiIndex.from_arrays([nodes.author_code.to_numpy(), nodes.modality_code.to_numpy(),
                                                           nodes.is_root.to_numpy(), size]))[0].astype(np.int64)
        self.k_grp = np.sort(self.grp * BIG + self.birth)

    def n_newer(self, c, t):
        g = self.grp[c]
        return np.maximum(count_before(self.k_grp, g, t) - count_before(self.k_grp, g, self.birth[c] + 1), 0)

    def matrix(self, c, t):
        """columns SUCC = (superseded, log_newer)."""
        n = self.n_newer(np.asarray(c, np.int64), np.asarray(t, np.int64))
        return np.column_stack([(n > 0).astype(np.float64), np.log1p(n)])


SUCC = ["superseded", "log_newer"]


def brake_features(rows, t_of_choice):
    from hfpa.features.groups import MAIN
    nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet",
                            columns=["birth", "author_code", "root", "is_root", "modality_code", "params_b"])
    birth = nodes.birth.to_numpy(np.int64)
    org = nodes.author_code.to_numpy(np.int64)[nodes.root.to_numpy()]
    E = pd.read_parquet(paths.PROCESSED / "edges" / "edges.parquet", columns=["child_idx", "parent_idx", "rel_type"])
    E = E[E.rel_type.isin(MAIN)]
    et = birth[E.child_idx.to_numpy()]
    ep = E.parent_idx.to_numpy(np.int64)
    k_par = np.sort(ep * BIG + et)
    k_org = np.sort(org[ep] * BIG + et)
    c = rows.cand_id.to_numpy(np.int64)
    t = t_of_choice
    d_own = count_before(k_par, c, t)
    d_org = count_before(k_org, org[c], t)
    F = {"org_eco": np.log1p(np.maximum(d_org - d_own, 0)).astype(np.float32)}
    n_newer = SuccIndex(nodes).n_newer(c, t)
    F["superseded"] = (n_newer > 0).astype(np.float32)
    F["log_newer"] = np.log1p(n_newer).astype(np.float32)
    # controls (p2 round 2): a prolific uploader vs replacement by a substitute
    au = nodes.author_code.to_numpy(np.int64)
    k_au = np.sort(au * BIG + birth)
    n_any = np.maximum(count_before(k_au, au[c], t) - count_before(k_au, au[c], birth[c] + 1), 0)
    F["log_newer_other"] = np.log1p(np.maximum(n_any - n_newer, 0)).astype(np.float32)
    F["log_up_before"] = np.log1p(count_before(k_au, au[c], birth[c])).astype(np.float32)
    return F


BRAKES = {"org_eco": ["org_eco"], "succession": ["superseded", "log_newer"], "both": ["org_eco", "superseded", "log_newer"]}
# round 2: succession with the placebo (newer models of a different type by the same uploader) and prolificness
BRAKES2 = {"succession": ["superseded", "log_newer"],
           "succession + controls": ["superseded", "log_newer", "log_newer_other", "log_up_before"]}


def part_p2(fracs, seeds, brakes=None, table="v2m_brake_fit"):
    brakes = brakes or BRAKES
    from hfpa.features.groups import GROUPS5
    from hfpa.models.clogit import CLogit, to_buckets, uniform_ll
    from v2_explore import subsample
    from hfpa.v2data import drop_constant
    rows, ch = load_rows(SPEC, "planA")
    t = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    B = brake_features(rows, t.reindex(rows.choice_id).to_numpy(np.int64))
    for k, v in B.items():
        rows[k] = v
    ch_r = rows[rows.chosen == 1]
    print({k: (float(rows[k].mean()), float(ch_r[k].mean())) for k in B}, flush=True)
    base = sum(GROUPS5.values(), [])
    out = []
    for f in fracs:
        for s in (seeds if f < 1 else [0]):
            R = subsample(rows, ch, f, s)
            tr, ho = split(R, ch)
            for name, extra in [("base", [])] + list(brakes.items()):
                feats = drop_constant(tr, base + extra)
                D, Dh = to_buckets(tr, feats), to_buckets(ho, feats)
                m = CLogit(len(feats))
                res = m.fit(D, cluster=ch.author.reindex(D.choice_ids).to_numpy())
                hold = float(m.ll_per_choice(Dh).mean() - uniform_ll(Dh).mean())
                rec = dict(frac=f, seed=s, model=name, n=D.n, ll=res["ll"], hold_gain=hold)
                for x in ["org_eco", "superseded", "log_newer", "log_newer_other", "log_up_before", "log_deg", "lrec30"]:
                    if x in feats:
                        i = feats.index(x)
                        rec[f"b_{x}"], rec[f"se_{x}"] = float(res["coef"][i]), float(res["se_cl"][i])
                out.append(rec)
                print(rec, flush=True)
                del D, Dh
            base_ll = next(r["ll"] for r in out if r["frac"] == f and r["seed"] == s and r["model"] == "base")
            for r in out:
                if r["frac"] == f and r["seed"] == s:
                    r["LR"] = 2 * (r["ll"] - base_ll)
    write(pd.DataFrame(out), table, "Phase 2 (small scale): brake features added to the five-group model, "
          "author subsamples", "org_eco = log(1 + earlier adoptions of other models of the same root organization); "
          "superseded / log_newer = the uploader released a newer model of the same modality, root status and size "
          "class. LR against the base model on the same subsample; hold_gain = holdout mean log-likelihood over "
          "uniform (nats per choice).")


# ---------------------------------------------------------------- Phase 1: network-level Shapley
P5_ORDER = ["pop", "qual", "match", "self", "habit"]


def shapley_from_values(v, n=5):
    """v: {bitmask int: value}; bit i (from the left of the 5-char string) = player i. Returns list of values."""
    from math import factorial
    phi = np.zeros(n)
    for S in range(2 ** n):
        for i in range(n):
            bit = 1 << (n - 1 - i)
            if S & bit:
                continue
            k = bin(S).count("1")
            w = factorial(k) * factorial(n - k - 1) / factorial(n)
            phi[i] += w * (v[S | bit] - v[S])
    return phi


def part_s5(prefix="S5"):
    """prefix S5 = linear kernel subset fits (P5); H5 = hinge kernel subset fits (h5_fit.pkl)."""
    from v2_networks import metrics
    nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet", columns=["root", "author"])
    org = pd.factorize(nodes.author)[0][nodes.root.to_numpy()]
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    rec = []
    for f in sorted(glob.glob(str(OUTD / "mech" / f"{prefix}_*__*__*.parquet"))):
        net, until, seed = os.path.basename(f)[:-8].split("__")
        r = pd.read_parquet(f)
        t = ch.loc[r.choice_id].to_numpy()
        m = metrics(r.sim_parent.to_numpy(), t)
        mo = metrics(org[r.sim_parent.to_numpy()], t)
        real_top = set(r.real_parent.value_counts().index[:10])
        rec.append(dict(net=net, bits=net[3:], until=until, seed=int(seed), n=len(r), top10=m["top10"],
                        eff=m["eff_parents"], conc=-np.log(m["eff_parents"]), gini=m["gini"], turnover=m["turnover"],
                        org_top10=mo["top10"], org_turnover=mo["turnover"],
                        overlap_real_top10=len(set(r.sim_parent.value_counts().index[:10]) & real_top) / 10))
        if net == f"{prefix}_00000" and seed == "0":
            mr = metrics(r.real_parent.to_numpy(), t)
            mro = metrics(org[r.real_parent.to_numpy()], t)
            rec.append(dict(net="REAL", bits="REAL", until=until, seed=0, n=len(r), top10=mr["top10"],
                            eff=mr["eff_parents"], conc=-np.log(mr["eff_parents"]), gini=mr["gini"],
                            turnover=mr["turnover"], org_top10=mro["top10"], org_turnover=mro["turnover"],
                            overlap_real_top10=1.0))
    N = pd.DataFrame(rec)
    write(N.sort_values(["until", "bits", "seed"]), f"v2m_{prefix.lower()}_nets", "Phase 1: networks grown by the subset models "
          "(five-group model re-estimated on each subset of the groups)")
    lab = {"pop": "popularity", "qual": "general quality", "match": "demand match", "self": "self-supply", "habit": "habit"}
    if prefix == "S5":
        L = pd.read_csv(T / "v2s_P5_shapley.csv")
        L = L[(L.variant == "no FE") & (L.partition == "groups") & (L.measure == "in-sample")]
    else:
        from hfpa.v2data import shares
        Hf = pickle.load(open(OUT / "h5_fit.pkl", "rb"))
        sh, _ = shares(Hf["fits"], list(Hf["groups"]))
        L = pd.DataFrame([dict(group=lab[g], share=v["share"]) for g, v in sh.items()])
    out = []
    for until, G in N[N.net != "REAL"].groupby("until"):
        M = G.groupby("bits")[["conc", "top10", "org_top10", "overlap_real_top10"]].mean()
        if len(M) < 32:
            print(f"{until}: only {len(M)} subsets", flush=True)
            continue
        for metric in ["conc", "top10", "org_top10", "overlap_real_top10"]:
            v = {int(b, 2): M.loc[b, metric] for b in M.index}
            phi = shapley_from_values(v)
            tot = v[31] - v[0]
            for g, x in zip(P5_ORDER, phi):
                out.append(dict(until=until, metric=metric, group=lab[g], value=x, share=x / tot if tot else np.nan,
                                total=tot, likelihood_share=float(L.set_index("group").share.get(lab[g], np.nan)),
                                seeds=int(G.seed.nunique())))
    write(pd.DataFrame(out), f"v2m_{prefix.lower()}_shapley", "Phase 1: network-level Shapley - each group's contribution to the "
          "concentration of the grown network, next to its likelihood share",
          "conc = -log(effective number of parents); value of a subset = metric of its network minus that of the "
          "uniform network (empty subset). Shares can be negative (a dispersing group). Mean over seeds.")


def part_succ_full():
    """A, step 1: full-data fits with the succession features (five groups + succession; popularity + succession),
    coefficients saved for the growth simulator (v2_grow.py SUCC_FULL / SUCC_POP) -> v2_mech/succ_fit.pkl,
    v2m_succ_full."""
    from hfpa.features.groups import GROUPS5
    from hfpa.models.clogit import CLogit, to_buckets, uniform_ll
    from hfpa.v2data import drop_constant
    rows, ch = load_rows(SPEC, "planA")
    t = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    X = SuccIndex().matrix(rows.cand_id.to_numpy(), t.reindex(rows.choice_id).to_numpy(np.int64))
    for i, c in enumerate(SUCC):
        rows[c] = X[:, i].astype(np.float32)
    tr, ho = split(rows, ch)
    del rows
    P = pickle.load(open(CDIR / "v2_samples" / "P5" / "fit.pkl", "rb"))
    out, save = [], {}
    for name, base_key, groups in (("SUCC_FULL", frozenset(GROUPS5), list(GROUPS5)), ("SUCC_POP", frozenset(["pop"]), ["pop"])):
        feats = drop_constant(tr, sum((GROUPS5[g] for g in groups), []) + SUCC)
        D, Dh = to_buckets(tr, feats), to_buckets(ho, feats)
        m = CLogit(len(feats))
        res = m.fit(D, cluster=ch.author.reindex(D.choice_ids).to_numpy())
        hold = float(m.ll_per_choice(Dh).mean())
        base = P["fits"][base_key]
        save[name] = dict(feats=feats, coef=np.asarray(res["coef"]), se_cl=np.asarray(res["se_cl"]), ll=res["ll"],
                          hold_ll=hold)
        rec = dict(model=name, n=D.n, ll=res["ll"], LR=2 * (res["ll"] - base["ll"]),
                   hold_gain=hold - float(uniform_ll(Dh).mean()), hold_gain_base=base["hold_ll"] - P["u0h"])
        for x in SUCC + ["log_deg", "lrec30", "has_deg", "task_hist"]:
            if x in feats:
                i = feats.index(x)
                rec[f"b_{x}"], rec[f"se_{x}"] = float(res["coef"][i]), float(res["se_cl"][i])
        out.append(rec)
        print(rec, flush=True)
        del D, Dh
    pickle.dump(save, open(OUT / "succ_fit.pkl", "wb"))
    write(pd.DataFrame(out), "v2m_succ_full", "A: full-data fits with the succession features (training first adoptions)",
          "LR against the same model without succession (P5 subset fits); hold_gain = holdout mean log-likelihood "
          "over uniform, nats per choice (base = without succession).")


# ---------------------------------------------------------------- three diagnostics of the feedback gap
HORIZONS = [("<= 2024-03", "2024-03"), ("<= 2024-09", "2024-09"), ("full", "9999-12")]


def part_support():
    """1. Support check: how far does feedback push the popularity state beyond the real data? Chosen parents and
    all candidates, log_deg and lrec30, simulated (v2_grow EST / SF, seed 0, full run with feedback) vs real; by
    horizon (cumulative windows) -> v2m_support."""
    cols = ["choice_id", "chosen", "log_deg", "lrec30"]
    real, _ = load_rows(SPEC, "planA", cols=["log_deg", "lrec30"])
    real = real[cols]
    mon = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    mon = pd.to_datetime(mon, unit="s").dt.strftime("%Y-%m")
    S = {"REAL": real}
    for net in ("EST", "SF"):
        S[net] = pd.read_parquet(OUTD / f"{net}_0_rows.parquet", columns=cols)
    out = []
    for hlab, hmax in HORIZONS:
        R = S["REAL"][mon.reindex(S["REAL"].choice_id).to_numpy() <= hmax]
        rmax = {v: float(R[v].max()) for v in ("log_deg", "lrec30")}
        rq = {v: float(R.loc[R.chosen == 1, v].quantile(0.99)) for v in ("log_deg", "lrec30")}
        for net, X in S.items():
            X = X[mon.reindex(X.choice_id).to_numpy() <= hmax]
            C = X[X.chosen == 1]
            for v in ("log_deg", "lrec30"):
                q = C[v].quantile([0.5, 0.9, 0.99]).to_numpy()
                out.append(dict(horizon=hlab, network=net, var=v, choices=len(C), chosen_p50=q[0], chosen_p90=q[1],
                                chosen_p99=q[2], chosen_max=float(C[v].max()), cand_max=float(X[v].max()),
                                chosen_above_real_max=float((C[v] > rmax[v]).mean()),
                                chosen_above_real_p99=float((C[v] > rq[v]).mean()),
                                cand_above_real_max=float((X[v] > rmax[v]).mean())))
    write(pd.DataFrame(out), "v2m_support", "Diagnostic 1: popularity state of chosen parents and candidates, "
          "simulated with feedback (seed 0) vs real, cumulative horizons",
          "log_deg = log max(d, 1); lrec30 = log(1 + adoptions in the last 30 days). above_real_max / p99 = share "
          "of simulated chosen parents (or candidate rows) beyond the real maximum over all candidates / the real 99th "
          "percentile of chosen parents in the same window.")


# saturation: piecewise-linear (hinge) terms on top of log_deg and lrec30
KNOTS = {"log_deg": [np.log(10), np.log(100), np.log(1000)], "lrec30": [np.log1p(3), np.log1p(10), np.log1p(30), np.log1p(100)]}
HINGE = [f"{v}_h{i}" for v, ks in KNOTS.items() for i in range(len(ks))]


def hinge(log_deg, lrec30):
    """columns HINGE: max(0, x - knot)."""
    x = {"log_deg": np.asarray(log_deg, np.float64), "lrec30": np.asarray(lrec30, np.float64)}
    return np.column_stack([np.maximum(x[v] - k, 0) for v, ks in KNOTS.items() for k in ks])


def part_sat(fracs, seeds):
    """2. Saturation, estimation tier: five-group model with hinge terms on log_deg and lrec30 (author
    subsamples); segment slopes, LR, holdout gain -> v2m_sat_fit; coefficients of every fit -> v2_mech/sat_fit.pkl
    (the growth tier uses frac 0.5 seed 0, base vs spline)."""
    from hfpa.features.groups import GROUPS5
    from hfpa.models.clogit import CLogit, to_buckets, uniform_ll
    from v2_explore import subsample
    from hfpa.v2data import drop_constant
    rows, ch = load_rows(SPEC, "planA")
    H = hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(HINGE):
        rows[c] = H[:, i].astype(np.float32)
    ch_r = rows[rows.chosen == 1]
    print("chosen parents above each knot:", {c: float((ch_r[c] > 0).mean()) for c in HINGE}, flush=True)
    base = sum(GROUPS5.values(), [])
    out, save = [], {}
    for f in fracs:
        for s in (seeds if f < 1 else [0]):
            R = subsample(rows, ch, f, s)
            tr, ho = split(R, ch)
            res_b = None
            for name, feats0 in (("base", base), ("spline", base + HINGE)):
                feats = drop_constant(tr, feats0)
                D, Dh = to_buckets(tr, feats), to_buckets(ho, feats)
                m = CLogit(len(feats))
                res = m.fit(D, cluster=ch.author.reindex(D.choice_ids).to_numpy())
                hold = float(m.ll_per_choice(Dh).mean() - uniform_ll(Dh).mean())
                c = dict(zip(feats, res["coef"]))
                se = dict(zip(feats, res["se_cl"]))
                save[(f, s, name)] = dict(feats=feats, coef=np.asarray(res["coef"]))
                rec = dict(frac=f, seed=s, model=name, n=D.n, ll=res["ll"], hold_gain=hold)
                if name == "base":
                    res_b = res
                else:
                    rec["LR"] = 2 * (res["ll"] - res_b["ll"])
                for v, ks in KNOTS.items():  # slope in each segment = base slope + sum of hinge coefficients so far
                    sl = c.get(v, 0.0)
                    rec[f"{v}_slope_0"] = sl
                    for i in range(len(ks)):
                        sl += c.get(f"{v}_h{i}", 0.0)
                        rec[f"{v}_slope_{i + 1}"] = sl
                        if f"{v}_h{i}" in se:
                            rec[f"{v}_h{i}_se"] = float(se[f"{v}_h{i}"])
                out.append(rec)
                print(rec, flush=True)
                del D, Dh
    pickle.dump(save, open(OUT / "sat_fit.pkl", "wb"))
    write(pd.DataFrame(out), "v2m_sat_fit", "Diagnostic 2: saturation of the popularity response, five-group model "
          "with piecewise-linear log_deg and lrec30 (author subsamples)",
          "Knots: log_deg at d = 10, 100, 1000; lrec30 at 3, 10, 30, 100 recent adoptions. slope_i = utility slope in "
          "segment i (0 = below the first knot). LR = spline against base on the same subsample.")


def part_xi(fracs, seeds):
    """3. Persistence of the hub premium xi: five-group model + hub FE estimated separately on the first and the
    second half (in time) of the training choices of each author subsample; correlation of the FE across halves
    for hubs chosen at least MIN_CH times in both halves, raw and corrected for estimation noise -> v2m_xi,
    v2_mech/xi_<f>_<s>.parquet (per-hub estimates)."""
    from hfpa.features.groups import GROUPS5
    from hfpa.models.clogit import CLogit, to_buckets
    from v2_explore import subsample
    from hfpa.v2data import drop_constant
    MIN_CH, N_FE = 5, 500
    rows, ch = load_rows(SPEC, "planA")
    base = sum(GROUPS5.values(), [])
    out = []
    for f in fracs:
        for s in (seeds if f < 1 else [0]):
            R = subsample(rows, ch, f, s)
            tr, _ = split(R, ch)
            t = ch.t.reindex(tr.choice_id).to_numpy()
            cut = np.median(ch.t.reindex(np.unique(tr.choice_id)).to_numpy())
            est = {}
            for half, mask in (("first", t < cut), ("second", t >= cut)):
                X = tr[mask].reset_index(drop=True)
                feats = drop_constant(X, base)
                D = to_buckets(X, feats, fe_col="fe")
                m = CLogit(len(feats), n_fe=N_FE, l2_fe=1e-4)
                res = m.fit(D, cluster=None, se=True)
                nch = np.bincount(X.fe.to_numpy()[X.chosen.to_numpy() == 1], minlength=N_FE + 1)[1:]
                est[half] = pd.DataFrame({"hub": np.arange(1, N_FE + 1), "phi": res["coef"][len(feats):],
                                          "se": res["se"][len(feats):], "n_chosen": nch})
            E = est["first"].merge(est["second"], on="hub", suffixes=("_1", "_2"))
            E.to_parquet(OUT / f"xi_{f}_{s}.parquet", index=False)
            K = E[(E.n_chosen_1 >= MIN_CH) & (E.n_chosen_2 >= MIN_CH)]
            r = float(np.corrcoef(K.phi_1, K.phi_2)[0, 1]) if len(K) > 2 else np.nan
            rel = lambda p, e: max(1 - np.mean(e ** 2) / np.var(p), 1e-6)
            r1, r2 = rel(K.phi_1, K.se_1), rel(K.phi_2, K.se_2)
            out.append(dict(frac=f, seed=s, hubs_both=len(K), corr=r,
                            spearman=float(K[["phi_1", "phi_2"]].corr("spearman").iloc[0, 1]) if len(K) > 2 else np.nan,
                            reliability_1=r1, reliability_2=r2, corr_noise_corrected=r / np.sqrt(r1 * r2),
                            sd_phi_1=float(K.phi_1.std()), sd_phi_2=float(K.phi_2.std())))
            print(out[-1], flush=True)
    write(pd.DataFrame(out), "v2m_xi", "Diagnostic 3: persistence of the hub premium - FE estimated on the two time "
          "halves of the training choices (author subsamples)",
          f"Hubs chosen >= {MIN_CH} times in both halves. Noise-corrected correlation = raw / sqrt(rel_1 rel_2), "
          "rel = 1 - mean(se^2) / var(phi) (analytic SE).")


# ---------------------------------------------------------------- shape of the popularity response (kernel)
# step functions (sieve): degree d >= 1 (reference [1, 2); d = 0 is has_deg), recent adoptions r (reference 0)
DEG_FINE, DEG_COARSE = [2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 3000], [2, 10, 100, 1000]
REC_FINE, REC_COARSE = [1, 2, 3, 5, 10, 20, 50, 100, 300], [1, 5, 20, 100]


def counts(log_deg, lrec30):
    d = np.rint(np.exp(np.asarray(log_deg, np.float64)))  # log max(d, 1): d = 0 and 1 both give 1 (has_deg separates)
    r = np.rint(np.expm1(np.asarray(lrec30, np.float64)))
    return d, r


def step_basis(log_deg, lrec30, deg_edges, rec_edges):
    d, r = counts(log_deg, lrec30)
    cols, names = [], []
    for v, x, ed in (("d", d, deg_edges), ("r", r, rec_edges)):
        e = list(ed) + [np.inf]
        for lo, hi in zip(e[:-1], e[1:]):
            cols.append(((x >= lo) & (x < hi)).astype(np.float64))
            names.append(f"{v}_bin_{int(lo)}")
    return np.column_stack(cols), names


# momentum as 1[r > 0] + log r (2026-11-30, note3 §14.2). With lrec30 = log(1 + r) the kernel elasticity in r is an
# elasticity with respect to 1 + r, and the share elasticity (d and r both up 1%) is e_d + e_r r / (1 + r). With
# has_rec = 1[r > 0] and lrec = log max(r, 1) (the convention of has_deg / log_deg), psi'(log r) is the elasticity
# with respect to r itself: for r >= 1 the kernel elasticity equals the share elasticity, and the jump from r = 0 to
# r = 1 is the separate coefficient on has_rec. Hinge knots at the same counts r = 3, 10, 30, 100, now in log r.
KNOTS_R = [np.log(3), np.log(10), np.log(30), np.log(100)]
HINGE_RD = [f"log_deg_h{i}" for i in range(len(KNOTS["log_deg"]))]  # same columns as the log_deg part of HINGE
HINGE_R = [f"lrec_h{i}" for i in range(len(KNOTS_R))]
RPAR = ["has_rec", "lrec"]


def rec_basis(log_deg, lrec30, form):
    """Columns of the 1[r > 0] + log r parametrization: has_rec, lrec; for form 'hinge' also the log_deg hinge terms
    (HINGE_RD) and hinge terms max(0, log r - log knot) (HINGE_R). lrec30 = log(1 + r) is the stored feature."""
    r = np.rint(np.expm1(np.asarray(lrec30, np.float64)))
    lr = np.log(np.maximum(r, 1))
    cols, names = [(r > 0).astype(np.float64), lr], list(RPAR)
    if form == "hinge":
        ld = np.asarray(log_deg, np.float64)
        cols += [np.maximum(ld - k, 0) for k in KNOTS["log_deg"]] + [np.maximum(lr - k, 0) for k in KNOTS_R]
        names += HINGE_RD + HINGE_R
    return np.column_stack(cols), names


BASES = {"steps_fine": lambda a, b: step_basis(a, b, DEG_FINE, REC_FINE),
         "steps_coarse": lambda a, b: step_basis(a, b, DEG_COARSE, REC_COARSE),
         "hinge": lambda a, b: (hinge(a, b), HINGE),
         "lin_r": lambda a, b: rec_basis(a, b, "linear"),
         "hinge_r": lambda a, b: rec_basis(a, b, "hinge")}


def boxcox(x, lam):
    x = np.asarray(x, np.float64)
    return np.log(x) if abs(lam) < 1e-9 else (x ** lam - 1) / lam


def fit_one(tr, ho, feats, ch):
    from hfpa.models.clogit import CLogit, to_buckets, uniform_ll
    D, Dh = to_buckets(tr, feats), to_buckets(ho, feats)
    m = CLogit(len(feats))
    res = m.fit(D, cluster=ch.author.reindex(D.choice_ids).to_numpy())
    hold = float(m.ll_per_choice(Dh).mean() - uniform_ll(Dh).mean())
    n = D.n
    del D, Dh
    return dict(ll=res["ll"], hold_gain=hold, n=n, coef=dict(zip(feats, res["coef"])), se=dict(zip(feats, res["se_cl"])))


def slopes(c):
    out = {}
    for v, ks in KNOTS.items():
        sl = c.get(v, 0.0)
        out[f"{v}_slope_0"] = sl
        for i in range(len(ks)):
            sl += c.get(f"{v}_h{i}", 0.0)
            out[f"{v}_slope_{i + 1}"] = sl
    return out


def rank_features(rows, t):
    """Rank of the candidate by degree within its modality at the start of the choice's month (1 = most adopted),
    from the real first-adoption-relevant edges: log(rank), top-10 and top-100 indicators."""
    from hfpa.features.groups import MAIN
    nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet", columns=["birth", "modality_code"])
    birth, mod = nodes.birth.to_numpy(np.int64), nodes.modality_code.to_numpy(np.int64)
    E = pd.read_parquet(paths.PROCESSED / "edges" / "edges.parquet", columns=["child_idx", "parent_idx", "rel_type"])
    E = E[E.rel_type.isin(MAIN)]
    et, ep = birth[E.child_idx.to_numpy()], E.parent_idx.to_numpy(np.int64)
    mon = pd.to_datetime(t, unit="s").to_period("M")
    starts = {m: int(m.to_timestamp().timestamp()) for m in mon.unique()}
    c = rows.cand_id.to_numpy(np.int64)
    rank = np.full(len(rows), np.nan)
    M = mod.max() + 1
    for m, t0 in starts.items():
        sel = np.flatnonzero(mon == m)
        deg = np.bincount(ep[et < t0], minlength=len(birth))
        alive = np.flatnonzero((birth < t0) & (deg > 0))
        for mm in range(M):
            a = alive[mod[alive] == mm]
            if not len(a):
                continue
            srt = np.sort(deg[a])
            s2 = sel[mod[c[sel]] == mm]
            rank[s2] = len(srt) - np.searchsorted(srt, deg[c[s2]], "right") + 1
    rank = np.where(np.isnan(rank), 1e6, rank)
    used = (np.exp(rows.log_deg.to_numpy()) >= 1) & (rows.has_deg.to_numpy() > 0)
    return {"log_rank": np.where(used, np.log(rank), np.log(1e6)).astype(np.float32),
            "top10_mod": (used & (rank <= 10)).astype(np.float32),
            "top100_mod": (used & (rank <= 100)).astype(np.float32)}


AGE_KNOTS = [np.log1p(30), np.log1p(90), np.log1p(180), np.log1p(365)]


def part_shape(test, fracs, seeds):
    from hfpa.features.groups import GROUPS5
    from v2_explore import subsample
    from hfpa.v2data import drop_constant
    rows, ch = load_rows(SPEC, "planA")
    t_all = ch.t.reindex(rows.choice_id).to_numpy(np.int64)
    base = sum(GROUPS5.values(), [])
    H = hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(HINGE):
        rows[c] = H[:, i].astype(np.float32)
    models = {}
    if test == "np":
        models["linear"] = base
        for nm in ("steps_coarse", "steps_fine"):
            B, names = BASES[nm](rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
            for i, c in enumerate(names):
                rows[c] = B[:, i].astype(np.float32)
            models[nm] = [f for f in base if f not in ("log_deg", "lrec30")] + names
        models["hinge"] = base + HINGE
    elif test == "bc":
        d, r = counts(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
        grid = [-0.6, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4]
        for lam in grid:
            rows[f"bcd_{lam}"] = boxcox(np.maximum(d, 1), lam).astype(np.float32)
            rows[f"bcr_{lam}"] = boxcox(1 + r, lam).astype(np.float32)
        for lam in grid:  # one-dimensional profiles, the other variable at its log form
            models[f"deg lambda={lam}"] = [f if f != "log_deg" else f"bcd_{lam}" for f in base]
            models[f"rec lambda={lam}"] = [f if f != "lrec30" else f"bcr_{lam}" for f in base]
    elif test == "rank":
        Rf = rank_features(rows, t_all)
        for k, v in Rf.items():
            rows[k] = v
        models["hinge"] = base + HINGE
        models["hinge + rank"] = base + HINGE + list(Rf)
        models["linear + rank"] = base + list(Rf)
    elif test == "conf":
        Xs = SuccIndex().matrix(rows.cand_id.to_numpy(), t_all)
        for i, c in enumerate(SUCC):
            rows[c] = Xs[:, i].astype(np.float32)
        la = rows.log_age.to_numpy(np.float64)
        ages = [f"log_age_h{i}" for i in range(len(AGE_KNOTS))]
        for i, k in enumerate(AGE_KNOTS):
            rows[ages[i]] = np.maximum(la - k, 0).astype(np.float32)
        models["hinge"] = base + HINGE
        models["hinge + age shape"] = base + HINGE + ages
        models["hinge + age shape + succession"] = base + HINGE + ages + SUCC
    elif test == "type":
        at = ch.author.map(__import__("v2_samples").author_types())
        grp = at.map({"indiv_light": "novice individuals", "indiv_mid": "experienced individuals",
                      "indiv_heavy": "experienced individuals", "org_other": "organizations",
                      "org_redistributor": "organizations", "org_major": "organizations"})
        for g in ("novice individuals", "experienced individuals", "organizations"):
            models[g] = (base + HINGE, set(ch.index[(grp == g).to_numpy()]))
    out, save = [], {}
    for f in fracs:
        for s in (seeds if f < 1 else [0]):
            R = subsample(rows, ch, f, s)
            tr0, ho0 = split(R, ch)
            ref = None
            for name, spec in models.items():
                feats0, keep = (spec if isinstance(spec, tuple) else (spec, None))
                tr, ho = (tr0, ho0) if keep is None else (tr0[tr0.choice_id.isin(keep)], ho0[ho0.choice_id.isin(keep)])
                feats = drop_constant(tr, feats0)
                r = fit_one(tr.reset_index(drop=True), ho.reset_index(drop=True), feats, ch)
                save[(test, name, f, s)] = dict(feats=feats, coef=np.array([r["coef"][x] for x in feats]))
                rec = dict(test=test, model=name, frac=f, seed=s, n=r["n"], ll=r["ll"], hold_gain=r["hold_gain"],
                           k=len(feats))
                if keep is None:
                    ref = ref if ref is not None else r["ll"]
                    rec["LR_vs_first"] = 2 * (r["ll"] - ref)
                rec.update(slopes(r["coef"]))
                for x, v in r["coef"].items():
                    if x.startswith(("d_bin", "r_bin", "log_rank", "top10", "top100", "superseded", "log_newer",
                                     "log_age", "has_deg")):
                        rec[f"b_{x}"], rec[f"se_{x}"] = float(v), float(r["se"][x])
                out.append(rec)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                       if not k.startswith("se_")}, flush=True)
    sfx = "_full" if all(f >= 1 for f in fracs) else ""  # full-sample runs keep the subsample tables intact
    pickle.dump(save, open(OUT / f"shape_fit_{test}{sfx}.pkl", "wb"))  # one file per test (jobs run in parallel)
    write(pd.DataFrame(out), f"v2m_shape_{test}{sfx}", f"Shape of the popularity response, test '{test}' ("
          + ("all training first adoptions" if sfx else "author subsamples") + ")", "slope_i = utility slope of the hinge model in segment i (log_deg knots d = 10, 100, 1000; "
          "lrec30 knots 3, 10, 30, 100). Step models: b_d_bin_<lo> / b_r_bin_<lo> = utility of the degree / recent bin "
          "relative to d = 1 / r = 0. LR_vs_first = against the first model of the test on the same subsample.")


# ---------------------------------------------------------------- the top of the kernel: superstar bonus or xi?
DEG_TOP = DEG_FINE + [10000]
KNOTS_TOP = KNOTS["log_deg"] + [np.log(3000), np.log(10000)]
HINGE_TOP = [f"log_deg_t{i}" for i in range(len(KNOTS_TOP))] + [f"lrec30_h{i}" for i in range(len(KNOTS["lrec30"]))]


def fit_fe(tr, ho, feats, ch, fe):
    from hfpa.models.clogit import CLogit, to_buckets, uniform_ll
    D = to_buckets(tr, feats, fe_col="fe" if fe else None)
    Dh = to_buckets(ho, feats, fe_col="fe" if fe else None)
    m = CLogit(len(feats), n_fe=500 if fe else 0, l2_fe=1e-4 if fe else 0.0)
    res = m.fit(D, cluster=None if fe else ch.author.reindex(D.choice_ids).to_numpy())
    hold = float(m.ll_per_choice(Dh).mean() - uniform_ll(Dh).mean())
    se = res["se"] if fe else res["se_cl"]
    n = D.n
    del D, Dh
    return dict(ll=res["ll"], hold_gain=hold, n=n, coef=dict(zip(feats, res["coef"][: len(feats)])),
                se=dict(zip(feats, se[: len(feats)])))


def part_top(fracs, seeds):
    from hfpa.features.groups import GROUPS5
    from v2_explore import subsample
    from hfpa.v2data import drop_constant
    rows, ch = load_rows(SPEC, "planA")
    base = sum(GROUPS5.values(), [])
    d, r = counts(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    B, bnames = step_basis(rows.log_deg.to_numpy(), rows.lrec30.to_numpy(), DEG_TOP, REC_FINE)
    for i, c in enumerate(bnames):
        rows[c] = B[:, i].astype(np.float32)
    ld = rows.log_deg.to_numpy(np.float64)
    for i, k in enumerate(KNOTS_TOP):
        rows[f"log_deg_t{i}"] = np.maximum(ld - k, 0).astype(np.float32)
    H = hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(HINGE):
        if c.startswith("lrec30"):
            rows[c] = H[:, i].astype(np.float32)
    # descriptive: who sits in the top bins (training choices)
    tr_all, _ = split(rows, ch)
    C = tr_all[tr_all.chosen == 1]
    dc = np.rint(np.exp(C.log_deg.to_numpy()))
    desc = []
    for lo, hi in ((1000, 3000), (3000, 10000), (10000, np.inf)):
        k = (dc >= lo) & (dc < hi) & (C.has_deg.to_numpy() > 0)
        desc.append(dict(bin=f"[{lo}, {hi})", chosen=int(k.sum()), share_of_choices=float(k.mean()),
                         distinct_parents=int(C.cand_id[k].nunique()),
                         top5_parents_share_of_bin=float(C.cand_id[k].value_counts().iloc[:5].sum() / max(k.sum(), 1))))
    write(pd.DataFrame(desc), "v2m_top_desc", "Top of the kernel: chosen parents in the highest degree bins "
          "(training first adoptions)")
    print(desc, flush=True)
    steps = [f for f in base if f not in ("log_deg", "lrec30")] + bnames
    hin = base + HINGE_TOP
    out = []
    for f in fracs:
        for s in (seeds if f < 1 else [0]):
            R = subsample(rows, ch, f, s)
            tr, ho = split(R, ch)
            top10 = tr[tr.chosen == 1].cand_id.value_counts().index[:10]
            drop = lambda X: X[~X.cand_id.isin(top10)].pipe(
                lambda Y: Y[Y.groupby("choice_id").chosen.transform("max") == 1]).reset_index(drop=True)
            for name, feats0, fe, dt in (("steps", steps, False, False), ("steps + hub FE", steps, True, False),
                                         ("hinge", hin, False, False), ("hinge + hub FE", hin, True, False),
                                         ("hinge, top-10 hubs dropped", hin, False, True)):
                a, b = (drop(tr), drop(ho)) if dt else (tr, ho)
                feats = drop_constant(a, feats0)
                res = fit_fe(a, b, feats, ch, fe)
                c, se = res["coef"], res["se"]
                rec = dict(model=name, frac=f, seed=s, n=res["n"], ll=res["ll"], hold_gain=res["hold_gain"])
                if name.startswith("steps"):
                    for x in bnames:
                        if x.startswith("d_bin") and int(x.split("_")[-1]) >= 500:
                            rec[f"b_{x}"], rec[f"se_{x}"] = float(c.get(x, np.nan)), float(se.get(x, np.nan))
                else:
                    sl = c.get("log_deg", 0.0)
                    edges = ["<10", "10-100", "100-1000", "1000-3000", "3000-10000", ">10000"]
                    rec[f"deg_slope_{edges[0]}"] = sl
                    for i in range(len(KNOTS_TOP)):
                        sl += c.get(f"log_deg_t{i}", 0.0)
                        rec[f"deg_slope_{edges[i + 1]}"] = sl
                    rs = c.get("lrec30", 0.0) + sum(c.get(f"lrec30_h{i}", 0.0) for i in range(len(KNOTS["lrec30"])))
                    rec["rec_slope_top"] = rs
                    rec["kappa_top(>10000)"] = sl + rs
                out.append(rec)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if not k.startswith("se_")},
                      flush=True)
    write(pd.DataFrame(out), "v2m_top", "Top of the kernel (author subsamples): highest degree bins and hinge "
          "slopes, without / with hub FE, and with the 10 most-chosen hubs dropped",
          "Steps: b_d_bin_<lo> = utility relative to d = 1 (d_bin_10000 = d >= 10000). Hinge knots for log_deg at "
          "d = 10, 100, 1000, 3000, 10000. kappa_top = degree slope above 10000 + momentum slope above 100 recent "
          "adoptions. Hub FE: 500 ex-ante hubs, ridge 1e-4, analytic SE. Dropping hubs removes them from every "
          "candidate set (valid under IIA) and drops the choices of them.")


# ---------------------------------------------------------------- kernel, full data (main specification)
KERNEL_MODELS = {"K_LIN": ("linear", False), "K_HINGE": ("hinge", False), "K_HINGE_FE": ("hinge", True)}


def part_kernel_full():
    """Full-data fits of the three kernel specifications used by the growth simulator (v2_grow.py K_*): linear
    (log-linear kernel, the five-group model), hinge (knots log_deg d = 10, 100, 1000; lrec30 r = 3, 10, 30, 100)
    and hinge + hub FE -> v2_mech/kernel_fit.pkl, v2m_kernel_full."""
    from hfpa.features.groups import GROUPS5
    from hfpa.models.clogit import CLogit, to_buckets, uniform_ll
    from hfpa.v2data import drop_constant
    rows, ch = load_rows(SPEC, "planA")
    H = hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(HINGE):
        rows[c] = H[:, i].astype(np.float32)
    tr, ho = split(rows, ch)
    del rows
    base = sum(GROUPS5.values(), [])
    out, save = [], {}
    for net, (form, fe) in KERNEL_MODELS.items():
        feats = drop_constant(tr, base + (HINGE if form == "hinge" else []))
        D = to_buckets(tr, feats, fe_col="fe" if fe else None)
        Dh = to_buckets(ho, feats, fe_col="fe" if fe else None)
        m = CLogit(len(feats), n_fe=500 if fe else 0, l2_fe=1e-4 if fe else 0.0)
        res = m.fit(D, cluster=ch.author.reindex(D.choice_ids).to_numpy())
        hold = float(m.ll_per_choice(Dh).mean() - uniform_ll(Dh).mean())
        coef = np.asarray(res["coef"])
        save[net] = dict(feats=feats, coef=coef[: len(feats)], fe=np.r_[0.0, coef[len(feats):]] if fe else np.zeros(501))
        c, se = dict(zip(feats, coef)), dict(zip(feats, res["se_cl"]))
        rec = dict(model=net, form=form, hub_fe=fe, n=D.n, ll=res["ll"], hold_gain=hold, k=len(coef))
        rec.update(slopes(c))
        for x in ["has_deg", "log_deg", "lrec30"] + HINGE:
            if x in se:
                rec[f"se_{x}"] = float(se[x])
        out.append(rec)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if not k.startswith("se_")}, flush=True)
        del D, Dh
    pickle.dump(save, open(OUT / "kernel_fit.pkl", "wb"))
    write(pd.DataFrame(out), "v2m_kernel_full", "Kernel specifications, full data (training first adoptions): "
          "linear vs hinge vs hinge + hub FE", "slope_i = utility slope in segment i (log_deg: d < 10, 10-100, "
          "100-1000, > 1000; lrec30: r < 3, 3-10, 10-30, 30-100, > 100). SE clustered by author.")


def part_mechnets():
    """Metrics of every network in grow/mech/ (<net>__<until>__<seed>.parquet) and of the real first adoptions of
    the same choices, per horizon -> v2m_mech_nets (one row per network x horizon x seed)."""
    from v2_networks import metrics
    nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet", columns=["root", "author"])
    org = pd.factorize(nodes.author)[0][nodes.root.to_numpy()]
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    rec, done_real = [], set()
    for f in sorted(glob.glob(str(OUTD / "mech" / "*__*__*.parquet"))):
        net, until, seed = os.path.basename(f)[:-8].split("__")
        r = pd.read_parquet(f)
        t = ch.loc[r.choice_id].to_numpy()
        for lab, par in [(net, r.sim_parent.to_numpy())] + ([("REAL", r.real_parent.to_numpy())] if until not in done_real else []):
            m, mo = metrics(par, t), metrics(org[par], t)
            real_top = set(r.real_parent.value_counts().index[:10])
            rec.append(dict(network=lab, until=until, seed=int(seed) if lab != "REAL" else 0, n=len(r), top10=m["top10"],
                            eff_parents=m["eff_parents"], gini=m["gini"], tail_alpha=m["tail_alpha"],
                            turnover=m["turnover"], n_parents=m["n_parents"], org_top10=mo["top10"],
                            org_turnover=mo["turnover"],
                            overlap_real_top10=len(set(pd.Series(par).value_counts().index[:10]) & real_top) / 10))
        done_real.add(until)
    write(pd.DataFrame(rec), "v2m_mech_nets", "All growth networks of the mechanism round (grow/mech) with the real "
          "network of the same choices, by horizon",
          "SAT_* / NP_*: 50% author-subsample fits; S5_*: five-group subset fits on the full data. Metrics as in "
          "v2_networks.metrics; org = author of the lineage root.")


# ---------------------------------------------------------------- round 3: hinge-kernel Shapley, platform, novices
def part_h5_fits():
    """Five-group subset fits with the hinge popularity terms in the popularity group (32 fits, full data) for the
    network-level Shapley under the hinge kernel (v2_grow.py H5_*) -> v2_mech/h5_fit.pkl."""
    from hfpa.features.groups import GROUPS5
    from hfpa.models.clogit import to_buckets
    from hfpa.v2data import drop_constant, shapley_fits
    rows, ch = load_rows(SPEC, "planA")
    H = hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(HINGE):
        rows[c] = H[:, i].astype(np.float32)
    tr, ho = split(rows, ch)
    del rows
    groups = {g: list(v) + (HINGE if g == "pop" else []) for g, v in GROUPS5.items()}
    feats = drop_constant(tr, sum(groups.values(), []))
    groups = {g: [f for f in v if f in feats] for g, v in groups.items()}
    D, Dh = to_buckets(tr, feats), to_buckets(ho, feats)
    fits = shapley_fits(D, feats, groups=groups, Dh=Dh, log=print)
    pickle.dump(dict(feats=feats, groups=groups, fits=fits), open(OUT / "h5_fit.pkl", "wb"))


def part_platform_closed():
    """Platform interventions in the closed loop (v2_grow.py PF_*): concentration, chosen match index and the implied
    retention change (individual authors' author-FE retention coefficient 0.2209 and mean stay rate 0.2825, as in the
    replay counterfactual) -> v2m_platform_closed."""
    from v2_networks import metrics
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    beta_ret, pbar = 0.2209, 0.2825
    rec = []
    for f in sorted(glob.glob(str(OUTD / "PF_*_[0-9].parquet"))):
        net, seed = os.path.basename(f)[:-8].rsplit("_", 1)
        r = pd.read_parquet(f)
        m = metrics(r.sim_parent.to_numpy(), ch.loc[r.choice_id].to_numpy())
        rec.append(dict(variant=net, seed=int(seed), chosen_match=float(r.chosen_match.mean()), **m))
    D = pd.DataFrame(rec)
    base = D[D.variant == "PF_BASE"].set_index("seed")
    D["d_top10"] = D.top10 - D.seed.map(base.top10)
    D["d_log_eff"] = np.log(D.eff_parents) - np.log(D.seed.map(base.eff_parents))
    D["d_retention_pp"] = 100 * beta_ret * (D.chosen_match - D.seed.map(base.chosen_match)) * pbar * (1 - pbar)
    S = D.groupby("variant").agg(top10=("top10", "mean"), top10_sd=("top10", "std"), eff=("eff_parents", "mean"),
                                 gini=("gini", "mean"), n_parents=("n_parents", "mean"), d_top10=("d_top10", "mean"),
                                 d_top10_sd=("d_top10", "std"), d_log_eff=("d_log_eff", "mean"),
                                 d_log_eff_sd=("d_log_eff", "std"), d_retention_pp=("d_retention_pp", "mean"),
                                 d_retention_sd=("d_retention_pp", "std"), seeds=("seed", "size")).reset_index()
    write(S, "v2m_platform_closed", "Platform interventions in the closed loop (hinge kernel, full data, 5 seeds)",
          "MATCH2 = match weights x 2; BOOST = +0.5 utility for candidates with < 10 adoptions and < 90 days old; DEMOTE "
          "= -0.5 for candidates with >= 1,000 adoptions; CAP = displayed counts capped at d = 100, r = 30. Differences "
          "are against PF_BASE with the same seed (same random stream, different paths). Retention change = 100 x "
          "0.2209 x (chosen match index - base) x p(1 - p), p = 0.2825.")


def part_novice():
    """Composition prediction: cells of modality x quarter (and modality x month), first adoptions; concentration of
    the chosen parents within the cell (unbiased HHI, top-1 share, distinct parents per choice) on the share of
    novice individual authors, controlling for log cell size, modality and period fixed effects; cells with >= 30
    choices, weighted by size, HC1 SE -> v2m_novice."""
    import statsmodels.formula.api as smf
    from v2_samples import author_types
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t", "parent", "author", "modality",
                                                              "pair_first"])
    rows, _ = load_rows(SPEC, "planA", cols=["log_deg"])
    ids = np.unique(rows.choice_id)
    del rows
    CH = ch.set_index("choice_id").loc[ids].reset_index()
    CH["novice"] = (CH.author.map(author_types()) == "indiv_light").astype(float)
    out = []
    for per, fmt in (("quarter", "Q"), ("month", "M")):
        CH["per"] = pd.to_datetime(CH.t, unit="s").dt.to_period(fmt).astype(str)
        g = CH.groupby(["modality", "per"])
        cnt = CH.groupby(["modality", "per", "parent"]).size().rename("c").reset_index()
        hhi = cnt.groupby(["modality", "per"]).apply(lambda x: (x.c * (x.c - 1)).sum() / max(x.c.sum() * (x.c.sum() - 1), 1))
        top1 = cnt.groupby(["modality", "per"]).c.max() / cnt.groupby(["modality", "per"]).c.sum()
        cell = pd.DataFrame({"n": g.size(), "novice_share": g.novice.mean(), "hhi": hhi, "top1": top1,
                             "distinct_per_choice": cnt.groupby(["modality", "per"]).size() / g.size()}).reset_index()
        cell = cell[cell.n >= 30]
        cell["log_n"] = np.log(cell.n)
        for y in ("hhi", "top1", "distinct_per_choice"):
            res = smf.wls(f"{y} ~ novice_share + log_n + C(modality) + C(per)", data=cell, weights=cell.n).fit(cov_type="HC1")
            out.append(dict(period=per, outcome=y, cells=len(cell), coef_novice=res.params["novice_share"],
                            se=res.bse["novice_share"], p=res.pvalues["novice_share"], mean_y=float(np.average(cell[y], weights=cell.n)),
                            sd_novice=float(cell.novice_share.std())))
            print(out[-1], flush=True)
    write(pd.DataFrame(out), "v2m_novice", "Composition prediction: concentration within modality x period cells and "
          "the share of novice individual authors (first adoptions)",
          "WLS by cell size, modality and period FE, log cell size, HC1 SE; cells with >= 30 first adoptions. hhi = "
          "unbiased Herfindahl of the chosen parents; top1 = share of the most chosen parent; distinct_per_choice = "
          "number of distinct parents per choice.")


def part_phase():
    """Phase diagram: networks grown with the K_LIN / K_HINGE attachment kernel scaled by c (v2_grow PH_* nets).
    Per (kernel, c, horizon): concentration, turnover, last-quarter top-10 share (time direction), and across seeds
    the unpredictability U and the between-world top-10 overlap -> v2m_phase."""
    from v2_networks import metrics
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    K = pickle.load(open(OUT / "kernel_fit.pkl", "rb"))
    cl = dict(zip(K["K_LIN"]["feats"], K["K_LIN"]["coef"]))
    kappa_lin = cl["log_deg"] + cl["lrec30"]
    G = defaultdict(list)
    for f in sorted(glob.glob(str(OUTD / "mech" / "PH_*__*__*.parquet"))):
        net, until, seed = os.path.basename(f)[:-8].split("__")
        G[(net, until)].append(pd.read_parquet(f))
    rows, real_done = [], set()

    def lastq(par, t):
        q = pd.to_datetime(t, unit="s").to_period("Q")
        m = q == q.max()
        c = pd.Series(par[m]).value_counts()
        return float(c.iloc[:10].sum() / c.sum())

    for (net, until), L in sorted(G.items()):
        _, k, cs = net.split("_")
        t = ch.loc[L[0].choice_id].to_numpy()
        M = [metrics(l.sim_parent.to_numpy(), t) for l in L]
        counts = [l.sim_parent.value_counts() for l in L]
        tops = [set(c.index[:10]) for c in counts]
        S = pd.concat([c / c.sum() for c in counts], axis=1).fillna(0)
        real_top = set(L[0].real_parent.value_counts().index[:10])
        r = dict(kernel=k, c=float(cs), kappa_lin=kappa_lin * float(cs) if k == "LIN" else np.nan, until=until,
                 seeds=len(L), n=len(L[0]))
        for m in ("top10", "eff_parents", "gini", "tail_alpha", "turnover"):
            v = np.array([x[m] for x in M])
            r[m], r[m + "_sd"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else np.nan
        lq = [lastq(l.sim_parent.to_numpy(), t) for l in L]
        r["top10_lastq"] = float(np.mean(lq))
        r["U"] = float(S.var(axis=1, ddof=1).mean()) if len(L) > 1 else np.nan
        r["overlap_between_worlds"] = float(np.mean([len(a & b) / 10 for a, b in combinations(tops, 2)])) if len(L) > 1 else np.nan
        r["overlap_real_top10"] = float(np.mean([len(x & real_top) / 10 for x in tops]))
        rows.append(r)
        if until not in real_done:
            real_done.add(until)
            mr = metrics(L[0].real_parent.to_numpy(), t)
            rows.append(dict(kernel="REAL", c=np.nan, kappa_lin=np.nan, until=until, seeds=1, n=len(L[0]),
                             **{m: mr[m] for m in ("top10", "eff_parents", "gini", "tail_alpha", "turnover")},
                             top10_lastq=lastq(L[0].real_parent.to_numpy(), t), overlap_real_top10=1.0))
    D = pd.DataFrame(rows).sort_values(["until", "kernel", "c"])
    # trajectories (full horizon): cumulative top-10 share at each quarter end, per seed, and the real one
    tr = []

    def traj(par, t):
        q = pd.to_datetime(t, unit="s").to_period("Q")
        o = np.argsort(t, kind="stable")
        par, q = par[o], q[o]
        out = []
        for qq in sorted(set(q)):
            c = pd.Series(par[q <= qq]).value_counts()
            prev = pd.Series(par[q < qq]).value_counts()  # stock before the quarter
            flow = par[q == qq]
            if len(prev) >= 10:
                H = set(prev.index[:10])
                st, fl = float(prev.iloc[:10].sum() / prev.sum()), float(np.isin(flow, list(H)).mean())
            else:
                st = fl = np.nan
            out.append((str(qq), float(c.iloc[:10].sum() / c.sum()), float(np.exp(-(c / c.sum() * np.log(c / c.sum())).sum())),
                        st, fl))
        return out

    for (net, until), L in sorted(G.items()):
        if until != "full":
            continue
        _, k, cs = net.split("_")
        t = ch.loc[L[0].choice_id].to_numpy()
        for sd, l in enumerate(L):
            tr += [dict(kernel=k, c=float(cs), seed=sd, quarter=a, top10=b, eff_parents=e, stock_top10_start=st,
                        flow_share_stock_top10=fl) for a, b, e, st, fl in traj(l.sim_parent.to_numpy(), t)]
        if not any(x["kernel"] == "REAL" for x in tr):
            tr += [dict(kernel="REAL", c=np.nan, seed=0, quarter=a, top10=b, eff_parents=e, stock_top10_start=st,
                        flow_share_stock_top10=fl) for a, b, e, st, fl in traj(L[0].real_parent.to_numpy(), t)]
    if tr:
        write(pd.DataFrame(tr), "v2m_phase_traj", "Phase diagram: cumulative top-10 share and effective parents at "
              "each quarter end (full horizon, per seed); stock_top10_start = share of the 10 most adopted parents "
              "before the quarter, flow_share_stock_top10 = their share of the quarter's first adoptions (Lemma drift)")
    write(D, "v2m_phase", "Phase diagram: closed-loop networks with the attachment kernel scaled by c",
          "PH_LIN / PH_HINGE = K_LIN / K_HINGE with has_deg, log_deg, lrec30 and the hinge terms multiplied by c; all "
          "other coefficients unchanged. kappa_lin = c x (b_log_deg + b_lrec30) of K_LIN (mean-field returns exponent; "
          "critical at 1). top10_lastq = top-10 share within the last quarter of the horizon (time direction). U = mean "
          "over parents of the across-seed variance of the market share.")
    print(D.round(4).to_string(), flush=True)


BC_GRID_D = [-0.6, -0.4, -0.2]
BC_GRID_R = [-0.4, -0.2, 0.0]


def part_bc_kernel():
    """Joint Box-Cox kernel on all training first adoptions: log_deg -> boxcox(max(d,1), lam_d), lrec30 ->
    boxcox(1+r, lam_r), all other features of the five-group model; 3 x 3 grid of (lam_d, lam_r). The best pair by
    in-sample log-likelihood is saved for the growth simulator (v2_grow.py K_BC) -> v2_mech/bc_fit.pkl, v2m_bc_kernel."""
    from hfpa.features.groups import GROUPS5
    from hfpa.v2data import drop_constant
    rows, ch = load_rows(SPEC, "planA")
    d = np.exp(rows.log_deg.to_numpy(np.float64))
    r1 = np.exp(rows.lrec30.to_numpy(np.float64))
    for ld in BC_GRID_D:
        rows[f"bcd_{ld}"] = boxcox(d, ld).astype(np.float32)
    for lr in BC_GRID_R:
        rows[f"bcr_{lr}"] = boxcox(r1, lr).astype(np.float32)
    tr, ho = split(rows, ch)
    del rows
    base = sum(GROUPS5.values(), [])
    out, fits = [], {}
    for ld in BC_GRID_D:
        for lr in BC_GRID_R:
            feats = drop_constant(tr, [f if f not in ("log_deg", "lrec30") else (f"bcd_{ld}" if f == "log_deg" else
                                                                                 f"bcr_{lr}") for f in base])
            res = fit_one(tr.reset_index(drop=True), ho.reset_index(drop=True), feats, ch)
            c = res["coef"]
            a, g = c[f"bcd_{ld}"], c[f"bcr_{lr}"]
            sup = c.get("has_deg", 0.0) + (a / abs(ld) if ld < 0 else np.inf) + (g / abs(lr) if lr < 0 else np.inf)
            rec = dict(lam_d=ld, lam_r=lr, n=res["n"], ll=res["ll"], hold_gain=res["hold_gain"], alpha=a,
                       se_alpha=res["se"][f"bcd_{ld}"], gamma=g, se_gamma=res["se"][f"bcr_{lr}"],
                       has_deg=c.get("has_deg", np.nan), sup_pop_utility=sup)
            out.append(rec)
            fits[(ld, lr)] = dict(feats=feats, coef=np.array([c[x] for x in feats]), lam_d=ld, lam_r=lr)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    D = pd.DataFrame(out)
    D["LR_vs_best"] = 2 * (D.ll - D.ll.max())
    best = D.loc[D.ll.idxmax()]
    B = fits[(best.lam_d, best.lam_r)]
    pickle.dump(dict(best=B, fits=fits), open(OUT / "bc_fit.pkl", "wb"))
    write(D, "v2m_bc_kernel", "Joint Box-Cox kernel, all training first adoptions (3 x 3 grid of curvatures)",
          "alpha / gamma = coefficients on boxcox(max(d,1), lam_d) / boxcox(1+r, lam_r); sup_pop_utility = has_deg + "
          "alpha/|lam_d| + gamma/|lam_r| (upper bound of the popularity utility, Lemma bounded; inf if a curvature is "
          "0). The best pair is used by v2_grow.py K_BC.")


# ---------------------------------------------------------------- momentum parametrization: log(1 + r) vs 1[r>0] + log r
RPAR_MODELS = {  # name -> (form, momentum parametrization)
    "linear, log(1+r)": ("linear", "log1p"), "hinge, log(1+r)": ("hinge", "log1p"),
    "linear, 1[r>0] + log r": ("linear", "logr"), "hinge, 1[r>0] + log r": ("hinge", "logr")}


def rec_slopes(c, param):
    """Momentum slopes per segment (r < 3, 3-10, 10-30, 30-100, > 100): in log(1 + r) for param 'log1p' (= slopes()),
    in log r for 'logr'."""
    if param == "log1p":
        s = slopes(c)
        return [s[f"lrec30_slope_{i}"] for i in range(5)]
    sl, out = c.get("lrec", 0.0), []
    out.append(sl)
    for i in range(len(KNOTS_R)):
        sl += c.get(f"lrec_h{i}", 0.0)
        out.append(sl)
    return out


def elasticities(c, param):
    """Kernel elasticity e = e_d + e_r (definition of note3 §14.2: e_r with respect to the kernel's own argument) and
    share elasticity e^s = e_d + elasticity with respect to r, at take-off (1 <= d < 10, 1 <= r < 3; inf over the
    region) and at the head (d >= 1000, r >= 30; sup). For log(1 + r) the share elasticity is e_d + e_r r / (1 + r):
    inf at r = 1 (factor 1/2), sup at r -> 100 in segment 3 (factor 99/100) or r -> inf in segment 4. For log r both
    coincide."""
    s = slopes(c)
    d0, d3 = s["log_deg_slope_0"], s["log_deg_slope_3"]
    r = rec_slopes(c, param)
    ek0, ek1 = d0 + r[0], d3 + max(r[3], r[4])
    if param == "log1p":
        # factor r / (1 + r): {1/2, 2/3} at take-off; [30/31, 99/100] in segment 3, [100/101, 1) in segment 4
        es0 = d0 + min(r[0] * 0.5, r[0] * 2 / 3)
        es1 = d3 + max(r[3] * 30 / 31, r[3] * 0.99, r[4] * 100 / 101, r[4])
    else:
        es0, es1 = ek0, ek1
    return dict(e_kernel_takeoff=ek0, e_kernel_head=ek1, rho_kernel=ek1 / ek0 if ek0 > 0 else np.nan,
                e_share_takeoff=es0, e_share_head=es1, rho_share=es1 / es0 if es0 > 0 else np.nan)


def part_rpar(fracs, seeds, fe=False):
    """Momentum as 1[r > 0] + log r instead of log(1 + r): on each author subsample (or the full data, --fracs 1.0),
    linear and hinge kernels in both parametrizations, all other features of the five-group model; with --fe the same
    four with hub FE. Fit, segment slopes, has_deg / has_rec, kernel and share elasticities and shape indices ->
    v2m_rpar[_fe][_full], v2_mech/rpar_fit[_fe][_full].pkl (key (model, frac, seed); the growth simulator's R_LIN /
    R_HINGE use the 50% seed-0 no-FE fits)."""
    from hfpa.features.groups import GROUPS5
    from v2_explore import subsample
    from hfpa.v2data import drop_constant
    rows, ch = load_rows(SPEC, "planA")
    H = hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(HINGE):
        rows[c] = H[:, i].astype(np.float32)
    B, bn = rec_basis(rows.log_deg.to_numpy(), rows.lrec30.to_numpy(), "hinge")
    for i, c in enumerate(bn):
        rows[c] = B[:, i].astype(np.float32)
    del H, B
    ch_r = rows[rows.chosen == 1]
    print("chosen parents: share r = 0", float((ch_r.has_rec == 0).mean()), "share r = 1",
          float((ch_r.lrec == 0).mean() - (ch_r.has_rec == 0).mean()), flush=True)
    base = sum(GROUPS5.values(), [])
    nolrec = [f for f in base if f != "lrec30"]
    feats_of = {"linear, log(1+r)": base, "hinge, log(1+r)": base + HINGE,
                "linear, 1[r>0] + log r": nolrec + RPAR, "hinge, 1[r>0] + log r": nolrec + RPAR + HINGE_RD + HINGE_R}
    out, save = [], {}
    for f in fracs:
        for s in (seeds if f < 1 else [0]):
            R = subsample(rows, ch, f, s)
            tr, ho = split(R, ch)
            tr, ho = tr.reset_index(drop=True), ho.reset_index(drop=True)
            ll_of = {}
            for name, (form, param) in RPAR_MODELS.items():
                feats = drop_constant(tr, feats_of[name])
                r = fit_fe(tr, ho, feats, ch, fe) if fe else fit_one(tr, ho, feats, ch)
                c = r["coef"]
                save[(name, f, s)] = dict(feats=feats, coef=np.array([c[x] for x in feats]), form=form, param=param)
                ll_of[name] = r["ll"]
                rec = dict(frac=f, seed=s, model=name, form=form, param=param, hub_fe=fe, n=r["n"], ll=r["ll"],
                           hold_gain=r["hold_gain"], k=len(feats))
                other = name.replace("1[r>0] + log r", "log(1+r)")
                if param == "logr" and other in ll_of:
                    rec["dll_vs_log1p"] = r["ll"] - ll_of[other]
                sd = slopes(c)
                rec.update({f"deg_slope_{i}": sd[f"log_deg_slope_{i}"] for i in range(4)})
                rec.update({f"rec_slope_{i}": v for i, v in enumerate(rec_slopes(c, param))})
                for x in ("has_deg", "has_rec"):
                    if x in c:
                        rec[f"b_{x}"], rec[f"se_{x}"] = float(c[x]), float(r["se"][x])
                # utility gain from r = 0 to r = 1: psi(log 2) under log(1 + r), has_rec under log r
                rec["jump_r0_r1"] = rec_slopes(c, param)[0] * np.log(2) if param == "log1p" else float(c.get("has_rec", 0.0))
                rec.update(elasticities(c, param))
                out.append(rec)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if not k.startswith("se_")}, flush=True)
    sfx = ("_fe" if fe else "") + ("_full" if all(f >= 1 for f in fracs) else "")
    pickle.dump(save, open(OUT / f"rpar_fit{sfx}.pkl", "wb"))
    write(pd.DataFrame(out), f"v2m_rpar{sfx}", "Momentum parametrization: log(1 + r) vs 1[r > 0] + log r, linear and "
          "hinge kernels" + (" with hub FE" if fe else "") + (" (all training first adoptions)" if "_full" in sfx
                                                               else " (author subsamples)"),
          "deg_slope_i: log_deg segments d < 10, 10-100, 100-1000, > 1000. rec_slope_i: momentum segments r < 3, 3-10, "
          "10-30, 30-100, > 100, slope in log(1 + r) or in log r. jump_r0_r1 = utility from r = 0 to r = 1. "
          "e_kernel = e_d + e_r (e_r in the kernel's own argument); e_share = e_d + elasticity with respect to r "
          "(= e_kernel under log r); take-off = inf over 1 <= d < 10, 1 <= r < 3; head = sup over d >= 1000, r >= 30; "
          "rho = head / take-off. dll_vs_log1p = log-likelihood minus that of the same form with log(1 + r).")


def part_rpar_nets():
    """Closed loops of the momentum-parametrization round: R_LIN / R_HINGE (1[r>0] + log r, 50% seed-0 fits) against
    NP_LIN / NP_HINGE (log(1 + r), same subsample) and REAL, by horizon; flow elasticity eta at the full horizon ->
    v2m_rpar_nets."""
    M = pd.read_csv(T / "v2m_mech_nets.csv")
    M = M[M.network.isin(["REAL", "NP_LIN", "NP_HINGE", "R_LIN", "R_HINGE"])]
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    eta = {}
    for f in sorted(glob.glob(str(OUTD / "mech" / "*__full__*.parquet"))):
        net, _, sd = os.path.basename(f)[:-8].split("__")
        if net not in ("NP_LIN", "NP_HINGE", "R_LIN", "R_HINGE"):
            continue
        r = pd.read_parquet(f)
        t = ch.loc[r.choice_id].to_numpy()
        eta[(net, int(sd))] = flow_elasticity(r.sim_parent.to_numpy(), t)[0]
        if ("REAL", 0) not in eta:
            eta[("REAL", 0)] = flow_elasticity(r.real_parent.to_numpy(), t)[0]
    M = M.copy()
    M["eta"] = [eta.get((n, s), np.nan) if u == "full" else np.nan for n, u, s in zip(M.network, M.until, M.seed)]
    write(M.reset_index(drop=True), "v2m_rpar_nets", "Closed loops, momentum parametrization: 1[r>0] + log r (R_*) vs "
          "log(1 + r) (NP_*), 50% author-subsample fits, by horizon",
          "Rows from v2m_mech_nets; eta = flow elasticity of the head (flow_elasticity, 2024Q1 on) at the full horizon.")
    print(M.groupby(["until", "network"])[["top10", "eff_parents", "gini", "tail_alpha", "turnover", "eta"]].mean().round(3).to_string())


# joint Box-Cox grid extended (2026-11-30): the full-sample optimum lam_d = -0.2 sat on the edge of BC_GRID_D, so the
# joint curvature of degree is bracketed from above (lam_d up to 0.1) and lam_r is refined; small-scale tier first
BC_EXT_D = [-0.6, -0.4, -0.2, -0.1, 0.0, 0.1]
BC_EXT_R = [-0.4, -0.2, -0.1, 0.0]


def part_bc_kernel_ext(fracs, seeds):
    """Joint Box-Cox kernel on an extended grid (BC_EXT_D x BC_EXT_R), author subsamples (or all training first
    adoptions with --fracs 1.0): log_deg -> boxcox(max(d,1), lam_d), lrec30 -> boxcox(1+r, lam_r), all other features
    of the five-group model -> v2m_bc_ext[_full], v2_mech/bc_ext[_full].pkl. Does not touch bc_fit.pkl (K_BC)."""
    from hfpa.features.groups import GROUPS5
    from v2_explore import subsample
    from hfpa.v2data import drop_constant
    rows, ch = load_rows(SPEC, "planA")
    d = np.exp(rows.log_deg.to_numpy(np.float64))
    r1 = np.exp(rows.lrec30.to_numpy(np.float64))
    for ld in BC_EXT_D:
        rows[f"bcd_{ld}"] = boxcox(d, ld).astype(np.float32)
    for lr in BC_EXT_R:
        rows[f"bcr_{lr}"] = boxcox(r1, lr).astype(np.float32)
    del d, r1
    base = sum(GROUPS5.values(), [])
    out, fits = [], {}
    for f in fracs:
        for s in (seeds if f < 1 else [0]):
            R = subsample(rows, ch, f, s)
            tr, ho = split(R, ch)
            tr, ho = tr.reset_index(drop=True), ho.reset_index(drop=True)
            del R
            for ld in BC_EXT_D:
                for lr in BC_EXT_R:
                    feats = drop_constant(tr, [f"bcd_{ld}" if x == "log_deg" else f"bcr_{lr}" if x == "lrec30" else x
                                               for x in base])
                    res = fit_one(tr, ho, feats, ch)
                    c = res["coef"]
                    a, g = c[f"bcd_{ld}"], c[f"bcr_{lr}"]
                    sup = c.get("has_deg", 0.0) + (a / abs(ld) if ld < 0 else np.inf) + (g / abs(lr) if lr < 0 else np.inf)
                    rec = dict(frac=f, seed=s, lam_d=ld, lam_r=lr, n=res["n"], ll=res["ll"], hold_gain=res["hold_gain"],
                               alpha=a, se_alpha=res["se"][f"bcd_{ld}"], gamma=g, se_gamma=res["se"][f"bcr_{lr}"],
                               has_deg=c.get("has_deg", np.nan), sup_pop_utility=sup)
                    out.append(rec)
                    fits[(f, s, ld, lr)] = dict(feats=feats, coef=np.array([c[x] for x in feats]))
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    D = pd.DataFrame(out)
    g = D.groupby(["frac", "seed"])
    D["LR_vs_best"] = 2 * (D.ll - g.ll.transform("max"))
    D["hold_vs_best"] = D.hold_gain - g.hold_gain.transform("max")
    D["best_in_sample"] = D.ll == g.ll.transform("max")
    D["best_holdout"] = D.hold_gain == g.hold_gain.transform("max")
    sfx = "_full" if all(f >= 1 for f in fracs) else ""
    pickle.dump(fits, open(OUT / f"bc_ext{sfx}.pkl", "wb"))
    write(D, f"v2m_bc_ext{sfx}", "Joint Box-Cox kernel on an extended grid of curvatures (" +
          ("all training first adoptions" if sfx else "author subsamples") + ")",
          "lam_d in " + str(BC_EXT_D) + ", lam_r in " + str(BC_EXT_R) + ". LR_vs_best = 2 x (ll - max ll) within the "
          "same subsample; hold_vs_best = holdout gain minus the best on the subsample. sup_pop_utility as in "
          "v2m_bc_kernel (inf if a curvature is >= 0).")
    for (f, s), G in D.groupby(["frac", "seed"]):
        b, h = G.loc[G.ll.idxmax()], G.loc[G.hold_gain.idxmax()]
        print(f"frac {f} seed {s}: best in sample ({b.lam_d}, {b.lam_r}); best holdout ({h.lam_d}, {h.lam_r})", flush=True)


def part_traj_kernels():
    """Quarterly cumulative top-10 share of the main closed loops of Section 7.1 (tab_growth: K_LIN, K_HINGE, K_BC;
    5 seeds each, saved networks only) and of the real network -> v2m_traj_kernels (one row per network x seed x
    quarter; used by paper_figures_kernel.fig_traj)."""
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    out, r = [], None
    for net in ("K_LIN", "K_HINGE", "K_BC"):
        for f in sorted(glob.glob(str(OUTD / f"{net}_[0-9].parquet"))):
            sd = int(os.path.basename(f)[:-8].rsplit("_", 1)[1])
            r = pd.read_parquet(f)
            t = ch.loc[r.choice_id].to_numpy()
            out += [dict(network=net, seed=sd, **x) for x in traj_stats(r.sim_parent.to_numpy(), t)]
    out += [dict(network="REAL", seed=0, **x) for x in traj_stats(r.real_parent.to_numpy(), t)]
    D = pd.DataFrame(out)
    write(D, "v2m_traj_kernels", "Quarterly cumulative top-10 share: closed loops of the linear, hinge and Box-Cox kernels "
          "(5 seeds each) and the real network", "Columns as in v2m_phase_traj.")
    print(D.groupby(["quarter", "network"]).top10.agg(["mean", "min", "max"]).unstack().round(3).to_string())


WORLDS = {"PF_BASE": "2: all features", "W_POP": "1: popularity only", "W_FIT": "3: fit only (threshold kept)",
          "W_FITX": "3x: fit only, fit weights scaled (appendix)"}


def part_fit_scale():
    """Scale factor of the appendix world W_FITX: on the real training candidate sets, among candidates with d >= 1,
    k = mean within-set SD of the full hinge utility (K_HINGE, without the -log pi offset) / mean within-set SD of its
    quality + match index. W_FITX multiplies the quality and match weights of W_FIT by k, so that among visible models
    fit separates candidates as strongly as the full utility does -> v2_mech/fit_scale.pkl, v2m_fit_scale."""
    from hfpa.features.groups import GROUPS5
    rows, ch = load_rows(SPEC, "planA")
    tr, _ = split(rows, ch)
    del rows
    tr = tr[tr.has_deg.to_numpy() > 0].reset_index(drop=True)
    H = hinge(tr.log_deg.to_numpy(), tr.lrec30.to_numpy())
    for i, c in enumerate(HINGE):
        tr[c] = H[:, i]
    R = pickle.load(open(OUT / "kernel_fit.pkl", "rb"))["K_HINGE"]
    c = dict(zip(R["feats"], R["coef"]))
    fit = [f for f in R["feats"] if f in GROUPS5["qual"] + GROUPS5["match"]]
    I_full = tr[R["feats"]].to_numpy(np.float64) @ R["coef"]
    I_fit = tr[fit].to_numpy(np.float64) @ np.array([c[f] for f in fit])
    D = pd.DataFrame({"choice_id": tr.choice_id.to_numpy(), "full": I_full, "fit": I_fit})
    g = D.groupby("choice_id")
    sd = g[["full", "fit"]].std().dropna()
    sd = sd[g.size().reindex(sd.index) >= 2]
    k = float(sd.full.mean() / sd.fit.mean())
    out = dict(k=k, sd_full_mean=float(sd.full.mean()), sd_fit_mean=float(sd.fit.mean()),
               sd_full_median=float(sd.full.median()), sd_fit_median=float(sd.fit.median()),
               k_median=float(sd.full.median() / sd.fit.median()), sets=len(sd), fit_feats=", ".join(fit))
    pickle.dump(out, open(OUT / "fit_scale.pkl", "wb"))
    write(pd.DataFrame([out]), "v2m_fit_scale", "Scale factor of the appendix world W_FITX (fit weights scaled)",
          "Training first adoptions, candidates with d >= 1, sets with at least 2 such candidates. k = mean within-set "
          "SD of the full K_HINGE utility / mean within-set SD of its quality + match index.")
    print(out, flush=True)


def part_worlds(worlds=None, table="v2m_worlds"):
    """The three worlds of the paper (v2_grow.py W_POP / W_FIT; world 2 = PF_BASE, the full hinge model), every saved
    run (full horizon in grow/, truncated horizons in grow/mech/) and the real network: concentration (parent and
    root-organization level), chosen match index and the implied retention change against world 2 (same formula as
    part_platform_closed), share of first adoptions to models younger than 90 days, flow elasticity at the full
    horizon -> v2m_worlds (one row per world x horizon x seed); quarterly top-10 trajectories -> v2m_worlds_traj."""
    from v2_networks import metrics
    nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet", columns=["root", "author", "birth"])
    org = pd.factorize(nodes.author)[0][nodes.root.to_numpy()]
    birth = nodes.birth.to_numpy(np.float64)
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    beta_ret, pbar = 0.2209, 0.2825
    worlds = WORLDS if worlds is None else worlds
    files = []
    for net in worlds:
        files += [(net, "full", f) for f in sorted(glob.glob(str(OUTD / f"{net}_[0-9].parquet")))]
        files += [(net, None, f) for f in sorted(glob.glob(str(OUTD / "mech" / f"{net}__*__*.parquet")))]
    rec, traj, real_done, real_rows = [], [], set(), []
    po_f = OUT / "parent_outcomes.parquet"
    PO = pd.read_parquet(po_f).set_index("parent") if po_f.exists() else None
    prior = pickle.load(open(OUT / "parent_outcomes_prior.pkl", "rb")) if PO is not None else None
    for net, until, f in files:
        b = os.path.basename(f)[:-8]
        if until is None:
            _, until, sd = b.split("__")
        else:
            sd = b.rsplit("_", 1)[1]
        r = pd.read_parquet(f)
        t = ch.loc[r.choice_id].to_numpy()
        if PO is not None:
            real_rows.append(dict(network=net, until=until, seed=int(sd), **real_welfare(r, PO, prior)))
            if until not in real_done:  # the real network judged by the same yardstick
                rr = r.assign(sim_parent=r.real_parent)
                real_rows.append(dict(network="REAL", until=until, seed=0, **real_welfare(rr, PO, prior)))
        lab = [(net, r.sim_parent.to_numpy())] + ([("REAL", r.real_parent.to_numpy())] if until not in real_done else [])
        real_done.add(until)
        for name, par in lab:
            m, mo = metrics(par, t), metrics(org[par], t)
            young = float(np.mean((t - birth[par]) < 90 * 86400))
            row = dict(world=worlds.get(name, "real"), network=name, until=until, seed=int(sd) if name != "REAL" else 0,
                       **m, org_top10=mo["top10"], share_young90=young,
                       chosen_match=float(r.chosen_match.mean()) if name != "REAL" else np.nan,
                       chosen_ipop=float(r.chosen_ipop.mean()) if name != "REAL" and "chosen_ipop" in r else np.nan,
                       chosen_imatch=float(r.chosen_imatch.mean()) if name != "REAL" and "chosen_imatch" in r else np.nan,
                       eta=flow_elasticity(par, t)[0] if until == "full" else np.nan)
            rec.append(row)
            if until == "full":
                traj += [dict(network=name, seed=row["seed"], **x) for x in traj_stats(par, t)]
    D = pd.DataFrame(rec)
    base = D[D.network == "PF_BASE"].groupby("until").chosen_match.mean()
    # match-only conversion of the platform section (kept for comparison) and the shared developer welfare
    D["d_retention_match_only_pp"] = 100 * beta_ret * (D.chosen_match - D.until.map(base)) * pbar * (1 - pbar)
    D = add_welfare(D, "PF_BASE", welfare_coefs())
    if real_rows:
        R_ = pd.DataFrame(real_rows)
        D = D.merge(R_, on=["network", "until", "seed"], how="left")
        rb = D[D.network == "PF_BASE"].groupby("until")[["real_stay_cov", "real_child_cov"]].mean()
        D["d_stay_real_pp"] = 100 * (D.real_stay_cov - D.until.map(rb.real_stay_cov))  # observed parents only
        D["d_child_real_pct"] = 100 * (D.real_child_cov - D.until.map(rb.real_child_cov))
    write(D, table, "Three worlds in the closed loop (hinge kernel, full-model coefficients, other groups set to "
          "zero): 1 popularity only, 2 all features (PF_BASE), 3 fit only with the has_deg threshold and visibility "
          "terms kept", "chosen_match = mean match index of the chosen parents under the full model's match weights; "
          "chosen_ipop / chosen_imatch = indices of the linear plan-A model (retention model); d_retention_pp, "
          "d_child_pct = developer welfare against world 2 (welfare_coefs, as --part popweight); "
          "d_retention_match_only_pp = the platform section's match-only conversion; share_young90 = "
          "share of first adoptions to parents younger than 90 days; org = author of the lineage root; eta = flow "
          "elasticity of the head (full horizon).")
    if traj:
        write(pd.DataFrame(traj), f"{table}_traj", "Three worlds: quarterly cumulative top-10 share (full horizon)",
              "Columns as in v2m_phase_traj.")
    cols = ["top10", "eff_parents", "gini", "tail_alpha", "turnover", "n_parents", "org_top10", "share_young90",
            "chosen_ipop", "chosen_imatch", "d_retention_pp", "d_child_pct", "eta"]
    print(D.groupby(["until", "network"])[cols].mean().round(3).to_string())
    print(D[D.network != "REAL"].groupby(["until", "network"]).top10.agg(["min", "max", "size"]).round(3).to_string())


# ---------------------------------------------------------------- welfare and the popularity weight (2026-12-01)
def demean(df, cols, fes, n_iter=50, tol=1e-8):
    """Partial out several sets of fixed effects by alternating projections (as scripts/p16_welfare.py)."""
    X = df[cols].astype(float).copy()
    for _ in range(n_iter):
        prev = X.to_numpy().copy()
        for f in fes:
            X = X - X.groupby(df[f].to_numpy()).transform("mean")
        if np.abs(X.to_numpy() - prev).max() < tol:
            break
    return X


def child_outcome_data():
    """Plan-A first adoptions with the popularity and match indices of the chosen parent (v2_retention.chosen_indices:
    linear plan-A model, the indices of the retention model) and the outcomes of the child: y_children180 =
    log(1 + main-type children within 180 days of the child's birth; missing if born within 180 days of the data
    end), y_likes = log(1 + likes) (snapshot)."""
    from hfpa.features.groups import MAIN
    from hfpa.v2data import load_choices
    from v2_retention import chosen_indices
    ch = load_choices(SPEC)
    idx = chosen_indices()
    A = ch[ch.pair_first].join(idx[["I_pop", "I_match"]], how="inner")
    nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet", columns=["birth", "likes"])
    birth = nodes.birth.to_numpy(np.int64)
    E = pd.read_parquet(paths.PROCESSED / "edges" / "edges.parquet", columns=["child_idx", "parent_idx", "rel_type"])
    m = E[E.rel_type.isin(MAIN)]
    win = 180 * 86400
    lag = birth[m.child_idx.to_numpy()] - birth[m.parent_idx.to_numpy()]
    early = m[(lag >= 0) & (lag < win)].parent_idx.value_counts()
    kid = A.child.to_numpy(np.int64)
    A["y_children180"] = np.where(birth[kid] <= birth.max() - win, np.log1p(early.reindex(kid).fillna(0).to_numpy()),
                                  np.nan)
    A["y_likes"] = np.log1p(nodes.likes.to_numpy(float)[kid])
    A["month"] = (A.t.to_numpy(np.int64) // (30 * 86400)).astype(int)
    return A


def part_child_outcome(fracs, seeds):
    """Developer welfare, second outcome: OLS of the child's outcomes on the chosen parent's I_pop and I_match with
    month + modality FE, and with author FE added; SE clustered by parent; author subsamples (or --fracs 1.0) ->
    v2m_child_outcome[_full]. Support of I_pop / I_match of the chosen parents (1st / 99th percentile) ->
    v2_mech/welfare_support.pkl (used by --part popweight)."""
    import statsmodels.api as sm
    from v2_explore import author_subset
    A = child_outcome_data()
    pickle.dump({v: (float(A[v].quantile(0.01)), float(A[v].quantile(0.99)), float(A[v].mean())) for v in ("I_pop", "I_match")},
                open(OUT / "welfare_support.pkl", "wb"))
    xs, out = ["I_pop", "I_match"], []
    for f in fracs:
        for s in (seeds if f < 1 else [0]):
            keep = author_subset(A, f, s)
            D0 = A if keep is None else A[A.author.isin(keep)]
            for y in ("y_children180", "y_likes"):
                for fes in (["month", "modality"], ["month", "modality", "author"]):
                    d = D0.dropna(subset=[y] + xs)
                    Z = demean(d, [y] + xs, fes)
                    r = sm.OLS(Z[y], Z[xs]).fit(cov_type="cluster", cov_kwds={"groups": d.parent.to_numpy()})
                    for x in xs:
                        out.append(dict(frac=f, seed=s, outcome=y, fe="+".join(fes), x=x, coef=float(r.params[x]),
                                        se=float(r.bse[x]), n=len(d), mean_y=float(d[y].mean())))
                    print(out[-2], out[-1], flush=True)
    sfx = "_full" if all(f >= 1 for f in fracs) else ""
    write(pd.DataFrame(out), f"v2m_child_outcome{sfx}", "Developer welfare: the child's outcomes on the chosen "
          "parent's popularity and match indices (plan-A first adoptions)", "y_children180 = log(1 + children within "
          "180 days of the child's birth); y_likes = log(1 + likes). I_pop, I_match = group indices of the linear "
          "plan-A model (as the retention model). SE clustered by parent.")


def welfare_coefs():
    """Developer-welfare coefficients shared by --part worlds and --part popweight: individual authors' author-FE
    retention coefficients on I_pop and I_match and their mean stay rate (v2s_retention_bytype), and the author-FE
    child-outcome coefficients (y_children180; full sample if available, else the mean over the largest subsample
    tier of v2m_child_outcome)."""
    RB = pd.read_csv(T / "v2s_retention_bytype.csv")
    RB = RB[(RB.stratum == "individuals (light + mid)") & (RB.model == "conditional logit, author FE")].set_index("var")
    CO = T / "v2m_child_outcome_full.csv"
    C = pd.read_csv(CO if CO.exists() else T / "v2m_child_outcome.csv")
    C = C[(C.outcome == "y_children180") & (C.fe == "month+modality+author")]
    C = C[C.frac == C.frac.max()].groupby("x").coef.mean()
    return dict(b_pop=RB.loc["I_pop", "coef"], b_match=RB.loc["I_match", "coef"], p=RB.loc["I_pop", "mean_y"],
                g_pop=C["I_pop"], g_match=C["I_match"])


def add_welfare(D, base_net, wc):
    """d_retention_pp, d_child_pct relative to base_net at the same horizon (mean over its seeds)."""
    base = D[D.network == base_net].groupby("until")[["chosen_ipop", "chosen_imatch"]].mean()
    dI_pop = D.chosen_ipop - D.until.map(base.chosen_ipop)
    dI_match = D.chosen_imatch - D.until.map(base.chosen_imatch)
    D["d_retention_pp"] = 100 * wc["p"] * (1 - wc["p"]) * (wc["b_pop"] * dI_pop + wc["b_match"] * dI_match)
    D["d_child_pct"] = 100 * (wc["g_pop"] * dI_pop + wc["g_match"] * dI_match)
    return D


def eb_shrink(sum_, n, mu, sig2, tau2):
    """Empirical-Bayes posterior mean of a parent's mean outcome: mu + tau2 / (tau2 + sig2 / n) x (mean - mu)."""
    n = np.asarray(n, np.float64)
    m = np.where(n > 0, np.asarray(sum_, np.float64) / np.maximum(n, 1), mu)
    w = np.where(n > 0, tau2 / (tau2 + sig2 / np.maximum(n, 1)), 0.0)
    return mu + w * (m - mu)


def outcome_samples():
    """Real outcome observations of plan-A first adoptions: stay (the author's next 24h decision uses the same parent,
    as v2_retention R) and child (y_children180), indexed by choice_id, with parent and author."""
    from hfpa.v2data import load_choices
    ch = load_choices(SPEC)
    d = ch[ch.dfirst24].sort_values(["author", "t"], kind="stable")
    nxt = d.groupby("author").parent.shift(-1)
    S = d[d.pair_first & nxt.notna()].assign(stay=lambda x: (nxt.loc[x.index] == x.parent).astype(float))
    A = child_outcome_data().dropna(subset=["y_children180"])
    return {"stay": (S, "stay"), "child": (A, "y_children180")}


def eb_prior(X, y, key="parent"):
    """Per-group sums and counts of X[y] and the method-of-moments EB prior: mu = mean, sig2 = pooled within-group
    variance SS_within / (N - J), tau2 = between-group variance."""
    g = X.groupby(key)[y]
    sm_, n = g.sum(), g.size()
    mu = float(X[y].mean())
    dev = X[y] - X.groupby(key)[y].transform("mean")
    sig2 = float((dev ** 2).sum() / max(len(X) - len(n), 1))
    mbar = sm_ / n
    tau2 = max(float(np.average((mbar - mu) ** 2, weights=n)) - float(np.average(sig2 / n, weights=n)), 1e-6)
    return sm_, n, mu, sig2, tau2


def part_parent_outcomes():
    """Main developer welfare (2026-12-01): each parent's REAL performance, so that a closed loop is judged by how its
    chosen parents actually did and not by popularity it generated itself. Per parent, over the real plan-A first
    adoptions: stay = the author's next 24h decision uses the same parent (as v2_retention R); child =
    y_children180 of the child. Empirical-Bayes shrinkage (method of moments) toward the overall mean; parents
    without real choices get the mean. Sums and counts are kept for leave-one-out when a simulated choice picks its
    real parent -> v2_mech/parent_outcomes.parquet, parent_outcomes_prior.pkl, v2m_parent_outcomes."""
    S = outcome_samples()
    out, prior = [], {}
    for name, (X, y) in S.items():
        sm_, n, mu, sig2, tau2 = eb_prior(X, y)
        prior[name] = dict(mu=mu, sig2=sig2, tau2=tau2, n_obs=len(X), n_parents=len(n))
        out.append(pd.DataFrame({"parent": n.index, f"{name}_sum": sm_.to_numpy(), f"{name}_n": n.to_numpy(),
                                 f"{name}_eb": eb_shrink(sm_.to_numpy(), n.to_numpy(), mu, sig2, tau2)}))
        # own outcome of each real choice (for leave-one-out)
        prior[f"{name}_own"] = X[y].to_dict()
    PO = out[0].merge(out[1], on="parent", how="outer")
    PO.to_parquet(OUT / "parent_outcomes.parquet", index=False)
    pickle.dump(prior, open(OUT / "parent_outcomes_prior.pkl", "wb"))
    write(pd.DataFrame([{"outcome": k, **{a: b for a, b in v.items()}} for k, v in prior.items() if not k.endswith("_own")]),
          "v2m_parent_outcomes", "Parent-level real outcomes for the welfare of closed loops (empirical Bayes)",
          "stay: next 24h decision of the author uses the same parent (plan-A first adoptions with a next decision); "
          "child: log(1 + children within 180 days) of the child. mu = mean, sig2 = pooled within-parent variance, "
          "tau2 = between-parent variance (method of moments).")
    print(prior["stay"], prior["child"], flush=True)


def real_welfare(r, PO, prior):
    """Mean real performance of the parents a closed loop chose: EB stay rate and EB child outcome of each chosen
    parent, leave-one-out when the simulated choice picked its real parent (its own outcome is removed); coverage =
    share of choices whose parent has real observations."""
    out = {}
    par = r.sim_parent.to_numpy()
    same = (par == r.real_parent.to_numpy())
    cid = r.choice_id.to_numpy()
    for name in ("stay", "child"):
        pr = prior[name]
        sm_ = PO[f"{name}_sum"].reindex(par).fillna(0).to_numpy()
        n = PO[f"{name}_n"].reindex(par).fillna(0).to_numpy()
        own = pd.Series(prior[f"{name}_own"]).reindex(cid)
        loo = same & own.notna().to_numpy()
        sm_ = np.where(loo, sm_ - np.nan_to_num(own.to_numpy()), sm_)
        n = np.where(loo, n - 1, n)
        eb = eb_shrink(sm_, n, pr["mu"], pr["sig2"], pr["tau2"])
        out[f"real_{name}"] = float(eb.mean())  # unobserved parents at the prior mean
        out[f"real_{name}_cov"] = float(eb[n > 0].mean()) if (n > 0).any() else np.nan  # observed parents only (main)
        out[f"cover_{name}"] = float((n > 0).mean())
    return out


AT_GROUPS = {"indiv_light": "novice individuals", "indiv_mid": "experienced individuals",
             "indiv_heavy": "experienced individuals", "org_other": "organizations", "org_redistributor": "organizations",
             "org_major": "organizations"}


PW_C = ["0.00", "0.25", "0.50", "0.75", "1.00", "1.25", "1.50"]
OMEGAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def part_popweight():
    """Popularity-weight scan (v2_grow.py PW_<F1|FK>_<c>): ecosystem measures (as part_worlds) and developer welfare
    relative to PW_F1_1.00 (world 2) at the same horizon:
      d_retention_pp = 100 p(1-p) (b_pop dI_pop + b_match dI_match), author-FE retention coefficients of individual
                       authors (v2s_retention_bytype), p = their mean stay rate
      d_child_pct    = 100 (g_pop dI_pop + g_match dI_match), author-FE child-outcome coefficients (y_children180;
                       full sample if available, else the mean over the largest subsample tier)
      support_pop    = share of choices whose chosen I_pop lies within the real 1st-99th percentile
    -> v2m_popweight (one row per net x horizon x seed); per (fit scale, horizon): c maximizing each welfare and
    S_omega = d_retention_pp + omega x 100 d log(eff parents) / 10 (omega = pp of retention per +10% effective
    parents) -> v2m_popweight_summary."""
    from v2_networks import metrics
    wc = welfare_coefs()
    b_pop, b_match, p, g_pop, g_match = wc["b_pop"], wc["b_match"], wc["p"], wc["g_pop"], wc["g_match"]
    sup = pickle.load(open(OUT / "welfare_support.pkl", "rb"))
    nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet", columns=["root", "author", "birth"])
    org = pd.factorize(nodes.author)[0][nodes.root.to_numpy()]
    birth = nodes.birth.to_numpy(np.float64)
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    rec = []
    PO = pd.read_parquet(OUT / "parent_outcomes.parquet").set_index("parent")
    prior = pickle.load(open(OUT / "parent_outcomes_prior.pkl", "rb"))
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(AT_GROUPS)
    auth = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "author"]).set_index("choice_id").author
    bytype = []
    files = sorted(glob.glob(str(OUTD / "mech" / "PW_*__*__*.parquet")) + glob.glob(str(OUTD / "mech" / "PWQ_*__*__*.parquet")))
    for f in files:
        net, until, sd = os.path.basename(f)[:-8].split("__")
        fs, cs = (("Q", net.split("_")[1]) if net.startswith("PWQ_") else tuple(net.split("_")[1:]))
        r = pd.read_parquet(f)
        grp = auth.reindex(r.choice_id).map(AT).to_numpy()
        for gname in ("novice individuals", "experienced individuals", "organizations"):
            rg = r[grp == gname]
            if len(rg):
                bytype.append(dict(network=net, fit_scale=fs, c=float(cs), until=until, seed=int(sd), group=gname,
                                   n=len(rg), **real_welfare(rg, PO, prior)))
        t = ch.loc[r.choice_id].to_numpy()
        par = r.sim_parent.to_numpy()
        m, mo = metrics(par, t), metrics(org[par], t)
        lo, hi, _ = sup["I_pop"]
        rec.append(dict(network=net, fit_scale=fs, c=float(cs), until=until, seed=int(sd), **m, org_top10=mo["top10"],
                        share_young90=float(np.mean((t - birth[par]) < 90 * 86400)),
                        chosen_ipop=float(r.chosen_ipop.mean()), chosen_imatch=float(r.chosen_imatch.mean()),
                        support_pop=float(r.chosen_ipop.between(lo, hi).mean()),
                        eta=flow_elasticity(par, t)[0] if until == "full" else np.nan, **real_welfare(r, PO, prior)))
    D = pd.DataFrame(rec)
    base = D[D.network == "PW_F1_1.00"].groupby("until")[["eff_parents"]].mean()
    D = add_welfare(D, "PW_F1_1.00", wc)
    rb = D[D.network == "PW_F1_1.00"].groupby("until")[["real_stay_cov", "real_child_cov"]].mean()
    D["d_stay_real_pp"] = 100 * (D.real_stay_cov - D.until.map(rb.real_stay_cov))  # observed parents only
    D["d_child_real_pct"] = 100 * (D.real_child_cov - D.until.map(rb.real_child_cov))
    if bytype:
        B = pd.DataFrame(bytype)
        bb = B[B.network == "PW_F1_1.00"].groupby(["until", "group"])[["real_stay_cov", "real_child_cov"]].mean()
        key = list(zip(B.until, B.group))
        B["d_stay_real_pp"] = 100 * (B.real_stay_cov - bb.real_stay_cov.reindex(key).to_numpy())
        B["d_child_real_pct"] = 100 * (B.real_child_cov - bb.real_child_cov.reindex(key).to_numpy())
        write(B, "v2m_popweight_bytype", "Popularity-weight scan: real-outcome welfare by author type of the choosing "
              "author", "Pooled model (preferences are not type-specific in the closed loop); welfare = real "
              "performance of the chosen parents (part_parent_outcomes), relative to PW_F1_1.00 within the type.")
    D["d_log_eff"] = np.log(D.eff_parents) - np.log(D.until.map(base.eff_parents))
    write(D, "v2m_popweight", "Popularity-weight scan in the closed loop: social signals x c, fit x 1 or k",
          f"Welfare relative to PW_F1_1.00 (world 2) at the same horizon. Retention: individual authors' author-FE "
          f"coefficients b_pop = {b_pop:.4f}, b_match = {b_match:.4f}, p = {p:.3f}. Child outcome (y_children180, author "
          f"FE): g_pop = {g_pop:.4f}, g_match = {g_match:.4f}. support_pop = share of chosen I_pop within the real "
          "1st-99th percentile.")
    M = D.groupby(["fit_scale", "until", "c"]).mean(numeric_only=True).reset_index()
    summ = []
    for (fs, until), G in M.groupby(["fit_scale", "until"]):
        G = G.set_index("c")
        row = dict(fit_scale=fs, until=until, c_best_stay_real=float(G.d_stay_real_pp.idxmax()),
                   c_best_child_real=float(G.d_child_real_pct.idxmax()),
                   c_best_retention_index=float(G.d_retention_pp.idxmax()),
                   c_best_child_index=float(G.d_child_pct.idxmax()), c_most_diverse=float(G.d_log_eff.idxmax()))
        for w in OMEGAS:
            S = G.d_stay_real_pp + w * 100 * G.d_log_eff / 10
            row[f"c_best_S_omega{w}"] = float(S.idxmax())
        summ.append(row)
    write(pd.DataFrame(summ), "v2m_popweight_summary", "Popularity-weight scan: welfare-maximizing c by horizon",
          "Main welfare = d_stay_real_pp (real stay rate of the chosen parents, observed parents only, vs world 2). S_omega = d_stay_real_pp + "
          "omega x (percentage change in effective parents) / 10, i.e. omega pp of stay rate per +10% effective "
          "parents. *_index = the index-based conversions (appendix). c on the grid " + ", ".join(PW_C) + ".")
    cols = ["top10", "eff_parents", "org_top10", "share_young90", "support_pop", "cover_stay", "d_stay_real_pp",
            "d_child_real_pct", "d_retention_pp", "d_child_pct", "eta"]
    print(M.set_index(["fit_scale", "until", "c"])[cols].round(3).to_string())
    print(pd.DataFrame(summ).to_string())


def replay_weights(feats, coef, c, f):
    """Weights over the kernel-fit features (incl. the hinge terms) for the replay welfare: as
    v2_grow.popweight_weights, with the hinge terms (social signals) also multiplied by c."""
    from v2_grow import popweight_weights
    w = popweight_weights(feats, coef, c, f)
    return np.array([x * c if feats[i] in HINGE else x for i, x in enumerate(w)])


def part_replay_welfare(fracs, seeds):
    """Developer welfare in the REPLAY (2026-12-01): at every real choice, on its real PPS candidate set and real state,
    the choice probabilities under the popularity weight c and the fit scale f (same grid as the closed-loop scan,
    plus the quality upper bound on the hinge + hub FE model), and the probability-weighted REAL performance of the
    candidates (EB stay rate and child outcome of part_parent_outcomes; leave-one-out for the chosen real parent).
    Reported: welfare among candidates with real data (renormalised) and the probability mass on them; by author
    type of the chooser. No state drift, so the wrong-identity problem of the closed loop does not arise ->
    v2m_replay_welfare[_full], v2m_replay_welfare_bytype[_full]."""
    from v2_explore import subsample
    from v2_grow import PW_FITS, PW_SCALES
    rows, ch = load_rows(SPEC, "planA")
    H = hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(OUT / "kernel_fit.pkl", "rb"))
    k_fit = pickle.load(open(OUT / "fit_scale.pkl", "rb"))["k"]
    PO = pd.read_parquet(OUT / "parent_outcomes.parquet").set_index("parent")
    prior = pickle.load(open(OUT / "parent_outcomes_prior.pkl", "rb"))
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(AT_GROUPS)
    grid = [(fs, cs) for fs in PW_FITS for cs in PW_SCALES] + [("Q", cs) for cs in PW_SCALES]
    out, bt = [], []
    for fr in fracs:
        for sd in (seeds if fr < 1 else [0]):
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            ids = cid[starts]
            grp = ch.author.reindex(ids).map(AT).to_numpy()
            cand = R.cand_id.to_numpy()
            chosen = R.chosen.to_numpy() == 1
            Y = {}
            for name in ("stay", "child"):
                pr = prior[name]
                sm_ = PO[f"{name}_sum"].reindex(cand).fillna(0).to_numpy()
                n = PO[f"{name}_n"].reindex(cand).fillna(0).to_numpy()
                own = pd.Series(prior[f"{name}_own"]).reindex(cid).to_numpy()
                loo = chosen & ~np.isnan(own)
                sm_ = np.where(loo, sm_ - np.nan_to_num(own), sm_)
                n = np.where(loo, n - 1, n)
                Y[name] = (eb_shrink(sm_, n, pr["mu"], pr["sig2"], pr["tau2"]), n > 0)
            lq = R.log_q.to_numpy(np.float64)
            fe_id = R.fe.to_numpy()
            assert K["K_HINGE"]["feats"] == K["K_HINGE_FE"]["feats"]
            X = R[K["K_HINGE"]["feats"]].to_numpy(np.float64)  # once per subsample (same features in both models)
            # the real choices on the same yardstick (leave-one-out): reference line
            ref = {f"real_{nm}_cov": float(np.nanmean(np.where(Y[nm][1] & chosen, Y[nm][0], np.nan)[chosen]))
                   for nm in ("stay", "child")}
            for fs, cs in grid:
                M = K["K_HINGE_FE" if fs == "Q" else "K_HINGE"]
                coef = dict(zip(M["feats"], M["coef"]))
                f = k_fit if fs == "FK" else (1.0 if fs == "Q" else PW_FITS[fs])
                w = replay_weights(M["feats"], coef, float(cs), f)
                v = X @ w + np.asarray(M["fe"])[fe_id] - lq
                v = v - np.repeat(np.maximum.reduceat(v, starts), lens)
                e = np.exp(v)
                p = e / np.repeat(np.add.reduceat(e, starts), lens)
                rec = dict(frac=fr, seed=sd, fit_scale=fs, c=float(cs), choices=len(starts), **ref)
                per = {}
                for nm, (y, cov) in Y.items():
                    mass = np.add.reduceat(p * cov, starts)
                    num = np.add.reduceat(p * cov * y, starts)
                    per[nm] = (num, mass)
                    ok = mass > 0
                    rec[f"w_{nm}_cov"] = float((num[ok] / mass[ok]).mean())  # among candidates with real data
                    rec[f"mass_{nm}"] = float(mass.mean())
                rec["p_chosen_real"] = float(np.add.reduceat(p * chosen, starts).mean())
                out.append(rec)
                for gname in ("novice individuals", "experienced individuals", "organizations"):
                    gsel = grp == gname
                    if gsel.any():
                        r2 = dict(frac=fr, seed=sd, fit_scale=fs, c=float(cs), group=gname, choices=int(gsel.sum()))
                        for nm, (num, mass) in per.items():
                            ok = gsel & (mass > 0)
                            r2[f"w_{nm}_cov"] = float((num[ok] / mass[ok]).mean())
                            r2[f"mass_{nm}"] = float(mass[gsel].mean())
                        bt.append(r2)
            print(fr, sd, "done", flush=True)
            del R, X
    sfx = "_full" if all(f >= 1 for f in fracs) else ""
    D = pd.DataFrame(out)
    base = D[(D.fit_scale == "F1") & (D.c == 1.0)].set_index(["frac", "seed"])
    key = list(zip(D.frac, D.seed))
    D["d_stay_pp"] = 100 * (D.w_stay_cov - base.w_stay_cov.reindex(key).to_numpy())
    D["d_child_pct"] = 100 * (D.w_child_cov - base.w_child_cov.reindex(key).to_numpy())
    write(D, f"v2m_replay_welfare{sfx}", "Developer welfare in the replay: real performance of the parents chosen under "
          "popularity weight c and fit scale f, at the real states", "w_*_cov = probability-weighted EB real outcome "
          "among candidates with real data (renormalised), averaged over choices; mass_* = probability on such "
          "candidates; d_* relative to (F1, c = 1) on the same subsample; real_*_cov = the real choices on the same "
          "yardstick (leave-one-out); p_chosen_real = probability of the real parent. Q = hinge + hub FE model.")
    B = pd.DataFrame(bt)
    bb = B[(B.fit_scale == "F1") & (B.c == 1.0)].set_index(["frac", "seed", "group"])
    key = list(zip(B.frac, B.seed, B.group))
    B["d_stay_pp"] = 100 * (B.w_stay_cov - bb.w_stay_cov.reindex(key).to_numpy())
    B["d_child_pct"] = 100 * (B.w_child_cov - bb.w_child_cov.reindex(key).to_numpy())
    write(B, f"v2m_replay_welfare_bytype{sfx}", "Replay welfare by author type of the chooser", "As v2m_replay_welfare.")
    print(D.groupby(["frac", "fit_scale", "c"])[["d_stay_pp", "d_child_pct", "mass_stay", "p_chosen_real"]].mean()
          .round(3).to_string())


MD_BINS = [0, 10, 30, 100, 300, 1000, np.inf]
MD_LAB = ["<10", "10-30", "30-100", "100-300", "300-1k", ">=1k"]
SIB_BINS = [-1, 0, 5, 20, 100, np.inf]
SIB_LAB = ["0", "1-5", "6-20", "21-100", ">100"]


def siblings(A, days=90):
    """Number of OTHER plan-A first adoptions of the same parent within +-days of each choice."""
    out = np.zeros(len(A), np.int64)
    t = A.t.to_numpy(np.int64)
    w = days * 86400
    for _, ix in A.groupby("parent").indices.items():
        tt = t[ix]
        o = np.argsort(tt, kind="stable")
        ts = tt[o]
        cnt = np.searchsorted(ts, ts + w, "right") - np.searchsorted(ts, ts - w, "left") - 1
        out[ix[o]] = cnt
    return out


def part_mech_diag():
    """Mechanism diagnostics for the research-story narrative (2026-12-03), from saved outputs only:
      takeoff  closed-loop concentration along the popularity weight c (v2m_popweight, fit x 1, full horizon, 5 seeds)
               next to the scaled share elasticities of K_HINGE: c x e^s at take-off (1 <= d < 10, r = 1) and at the
               head (d >= 1000, r >= 30); c* = 1 / e^s is where the scaled elasticity crosses 1 (increasing returns
               to a share above it) -> v2m_mech_diag_takeoff
      reuse    real stay rate and child outcome of parents by their number of real first adoptions (parent_outcomes:
               raw mean and EB), weighted by observations; Spearman correlations over parents -> v2m_mech_diag_reuse
      crowding child outcome (y_children180) by the number of siblings (other first adoptions of the same parent
               within +-90 days): across choices, and within author (author FE; author + month FE) as a slope on
               log(1 + siblings) with SE clustered by author; binned within-author means -> v2m_mech_diag_crowding
      discrim  how well the fit signals discriminate within a candidate set (v2x_within, v2m_fit_scale, v2x_ties)
               -> v2m_mech_diag_discrim"""
    import statsmodels.api as sm
    from scipy.stats import spearmanr
    # ---- takeoff
    K = pd.read_csv(T / "v2m_kernel_full.csv").set_index("model").loc["K_HINGE"]
    e_take = K.log_deg_slope_0 + 0.5 * K.lrec30_slope_0
    e_head = K.log_deg_slope_3 + max(30 / 31 * K.lrec30_slope_3, 0.99 * K.lrec30_slope_3,
                                     100 / 101 * K.lrec30_slope_4, K.lrec30_slope_4)
    P = pd.read_csv(T / "v2m_popweight.csv")
    P = P[(P.fit_scale == "F1") & (P.until == "full")]
    G = P.groupby("c").agg(top10=("top10", "mean"), top10_min=("top10", "min"), top10_max=("top10", "max"),
                           eff_parents=("eff_parents", "mean"), eff_min=("eff_parents", "min"),
                           eff_max=("eff_parents", "max"), share_young90=("share_young90", "mean"),
                           eta=("eta", "mean"), seeds=("seed", "nunique")).reset_index()
    G["e_takeoff_c"] = G.c * e_take
    G["e_head_c"] = G.c * e_head
    G["c_star_takeoff"] = 1 / e_take
    G["c_star_head"] = 1 / e_head
    write(G, "v2m_mech_diag_takeoff", "Mechanism 1 (take-off threshold): concentration along the popularity weight c "
          "and the scaled share elasticities", f"Closed loop PW_F1_<c>, full horizon, mean and range over seeds. Share "
          f"elasticity of K_HINGE (d and r up 1%): take-off e^s = {e_take:.3f} (1 <= d < 10, r = 1), head e^s = "
          f"{e_head:.3f} (d >= 1000, r >= 30). Scaled by c, the take-off elasticity crosses 1 at c* = "
          f"{1 / e_take:.3f}, the head elasticity at {1 / e_head:.3f}.")
    print(G.round(3).to_string(), flush=True)
    # ---- reuse
    A = child_outcome_data()
    nfirst = A.parent.value_counts()  # parent popularity = its number of real plan-A first adoptions
    PO = pd.read_parquet(OUT / "parent_outcomes.parquet")
    PO["n_first"] = nfirst.reindex(PO.parent).fillna(0).to_numpy()
    rows = []
    for name in ("stay", "child"):
        X = PO.dropna(subset=[f"{name}_n"])
        X = X[X[f"{name}_n"] > 0]
        nb = pd.cut(X.n_first, MD_BINS, right=False, labels=MD_LAB)
        for lab, g in X.groupby(nb, observed=True):
            n = g[f"{name}_n"]
            rows.append(dict(outcome=name, bin=lab, parents=len(g), obs=int(n.sum()), share_obs=float(n.sum() / X[f"{name}_n"].sum()),
                             raw_mean=float(g[f"{name}_sum"].sum() / n.sum()), eb_mean=float(np.average(g[f"{name}_eb"], weights=n))))
        Xw = X[X[f"{name}_n"] >= 10]
        rho = spearmanr(Xw.n_first, Xw[f"{name}_sum"] / Xw[f"{name}_n"]).statistic
        rows.append(dict(outcome=name, bin="spearman(n_first, mean), parents with >= 10 obs", parents=len(Xw),
                         obs=int(Xw[f"{name}_n"].sum()), share_obs=np.nan, raw_mean=float(rho), eb_mean=np.nan))
    R = pd.DataFrame(rows)
    write(R, "v2m_mech_diag_reuse", "Mechanism 2 (super-hub reuse): real stay rate and child outcome of parents by their "
          "number of real first adoptions", "Bins of n_first = the parent's real plan-A first adoptions. stay: the "
          "author's next decision uses the parent again; child: log(1 + children within 180 days). obs = outcome "
          "observations in the bin; raw_mean = pooled mean over them; eb_mean = observation-weighted EB parent mean "
          "(part_parent_outcomes). Last row per outcome: Spearman correlation of n_first with the parent mean over "
          "parents with at least 10 observations (raw_mean column).")
    print(R.round(3).to_string(), flush=True)
    # ---- crowding
    A["sib"] = siblings(A)
    d = A.dropna(subset=["y_children180"]).copy()
    d["lsib"] = np.log1p(d.sib)
    rows = []
    b = pd.cut(d.sib, SIB_BINS, labels=SIB_LAB)
    yw = demean(d, ["y_children180"], ["author"]).y_children180 + d.y_children180.mean()
    for lab, g in d.groupby(b, observed=True):
        rows.append(dict(kind="bin", spec=lab, n=len(g), authors=g.author.nunique(), mean_y=float(g.y_children180.mean()),
                         mean_y_within_author=float(yw[g.index].mean()), coef=np.nan, se=np.nan))
    for spec, fes in (("no FE", []), ("author FE", ["author"]), ("author + month FE", ["author", "month"]),
                      ("parent FE", ["parent"]), ("author + parent FE", ["author", "parent"])):
        if fes:
            Z = demean(d, ["y_children180", "lsib"], fes)
            X_ = Z[["lsib"]]
        else:
            Z = d[["y_children180", "lsib"]]
            X_ = sm.add_constant(Z[["lsib"]])
        r = sm.OLS(Z.y_children180, X_).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.author)[0]})
        rows.append(dict(kind="slope on log(1 + siblings)", spec=spec, n=len(d), authors=d.author.nunique(),
                         mean_y=float(d.y_children180.mean()), mean_y_within_author=np.nan,
                         coef=float(r.params["lsib"]), se=float(r.bse["lsib"])))
    Cr = pd.DataFrame(rows)
    write(Cr, "v2m_mech_diag_crowding", "Mechanism 3 (adopter composition vs crowding): child outcome by the number of "
          "siblings", "siblings = other plan-A first adoptions of the same parent within +-90 days; outcome = log(1 + "
          "children within 180 days). Bins: raw mean and within-author mean (author-demeaned + grand mean). Slopes: OLS "
          "on log(1 + siblings), SE clustered by author. A negative slope across choices that vanishes or reverses within "
          "author points to who adopts crowded parents (composition), not to crowding itself.")
    print(Cr.round(4).to_string(), flush=True)
    # ---- discrimination
    Wn = pd.read_csv(T / "v2x_within.csv").set_index("group")
    FS = pd.read_csv(T / "v2m_fit_scale.csv").iloc[0]
    TI = pd.read_csv(T / "v2x_ties.csv").iloc[0]
    rows = [dict(measure="within-set SD of the popularity index (median)", value=Wn.loc["pop", "sd_median"], source="v2x_within"),
            dict(measure="within-set SD of the match index (median)", value=Wn.loc["match", "sd_median"], source="v2x_within"),
            dict(measure="within-set SD of the quality index (median)", value=Wn.loc["qual", "sd_median"], source="v2x_within"),
            dict(measure="share of sets with a constant match index", value=Wn.loc["match", "share_constant"], source="v2x_within"),
            dict(measure="share of sets with a constant quality index", value=Wn.loc["qual", "share_constant"], source="v2x_within"),
            dict(measure="within-set SD of the full K_HINGE utility (mean)", value=FS.sd_full_mean, source="v2m_fit_scale"),
            dict(measure="within-set SD of the quality + match index of K_HINGE (mean)", value=FS.sd_fit_mean, source="v2m_fit_scale"),
            dict(measure="ratio k (fit scale of world 3x)", value=FS.k, source="v2m_fit_scale"),
            dict(measure="chosen parent at the highest match index (share of choices with a demand signal)", value=TI.chosen_at_max, source="v2x_ties"),
            dict(measure="random candidate at the highest match index", value=TI.rand_at_max, source="v2x_ties"),
            dict(measure="share of sets with a tie at the highest match index", value=TI.multi_tie, source="v2x_ties"),
            dict(measure="candidates tied at the highest match index (mean)", value=TI.ties_mean, source="v2x_ties"),
            dict(measure="candidates tied at the highest match index (median)", value=TI.ties_median, source="v2x_ties")]
    write(pd.DataFrame(rows), "v2m_mech_diag_discrim", "Mechanism 4 (weak discrimination of the fit signals): within-set "
          "variation of fit vs popularity", "Collected from v2x_within (P5 group indices, training first adoptions, PPS "
          "sets), v2m_fit_scale (K_HINGE, candidates with d >= 1) and v2x_ties (sampled candidates with d > 0 plus the "
          "chosen parent, choices with a demand signal).")


def _ow(z, g):
    """One-way EB effect (prior mean 0, method of moments) of groups g on z: per-observation fitted effect, sig2, tau2."""
    n = np.bincount(g).astype(np.float64)
    m = np.bincount(g, z) / n
    sig2 = float(((z - m[g]) ** 2).sum() / max(len(z) - len(n), 1))
    tau2 = max(float(np.average(m ** 2, weights=n) - np.average(sig2 / n, weights=n)), 1e-6)
    return (tau2 / (tau2 + sig2 / n) * m)[g], sig2, tau2


def net_of_author(X, y, n_iter=50, tol=1e-8):
    """B2 (2026-12-03): the outcome net of the adopting author. Backfitting of an author fixed effect (authors with at
    least 2 observations; 0 otherwise) and a one-way EB parent effect (author effect from y - mu - parent effect,
    parent effect from y - mu - author effect) until convergence; returns z = y - author effect (one value per observation) and the variance
    components. The parent's net outcome is then the ordinary EB parent mean of z (eb_prior / eb_shrink, with
    leave-one-out), so an author who only adopts one parent contributes through the shrunk author effect."""
    yv = X[y].to_numpy(np.float64)
    mu = float(yv.mean())
    pa, au = pd.factorize(X.parent)[0], pd.factorize(X.author)[0]
    alpha = np.zeros(len(yv))
    na = np.bincount(au)
    multi = na[au] >= 2
    for it in range(n_iter):
        # author effect: unshrunk mean for authors with >= 2 observations (fixed effect), 0 for single-observation
        # authors (2026-12-03: the shrunk author effect collapsed to 0 for the child outcome, tau2_author = 0)
        r_ = yv - mu - alpha
        lam = np.where(multi, (np.bincount(au, r_) / na)[au], 0.0)
        s2a = float(((r_ - lam)[multi] ** 2).sum() / max(multi.sum() - len(np.unique(au[multi])), 1))
        t2a = float(np.var(lam[multi]))
        a2, s2p, t2p = _ow(yv - mu - lam, pa)
        done = np.abs(a2 - alpha).max() < tol
        alpha = a2
        if done:
            break
    return yv - lam, dict(mu=mu, tau2_author=t2a, sig2_author=s2a, tau2_parent=t2p, sig2=s2p, iters=it + 1, n_obs=len(yv),
                          n_parents=int(pa.max() + 1), n_authors=int(au.max() + 1))


TYPE_NETS = {"T_NOV": "novice individuals", "T_EXP": "experienced individuals", "T_ORG": "organizations"}
PF_REPLAY = ["PF_BOOST", "PF_DEMOTE", "PF_CAP", "PF_MATCH2"]


def part_replay_welfare_b(fracs, seeds, b2_full=False):
    """Better welfare yardsticks in the REPLAY (2026-12-03; real states, real PPS candidate sets):
      EB      probability-weighted EB real outcome of the candidates (as --part replay_welfare; full-data parent means)
      B1      the author-FE retention model applied at the real states: d_stay_b1_pp = 100 p(1-p) (b_pop dE[I_pop] +
              b_match dE[I_match]) and d_child_b1_pct = 100 (g_pop dE[I_pop] + g_match dE[I_match]), E = expectation
              over the candidate set under the scenario, I = linear plan-A group indices of the candidate (clogit.pkl,
              as v2_retention.chosen_indices); captures the match benefit specific to the author-parent pair
      B2      the parent's real outcome net of the adopting author (net_of_author), estimated on the same author
              subsample (full sample only with --b2-full); also the one-way EB re-estimated on that subsample
              (EBsub) so that B2 and EB are compared at equal data
    Scenarios: popularity weight c x fit scale (F1, FK) as the closed-loop scan; platform interventions PF_* at c = 1
    (BOOST +0.5 for d < 10 and age < 90 days; DEMOTE -0.5 for d >= 1000; CAP log_deg <= log 100 and lrec30 <=
    log(1 + 30) before the popularity and hinge terms; MATCH2 match x 2); type-anchored T_* (K_HINGE-form model
    estimated on one author type, shape_fit_type.pkl 50% seed 0, applied to every chooser). First-order ecosystem
    measures at the real states (no feedback): effective number of parents of the aggregate choice probability,
    its top-10 share and the probability on candidates younger than 90 days. By author type of the chooser as
    well. Placement of each type on the (c, f) plane: within-set OLS of the type utility on the pooled K_HINGE
    social, fit and rest indices, and within-set SD ratios -> v2m_replay_welfare_b[_full],
    v2m_replay_welfare_b_bytype[_full], v2m_parent_twfe, v2m_types_fit."""
    from v2_explore import author_subset, subsample
    from scipy.stats import spearmanr
    from v2_grow import PF_SHIFT, PW_FITS, PW_SCALES
    from hfpa.features.groups import GROUPS
    rows, ch = load_rows(SPEC, "planA")
    H = hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(OUT / "kernel_fit.pkl", "rb"))
    M = K["K_HINGE"]
    feats = list(M["feats"])
    coef = dict(zip(feats, M["coef"]))
    fe_u = np.asarray(M["fe"], np.float64)
    k_fit = pickle.load(open(OUT / "fit_scale.pkl", "rb"))["k"]
    TF = pickle.load(open(OUT / "shape_fit_type.pkl", "rb"))
    Cf = pickle.load(open(CDIR / "v2_est" / "clogit.pkl", "rb"))
    bI = dict(zip(Cf["feats"], Cf["nofe"]["coef"]))
    w_ipop = np.array([bI.get(f, 0.0) if f in GROUPS["pop"] else 0.0 for f in feats])
    w_imatch = np.array([bI.get(f, 0.0) if f in GROUPS["match"] else 0.0 for f in feats])
    wc = welfare_coefs()
    PO = pd.read_parquet(OUT / "parent_outcomes.parquet").set_index("parent")
    prior = pickle.load(open(OUT / "parent_outcomes_prior.pkl", "rb"))
    OS = outcome_samples()
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(AT_GROUPS)
    GN = ["novice individuals", "experienced individuals", "organizations"]
    # weight vectors of the scenarios (hinge terms are columns of X)
    w0 = replay_weights(feats, coef, 0.0, 0.0)
    w_soc = replay_weights(feats, coef, 1.0, 0.0) - w0
    w_fit = replay_weights(feats, coef, 0.0, 1.0) - w0
    scen = [(fs, float(cs), replay_weights(feats, coef, float(cs), k_fit if fs == "FK" else PW_FITS[fs]), None)
            for fs in ("F1", "FK") for cs in PW_SCALES]
    wb = replay_weights(feats, coef, 1.0, 1.0)
    im = np.array([f in GROUPS["match"] for f in feats])
    scen += [(pf, 1.0, np.where(im, 2 * wb, wb) if pf == "PF_MATCH2" else wb, pf) for pf in PF_REPLAY]
    for tn, tg in TYPE_NETS.items():
        R_ = TF[("type", tg, 0.5, 0)]
        assert list(R_["feats"]) == feats
        scen.append((tn, np.nan, np.asarray(R_["coef"], np.float64), "type"))
    tff = OUT / "shape_fit_type_full.pkl"
    if tff.exists():  # full-sample type fits (TF_*, approved 2026-12-03)
        TFF = pickle.load(open(tff, "rb"))
        for tn, tg in TYPE_NETS.items():
            R_ = TFF[("type", tg, 1.0, 0)]
            assert list(R_["feats"]) == feats
            scen.append(("TF" + tn[1:], np.nan, np.asarray(R_["coef"], np.float64), "type"))
    ild, ilr, ihd, iag = (feats.index(x) for x in ("log_deg", "lrec30", "has_deg", "log_age"))
    ih = [feats.index(x) for x in HINGE]
    out, bt, tw, place = [], [], [], []
    for fr in fracs:
        for sd in (seeds if fr < 1 else [0]):
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            keep = author_subset(ch, fr, sd)
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            ids = cid[starts]
            grp = ch.author.reindex(ids).map(AT).to_numpy()
            cand = R.cand_id.to_numpy()
            chosen = R.chosen.to_numpy() == 1
            Y = {}

            def loo_eb(sm_s, n_s, own_d, pr):
                sm_ = sm_s.reindex(cand).fillna(0).to_numpy()
                n = n_s.reindex(cand).fillna(0).to_numpy()
                own = pd.Series(own_d).reindex(cid).to_numpy()
                lo = chosen & ~np.isnan(own)
                sm_ = np.where(lo, sm_ - np.nan_to_num(own), sm_)
                n = np.where(lo, n - 1, n)
                return eb_shrink(sm_, n, pr[0], pr[1], pr[2]), n > 0
            for name in ("stay", "child"):
                pr = prior[name]
                Y[f"{name}_eb"] = loo_eb(PO[f"{name}_sum"], PO[f"{name}_n"], prior[f"{name}_own"],
                                         (pr["mu"], pr["sig2"], pr["tau2"]))
                if fr < 1 or b2_full:
                    X_, y = OS[name]
                    X_ = X_ if keep is None else X_[X_.author.isin(keep)]
                    sm_, n, mu, sig2, tau2 = eb_prior(X_, y)
                    Y[f"{name}_ebsub"] = loo_eb(sm_, n, X_[y].to_dict(), (mu, sig2, tau2))
                    Z = X_[["parent", "author"]].copy()
                    Z["z"], info = net_of_author(X_, y)
                    smz, nz, muz, s2z, t2z = eb_prior(Z, "z")
                    Y[f"{name}_net"] = loo_eb(smz, nz, Z.z.to_dict(), (muz, s2z, t2z))
                    one = eb_shrink(sm_.to_numpy(), n.to_numpy(), mu, sig2, tau2)
                    net = eb_shrink(smz.reindex(n.index).to_numpy(), n.to_numpy(), muz, s2z, t2z)
                    nf = n.to_numpy()
                    bins = pd.cut(nf, MD_BINS, right=False, labels=MD_LAB)
                    tw.append(dict(frac=fr, seed=sd, outcome=name, **info, tau2_parent_oneway=tau2, sig2_oneway=sig2,
                                   corr_w=float(np.corrcoef(one, net)[0, 1]) if len(nf) > 2 else np.nan,
                                   corr_obs_w=float(pd.DataFrame({"a": one, "b": net}).mul(np.sqrt(nf), axis=0).corr().iloc[0, 1]),
                                   spearman_n10=float(spearmanr(one[nf >= 10], net[nf >= 10]).statistic),
                                   **{f"oneway_{b}": float(np.average(one[bins == b], weights=nf[bins == b])) if (bins == b).any() else np.nan for b in MD_LAB},
                                   **{f"net_{b}": float(np.average(net[bins == b], weights=nf[bins == b])) if (bins == b).any() else np.nan for b in MD_LAB}))
                    print(tw[-1], flush=True)
            lq = R.log_q.to_numpy(np.float64)
            fe_id = R.fe.to_numpy()
            X = R[feats].to_numpy(np.float64)
            Xc = X.copy()
            Xc[:, ild] = np.minimum(Xc[:, ild], np.log(100))
            Xc[:, ilr] = np.minimum(Xc[:, ilr], np.log1p(30))
            Xc[:, ih] = hinge(Xc[:, ild], Xc[:, ilr])
            dd = np.where(X[:, ihd] > 0, np.exp(X[:, ild]), 0)
            age = np.expm1(X[:, iag])
            boost = PF_SHIFT * ((dd < 10) & (age < 90))
            demote = -PF_SHIFT * (dd >= 1000)
            young = (age < 90).astype(np.float64)
            Ipop, Imatch = X @ w_ipop, X @ w_imatch
            ref = {f"real_{nm}": float(np.nanmean(np.where(Y[nm][1] & chosen, Y[nm][0], np.nan)[chosen])) for nm in Y}
            ref.update(real_ipop=float(Ipop[chosen].mean()), real_imatch=float(Imatch[chosen].mean()))

            def rs(x):
                return np.add.reduceat(x, starts)
            # placement of the types on the (c, f) plane (within-set demeaned utilities)
            def dm(x):
                return x - np.repeat(rs(x) / lens, lens)

            def sdw(x):
                return float(np.sqrt(rs(x ** 2) / lens).mean())
            compd = np.column_stack([dm(X @ w_soc), dm(X @ w_fit), dm(X @ w0)])
            for fs, cs, w, kind in scen:
                if (kind == "type" and (fr < 1 or b2_full)) or (fs == "F1" and cs == 1.0):
                    vd = dm(X @ w)
                    beta = np.linalg.lstsq(compd, vd, rcond=None)[0]
                    place.append(dict(frac=fr, seed=sd, scenario=fs if kind == "type" else "pooled (K_HINGE)",
                                      c_ols=beta[0], f_ols=beta[1], rest_ols=beta[2],
                                      r2=float(1 - ((vd - compd @ beta) ** 2).sum() / (vd ** 2).sum()),
                                      sd_social=sdw(dm(X @ np.where(w_soc != 0, w, 0.0))),
                                      sd_fit=sdw(dm(X @ np.where(w_fit != 0, w, 0.0))), sd_total=sdw(vd)))
            for fs, cs, w, kind in scen:
                if kind == "type" and fr >= 1 and not b2_full:  # C at full scale only after approval
                    continue
                v = (Xc if kind == "PF_CAP" else X) @ w + fe_u[fe_id] - lq
                if kind == "PF_BOOST":
                    v = v + boost
                elif kind == "PF_DEMOTE":
                    v = v + demote
                v = v - np.repeat(np.maximum.reduceat(v, starts), lens)
                e = np.exp(v)
                p = e / np.repeat(rs(e), lens)
                agg = pd.Series(p).groupby(cand).sum().to_numpy()
                agg = agg / agg.sum()
                srt = np.sort(agg)[::-1]
                rec = dict(frac=fr, seed=sd, scenario=fs, c=cs, choices=len(starts), **ref,
                           eff_replay=float(np.exp(-(agg[agg > 0] * np.log(agg[agg > 0])).sum())),
                           top10_replay=float(srt[:10].sum()), young90_replay=float(rs(p * young).mean()),
                           p_chosen_real=float(rs(p * chosen).mean()))
                EI = {"ipop": rs(p * Ipop), "imatch": rs(p * Imatch)}
                rec["e_ipop"], rec["e_imatch"] = float(EI["ipop"].mean()), float(EI["imatch"].mean())
                per = {}
                for nm, (y, cov) in Y.items():
                    mass, num = rs(p * cov), rs(p * cov * y)
                    per[nm] = (num, mass)
                    ok = mass > 0
                    rec[f"w_{nm}"] = float((num[ok] / mass[ok]).mean())
                    rec[f"mass_{nm}"] = float(mass.mean())
                out.append(rec)
                for gname in GN:
                    gs = grp == gname
                    if gs.any():
                        r2 = dict(frac=fr, seed=sd, scenario=fs, c=cs, group=gname, choices=int(gs.sum()),
                                  e_ipop=float(EI["ipop"][gs].mean()), e_imatch=float(EI["imatch"][gs].mean()))
                        for nm, (num, mass) in per.items():
                            ok = gs & (mass > 0)
                            r2[f"w_{nm}"] = float((num[ok] / mass[ok]).mean())
                            r2[f"real_{nm}"] = float(np.nanmean(np.where(Y[nm][1] & chosen, Y[nm][0], np.nan)[chosen][gs]))
                        r2["real_ipop"] = float(Ipop[chosen][gs].mean())
                        r2["real_imatch"] = float(Imatch[chosen][gs].mean())
                        bt.append(r2)
            print(fr, sd, "done", flush=True)
            del R, X, Xc
    sfx = "_full" if all(f >= 1 for f in fracs) else ""
    pp = wc["p"] * (1 - wc["p"])

    def deltas(D, keys):
        base = D[(D.scenario == "F1") & (D.c == 1.0)].set_index(keys)
        k = list(zip(*[D[x] for x in keys]))
        for nm in [c[2:] for c in D.columns if c.startswith("w_")]:
            b = base[f"w_{nm}"].reindex(k).to_numpy()
            scale = 100.0
            D[f"d_{nm}" + ("_pp" if nm.startswith("stay") else "_pct")] = scale * (D[f"w_{nm}"] - b)
            if f"real_{nm}" in D:
                D[f"dreal_{nm}"] = scale * (D[f"real_{nm}"] - b)
        dI = D.e_ipop - base.e_ipop.reindex(k).to_numpy()
        dM = D.e_imatch - base.e_imatch.reindex(k).to_numpy()
        D["d_stay_b1_pp"] = 100 * pp * (wc["b_pop"] * dI + wc["b_match"] * dM)
        D["d_child_b1_pct"] = 100 * (wc["g_pop"] * dI + wc["g_match"] * dM)
        if "real_ipop" in D:
            rI = D.real_ipop - base.e_ipop.reindex(k).to_numpy()
            rM = D.real_imatch - base.e_imatch.reindex(k).to_numpy()
            D["dreal_stay_b1_pp"] = 100 * pp * (wc["b_pop"] * rI + wc["b_match"] * rM)
            D["dreal_child_b1_pct"] = 100 * (wc["g_pop"] * rI + wc["g_match"] * rM)
        return D
    D = deltas(pd.DataFrame(out), ["frac", "seed"])
    note = ("Replay at the real states. w_<m> = probability-weighted real outcome among candidates with data "
            "(renormalised), m = stay_eb / child_eb (full-data EB parent means), *_ebsub (one-way EB on the subsample), "
            "*_net (B2: EB parent mean of the outcome net of the author effect, same subsample); d_* relative to (F1, "
            "c = 1) on the same subsample, pp for stay, % (x100 log points) for child; dreal_* = the real choices on "
            "the same yardstick. B1: d_stay_b1_pp, d_child_b1_pct from the change in the expected I_pop / I_match "
            f"(b_pop = {wc['b_pop']:.4f}, b_match = {wc['b_match']:.4f}, p = {wc['p']:.3f}, g_pop = {wc['g_pop']:.4f}, "
            f"g_match = {wc['g_match']:.4f}). eff_replay / top10_replay / young90_replay = first-order ecosystem "
            "measures of the aggregate choice probability (no feedback). PF_* at c = 1; T_* = type-anchored models.")
    write(D, f"v2m_replay_welfare_b{sfx}", "Replay welfare with three yardsticks (EB parent means, B1 author-FE "
          "retention conversion, B2 parent outcome net of the author): popularity weight, platform interventions and "
          "type-anchored choice", note)
    B = deltas(pd.DataFrame(bt), ["frac", "seed", "group"])
    write(B, f"v2m_replay_welfare_b_bytype{sfx}", "Replay welfare with three yardsticks, by author type of the chooser",
          "As v2m_replay_welfare_b, within the chooser's type (base = F1, c = 1 within the type).")
    if tw:
        write(pd.DataFrame(tw), f"v2m_parent_twfe{sfx}", "B2: parent outcomes net of the adopting author (crossed EB "
              "parent and author effects) vs the one-way EB parent means", "Same author subsample. corr_w = correlation "
              "over parents; corr_obs_w = weighted by sqrt(n); spearman_n10 over parents with >= 10 observations; "
              "oneway_<bin> / net_<bin> = observation-weighted mean by the parent's number of observations.")
    write(pd.DataFrame(place), f"v2m_types_fit{sfx}", "Placement of the author-type choice models on the (c, f) plane",
          "Within-set OLS of the type's utility on the pooled K_HINGE social index (c_ols), fit index (f_ols) and rest "
          "(threshold, visibility, self-supply, habit; rest_ols), real PPS sets of the subsample; r2 = within-set fit. "
          "sd_social / sd_fit / sd_total = mean within-set SD of the type's own social, fit and total index.")
    cols = ["eff_replay", "top10_replay", "young90_replay", "d_stay_eb_pp", "d_child_eb_pct", "d_stay_b1_pp",
            "d_child_b1_pct"] + [c for c in D.columns if c.startswith("d_") and "_net" in c]
    print(D.groupby(["frac", "scenario", "c"], dropna=False)[cols].mean().round(3).to_string())
    print(pd.DataFrame(place).round(3).to_string())


def part_pareto():
    """Position test (2026-12-03): every replay scenario (full sample, v2m_replay_welfare_b_full) against the frontier
    traced by the popularity weight c (fit x 1): for each welfare yardstick, the scenario's value minus the frontier's
    value at the same first-order diversity (linear interpolation in log effective parents of the aggregate choice
    probability); gap > 0 = buys diversity more cheaply than turning popularity down. Closed-loop diversity next to it
    (v2m_platform_closed for PF_*, v2m_types_worlds for T_* / TF_*, v2m_popweight for the c scan). Pareto vs the status
    quo: no stay or child yardstick worse by more than 0.05 (pp / %) and diversity higher -> v2m_pareto."""
    D = pd.read_csv(T / "v2m_replay_welfare_b_full.csv")
    M = D.groupby(["scenario", "c"], dropna=False).mean(numeric_only=True).reset_index()
    F = M[M.scenario == "F1"].sort_values("c")
    xs = np.log(F.eff_replay.to_numpy())[::-1]
    base_eff = float(F[F.c == 1.0].eff_replay.iloc[0])
    ms = [c for c in M.columns if c.startswith("d_") and (c.startswith("d_stay") or c.startswith("d_child"))
          and "ebsub" not in c]
    PC = pd.read_csv(T / "v2m_platform_closed.csv").set_index("variant")
    TWf = T / "v2m_types_worlds.csv"
    TW = pd.read_csv(TWf) if TWf.exists() else None
    PW = pd.read_csv(T / "v2m_popweight.csv")
    PW = PW[(PW.fit_scale == "F1") & (PW.until == "full")].groupby("c").eff_parents.mean()
    rows = []
    for _, r in M.iterrows():
        lx = np.log(r.eff_replay)
        rec = dict(scenario=r.scenario, c=r.c, eff_replay=r.eff_replay, d_eff_replay_pct=100 * (r.eff_replay / base_eff - 1),
                   young90_replay=r.young90_replay, top10_replay=r.top10_replay)
        for m in ms:
            fr = float(np.interp(lx, xs, F[m].to_numpy()[::-1]))
            rec[m] = r[m]
            rec[f"gap_{m}"] = r[m] - fr if r.scenario != "F1" else 0.0
        eff_cl = np.nan
        if r.scenario.startswith("PF_") and r.scenario in PC.index:
            eff_cl = PC.loc[r.scenario, "eff"]
        elif r.scenario == "F1" and r.c in PW.index:
            eff_cl = PW.loc[r.c]
        elif TW is not None and r.scenario in set(TW.network):
            eff_cl = TW[(TW.network == r.scenario) & (TW.until == "full")].eff_parents.mean()
        rec["eff_closed"] = eff_cl
        rec["d_eff_closed_pct"] = 100 * (eff_cl / PC.loc["PF_BASE", "eff"] - 1) if pd.notna(eff_cl) else np.nan
        worse = max(-r[m] for m in ms if pd.notna(r[m]))
        rec["max_loss"] = worse
        rec["pareto_vs_status_quo"] = bool(worse <= 0.05 and rec["d_eff_replay_pct"] > 0)
        rec["above_frontier_all"] = bool(r.scenario != "F1" and all(rec[f"gap_{m}"] >= -0.02 for m in ms if pd.notna(r[m])))
        rows.append(rec)
    P = pd.DataFrame(rows)
    write(P, "v2m_pareto", "Position test: platform interventions and type-anchored choice against the popularity-weight "
          "frontier (replay, full sample)", "d_* = welfare change vs the status quo (F1, c = 1): stay in pp, child in % "
          "(x100 log points); eb = EB parent means, b1 = author-FE retention conversion, net = B2 (outcome net of the "
          "author). gap_* = value minus the c-frontier at the same first-order diversity (log effective parents of the "
          "aggregate choice probability, linear interpolation over c = 0, 0.25, ..., 1.5); > 0 = cheaper diversity "
          "than lowering c. eff_closed = effective parents in the closed loop (5 seeds; T_* 5 seeds incl. the small "
          "tier). pareto_vs_status_quo = no yardstick worse by more than 0.05 and diversity higher; above_frontier_all "
          "= every gap >= -0.02.")
    print(P.round(3).to_string(), flush=True)


def part_hub_mass():
    """Mechanism 2 made explicit (2026-12-03): where the choice probability goes as the popularity weight c changes.
    Replay at the real states (K_HINGE, fit x 1, c on the PW grid): average probability that a choice lands on a
    candidate in each popularity bin (bins of the candidate's real plan-A first adoptions, as v2m_mech_diag_reuse),
    next to the real choices; plus the stay rate of each bin (v2m_mech_diag_reuse) -> v2m_mech_diag_hubmass."""
    from v2_grow import PW_SCALES
    rows, ch = load_rows(SPEC, "planA")
    H = hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(OUT / "kernel_fit.pkl", "rb"))["K_HINGE"]
    feats = list(K["feats"])
    coef = dict(zip(feats, K["coef"]))
    nfirst = child_outcome_data().parent.value_counts()
    R = rows.sort_values("choice_id", kind="stable").reset_index(drop=True)
    cid = R.choice_id.to_numpy()
    st = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
    ln = np.diff(np.r_[st, len(cid)])
    nf = nfirst.reindex(R.cand_id.to_numpy()).fillna(0).to_numpy()
    edges = [0, 1, 10, 30, 100, 300, 1000, np.inf]
    labs = ["0", "1-9", "10-30", "30-100", "100-300", "300-1k", ">=1k"]
    bi = np.digitize(nf, edges[1:-1], right=False)
    X = R[feats].to_numpy(np.float64)
    lq = R.log_q.to_numpy(np.float64)
    chosen = R.chosen.to_numpy() == 1
    out = []
    for cs in PW_SCALES:
        w = replay_weights(feats, coef, float(cs), 1.0)
        v = X @ w - lq
        v = v - np.repeat(np.maximum.reduceat(v, st), ln)
        e = np.exp(v)
        p = e / np.repeat(np.add.reduceat(e, st), ln)
        for b, lab in enumerate(labs):
            out.append(dict(scenario="model", c=float(cs), bin=lab, mass=float(np.add.reduceat(p * (bi == b), st).mean())))
    for b, lab in enumerate(labs):
        out.append(dict(scenario="real choices", c=np.nan, bin=lab, mass=float((bi[chosen] == b).mean())))
    D = pd.DataFrame(out)
    RU = pd.read_csv(T / "v2m_mech_diag_reuse.csv")
    RU = RU[RU.outcome == "stay"].set_index("bin").raw_mean
    D["stay_rate_bin"] = D.bin.map({"1-9": RU.get("<10"), "10-30": RU.get("10-30"), "30-100": RU.get("30-100"),
                                    "100-300": RU.get("100-300"), "300-1k": RU.get("300-1k"), ">=1k": RU.get(">=1k")})
    write(D, "v2m_mech_diag_hubmass", "Mechanism 2: where the choice probability goes as the popularity weight c "
          "changes (replay)", "mass = average probability, over all real choices, that the choice lands on a candidate "
          "whose real plan-A first adoptions fall in the bin (0 = never adopted as a first choice); K_HINGE, fit x 1, real "
          "candidate sets and states. stay_rate_bin = real stay rate of the bin (v2m_mech_diag_reuse; bin '1-9' = '<10').")
    print(D.pivot_table(index="bin", columns="c", values="mass").reindex(labs).round(3).to_string(), flush=True)


def part_rpar_full_nets():
    """Full scale of the momentum-parametrization round: closed loops K_RLIN / K_RHINGE (1[r>0] + log r, full-sample
    fits, 5 seeds) against K_LIN / K_HINGE (log(1 + r)) and REAL: metrics of every seed (v2_networks.metrics) and the
    flow elasticity eta of the head -> v2m_rpar_full_nets."""
    from v2_networks import metrics
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    rec, real = [], None
    for net in ("K_LIN", "K_RLIN", "K_HINGE", "K_RHINGE"):
        for f in sorted(glob.glob(str(OUTD / f"{net}_[0-9].parquet"))):
            sd = int(os.path.basename(f)[:-8].rsplit("_", 1)[1])
            r = pd.read_parquet(f)
            t = ch.loc[r.choice_id].to_numpy()
            rec.append(dict(network=net, seed=sd, **metrics(r.sim_parent.to_numpy(), t),
                            eta=flow_elasticity(r.sim_parent.to_numpy(), t)[0]))
            if real is None:
                real = dict(network="REAL", seed=0, **metrics(r.real_parent.to_numpy(), t),
                            eta=flow_elasticity(r.real_parent.to_numpy(), t)[0])
    D = pd.DataFrame(rec + [real])
    write(D, "v2m_rpar_full_nets", "Closed loops, momentum parametrization at full scale: 1[r>0] + log r (K_RLIN / "
          "K_RHINGE) vs log(1 + r) (K_LIN / K_HINGE), full-sample fits, 5 seeds",
          "Metrics as in v2_networks.metrics; eta = flow elasticity of the head (flow_elasticity, 2024Q1 on).")
    print(D.groupby("network")[["top10", "eff_parents", "gini", "tail_alpha", "turnover", "eta"]].agg(["mean", "std"]).round(3).to_string())


def traj_stats(par, t):
    """Per quarter: cumulative top-10 share at the quarter end; stock share of the top 10 before the quarter and
    their share of the quarter's first adoptions."""
    q = pd.to_datetime(t, unit="s").to_period("Q")
    o = np.argsort(t, kind="stable")
    par, q = par[o], q[o]
    out = []
    for qq in sorted(set(q)):
        c = pd.Series(par[q <= qq]).value_counts()
        prev = pd.Series(par[q < qq]).value_counts()
        flow = par[q == qq]
        st = fl = np.nan
        if len(prev) >= 10:
            H = list(prev.index[:10])
            st, fl = float(prev.iloc[:10].sum() / prev.sum()), float(np.isin(flow, H).mean())
        out.append(dict(quarter=str(qq), top10=float(c.iloc[:10].sum() / c.sum()), stock_top10_start=st,
                        flow_share_stock_top10=fl))
    return out


def flow_elasticity(par, t, q0="2024Q1", min_stock=5):
    """Effective flow elasticity eta: Poisson regression of a model's first adoptions within a quarter on the log of
    its first adoptions before the quarter (quarter FE), models with stock >= min_stock, quarters from q0. Under
    the mean-field direction result, eta < 1 means the head's flow share falls short of its stock share."""
    import statsmodels.api as sm
    q = pd.to_datetime(t, unit="s").to_period("Q").astype(str).to_numpy()
    D = pd.DataFrame({"q": q, "p": par})
    rows = []
    for qq in sorted(set(q)):
        if qq < q0:
            continue
        stock = D[D.q < qq].p.value_counts()
        stock = stock[stock >= min_stock]
        flow = D[D.q == qq].p.value_counts().reindex(stock.index).fillna(0)
        rows.append(pd.DataFrame({"q": qq, "stock": stock.to_numpy(), "flow": flow.to_numpy()}))
    X = pd.concat(rows, ignore_index=True)
    Z = pd.get_dummies(X.q, drop_first=False, dtype=float)
    Z["log_stock"] = np.log(X.stock)
    m = sm.GLM(X.flow, Z, family=sm.families.Poisson()).fit(cov_type="HC1")
    return float(m.params["log_stock"]), float(m.bse["log_stock"]), len(X)


def part_bcgrow():
    """Closed loop of the joint Box-Cox kernel (v2_grow.py K_BC, 5 seeds): quarterly trajectory and head drift,
    against the linear and hinge kernels at c = 1 and the real network -> v2m_bc_traj; flow elasticity eta of every
    full-horizon closed loop (K_BC, phase runs) and of the real network -> v2m_eta."""
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t"]).set_index("choice_id").t
    tr, eta = [], []
    files = sorted(glob.glob(str(OUTD / "K_BC_[0-9].parquet")))
    for f in files:
        sd = int(os.path.basename(f)[:-8].rsplit("_", 1)[1])
        r = pd.read_parquet(f)
        t = ch.loc[r.choice_id].to_numpy()
        tr += [dict(kernel="BC", c=1.0, seed=sd, **x) for x in traj_stats(r.sim_parent.to_numpy(), t)]
        e, se, n = flow_elasticity(r.sim_parent.to_numpy(), t)
        eta.append(dict(kernel="BC", c=1.0, seed=sd, eta=e, se=se, n=n))
    r = pd.read_parquet(files[0])
    t = ch.loc[r.choice_id].to_numpy()
    tr += [dict(kernel="REAL", c=np.nan, seed=0, **x) for x in traj_stats(r.real_parent.to_numpy(), t)]
    e, se, n = flow_elasticity(r.real_parent.to_numpy(), t)
    eta.append(dict(kernel="REAL", c=np.nan, seed=0, eta=e, se=se, n=n))
    for f in sorted(glob.glob(str(OUTD / "mech" / "PH_*__full__*.parquet"))):
        net, _, sd = os.path.basename(f)[:-8].split("__")
        _, k, cs = net.split("_")
        r = pd.read_parquet(f)
        t = ch.loc[r.choice_id].to_numpy()
        e, se, n = flow_elasticity(r.sim_parent.to_numpy(), t)
        eta.append(dict(kernel=k, c=float(cs), seed=int(sd), eta=e, se=se, n=n))
        print(net, sd, round(e, 3), flush=True)
    write(pd.DataFrame(tr), "v2m_bc_traj", "Closed loop of the joint Box-Cox kernel: quarterly trajectory and head "
          "drift (5 seeds) and the real network", "Columns as in v2m_phase_traj.")
    E = pd.DataFrame(eta)
    write(E, "v2m_eta", "Effective flow elasticity of the head, 2024Q1 to the end of the data",
          "eta = Poisson coefficient of a model's first adoptions within a quarter on log(first adoptions before the "
          "quarter), quarter FE, models with at least 5 earlier first adoptions; HC1 SE. Closed loops: K_BC (5 seeds) "
          "and the phase runs (kernel x scale c, 3 seeds); REAL = observed first adoptions.")
    print(E.groupby(["kernel", "c"], dropna=False).eta.agg(["mean", "std"]).round(3).to_string(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["p0", "p2", "p2b", "s5", "succ_full", "support", "sat", "xi", "shape", "top", "kernel_full", "mechnets", "h5_fits", "h5", "platform_closed", "novice", "phase", "bc_kernel", "bcgrow", "rpar", "rpar_nets", "rpar_full_nets", "bc_ext", "traj_kernels", "worlds", "fit_scale", "child_outcome", "popweight", "parent_outcomes", "replay_welfare", "mech_diag", "replay_welfare_b", "types_worlds", "pareto", "hub_mass"])
    ap.add_argument("--test", choices=["np", "bc", "rank", "conf", "type"])
    ap.add_argument("--fe", action="store_true", help="--part rpar: hub FE versions")
    ap.add_argument("--b2-full", action="store_true", help="--part replay_welfare_b: B2 and the type-anchored scenarios also at the full sample (after approval)")
    ap.add_argument("--fracs", type=float, nargs="*", default=[0.1, 0.25, 0.5])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.part == "p0":
        G = grown()
        part_networks(G)
        part_rerun(G)
        part_levels(G)
        part_corr()
    if a.part == "phase":
        part_phase()
    if a.part == "bc_kernel":
        part_bc_kernel()
    if a.part == "bcgrow":
        part_bcgrow()
    if a.part == "rpar":
        part_rpar(a.fracs, a.seeds, a.fe)
    if a.part == "rpar_nets":
        part_rpar_nets()
    if a.part == "rpar_full_nets":
        part_rpar_full_nets()
    if a.part == "replay_welfare_b":
        part_replay_welfare_b(a.fracs, a.seeds, a.b2_full)
    if a.part == "hub_mass":
        part_hub_mass()
    if a.part == "pareto":
        part_pareto()
    if a.part == "mech_diag":
        part_mech_diag()
    if a.part == "replay_welfare":
        part_replay_welfare(a.fracs, a.seeds)
    if a.part == "parent_outcomes":
        part_parent_outcomes()
    if a.part == "child_outcome":
        part_child_outcome(a.fracs, a.seeds)
    if a.part == "popweight":
        part_popweight()
    if a.part == "fit_scale":
        part_fit_scale()
    if a.part == "worlds":
        part_worlds()
    if a.part == "types_worlds":  # type-anchored worlds (v2_grow.py T_*) next to world 2 -> v2m_types_worlds
        part_worlds({"PF_BASE": "2: all features (pooled)", "T_NOV": "everyone as novices",
                     "T_EXP": "everyone as experienced individuals", "T_ORG": "everyone as organizations",
                     "TF_NOV": "everyone as novices (full-sample fit)",
                     "TF_EXP": "everyone as experienced individuals (full-sample fit)",
                     "TF_ORG": "everyone as organizations (full-sample fit)"},
                    "v2m_types_worlds")
    if a.part == "traj_kernels":
        part_traj_kernels()
    if a.part == "bc_ext":
        part_bc_kernel_ext(a.fracs, a.seeds)
    if a.part == "s5":
        part_s5()
    if a.part == "succ_full":
        part_succ_full()
    if a.part == "support":
        part_support()
    if a.part == "sat":
        part_sat(a.fracs, a.seeds)
    if a.part == "xi":
        part_xi(a.fracs, a.seeds)
    if a.part == "h5_fits":
        part_h5_fits()
    if a.part == "h5":
        part_s5("H5")
    if a.part == "platform_closed":
        part_platform_closed()
    if a.part == "novice":
        part_novice()
    if a.part == "mechnets":
        part_mechnets()
    if a.part == "kernel_full":
        part_kernel_full()
    if a.part == "top":
        part_top(a.fracs, a.seeds)
    if a.part == "shape":
        part_shape(a.test, a.fracs, a.seeds)
    if a.part == "p2":
        part_p2(a.fracs, a.seeds)
    if a.part == "p2b":
        part_p2(a.fracs, a.seeds, BRAKES2, "v2m_brake_fit2")
