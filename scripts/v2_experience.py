"""Welfare-relevant popularity weight c_e and taste weight rho from repeat decisions (2026-12-07).

Idea (Ackerberg 2003; Erdem & Keane 1996 for the experienced / inexperienced contrast). At a repeat decision an author
chooses among the parents it used before (old: H_k, included with certainty) and new PPS candidates. On a new
candidate the author has only the signals (popularity, card, benchmarks); on an old one it has used the model. The
part of the popularity weight that only carries attention or a passing bias disappears for old parents; the part that
reflects real value (network benefits, quality that popularity predicts) stays. Same author, same decision, same day.

    U_kj = k_S S_j + k_F F_j + k_R R_j + k_A A_j
           + old_j (delta + D_S S_j + D_F F_j + D_R R_j + D_A A_j + psi CF_j + controls) + e_kj - log q_kj

S, F, R, A = indices of the plan-A kernel model (feature weights fixed at the plan-A estimates): S social signals
(log degree, recent heat and their hinge terms, major org, co-use, redistributor), F fit (bench_z and the six demand-
match features; Q3: + hub FE; Q2: + the part of the hub FE explained by external quality, the rest O enters as its
own index), R visibility / availability (W_FIT_KEEP), A self-supply and family (same_author, author_family).
Popularity is net of the author's own children (selfdeg), so using a parent does not raise its own S.

CF_j = E[e1 | j chosen at the author's first adoption of j] = gamma - ln P1_j (control function; Dubin & McFadden
1984, Train 2009 ch. 13). Under the logit, the chosen alternative's shock is Gumbel(-ln P1, 1). P1 is the full-pool
probability under the plan-A kernel model, from the PPS set: ln P1 = V1_j - ln sum_D exp(V1_i - ln pi_i).

Main normalisation (common utility scale for old and new parents in one logit, as Ackerberg 2003):
    c_e = (k_S + D_S) / k_S       share of the popularity weight that survives experience
    rho = psi / k_F               weight of the first-choice taste shock relative to the fit weight on new parents
rho is the same rho as in W = E_p[V^e] + rho H(p): if the welfare-relevant taste is tau with E[tau | e] = rho e, the
expected tau of an earlier chosen parent is rho CF (CF in plan-A utility units, k_F = scale of the fit index).
The part of e1 that CF does not capture adds noise of SD 1.28 psi to old rows (attenuation; small when psi is small;
measured by --part sim). Diagnostic (2026-12-07 10% tier: ill-conditioned, the old-row fit weight k_F + D_F is ~0):
fit-normalised c_e_fit = [(k_S + D_S)/(k_F + D_F)] / [k_S/k_F], rho_fit = psi/(k_F + D_F).
Also reported: the surviving share of every index, f_old = (k_F + D_F)/k_F, r_old, a_old.

--part build   plan-A CF (Q0: K_HINGE, Q2/Q3: K_HINGE_FE) and the repeat-decision rows -> v2_exp/{cf,rows,choices}.parquet
--part sim     recovery check: choices simulated on the real repeat-decision sets at known (c_e, rho), re-estimated
               with and without CF -> v2x_sim[_<fracs>]
--part est     estimates by quality tier x author type x specification -> v2x_est[_<fracs>]
usage: sbatch slurm/cpu_logsum.sbatch ... (build: CPU) ; sbatch slurm/gpu.sbatch scripts/v2_experience.py --part sim
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hfpa import paths  # noqa: E402
from hfpa.v2data import cdir, load_rows, write  # noqa: E402

SPEC = "v2_pps"
CDIR = cdir(SPEC)
OUTX = CDIR / "v2_exp"
EULER = 0.5772156649015329
DAY = 86400
T0 = time.time()
GN = ["novice individuals", "experienced individuals", "organizations"]
GROUPS_EST = ["all"] + GN
TIERS = ["Q0", "Q2", "Q3"]
SIM_CE = [0.0, 0.5, 1.0]
SIM_RHO = [0.0, 0.5, 1.0]


def log(s):
    print(f"[{time.time() - T0:7.0f}s] {s}", flush=True)


# ---------------------------------------------------------------- index definitions
def parts(feats):
    """Partition of the kernel features into S (social), F (fit), R (visibility / availability), A (self / family)."""
    import v2_mech as VM
    from v2_grow import W_FIT_KEEP
    from hfpa.features.groups import GROUPS5
    social = (set(GROUPS5["pop"]) - set(W_FIT_KEEP)) | set(VM.HINGE)
    fit = set(GROUPS5["qual"]) | set(GROUPS5["match"])
    selff = {"same_author", "author_family"}
    rest = set(W_FIT_KEEP)
    P = {"S": [f for f in feats if f in social], "F": [f for f in feats if f in fit],
         "R": [f for f in feats if f in rest], "A": [f for f in feats if f in selff]}
    assert sorted(sum(P.values(), [])) == sorted(feats), set(feats) - set(sum(P.values(), []))
    return P


def index_weights(feats, coef):
    """{index: weight vector over feats} with the kernel coefficients on the index's members, 0 elsewhere."""
    P = parts(feats)
    c = np.asarray(coef, np.float64)[: len(feats)]
    return {k: np.array([c[i] if f in m else 0.0 for i, f in enumerate(feats)]) for k, m in P.items()}


def kernels():
    K = pickle.load(open(CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))
    assert K["K_HINGE"]["feats"] == K["K_HINGE_FE"]["feats"]
    qx = np.load(CDIR / "v2_mech" / "q_ext_hinge.npy")
    assert len(qx) == 501 and qx[0] == 0
    return K["K_HINGE"], K["K_HINGE_FE"], qx


def add_hinge(rows):
    import v2_mech as VM
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, h in enumerate(VM.HINGE):
        rows[h] = H[:, i].astype(np.float32)


def seg(cid):
    starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
    return starts, np.diff(np.r_[starts, len(cid)])


def logsumexp_seg(u, starts, lens):
    mx = np.maximum.reduceat(u, starts)
    return mx + np.log(np.add.reduceat(np.exp(u - np.repeat(mx, lens)), starts))


# ---------------------------------------------------------------- build
def first_choice_cf(KH, KF):
    """CF at the first adoption of every (author, parent) pair (plan-A choices), Q0 (K_HINGE) and Q3 (K_HINGE_FE)."""
    import v2_mech as VM
    feats = KH["feats"]
    base = [f for f in feats if f not in VM.HINGE]
    rows, ch = load_rows(SPEC, "planA", cols=base)
    add_hinge(rows)
    log(f"plan-A rows {len(rows):,}, choices {rows.choice_id.nunique():,}")
    cid = rows.choice_id.to_numpy()
    starts, lens = seg(cid)
    chosen = rows.chosen.to_numpy() == 1
    assert np.array_equal(np.add.reduceat(chosen.astype(np.int64), starts), np.ones(len(starts), np.int64))
    ci = np.flatnonzero(chosen)
    lq = rows.log_q.to_numpy(np.float64)
    fe = rows.fe.to_numpy()
    out = pd.DataFrame({"choice_id": cid[starts]})
    X = rows[feats].to_numpy(np.float32)
    for tag, M in (("0", KH), ("3", KF)):
        v = np.zeros(len(rows))
        for i0 in range(0, len(rows), 5_000_000):  # chunks in float64
            sl = slice(i0, i0 + 5_000_000)
            v[sl] = X[sl].astype(np.float64) @ np.asarray(M["coef"], np.float64)[: len(feats)]
        if tag == "3":
            v += np.asarray(M["fe"], np.float64)[fe]
        iv = logsumexp_seg(v - lq, starts, lens)
        out[f"V1_{tag}"] = v[ci]
        out[f"IV1_{tag}"] = iv
        out[f"CF{tag}"] = EULER - (v[ci] - iv)
        out[f"lq1_{tag}"] = lq[ci]
    c = ch.reindex(out.choice_id)
    out["author"] = c.author.to_numpy()
    out["parent"] = c.parent.to_numpy().astype(np.int64)
    out["t1"] = c.t.to_numpy()
    assert np.array_equal(out.parent.to_numpy(), rows.cand_id.to_numpy()[ci].astype(np.int64))
    out = out.sort_values("t1", kind="stable").drop_duplicates(["author", "parent"], keep="first")
    del rows, X
    return out.reset_index(drop=True)


def old_controls(R, ch, old):
    """old_ldays = log(1 + days since the author's last use of j before t); old_newver = a newer family version (deg
    >= 20, same org) released since the last use (as v2_retention.nested_rows)."""
    import v2_retention as VR
    n, _ = VR.node_info()
    ci = ch.reindex(R.choice_id.to_numpy()[old])
    Q = pd.DataFrame({"row": np.flatnonzero(old), "author": ci.author.to_numpy(),
                      "parent": R.cand_id.to_numpy()[old].astype(np.int64), "t": ci.t.to_numpy().astype(np.float64)})
    allc = ch[["author", "parent", "t"]].rename(columns={"t": "tu"})
    allc = allc.assign(parent=allc.parent.astype(np.int64), tu=allc.tu.astype(np.float64)).sort_values("tu")
    Q = Q.sort_values("t")
    J = pd.merge_asof(Q, allc, left_on="t", right_on="tu", by=["author", "parent"], allow_exact_matches=False,
                      direction="backward")
    ok = J.tu.notna().to_numpy()
    r_days = np.where(ok, np.log1p((J.t - J.tu).fillna(0).to_numpy() / DAY), 0.0)
    org, fam, birth, deg = n.org.to_numpy(), n.fam.to_numpy(), n.birth.to_numpy(), n.deg.to_numpy()
    key = org + "|" + fam
    big = np.flatnonzero(deg >= 20)
    rel = pd.DataFrame({"k": key[big], "b": birth[big]}).sort_values(["k", "b"])
    groups = {k: g.b.to_numpy() for k, g in rel.groupby("k")}
    nv = np.zeros(len(J))
    par, tu, tt = J.parent.to_numpy(), J.tu.fillna(0).to_numpy(), J.t.to_numpy()
    for i in range(len(J)):
        p = par[i]
        bb = groups.get(key[p])
        if bb is not None and fam[p]:
            nv[i] = ((bb > max(tu[i], birth[p])) & (bb < tt[i])).any()
    out = {}
    for name, v in (("old_ldays", r_days), ("old_newver", nv)):
        col = np.zeros(len(R), np.float32)
        col[J.row.to_numpy()] = v
        out[name] = col
    log(f"old rows with an earlier use found: {ok.mean():.4f}")
    return out


def part_build():
    import v2_mech as VM
    OUTX.mkdir(parents=True, exist_ok=True)
    KH, KF, qx = kernels()
    feats = KH["feats"]
    cf = first_choice_cf(KH, KF)
    cf.to_parquet(OUTX / "cf.parquet")
    log(f"CF pairs {len(cf):,}; CF0 mean {cf.CF0.mean():.3f} sd {cf.CF0.std():.3f}; CF3 mean {cf.CF3.mean():.3f}")
    base = [f for f in feats if f not in VM.HINGE]
    R, ch = load_rows(SPEC, "decisions", cols=base + ["is_last"], selfdeg=True)
    keep = R.groupby("choice_id").author_reuse.transform("max").to_numpy() == 1
    R = R[keep].reset_index(drop=True)
    add_hinge(R)
    old = R.author_reuse.to_numpy() == 1
    log(f"repeat-decision rows {len(R):,}, decisions {R.choice_id.nunique():,}, old rows {old.sum():,}; "
        f"old rows with log_q != 0: {(R.log_q.to_numpy()[old] != 0).sum():,}")
    R.loc[old, "log_q"] = 0.0
    out = pd.DataFrame({"choice_id": R.choice_id.to_numpy(), "cand_id": R.cand_id.to_numpy(),
                        "chosen": R.chosen.to_numpy().astype(np.int8), "log_q": R.log_q.to_numpy(np.float32),
                        "old": old.astype(np.int8), "fe": R.fe.to_numpy()})
    X = R[feats].to_numpy(np.float64)
    fe = R.fe.to_numpy()
    for tag, M in (("0", KH), ("3", KF)):
        W = index_weights(feats, M["coef"])
        for k, w in W.items():
            out[f"{k}{tag}"] = (X @ w).astype(np.float32)
    phi = np.asarray(KF["fe"], np.float64)
    out["PHI3"] = phi[fe].astype(np.float32)
    out["QX"] = qx[fe].astype(np.float32)
    for f in ("is_last", "bench_na", "txt_na", "log_age", "major_org", "log_deg", "lrec30"):
        out[f] = R[f].to_numpy(np.float32)
    del X
    # CF of the old rows: first adoption of (author, parent)
    a = ch.author.reindex(R.choice_id.to_numpy()).to_numpy()
    out["author"] = a
    key = pd.MultiIndex.from_arrays([a[old], R.cand_id.to_numpy()[old].astype(np.int64)])
    cfi = cf.set_index(["author", "parent"])
    J = cfi.reindex(key)
    for c in ("CF0", "CF3", "V1_0", "IV1_0", "V1_3", "IV1_3"):
        col = np.zeros(len(R), np.float32)
        col[old] = J[c].to_numpy(np.float64)
        out[c] = col
    miss = np.zeros(len(R), np.int8)
    miss[old] = J.CF0.isna().to_numpy()
    out["cf_miss"] = miss
    for c in ("CF0", "CF3", "V1_0", "IV1_0", "V1_3", "IV1_3"):
        out[c] = out[c].fillna(0.0)
    t1 = np.zeros(len(R))
    t1[old] = J.t1.to_numpy()
    tt = ch.t.reindex(R.choice_id.to_numpy()).to_numpy()
    out["t1_lag"] = np.where(old, np.log1p(np.maximum(tt - np.nan_to_num(t1), 0) / DAY), 0).astype(np.float32)
    log(f"old rows without a plan-A first adoption: {miss[old].mean():.4f}")
    out = out.assign(**old_controls(R, ch, old))
    pid = np.full(len(R), -1, np.int64)
    pid[old] = pd.factorize(key)[0]
    out["pair"] = pid
    out.to_parquet(OUTX / "rows.parquet")
    # choice table
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(VM.AT_GROUPS)
    g = out.groupby("choice_id")
    C = pd.DataFrame({"n_rows": g.size(), "n_old": g.old.sum(),
                      "chosen_old": out[out.chosen == 1].set_index("choice_id").old})
    C = C.join(ch[["author", "t", "holdout"]], how="left")
    C["group"] = C.author.map(AT).fillna("unknown").to_numpy()
    C.reset_index().rename(columns={"index": "choice_id"}).to_parquet(OUTX / "choices.parquet")
    desc = [dict(quantity="repeat decisions (H nonempty)", value=len(C)),
            dict(quantity="  of which train", value=int((~C.holdout).sum())),
            dict(quantity="  share choosing an old parent", value=C.chosen_old.mean()),
            dict(quantity="rows", value=len(out)), dict(quantity="old rows", value=int(old.sum())),
            dict(quantity="old rows with plan-A first adoption (CF)", value=1 - miss[old].mean()),
            dict(quantity="CF0 mean (old rows with CF)", value=float(J.CF0.mean())),
            dict(quantity="CF0 sd", value=float(J.CF0.std())),
            dict(quantity="CF3 mean", value=float(J.CF3.mean())), dict(quantity="CF3 sd", value=float(J.CF3.std()))]
    for gname, gc in C.groupby("group"):
        desc.append(dict(quantity=f"decisions: {gname}", value=len(gc)))
        desc.append(dict(quantity=f"  share old chosen: {gname}", value=gc.chosen_old.mean()))
        desc.append(dict(quantity=f"  median H size: {gname}", value=gc.n_old.median()))
    write(pd.DataFrame(desc), "v2x_build", "Repeat decisions: sample and control function (CF) coverage",
          "CF = gamma - ln P1 at the author's first adoption of the parent (plan-A choice), Q0 = K_HINGE, Q3 = "
          "K_HINGE_FE. P1 = full-pool probability (PPS set, ln P1 = V1 - ln sum exp(V1 - ln pi)).")


# ---------------------------------------------------------------- estimation helpers
def design_cols(tier, spec):
    """Feature columns of the repeat-decision model for a quality tier and a specification."""
    ix = ["S", "F", "R", "A"] + (["O"] if tier == "Q2" else [])
    cols = [f"{tier}_{k}" for k in ix] + ["old"] + [f"{tier}_o{k}" for k in ix]
    if spec in ("main", "minctrl", "cflag"):
        cols += [f"{tier}_oCF"]
    if spec == "cflag":
        cols += [f"{tier}_oCFlag", "o_lag"]
    if spec == "splitcf":
        cols += [f"{tier}_omV1", f"{tier}_oIV1"]
    cols += ["o_cfmiss", "o_newver"]
    if spec in ("main", "nocf", "splitcf", "cflag"):
        cols += ["o_ldays", "o_last"]
    return cols


def build_design(R):
    """Columns for every tier / specification (float32) from the stored rows."""
    old = R.old.to_numpy().astype(np.float32)
    has = (R.cf_miss.to_numpy() == 0) & (old == 1)
    lag = R.t1_lag.to_numpy(np.float32) * old  # log(1 + days since the author's first adoption of the parent)
    if has.any():  # no first adoption -> no lag: the median (the o_cfmiss dummy absorbs the level)
        lag = np.where((R.cf_miss.to_numpy() == 1) & (old == 1), np.median(lag[has]), lag).astype(np.float32)
    D = {"old": old, "o_cfmiss": R.cf_miss.to_numpy(np.float32), "o_newver": R.old_newver.to_numpy(np.float32),
         "o_ldays": R.old_ldays.to_numpy(np.float32), "o_last": (R.is_last.to_numpy() * old).astype(np.float32),
         "o_lag": lag}
    for tier in TIERS + ["Q3p", "Q2p"]:
        t = "0" if tier == "Q0" else "3"
        S, R_, A = R[f"S{t}"].to_numpy(np.float32), R[f"R{t}"].to_numpy(np.float32), R[f"A{t}"].to_numpy(np.float32)
        F = R[f"F{t}"].to_numpy(np.float32)
        if tier == "Q3":
            F = F + R.PHI3.to_numpy(np.float32)
        if tier == "Q3p":  # 2026-12-09 lower FE bound: the hub FE counted as popularity (in S), not quality
            S = S + R.PHI3.to_numpy(np.float32)
        if tier == "Q2p":  # 2026-12-10: externally explained FE = quality (in F), unexplained FE = popularity (in S)
            F = F + R.QX.to_numpy(np.float32)
            S = S + R.PHI3.to_numpy(np.float32) - R.QX.to_numpy(np.float32)
        ix = {"S": S, "F": F, "R": R_, "A": A}
        if tier == "Q2":
            ix["F"] = F + R.QX.to_numpy(np.float32)
            ix["O"] = R.PHI3.to_numpy(np.float32) - R.QX.to_numpy(np.float32)
        for k, v in ix.items():
            D[f"{tier}_{k}"] = v
            D[f"{tier}_o{k}"] = v * old
        cf, v1, iv1 = (R[f"CF{t}"].to_numpy(np.float64), R[f"V1_{t}"].to_numpy(np.float64),
                       R[f"IV1_{t}"].to_numpy(np.float64))
        for nm, x in (("oCF", cf), ("omV1", -v1), ("oIV1", iv1)):
            fill = x[has].mean()  # rows without a plan-A first adoption: the mean, plus the o_cfmiss dummy
            D[f"{tier}_{nm}"] = np.where(has, x, np.where(old == 1, fill, 0.0)).astype(np.float32)
        D[f"{tier}_oCFlag"] = D[f"{tier}_oCF"] * lag
    return pd.DataFrame(D)


def load_all(train=True):
    C = pd.read_parquet(OUTX / "choices.parquet").set_index("choice_id")
    if train:
        C = C[~C.holdout]
    R = pd.read_parquet(OUTX / "rows.parquet")
    R = R[R.choice_id.isin(C.index)].reset_index(drop=True)
    return R, C


def subsample(RA, CA, frac, seed):
    """Author subsample (v2_explore.author_subset: the same authors as the other small-scale tiers)."""
    from v2_explore import author_subset
    A = author_subset(CA, frac, seed)
    if A is None:
        return RA, CA
    C = CA[CA.author.isin(A)]
    return RA[RA.choice_id.isin(C.index)].reset_index(drop=True), C


def to_data(R, cols):
    from hfpa.models.clogit import to_buckets
    Dd = build_design(R)
    Dd["choice_id"], Dd["chosen"], Dd["log_q"] = R.choice_id.to_numpy(), R.chosen.to_numpy(), R.log_q.to_numpy()
    Dd["nest"], Dd["pair"] = R.old.to_numpy().astype(np.int64), R.pair.to_numpy()
    return to_buckets(Dd, cols, extra_int={"nest": "nest", "pair": "pair"})


def delta(fn, coef, cov, h=1e-5):
    """Value and delta-method covariance of fn(coef) (vector valued), central differences."""
    coef = np.asarray(coef, np.float64)
    v = np.atleast_1d(fn(coef))
    G = np.zeros((len(v), len(coef)))
    for i in range(len(coef)):
        e = np.zeros(len(coef))
        e[i] = h * max(1.0, abs(coef[i]))
        G[:, i] = (np.atleast_1d(fn(coef + e)) - np.atleast_1d(fn(coef - e))) / (2 * e[i])
    return v, G @ cov @ G.T


def targets(cols, tier):
    """fn(coef) -> [c_e, rho, c_e_fit, rho_fit, f_old, r_old, a_old, rho_v1, rho_iv] (see module docstring)."""
    i = {c: k for k, c in enumerate(cols)}
    k = {x: i[f"{tier}_{x}"] for x in ("S", "F", "R", "A")}
    d = {x: i[f"{tier}_o{x}"] for x in ("S", "F", "R", "A")}
    pc, pv, pi_ = i.get(f"{tier}_oCF"), i.get(f"{tier}_omV1"), i.get(f"{tier}_oIV1")
    pl = i.get(f"{tier}_oCFlag")

    def fn(b):
        tot = {x: b[k[x]] + b[d[x]] for x in k}
        ce = tot["S"] / b[k["S"]]
        rho = b[pc] / b[k["F"]] if pc is not None else np.nan
        ce_fit = (tot["S"] / tot["F"]) / (b[k["S"]] / b[k["F"]])
        rho_fit = b[pc] / tot["F"] if pc is not None else np.nan
        rv = b[pv] / b[k["F"]] if pv is not None else np.nan  # splitcf: -V1 part and inclusive-value part of CF
        ri = b[pi_] / b[k["F"]] if pi_ is not None else np.nan
        # cflag: rho at d days since the first adoption, (psi0 + psi1 ln(1 + d)) / k_F
        rl = [(b[pc] + b[pl] * np.log1p(dd)) / b[k["F"]] if pl is not None else np.nan for dd in LAGS]
        return np.array([ce, rho, ce_fit, rho_fit, tot["F"] / b[k["F"]], tot["R"] / b[k["R"]], tot["A"] / b[k["A"]],
                         rv, ri] + rl)
    return fn


def fit_one(D, cols, cluster, w=None, init=None):
    from hfpa.models.clogit import CLogit
    Ds = D.subset_feats(cols)
    if w is not None:
        Ds.set_weights(w)
    m = CLogit(len(cols))
    if init is not None:
        m.init(init)
    r = m.fit(Ds, cluster=cluster, se=True)
    del Ds
    return r


LAGS = [7, 30, 180, 720]
NAMES = ["c_e", "rho", "c_e_fit", "rho_fit", "f_old", "r_old", "a_old", "rho_v1", "rho_iv"] + [f"rho_d{d}" for d in LAGS]


def summarise(r, cols, tier):
    fn = targets(cols, tier)
    val, cov = delta(fn, r["coef"], r["cov_cl"])
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    out = {}
    for j, nm in enumerate(NAMES):
        out[nm], out[f"{nm}_se"] = val[j], se[j]
    out.update(cov_ce_rho=cov[0, 1], ll=r["ll"], evals=r["func_evals"])
    for c, b, s_ in zip(cols, r["coef"], r["se_cl"]):
        out[f"b_{c}"], out[f"se_{c}"] = b, s_
    return out


# ---------------------------------------------------------------- simulation recovery
def part_sim(fracs, seeds):
    import torch
    from hfpa.models.clogit import Buckets
    tier, spec = "Q0", "main"
    cols = design_cols(tier, spec)
    i = {c: k for k, c in enumerate(cols)}
    out = []
    RA, CA = load_all()
    for fr in fracs:
        for sd in seeds:
            R, C = subsample(RA, CA, fr, sd)
            D = to_data(R, cols)
            author = C.author.reindex(D.choice_ids).to_numpy()
            real = fit_one(D, cols, author)
            s_real = summarise(real, cols, tier)
            log(f"[{fr} {sd}] real fit: c_e {s_real['c_e']:.3f} ({s_real['c_e_se']:.3f}), rho {s_real['rho']:.3f} "
                f"({s_real['rho_se']:.3f}); decisions {D.n:,}")
            b0 = np.asarray(real["coef"], np.float64)
            npair = int(R.pair.max()) + 1
            # mean old-row utility of the real fit (excluding delta): the simulated delta keeps it
            Dd = build_design(R)
            oldm = R.old.to_numpy() == 1
            Xo = Dd.loc[oldm, cols].to_numpy(np.float64)
            for ce in SIM_CE:
                for rho in SIM_RHO:
                    b = b0.copy()
                    phiF = b0[i[f"{tier}_F"]]  # psi = rho k_F (common scale); old-row F, R, A totals as in the real fit
                    b[i[f"{tier}_oS"]] = ce * b0[i[f"{tier}_S"]] - b0[i[f"{tier}_S"]]
                    b[i[f"{tier}_oCF"]] = rho * phiF
                    m_real = (Xo @ b0 - Xo[:, i["old"]] * b0[i["old"]]).mean()
                    m_new = (Xo @ b - Xo[:, i["old"]] * b[i["old"]]).mean()
                    b[i["old"]] = b0[i["old"]] + m_real - m_new  # the extra shock rho phiF (G - gamma) has mean 0
                    g = torch.Generator(device=D.device).manual_seed(10_000 * sd + 100 * int(10 * ce) + int(10 * rho))
                    Gp = -torch.log(-torch.log(torch.rand(npair, generator=g, device=D.device,
                                                          dtype=torch.float64).clamp(1e-300, 1 - 1e-16)))
                    bt = torch.as_tensor(b, device=D.device)
                    nb, n_old_ch = [], 0
                    for bb in D.batches:
                        u = bb["X"].double() @ bt - bb["lq"]
                        pr = bb["pair"]
                        extra = torch.where(pr >= 0, rho * phiF * (Gp[pr.clamp(min=0)] - EULER),
                                            torch.zeros_like(u))
                        eps = -torch.log(-torch.log(torch.rand(u.shape, generator=g, device=D.device,
                                                               dtype=torch.float64).clamp(1e-300, 1 - 1e-16)))
                        u = (u + extra + eps).masked_fill(~bb["mask"], -torch.inf)
                        chs = u.argmax(1)
                        n_old_ch += int((bb["nest"].gather(1, chs[:, None]) == 1).sum())
                        nb.append({**bb, "chosen": chs})
                    Ds = Buckets(nb, D.names, D.choice_ids, D.device)
                    rec = dict(frac=fr, seed=sd, true_c_e=ce, true_rho=rho, decisions=D.n,
                               sim_share_old=n_old_ch / D.n, real_share_old=float(C.chosen_old.mean()))
                    for sp, cc in (("main", cols), ("nocf", design_cols(tier, "nocf"))):
                        r = fit_one(Ds, cc, author)
                        s = summarise(r, cc, tier)
                        rec.update({f"{sp}_c_e": s["c_e"], f"{sp}_c_e_se": s["c_e_se"], f"{sp}_rho": s["rho"],
                                    f"{sp}_rho_se": s["rho_se"]})
                    log(f"  sim ce {ce} rho {rho}: main c_e {rec['main_c_e']:.3f} ({rec['main_c_e_se']:.3f}) rho "
                        f"{rec['main_rho']:.3f} ({rec['main_rho_se']:.3f}); nocf c_e {rec['nocf_c_e']:.3f}; old share "
                        f"{rec['sim_share_old']:.3f}")
                    out.append(rec)
                    del Ds, nb
            del D
            torch.cuda.empty_cache()
    T = pd.DataFrame(out)
    for sp in ("main", "nocf"):
        T[f"{sp}_bias_c_e"] = T[f"{sp}_c_e"] - T.true_c_e
    T["main_bias_rho"] = T.main_rho - T.true_rho
    T["main_cover_c_e"] = (T.main_bias_c_e.abs() <= 1.96 * T.main_c_e_se)
    T["main_cover_rho"] = (T.main_bias_rho.abs() <= 1.96 * T.main_rho_se)
    tag = "_".join(str(f) for f in fracs)
    write(T, f"v2x_sim_{tag}", "Simulation recovery: c_e and rho from simulated repeat decisions (Q0, all authors)",
          "Choices simulated on the real repeat-decision sets (author subsample) with the real-fit nuisance coefficients "
          "(new-row weights, old-row fit / rest / self weights, controls), the true (c_e, rho) of the row in the common-"
          "scale normalisation (old-row S weight = c_e k_S, psi = rho k_F), a persistent first-choice shock e1 ~ "
          "Gumbel(-ln P1) per (author, parent) and a fresh Gumbel shock; old-nest constant shifted so the mean old-row "
          "utility equals the real fit's. Re-estimated with CF (main) and without CF (nocf). SE clustered by author; "
          "cover = |bias| <= 1.96 SE.")


# ---------------------------------------------------------------- estimation tiers
def part_est(fracs, seeds, specs=("main", "nocf", "minctrl")):
    import torch
    allcols = list(dict.fromkeys(c for t in TIERS for s in list(specs) + ["splitcf", "cflag"] for c in design_cols(t, s)))
    out = []
    RA, CA = load_all()
    for fr in fracs:
        for sd in seeds:
            R, C = subsample(RA, CA, fr, sd)
            D = to_data(R, allcols)
            author = C.author.reindex(D.choice_ids).to_numpy()
            grp = C.group.reindex(D.choice_ids).to_numpy()
            chold = C.chosen_old.reindex(D.choice_ids).to_numpy()
            log(f"[{fr} {sd}] decisions {D.n:,}, rows {D.rows_total():,}")
            for tier in TIERS:
                for gname in GROUPS_EST:
                    w = None if gname == "all" else (grp == gname).astype(np.float64)
                    if w is not None and w.sum() < 200:
                        continue
                    sel = np.ones(D.n, bool) if w is None else w > 0
                    sp_list = list(specs) + ["cflag"] + (["splitcf"] if gname == "all" else [])
                    for spec in sp_list:
                        cols = design_cols(tier, spec)
                        r = fit_one(D, cols, author, w=w)
                        s = summarise(r, cols, tier)
                        rec = dict(frac=fr, seed=sd, tier=tier, group=gname, spec=spec, decisions=int(sel.sum()),
                                   authors=int(pd.Series(author[sel]).nunique()), share_old=float(chold[sel].mean()),
                                   **s)
                        out.append(rec)
                        log(f"  {tier} {gname[:12]:12s} {spec:8s} c_e {s['c_e']:.3f} ({s['c_e_se']:.3f}) rho "
                            f"{s['rho']:.3f} ({s['rho_se']:.3f}) f_old {s['f_old']:.3f} evals {s['evals']}")
            del D
            torch.cuda.empty_cache()
    T = pd.DataFrame(out)
    tag = "_".join(str(f) for f in fracs)
    T.to_csv(paths.TABLES / "v2" / f"v2x_est_{tag}_full.csv", index=False)
    keep = (["frac", "seed", "tier", "group", "spec", "decisions", "authors", "share_old"]
            + [x for nm in NAMES for x in (nm, f"{nm}_se")] + ["cov_ce_rho"])
    write(T[keep], f"v2x_est_{tag}", "Repeat decisions: welfare-relevant popularity weight c_e and taste weight rho",
          "Main (common scale): c_e = (k_S + D_S)/k_S, rho = psi/k_F. Diagnostic: c_e_fit, rho_fit normalised by the "
          "old-row fit weight. f_old, r_old, a_old = surviving share of the fit, visibility, self-supply weight. "
          "Delta-method SE from the author-clustered covariance. specs: main = CF + recency/habit controls; nocf = "
          "without CF; minctrl = CF, no recency/habit controls; splitcf = CF split into -V1 and the first-choice "
          "inclusive value (rho_v1, rho_iv; both equal rho if the CF restriction holds); cflag = main + CF x log(1 + "
          "days since the first adoption) and that lag (rho_d<d> = rho at d days).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["build", "sim", "est"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    if a.part == "build":
        part_build()
    elif a.part == "sim":
        part_sim(a.fracs, a.seeds)
    else:
        part_est(a.fracs, a.seeds)
