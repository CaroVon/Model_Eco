"""Choice-based developer welfare in the replay (2026-12-05): logsum consumer surplus with a welfare-relevant utility
that may differ from the decision utility (Train 2015; Bernheim & Rangel 2009; informed-chooser anchors as in
Bronnenberg et al. 2015). Small-scale tiers first (author subsamples), no re-estimation.

At every real plan-A choice k, on its real PPS candidate set and real state, under decision weights (c, f = 1) on the
K_HINGE model (social signals x c, as v2_mech.replay_weights):
    V^d_j = x_j' w(c, 1) + fe_j,   p_j ∝ exp(V^d_j - log q_j)   (the PPS correction, as the other replays)
    V^e_j = x_j' w(c_e, f_e) + fe_j                              (welfare-relevant utility of an anchor)
    W_k   = ln sum_j exp(V^d_j - log q_j) + sum_j p_j (V^e_j - V^d_j)          (Train 2015, eq. for CS in utils)
          = E_p[V^e]  +  [ln sum exp(V^d - log q) - E_p[V^d]]
            (value of the chosen attributes)  (taste-shock / entropy term: grows when p spreads)
By the Gibbs variational principle W is maximised at V^d = V^e, i.e. at c = c_e when f_e = 1 (a check, not a result).
Anchors (c_e, f_e): pure information (0, 1); retention-implied b_pop / b_match of the author-FE retention logit (all
authors, individuals); the author-type placements of v2m_types_fit_full (TF_ORG, TF_EXP, TF_NOV, own f) and their c
at f = 1; network benefit = the standard logsum (1, 1).
Reported per (frac, seed, c, anchor): mean W, E_p[V^e] and the entropy term relative to c = 1 (world 2), in utils and
in units of the mean within-set SD of the pooled fit index (sd_fit); replay diversity (effective parents and top-10
share of the aggregate choice probability); by author type of the chooser -> v2w_logsum[_full], v2w_logsum_bytype.
usage: sbatch slurm/cpu_logsum.sbatch --fracs 0.1 0.25 0.5 --seeds 0 1
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_mech as VM  # noqa: E402
from hfpa import paths  # noqa: E402
from hfpa.v2data import load_rows, write  # noqa: E402

T = paths.TABLES / "v2"
C_GRID = [round(x, 2) for x in np.arange(0.0, 1.5001, 0.05)]
GN = ["novice individuals", "experienced individuals", "organizations"]


def logsum_welfare(vd, ve, lq, starts):
    """Per-choice W, E_p[V^e], entropy term and p, for candidate rows sorted by choice (starts = first row of each).
    vd, ve exclude the sampling correction; lq = log q (subtracted in the choice probability only)."""
    lens = np.diff(np.r_[starts, len(vd)])
    v = vd - lq
    mx = np.maximum.reduceat(v, starts)
    e = np.exp(v - np.repeat(mx, lens))
    s = np.add.reduceat(e, starts)
    p = e / np.repeat(s, lens)
    L = mx + np.log(s)
    Ed = np.add.reduceat(p * vd, starts)
    Ee = np.add.reduceat(p * ve, starts)
    return L - Ed + Ee, Ee, L - Ed, p


def anchors():
    """(name, c_e, f_e) from the saved tables: type placements (full-sample type fits) and the retention ratio."""
    TF = pd.read_csv(T / "v2m_types_fit_full.csv").set_index("scenario")
    RB = pd.read_csv(T / "v2s_retention_bytype.csv")
    RB = RB[RB.model == "conditional logit, author FE"].set_index(["stratum", "var"]).coef
    r_all = RB[("all", "I_pop")] / RB[("all", "I_match")]
    r_ind = RB[("individuals (light + mid)", "I_pop")] / RB[("individuals (light + mid)", "I_match")]
    A = [("pure information", 0.0, 1.0), ("retention-implied, individuals", r_ind, 1.0),
         ("retention-implied, all", r_all, 1.0)]
    for nm, tg in (("organizations", "TF_ORG"), ("experienced", "TF_EXP"), ("novices", "TF_NOV")):
        A.append((f"{nm} (c only)", TF.loc[tg, "c_ols"], 1.0))
        A.append((f"{nm} (c, f)", TF.loc[tg, "c_ols"], TF.loc[tg, "f_ols"]))
    A.append(("network benefit (standard logsum)", 1.0, 1.0))
    return [(n, float(c), float(f)) for n, c, f in A]


def run(fracs, seeds):
    from v2_explore import subsample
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
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(VM.AT_GROUPS)
    AN = anchors()
    print("anchors", AN, flush=True)
    w0 = VM.replay_weights(feats, coef, 0.0, 0.0)
    w_fit = VM.replay_weights(feats, coef, 0.0, 1.0) - w0
    out, bt = [], []
    for fr in fracs:
        for sd in (seeds if fr < 1 else [0]):
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            grp = ch.author.reindex(cid[starts]).map(AT).to_numpy()
            cand = R.cand_id.to_numpy()
            lq = R.log_q.to_numpy(np.float64)
            X = R[feats].to_numpy(np.float64)
            fe = fe_u[R.fe.to_numpy()]
            fi = X @ w_fit
            m_ = np.add.reduceat(fi, starts) / lens
            sd_fit = float(np.sqrt(np.add.reduceat((fi - np.repeat(m_, lens)) ** 2, starts) / lens).mean())
            VE = {nm: X @ VM.replay_weights(feats, coef, ce, fe_) + fe for nm, ce, fe_ in AN}
            for c in C_GRID:
                vd = X @ VM.replay_weights(feats, coef, c, 1.0) + fe
                agg = None
                for nm, ce, fe_ in AN:
                    W, Ee, Hh, p = logsum_welfare(vd, VE[nm], lq, starts)
                    if agg is None:
                        a = pd.Series(p).groupby(cand).sum().to_numpy()
                        a = a / a.sum()
                        agg = dict(eff_replay=float(np.exp(-(a[a > 0] * np.log(a[a > 0])).sum())),
                                   top10_replay=float(np.sort(a)[::-1][:10].sum()))
                    out.append(dict(frac=fr, seed=sd, c=c, anchor=nm, c_e=ce, f_e=fe_, choices=len(starts),
                                    sd_fit=sd_fit, W=float(W.mean()), E_Ve=float(Ee.mean()), entropy=float(Hh.mean()),
                                    **agg))
                    for g in GN:
                        gs = grp == g
                        bt.append(dict(frac=fr, seed=sd, c=c, anchor=nm, group=g, choices=int(gs.sum()),
                                       W=float(W[gs].mean()), E_Ve=float(Ee[gs].mean()),
                                       entropy=float(Hh[gs].mean())))
            print(fr, sd, "done; sd_fit", round(sd_fit, 4), flush=True)
            del R, X, VE
    D = pd.DataFrame(out)
    B = pd.DataFrame(bt)
    for df, keys in ((D, ["frac", "seed", "anchor"]), (B, ["frac", "seed", "anchor", "group"])):
        base = df[df.c == 1.0].set_index(keys)
        k = list(zip(*[df[x] for x in keys]))
        for col in ("W", "E_Ve", "entropy"):
            df[f"d_{col}"] = df[col].to_numpy() - base[col].reindex(k).to_numpy()
    D["d_W_sdfit"] = D.d_W / D.sd_fit
    sfx = "_full" if all(f >= 1 for f in fracs) else ""
    write(D, f"v2w_logsum{sfx}", "Choice-based developer welfare in the replay: logsum CS with a welfare-relevant "
          "utility (Train 2015), decision weight c (f = 1) x welfare anchor (c_e, f_e)",
          "W = ln sum exp(V^d - log q) + sum p (V^e - V^d), mean over choices; E_Ve = sum p V^e; entropy = W - E_Ve "
          "(taste-shock term). d_* = relative to c = 1 (world 2) on the same subsample and anchor; d_W_sdfit = d_W / "
          "mean within-set SD of the pooled fit index. eff_replay / top10_replay: aggregate choice probability.")
    write(B, f"v2w_logsum_bytype{sfx}", "Logsum welfare in the replay by author type of the chooser",
          "As v2w_logsum; pooled preferences, anchors as in v2w_logsum.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    run(a.fracs, a.seeds)
