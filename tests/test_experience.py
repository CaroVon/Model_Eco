"""Checks for scripts/v2_experience.py: the control function, its PPS version, and recovery of (c_e, rho) on synthetic
repeat decisions (persistent first-choice shock, selection of old parents on S and F)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v2_experience as VX  # noqa: E402

G = VX.EULER


def gumbel(rng, size):
    return -np.log(-np.log(rng.random(size)))


def test_cf_conditional_mean():
    """E[e_j | j chosen] = gamma - ln P_j under the logit."""
    rng = np.random.default_rng(0)
    V = rng.normal(0, 1, 12)
    P = np.exp(V) / np.exp(V).sum()
    e = gumbel(rng, (400_000, 12))
    j = (V + e).argmax(1)
    ec = e[np.arange(len(j)), j]
    for k in range(12):
        sel = j == k
        if sel.sum() > 5000:
            assert abs(ec[sel].mean() - (G - np.log(P[k]))) < 0.03, (k, ec[sel].mean(), G - np.log(P[k]))


def test_cf_pps():
    """ln P1 from a Poisson-sampled set, ln P1 = V_j - ln sum_D exp(V_i - ln pi_i) (chosen at its own pi), is close to
    the full-pool ln P_j on average."""
    rng = np.random.default_rng(1)
    N = 3000
    V = rng.normal(0, 1.5, N)
    pi = np.minimum(1.0, 0.02 * (1 + np.exp(V)))
    lP = V - np.log(np.exp(V).sum())
    err = []
    for _ in range(3000):
        j = int((V + gumbel(rng, N)).argmax())
        take = rng.random(N) < pi
        take[j] = True
        lp1 = V[j] - np.log(np.sum(np.exp(V[take] - np.log(pi[take]))))
        err.append(lp1 - lP[j])
    assert abs(np.mean(err)) < 0.05, np.mean(err)


def synthetic(ce, rho, n_auth=3000, n_dec=2, n_old=4, n_new=60, seed=0):
    """Repeat decisions in the format of v2_exp/rows.parquet (Q0 columns; Q2 / Q3 columns copied)."""
    rng = np.random.default_rng(seed)
    kS, kF, kR, kA, dl = 0.9, 0.9, 0.5, 1.0, 1.0
    phiF = 0.05  # old-row fit weight near 0, as in the data (common-scale truth: old S = c_e kS, psi = rho kF)
    b = {"S": kS, "F": kF, "R": kR, "A": kA, "old": dl, "oS": ce * kS - kS, "oF": phiF - kF,
         "oR": 0.1, "oA": 0.0, "oCF": rho * kF, "o_newver": -0.3, "o_ldays": -0.2, "o_last": 0.5, "o_cfmiss": 0.0}
    rows = []
    cid = 0
    for a in range(n_auth):
        So, Fo = rng.normal(0, 1, n_old), rng.normal(0, 1, n_old)
        lP1 = -3 + 0.8 * So + 0.5 * Fo + rng.normal(0, 0.5, n_old)  # popular / well-fitting parents: higher P1
        e1 = -lP1 + gumbel(rng, n_old)  # persistent first-choice shock, Gumbel(-ln P1)
        miss = rng.random(n_old) < 0.05
        for _ in range(n_dec):
            n = n_old + n_new
            old = np.r_[np.ones(n_old), np.zeros(n_new)]
            S = np.r_[So + rng.normal(0, 0.2, n_old), rng.normal(0, 1, n_new)]
            F = np.r_[Fo + rng.normal(0, 0.2, n_old), rng.normal(0, 1, n_new)]
            R = rng.normal(0, 1, n)
            A = (rng.random(n) < 0.05).astype(float)
            lq = np.r_[np.zeros(n_old), np.log(rng.uniform(0.1, 1, n_new))]
            nv = (rng.random(n) < 0.1) * old
            ld = rng.uniform(0, 4, n) * old
            last = np.r_[np.eye(n_old)[rng.integers(n_old)], np.zeros(n_new)]
            cf = np.r_[G - lP1, np.zeros(n_new)]
            u = (b["S"] * S + b["F"] * F + b["R"] * R + b["A"] * A
                 + old * (b["old"] + b["oS"] * S + b["oF"] * F + b["oR"] * R + b["oA"] * A + b["oCF"] * np.r_[e1, np.zeros(n_new)]
                          + b["o_newver"] * nv + b["o_ldays"] * ld + b["o_last"] * last) - lq + gumbel(rng, n))
            ch = np.zeros(n, np.int8)
            ch[u.argmax()] = 1
            pair = np.r_[a * n_old + np.arange(n_old), -np.ones(n_new, int)]
            rows.append(pd.DataFrame({"choice_id": cid, "chosen": ch, "log_q": lq, "old": old.astype(np.int8),
                                      "S0": S, "F0": F, "R0": R, "A0": A, "CF0": np.where(np.r_[miss, np.zeros(n_new, bool)], 0, cf),
                                      "V1_0": 0.0, "IV1_0": 0.0, "cf_miss": np.r_[miss, np.zeros(n_new, bool)].astype(np.int8),
                                      "old_newver": nv, "old_ldays": ld, "is_last": last, "pair": pair, "author": a,
                                      "t1_lag": ld * old}))  # days since the first adoption (cflag spec only)
            cid += 1
    R = pd.concat(rows, ignore_index=True)
    for c in ("S", "F", "R", "A"):
        R[f"{c}3"] = R[f"{c}0"]
    R["PHI3"], R["QX"] = 0.0, 0.0
    for c in ("CF", "V1_", "IV1_"):
        R[f"{c}3"] = R[f"{c}0"]
    return R


def fit(R, spec):
    cols = VX.design_cols("Q0", spec)
    D = VX.to_data(R, cols)
    author = R.groupby("choice_id").author.first().reindex(D.choice_ids).to_numpy()
    r = VX.fit_one(D, cols, author)
    return VX.summarise(r, cols, "Q0")


def test_recovery():
    for ce, rho in ((0.4, 0.1), (0.4, 0.6), (1.0, 0.0)):
        R = synthetic(ce, rho)
        s = fit(R, "main")
        assert abs(s["c_e"] - ce) < 3 * s["c_e_se"] + 0.02, (ce, s["c_e"], s["c_e_se"])
        assert abs(s["rho"] - rho) < 3 * s["rho_se"] + 0.02, (rho, s["rho"], s["rho_se"])


def test_nocf_biased():
    """Without CF, old parents chosen despite low popularity carry a high persistent shock: c_e is biased."""
    R = synthetic(0.4, 0.8, seed=3)
    s, s0 = fit(R, "main"), fit(R, "nocf")
    assert abs(s["c_e"] - 0.4) < 3 * s["c_e_se"] + 0.02
    assert abs(s0["c_e"] - 0.4) > 3 * s0["c_e_se"], (s0["c_e"], s0["c_e_se"])


def test_delta():
    rng = np.random.default_rng(2)
    b = np.array([1.0, 0.9, 0.3, 0.2])  # kS, kF, dS, dF
    cov = np.diag([0.01, 0.01, 0.02, 0.02])
    fn = lambda x: np.array([((x[0] + x[2]) / (x[1] + x[3])) / (x[0] / x[1])])
    v, V = VX.delta(fn, b, cov)
    draws = np.array([fn(rng.multivariate_normal(b, cov))[0] for _ in range(20000)])
    assert abs(np.sqrt(V[0, 0]) - draws.std()) / draws.std() < 0.1
