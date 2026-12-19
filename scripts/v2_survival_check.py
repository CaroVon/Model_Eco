"""Are the surviving shares of the fit, visibility and self/family indices in repeat decisions mechanical? (2026-12-18)

The welfare measure discounts only popularity (c_e); the same repeat-decision logit also gives f_old, r_old, a_old
(v2x_est_*_full). Before reading those as "experienced value", check what variation identifies them. In the
conditional logit, D_X (the old x X coefficient) is identified from (i) differences in X among the old candidates of
one decision (needs >= 2 old candidates and X varying among them) and (ii) across decisions, from how the level of X
on the old candidates shifts the old-vs-new choice (with the old dummy absorbing the mean level). If X is constant on
old candidates by construction, only (ii) remains, which is confounded with anything that makes an author return.

Per index (Q0: S0, F0, R0, A0; train repeat decisions):
  mean on old / new rows; within-decision SD among old rows (decisions with >= 2 old) and among new rows; share of
  those decisions in which the index is constant on the old rows; share of the old-row variance that is within
  decisions (in decisions with >= 2 old).
Mechanical features:
  threshold: share of old rows with log_deg == 0 (no adoption by others; popularity is net of the author's own
  children); self / family: the A0 values on old rows decoded into (same_author, author_family) with the K_HINGE weights.
-> v2x_survival_check
usage: python scripts/v2_survival_check.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hfpa import paths  # noqa: E402
from hfpa.v2data import cdir, write  # noqa: E402

OUTX = cdir("v2_pps") / "v2_exp"


def main():
    C = pd.read_parquet(OUTX / "choices.parquet", columns=["choice_id", "holdout", "n_old", "group"])
    train = set(C.loc[~C.holdout, "choice_id"])
    R = pd.read_parquet(OUTX / "rows.parquet", columns=["choice_id", "old", "chosen", "S0", "F0", "R0", "A0", "log_deg"])
    R = R[R.choice_id.isin(train)].reset_index(drop=True)
    old = R.old.to_numpy() == 1
    nold = R[old].groupby("choice_id").size()
    multi = set(nold[nold >= 2].index)
    rows = [dict(item="train repeat decisions", value=R.choice_id.nunique()),
            dict(item="old rows", value=int(old.sum())),
            dict(item="share of decisions with >= 2 old candidates", value=len(multi) / R.choice_id.nunique()),
            dict(item="share of decisions choosing an old candidate", value=R[R.chosen == 1].old.mean())]
    O = R[old]
    Om = O[O.choice_id.isin(multi)]
    N = R[~old]
    for k in ("S0", "F0", "R0", "A0"):
        g = Om.groupby("choice_id")[k]
        rng = g.max() - g.min()
        within_var = (Om[k] - g.transform("mean")).pow(2).mean()
        tot_var = Om[k].var(ddof=0)
        rows += [dict(item=f"{k}: mean, old rows", value=O[k].mean()),
                 dict(item=f"{k}: mean, new rows", value=N[k].mean()),
                 dict(item=f"{k}: within-decision SD, old rows (>= 2 old)", value=g.std(ddof=0).mean()),
                 dict(item=f"{k}: within-decision SD, new rows", value=N.groupby("choice_id")[k].std(ddof=0).mean()),
                 dict(item=f"{k}: share of decisions constant on old rows (>= 2 old)", value=float((rng < 1e-6).mean())),
                 dict(item=f"{k}: share of old-row variance within decisions (>= 2 old)",
                      value=float(within_var / tot_var) if tot_var > 0 else np.nan)]
    rows.append(dict(item="threshold: share of old rows with no adoption by others (log_deg = 0)",
                     value=float((O.log_deg <= 0).mean())))
    rows.append(dict(item="threshold: share of new rows with log_deg = 0", value=float((N.log_deg <= 0).mean())))
    K = pickle.load(open(cdir("v2_pps") / "v2_mech" / "kernel_fit.pkl", "rb"))["K_HINGE"]
    co = dict(zip(K["feats"], K["coef"]))
    ts, tf = co["same_author"], co["author_family"]
    combos = {(0, 0): 0.0, (1, 0): ts, (0, 1): tf, (1, 1): ts + tf}
    a = O.A0.to_numpy(np.float64)
    lab = np.full(len(a), "other", object)
    for (s, f), v in combos.items():
        lab[np.abs(a - v) < 1e-4] = f"same_author={s}, author_family={f}"
    for name, share in pd.Series(lab).value_counts(normalize=True).items():
        rows.append(dict(item=f"self / family on old rows: {name}", value=float(share)))
    rows.append(dict(item="K_HINGE weight same_author", value=ts))
    rows.append(dict(item="K_HINGE weight author_family", value=tf))
    out = pd.DataFrame(rows)
    write(out, "v2x_survival_check", "What identifies the surviving shares of the indices in repeat decisions",
          "Train repeat decisions, Q0 indices (feature weights fixed at K_HINGE). Within-decision statistics over "
          "decisions with at least 2 old candidates. log_deg is net of the author's own children.")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
