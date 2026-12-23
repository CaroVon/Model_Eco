"""v2 growth networks with feedback: SF / QF / EST grown on the full market (follow-up of v2_networks.py).

The real event sequence is kept (every edge, its time, the child, its author and modality); only the parents of
the main choices are re-drawn. Time runs in groups of equal child birth time, as in hfpa.replay: the choices of a
group see the network state before the group, then the state is updated with every edge of the group.

  plan-A first adoptions (the estimation sample): a fresh (d+1) Poisson-PPS candidate set is drawn from the
      SIMULATED degrees (E|D| = 300, alive nodes of the child's modality), the author's earlier parents are removed
      (plan A), all 26 features are computed against the simulated state and one parent is drawn with weight
      exp(V - log pi) (importance resampling on the PPS set, i.e. an approximate full-market draw).
  repeat choices of an (author, real parent) pair follow the simulated parent of the pair's first choice, so the
      simulated degrees carry all 423k main choices and not only first adoptions.
  everything else (non-choice edges, quantized children, node attributes, card text, benchmarks) stays real.

State that follows the simulation: degree, 30-day adoptions, the PPS degree histogram, the author's parents and
families (author_family, plan-A exclusion), the author's choice history (size / task / language history), the
(dataset, parent) co-use index (ds_couse and the A4 own-children removal) and the two-hop co-user index (lco2,
rebuilt at each month start from the simulated edges, as in v2_features.twohop_month).

Utilities (v2_pps plan-A coefficients, clogit.pkl):
  SF      popularity group (no-FE fit)                       EST     all four groups (no-FE fit)
  QF      quality + match (no-FE fit) + externally explained FE part (q_ext.npy)
  SF_FE   popularity group + hub FE (FE fit)                 EST_FE  all four groups + hub FE (FE fit)

--check MONTHS  validation: every choice takes its real parent and features are recomputed on the REAL candidate
                sets of the given months; compared with processed/choices/v2_pps/feats (must agree).
--net NET --seed S [--save-rows]  one simulated network -> v2_est/grow/NET_S.parquet (+ rows for share recovery)
--collect       metrics of every saved network + REAL -> results/tables/v2/v2_grow.md
usage: sbatch --array=0-24 slurm/cpu_grow.sbatch      (task id -> NET x seed)
"""
import argparse
import glob
import os
import pickle
import sys
import time
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hfpa import paths
from hfpa.features.groups import GROUPS, LIB, MAIN, MIN_TOKENS, redistributors
from hfpa.features.match import build_v2
from hfpa.features.text import row_cosine

SPEC = "v2_pps"
DAY = 86400
S_PPS = 300
NETS = ["SF", "QF", "EST", "SF_FE", "EST_FE", "SF_NOMOM", "SF_CUM", "SUCC_FULL", "SUCC_POP", "SAT_BASE", "SAT_SPL",
        "NP_LIN", "NP_STEPC", "NP_STEPF", "NP_HINGE", "K_LIN", "K_HINGE", "K_HINGE_FE",
        "PF_BASE", "PF_MATCH2", "PF_BOOST", "PF_DEMOTE", "PF_CAP", "K_BC", "R_LIN", "R_HINGE", "K_RLIN", "K_RHINGE", "W_POP", "W_FIT", "W_FITX"]
# R_LIN / R_HINGE: momentum as 1[r > 0] + log r instead of log(1 + r) (v2_mech.py --part rpar -> rpar_fit.pkl, 50%
# author subsample, seed 0; compare with NP_LIN / NP_HINGE, the log(1 + r) fits on the same subsample)
R_NETS = {"R_LIN": ("linear, 1[r>0] + log r", "lin_r"), "R_HINGE": ("hinge, 1[r>0] + log r", "hinge_r")}
# K_RLIN / K_RHINGE: the same on all training first adoptions (--part rpar --fracs 1.0 -> rpar_fit_full.pkl), 5 seeds,
# compared with K_LIN / K_HINGE (log(1 + r), kernel_fit.pkl)
KR_NETS = {"K_RLIN": ("linear, 1[r>0] + log r", "lin_r"), "K_RHINGE": ("hinge, 1[r>0] + log r", "hinge_r")}
# W_*: the three worlds of the paper (2026-12-01). Coefficients of the full hinge model (kernel_fit.pkl K_HINGE), the
# other groups set to zero (same preferences, other signals ignored); world 2 (all features) is PF_BASE.
#   W_POP  popularity group of GROUPS5 incl. the hinge terms; quality, match, self-supply and habit set to zero
#   W_FIT  quality + match, keeping the threshold has_deg, the visibility terms and the missing-signal indicators
#          (W_FIT_KEEP); adoption counts, momentum, hinge terms, brand, co-use, redistributor, self, habit set to zero
#   W_FITX W_FIT with the quality and match weights multiplied by k (v2_mech.py --part fit_scale -> fit_scale.pkl):
#          among visible models fit separates candidates as strongly as the full utility (appendix world)
W_NETS = ["W_POP", "W_FIT", "W_FITX"]
# PW_<F1|FK>_<c>: popularity-weight scan (2026-12-01): full hinge model with the social signals (popularity group minus
# W_FIT_KEEP: counts, momentum, hinge terms, brand, co-use, redistributor) multiplied by c, the threshold and
# visibility terms, self-supply and habit unchanged, quality + match multiplied by 1 (F1) or k (FK, fit_scale.pkl).
# PW_F1_1.00 is world 2 (PF_BASE).
PW_SCALES = ["0.00", "0.25", "0.50", "0.75", "1.00", "1.25", "1.50"]
PW_FITS = {"F05": 0.5, "F1": 1.0, "F2": 2.0, "F4": 4.0, "FK": None}  # FK: k of fit_scale.pkl
PW_NETS = [f"PW_{f}_{c}" for f in PW_FITS for c in PW_SCALES]
# PWQ_<c>: quality upper bound (appendix): the same scan on the hinge + hub FE model (kernel_fit.pkl K_HINGE_FE), the
# hub FE kept as if they were quality (fit x 1), social signals x c
PWQ_NETS = [f"PWQ_{c}" for c in PW_SCALES]
# PWQ2_<c>: quality tier Q2 (2026-12-04): the PW_F1 scan (K_HINGE, fit x 1, social signals x c) plus the part of the
# K_HINGE_FE hub FE explained by the Open LLM Leaderboard v2 average (v2_risk_checks.py --part q2ext ->
# v2_mech/q_ext_hinge.npy). Q0 = PW_F1_<c>, Q3 = PWQ_<c>.
PWQ2_NETS = [f"PWQ2_{c}" for c in PW_SCALES]
# Closed-loop logsum (2026-12-14, v2_experience_eco.py): the worlds of the FE family on the K_HINGE_FE coefficients,
# as the replay's FE family (v2_experience_worlds.scenarios):
#   W1FE  world 1: popularity group incl. the hinge terms, no hub FE
#   W3Q3  world 3: fit + quality Q3 (upper bound) = W_FIT weights + all hub FE
#   W3Q2  world 3: fit + quality Q2 = W_FIT weights + the externally explained hub FE (q_ext_hinge.npy)
WFE_NETS = ["W1FE", "W3Q3", "W3Q2"]
# TL_<Q0|Q3>_<r>: tilt at today's dispersion, V^d = f (B0 + r Soc) on K_HINGE (Q0) or f (B0 + phi + r Soc) on
# K_HINGE_FE (Q3); f = the replay's f that keeps today's dispersion H at relative weight r (all authors;
# v2_experience_eco.py --part tiltf -> v2_mech/tilt_f.json)
TL_R = ["0.00", "0.30", "0.50", "0.70"]  # 0.00 (2026-12-15): popularity removed at today's dispersion
TL_NETS = [f"TL_{q}_{r}" for q in ("Q0", "Q3") for r in TL_R]
WEL_COLS = ["E_B0_q0", "E_soc_q0", "E_B0_fe", "E_soc_fe", "E_phi", "E_qx", "H"]  # --welfare output columns
# --welfare-parts (2026-12-19): E_p[B0] also split by part, as scripts/v2_welfare_decomp.part_masks, for the symmetric
# valuation (every index at its own surviving share); output in grow/wel_parts/, WEL_COLS unchanged
WEL_PARTS = ["match", "qual", "miss", "thr", "vis", "inert"]
WEL_PART_COLS = [f"E_{q}_{fam}" for fam in ("q0", "fe") for q in WEL_PARTS]
W_FIT_KEEP =["has_deg", "legacy", "log_age", "lquant", "size_na", "txt_na", "bench_na"] + [f"lib_{x}" for x in LIB]


def popweight_weights(feats, coef, c, f=1.0):
    """Weights over feats for the popularity-weight scan: social signals x c, quality + match x f, the rest unchanged
    (coef = {feature: full-model coefficient}). The hinge terms are scaled by c separately (they are not in feats)."""
    from hfpa.features.groups import GROUPS5
    social = set(GROUPS5["pop"]) - set(W_FIT_KEEP)
    fit = set(GROUPS5["qual"]) | set(GROUPS5["match"])
    return np.array([coef.get(x, 0.0) * (c if x in social else f if x in fit else 1.0) for x in feats])


def world_weights(feats, coef, world, k_fit=1.0):
    """Weights over feats for world W_POP / W_FIT from the full-model coefficients {feature: coef}; returns
    (w, keep_hinge)."""
    from hfpa.features.groups import GROUPS5
    if world == "W_POP":
        keep = set(GROUPS5["pop"])
    elif world in ("W_FIT", "W_FITX"):
        keep = set(GROUPS5["qual"]) | set(GROUPS5["match"]) | set(W_FIT_KEEP)
    else:
        raise ValueError(world)
    w = np.array([coef.get(f, 0.0) if f in keep else 0.0 for f in feats])
    if world == "W_FITX":
        fit = set(GROUPS5["qual"]) | set(GROUPS5["match"])
        w = w * np.array([k_fit if f in fit else 1.0 for f in feats])
    return w, world == "W_POP"
# PF_*: platform interventions in the closed loop, on the K_HINGE model: MATCH2 = match coefficients x 2; BOOST =
# +0.5 utility for candidates with fewer than 10 adoptions and younger than 90 days (cold-start exposure); DEMOTE =
# -0.5 for candidates with 1,000 or more adoptions; CAP = displayed counts capped at d = 100 and r = 30 (log_deg and
# lrec30 clipped before the popularity terms). Every PF run records the chosen parent's match index under the base
# coefficients (chosen_match) for the retention conversion.
PF_NETS = ["PF_BASE", "PF_MATCH2", "PF_BOOST", "PF_DEMOTE", "PF_CAP"]
PF_SHIFT = 0.5
# PFB_<shift>_<rule>: cold-start exposure sensitivity (risk check 5, 2026-12-04): +shift utility for candidates under
# the rule's adoption and age limits, on the K_HINGE model as PF_BOOST (= PFB_0.50_d10a90). rules: d10a90 = d < 10 and
# age < 90 days (PF_BOOST's rule), d3a30 = d < 3 and age < 30 days, a90 = age < 90 days only, d10 = d < 10 only.
PFB_RULES = {"d10a90": (10, 90), "d3a30": (3, 30), "a90": (np.inf, 90), "d10": (10, np.inf)}
PFB_NETS = [f"PFB_{s}_{r}" for s in ("0.25", "0.50", "1.00") for r in PFB_RULES]
# T_*: type-anchored worlds (2026-12-03): everyone chooses with the piecewise-kernel full model estimated on one author
# type only (v2_mech.py --part shape --test type -> shape_fit_type.pkl, 50% author subsample, seed 0; same 33
# features as K_HINGE, no hub FE). chosen_match / chosen_ipop / chosen_imatch as in the other runs.
T_NETS = {"T_NOV": "novice individuals", "T_EXP": "experienced individuals", "T_ORG": "organizations"}
# TF_*: the same with the full-sample type fits (approved full scale 2026-12-03; shape_fit_type_full.pkl, key frac 1.0)
TF_NETS = {"TF_NOV": "novice individuals", "TF_EXP": "experienced individuals", "TF_ORG": "organizations"}
NETS = NETS + list(T_NETS) + list(TF_NETS)
# MIX_*: mixed-type closed loop (2026-12-22, approved): every simulated choice uses the full-sample type fit of its
# author's type (shape_fit_type_full.pkl, as TF_*; author types as v2_mech.AT_GROUPS). MIX = real types. Composition
# counterfactuals (from type, to type, share): a fixed random share of the first type's choices is made with the second
# type's model. MIX_ALL<N|O> = every choice with one type's model (check: must reproduce TF_NOV / TF_ORG). The
# relabelling has its own RNG (MIX_SEED), so the simulation stream is untouched.
MIX_TYPES = ["novice individuals", "experienced individuals", "organizations"]
MIX_NETS = {"MIX": None, "MIX_N2E50": (0, 1, 0.5), "MIX_N2E": (0, 1, 1.0), "MIX_N2O": (0, 2, 1.0),
            "MIX_E2N": (1, 0, 1.0), "MIX_ALLN": ("all", 0), "MIX_ALLO": ("all", 2)}
MIX_SEED = 2027
# H5_<bits>: network-level Shapley under the hinge kernel (five-group subset fits with hinge popularity terms,
# v2_mech.py --part h5_fits -> h5_fit.pkl)
H5_NETS = ["H5_" + format(i, "05b") for i in range(32)]
# PH_<LIN|HINGE>_<c>: phase diagram - the attachment kernel of K_LIN / K_HINGE (has_deg, log_deg, lrec30 and the
# hinge terms) scaled by c; the linear kernel's mean-field returns exponent is kappa = c x 0.949 (critical at c ~ 1.05)
PH_SCALES = ["0.70", "0.85", "0.95", "1.00", "1.05", "1.10", "1.20", "1.35", "1.50"]
PH_NETS = [f"PH_{k}_{c}" for k in ("LIN", "HINGE") for c in PH_SCALES]
PH_KERNEL = ["has_deg", "log_deg", "lrec30"]
# K_*: main kernel specifications on the full data (v2_mech.py --part kernel_full -> kernel_fit.pkl):
# log-linear popularity terms, hinge (piecewise-linear in log d and log(1 + r)), hinge + hub FE
# NP_*: sieve check of the kernel shape, five-group model with linear / coarse steps / fine steps / hinge popularity
# terms, all estimated on the same 50% author subsample (v2_mech.py --part shape --test np -> shape_fit_np.pkl)
NP_MODELS = {"NP_LIN": "linear", "NP_STEPC": "steps_coarse", "NP_STEPF": "steps_fine", "NP_HINGE": "hinge"}
# SAT_BASE / SAT_SPL: five-group model without / with hinge terms on log_deg and lrec30, both estimated on the same
# 50% author subsample (v2_mech.py --part sat -> v2_mech/sat_fit.pkl, key (0.5, 0, base|spline))
# SUCC_FULL / SUCC_POP: five-group model / popularity group re-estimated with the succession features
# (v2_mech.py --part succ_full -> v2_mech/succ_fit.pkl; features from v2_mech.SuccIndex, static given t)
# growth ablations (v2_explore.py --part refit): popularity group of the five-group model re-estimated without
# momentum (lrec30) or with cumulative degree only (no lrec30, no log_age); SF itself equals "SF full (refit)"
REFIT_NETS = {"SF_NOMOM": "no momentum (refit)", "SF_CUM": "cumulative only (refit)"}
# network-level Shapley (v2_mech.py): S5_<bits> = the five-group model re-estimated on a subset of the groups
# (coefficients of v2_samples/P5/fit.pkl fits[subset]); bits over P5_ORDER, e.g. S5_10100 = popularity + match
P5_ORDER = ["pop", "qual", "match", "self", "habit"]
S5_NETS = ["S5_" + format(i, "05b") for i in range(32)]
CDIR = paths.PROCESSED / "choices" / SPEC
OUTD = CDIR / "v2_est" / "grow"
MECHD = OUTD / "mech"  # subset networks and truncated horizons (kept out of --collect)
WELPD = OUTD / "wel_parts"  # --welfare-parts runs (2026-12-19)
WELD = OUTD / "wel"  # --welfare runs (closed-loop logsum, v2_experience_eco.py)
IDX = paths.INTERIM / "v2_idx"
T_START = time.time()


def log(s):
    print(f"[{time.time() - T_START:7.0f}s] {s}", flush=True)


def pps_c(cnt, n0, S=S_PPS):
    """c with sum_j min(1, c (d_j + 1)) + n0 min(1, c) = S; cnt[d] = number of alive nodes of degree d > 0.
    Same closed form as hfpa.replay.Replay._pps_c; inf if the market is not larger than S."""
    d = np.flatnonzero(cnt)[::-1]
    d = d[d > 0]
    n = cnt[d].astype(np.float64)
    if n0 + n.sum() <= S:
        return np.inf
    w = n * (d + 1)
    nsat = np.r_[0.0, np.cumsum(n)]
    W = n0 + w.sum() - np.r_[0.0, np.cumsum(w)]
    with np.errstate(divide="ignore", invalid="ignore"):
        c = (S - nsat) / W
    K = len(d)
    ok = (c > 0) & np.isfinite(c)
    ok[1:] &= c[1:] * (d + 1) >= 1
    ok[:K] &= c[:K] * (d + 1) < 1
    ok &= c <= 1
    return float(c[int(np.flatnonzero(ok)[0])])


class Hist:
    """author -> (times, parents) of main choices, appended during the simulation (build_v2 interface)."""

    def __init__(self):
        self.t, self.p, self.cache = defaultdict(list), defaultdict(list), {}

    def add(self, a, t, p):
        self.t[a].append(t)
        self.p[a].append(p)
        self.cache.pop(a, None)

    def get(self, a, default=None):
        if a not in self.t:
            return default
        r = self.cache.get(a)
        if r is None:
            r = self.cache[a] = (np.array(self.t[a], np.int64), np.array(self.p[a], np.int64))
        return r


class Couse:
    """(dataset, parent) -> (child births, child authors, child ids) of main choices (build_v2 cidx interface)."""

    def __init__(self):
        self.v, self.cache = defaultdict(list), {}

    def add(self, d, p, t, a, c):
        self.v[(d, p)].append((t, a, c))
        self.cache.pop((d, p), None)

    def get(self, k, default=None):
        if k not in self.v:
            return default
        r = self.cache.get(k)
        if r is None:
            v = self.v[k]  # appended in time order
            r = self.cache[k] = tuple(np.array([x[i] for x in v]) for i in range(3))
        return r


class Grow:
    def __init__(self):
        t0 = time.time()
        nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet",
                                columns=["model_id", "birth", "modality_code", "author_code", "root", "legacy",
                                         "major_org", "library_cat"])
        E = pd.read_parquet(paths.PROCESSED / "edges" / "edges.parquet", columns=["child_idx", "parent_idx", "rel_type"])
        self.N = N = len(nodes)
        self.birth = nodes.birth.to_numpy(np.int64)
        self.mod = nodes.modality_code.to_numpy(np.int64)
        self.author = nodes.author_code.to_numpy(np.int64)
        self.root = nodes.root.to_numpy(np.int64)
        self.M = int(self.mod.max()) + 1
        self.mod_nodes = [np.flatnonzero(self.mod == m) for m in range(self.M)]  # birth-sorted (nodes are)
        self.mod_birth = [self.birth[x] for x in self.mod_nodes]
        # static node features
        lib = nodes.library_cat.to_numpy()
        self.static = {"legacy": nodes.legacy.to_numpy(np.float32), "major_org": nodes.major_org.to_numpy(np.float32),
                       "redistributor": np.load(IDX / "redistributor.npy").astype(np.float32),
                       **{f"lib_{x}": (lib == x).astype(np.float32) for x in LIB}}
        B = pd.read_parquet(paths.PROCESSED / "nodes" / "bench.parquet")
        bz = np.full(N, np.nan, np.float32)
        bz[B.node.to_numpy()] = B.bench_z.to_numpy()
        self.static["bench_na"] = np.isnan(bz).astype(np.float32)
        self.static["bench_z"] = np.nan_to_num(bz).astype(np.float32)
        ld = lambda n: pickle.load(open(IDX / f"{n}.pkl", "rb"))
        self.A, self.prof = ld("A"), ld("prof")
        self.X = sp.load_npz(paths.INTERIM / "v2_text_tfidf.npz").tocsr()
        T = np.load(paths.INTERIM / "v2_text_rows.npz")
        self.crow, self.prow, self.ntc, self.ntp = T["crow"], T["prow"], T["ntok_child"], T["ntok_cand"]
        # choices
        ch = pd.read_parquet(CDIR / "decisions.parquet",
                             columns=["choice_id", "child", "parent", "t", "modality", "author", "pair_first", "holdout"])
        self.ch = ch.set_index("choice_id", drop=False)
        # plan-A estimation sample: first choices whose chosen parent is not an earlier parent of the author
        P = []
        for f in sorted(glob.glob(str(CDIR / "feats" / "*.parquet"))):
            if f.endswith(".notext.parquet"):
                continue
            x = pd.read_parquet(f, columns=["choice_id", "chosen", "author_reuse"])
            if len(x):
                P.append(x.choice_id[(x.chosen == 1) & (x.author_reuse == 0)].to_numpy())
        okc = np.zeros(int(ch.choice_id.max()) + 1, bool)
        okc[np.concatenate(P)] = True
        self.sim_choice = okc & np.isin(np.arange(len(okc)), ch.choice_id[ch.pair_first].to_numpy())
        # pair first of every choice
        o = np.argsort(ch.t.to_numpy(), kind="stable")
        key = pd.Series(list(zip(ch.author.to_numpy()[o], ch.parent.to_numpy()[o])))
        firsts = pd.Series(ch.choice_id.to_numpy()[o]).groupby(key.values).transform("first").to_numpy()
        self.pair_first_of = np.empty(len(okc), np.int64)
        self.pair_first_of[ch.choice_id.to_numpy()[o]] = firsts
        # edges with their choice id (cumcount aligns duplicated child-parent edges)
        E = E[E.rel_type.isin(MAIN + ["quantized"])].copy()
        E["t"] = self.birth[E.child_idx.to_numpy()]
        E = E.sort_values("t", kind="stable").reset_index(drop=True)
        E["k"] = E.groupby(["child_idx", "parent_idx"]).cumcount()
        C = pd.DataFrame({"child_idx": ch.child.to_numpy(), "parent_idx": ch.parent.to_numpy(),
                          "choice_id": ch.choice_id.to_numpy()}).sort_values("choice_id")
        C["k"] = C.groupby(["child_idx", "parent_idx"]).cumcount()
        E = E.merge(C, on=["child_idx", "parent_idx", "k"], how="left")
        E["choice_id"] = E.choice_id.fillna(-1).astype(np.int64)
        E.loc[~E.rel_type.isin(MAIN), "choice_id"] = -1
        assert (E.choice_id >= 0).sum() == len(ch), "every choice must map to one edge"
        self.e_child, self.e_par, self.e_t = E.child_idx.to_numpy(np.int64), E.parent_idx.to_numpy(np.int64), E.t.to_numpy()
        self.e_main, self.e_cid = E.rel_type.isin(MAIN).to_numpy(), E.choice_id.to_numpy()
        from hfpa.data.build import T0
        self.t_start = int(T0.timestamp())
        # FE ids (ex-ante: top 500 by degree before the train / holdout cut), checked against the rows
        t_h = int(ch.t[ch.holdout].min())
        de = self.e_main & (self.e_t < t_h)
        dh = np.bincount(self.e_par[de], minlength=N)
        top = np.argsort(-dh, kind="stable")[:500]
        top = top[dh[top] > 0]
        self.fe = np.zeros(N, np.int64)
        self.fe[top] = np.arange(1, len(top) + 1)
        x = pd.read_parquet(sorted(glob.glob(str(CDIR / "feats" / "2024-*.parquet")))[0], columns=["cand_id", "fe"])
        assert np.array_equal(self.fe[x.cand_id.to_numpy()], x.fe.to_numpy()), "FE ids differ from the replay"
        # coefficients
        Cf = pickle.load(open(CDIR / "v2_est" / "clogit.pkl", "rb"))
        self.feats, self.b, self.bfe = Cf["feats"], np.asarray(Cf["nofe"]["coef"]), np.asarray(Cf["fe"]["coef"])
        # popularity and match indices of the chosen parent under the linear plan-A model (clogit.pkl, no FE), the
        # indices of the retention model (v2_retention.chosen_indices): chosen_ipop, chosen_imatch of every run
        self.wpop = np.where([f in GROUPS["pop"] for f in self.feats], self.b, 0.0)
        self.wmat5 = np.where([f in GROUPS["match"] for f in self.feats], self.b, 0.0)
        q = CDIR / "v2_est" / "q_ext.npy"
        self.qext = np.r_[0.0, np.load(q)] if q.exists() else None
        rf = CDIR / "v2_explore" / "refit.pkl"
        self.refit = pickle.load(open(rf, "rb")) if rf.exists() else None
        p5 = CDIR / "v2_samples" / "P5" / "fit.pkl"
        self.p5 = pickle.load(open(p5, "rb")) if p5.exists() else None
        sys.path.insert(0, str(paths.REPO / "scripts"))
        from v2_mech import BASES, HINGE, SUCC, SuccIndex, hinge
        self.BASES = BASES
        npf = CDIR / "v2_mech" / "shape_fit_np.pkl"
        self.np_fit = pickle.load(open(npf, "rb")) if npf.exists() else None
        rpf = CDIR / "v2_mech" / "rpar_fit.pkl"
        self.rpar_fit = pickle.load(open(rpf, "rb")) if rpf.exists() else None
        rpf = CDIR / "v2_mech" / "rpar_fit_full.pkl"
        self.rpar_full = pickle.load(open(rpf, "rb")) if rpf.exists() else None
        self.basis = None  # (basis function, weights) for the NP_* and K_* nets
        bf = CDIR / "v2_mech" / "bc_fit.pkl"
        self.bc_fit = pickle.load(open(bf, "rb"))["best"] if bf.exists() else None
        hf = CDIR / "v2_mech" / "h5_fit.pkl"
        self.h5 = pickle.load(open(hf, "rb")) if hf.exists() else None
        self.pf = None  # platform intervention name (PF nets)
        self.mix = None  # (weights F x 3, hinge weights H x 3, type index per choice_id) of the MIX nets
        self.pfb = None  # (shift, d limit, age limit in days) of the PFB nets
        self.wm = None  # base match weights over self.feats (PF nets): chosen_match
        kf = CDIR / "v2_mech" / "kernel_fit.pkl"
        self.kernel_fit = pickle.load(open(kf, "rb")) if kf.exists() else None
        self.hinge, self.HINGE = hinge, HINGE
        sp_ = CDIR / "v2_mech" / "sat_fit.pkl"
        self.sat_fit = pickle.load(open(sp_, "rb")) if sp_.exists() else None
        self.hw = None  # weights on the hinge terms (SAT_SPL only)
        self.SUCC = SUCC
        self.succ = SuccIndex()
        sf = CDIR / "v2_mech" / "succ_fit.pkl"
        self.succ_fit = pickle.load(open(sf, "rb")) if sf.exists() else None
        self.wx = None  # weights on the succession features (SUCC nets only)
        log(f"loaded in {time.time() - t0:.0f}s: {N:,} nodes, {len(E):,} edges, {len(ch):,} choices, "
            f"{self.sim_choice.sum():,} simulated first choices")

    def mix_labels(self, net):
        """Type index (MIX_TYPES) per choice_id for a MIX net: the author's type (v2_mech.AT_GROUPS), relabelled as
        MIX_NETS[net] says with a fixed RNG of its own."""
        AT_GROUPS = {"indiv_light": "novice individuals", "indiv_mid": "experienced individuals",
                     "indiv_heavy": "experienced individuals", "org_other": "organizations",
                     "org_redistributor": "organizations", "org_major": "organizations"}
        AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(AT_GROUPS)
        ids = self.ch.choice_id.to_numpy()
        g = AT.reindex(self.ch.author.to_numpy()).map({t: i for i, t in enumerate(MIX_TYPES)}).to_numpy()
        assert not np.isnan(g[self.sim_choice[ids]]).any(), "simulated choice without an author type"
        lab = np.full(int(ids.max()) + 1, -1, np.int64)
        lab[ids] = np.nan_to_num(g, nan=0).astype(np.int64)
        spec = MIX_NETS[net]
        if spec is not None and spec[0] == "all":
            lab[:] = spec[1]
        elif spec is not None:
            fr, to, share = spec
            u = np.random.default_rng(MIX_SEED).random(len(lab))
            lab[(lab == fr) & (u < share)] = to
        return lab

    # ------------------------------------------------------------ utility of a network
    def utility(self, net):
        F = len(self.feats)
        gi = lambda gs: [i for i, f in enumerate(self.feats) if any(f in GROUPS[g] for g in gs)]
        w = np.zeros(F)
        fe = np.zeros(501)
        if net == "SF":
            w[gi(["pop"])] = self.b[gi(["pop"])]
        elif net == "QF":
            w[gi(["qual", "match"])] = self.b[gi(["qual", "match"])]
            fe = self.qext
        elif net == "EST":
            w = self.b.copy()
        elif net == "SF_FE":
            w[gi(["pop"])] = self.bfe[gi(["pop"])]
            fe = np.r_[0.0, self.bfe[F:]]
        elif net == "EST_FE":
            w = self.bfe[:F].copy()
            fe = np.r_[0.0, self.bfe[F:]]
        elif net.startswith("H5_"):
            S = [g for g, bit in zip(P5_ORDER, net[3:]) if bit == "1"]
            gr, fh = self.h5["groups"], self.h5["feats"]
            cols = [f for f in fh if any(f in gr[g] for g in S)]
            c = dict(zip(cols, self.h5["fits"][frozenset(S)]["coef"]))
            w = np.array([c.get(f, 0.0) for f in self.feats])
            self.basis = (self.BASES["hinge"], np.array([c.get(x, 0.0) for x in self.HINGE]))
        elif net in ("K_LIN", "K_HINGE", "K_HINGE_FE") or net in PF_NETS or net in PFB_NETS:
            if net in PFB_NETS:
                _, sh, rule = net.split("_")
                self.pfb = (float(sh), *PFB_RULES[rule])
                net_ = "PF_BOOST"
            else:
                net_ = net
            R = self.kernel_fit["K_HINGE" if net_ in PF_NETS else net]
            c = dict(zip(R["feats"], R["coef"]))
            w = np.array([c.get(f, 0.0) for f in self.feats])
            fe = np.asarray(R["fe"], np.float64)
            if net != "K_LIN":
                fn = self.BASES["hinge"]
                self.basis = (fn, np.array([c.get(x, 0.0) for x in self.HINGE]))
            if net_ in PF_NETS:
                self.pf = "PFB" if net in PFB_NETS else net
                im = [i for i, f in enumerate(self.feats) if f in GROUPS["match"]]
                self.wm = np.zeros(len(self.feats))
                self.wm[im] = w[im]
                if net == "PF_MATCH2":
                    w = w.copy()
                    w[im] *= 2
        elif net in T_NETS or net in TF_NETS:
            R = (pickle.load(open(CDIR / "v2_mech" / "shape_fit_type.pkl", "rb"))[("type", T_NETS[net], 0.5, 0)]
                 if net in T_NETS else
                 pickle.load(open(CDIR / "v2_mech" / "shape_fit_type_full.pkl", "rb"))[("type", TF_NETS[net], 1.0, 0)])
            assert list(R["feats"]) == list(self.kernel_fit["K_HINGE"]["feats"])
            c = dict(zip(R["feats"], R["coef"]))
            w = np.array([c.get(f, 0.0) for f in self.feats])
            self.basis = (self.BASES["hinge"], np.array([c.get(x, 0.0) for x in self.HINGE]))
            cb = dict(zip(self.kernel_fit["K_HINGE"]["feats"], self.kernel_fit["K_HINGE"]["coef"]))
            im = [i for i, f in enumerate(self.feats) if f in GROUPS["match"]]
            self.wm = np.zeros(len(self.feats))  # base match weights of the full model: chosen_match
            self.wm[im] = [cb.get(self.feats[i], 0.0) for i in im]
        elif net in MIX_NETS:
            Rf = pickle.load(open(CDIR / "v2_mech" / "shape_fit_type_full.pkl", "rb"))
            Ws, Hs = [], []
            for tname in MIX_TYPES:
                R = Rf[("type", tname, 1.0, 0)]
                assert list(R["feats"]) == list(self.kernel_fit["K_HINGE"]["feats"])
                c = dict(zip(R["feats"], R["coef"]))
                Ws.append([c.get(f, 0.0) for f in self.feats])
                Hs.append([c.get(x, 0.0) for x in self.HINGE])
            self.mix = (np.array(Ws, np.float64).T, np.array(Hs, np.float64).T, self.mix_labels(net))
            cb = dict(zip(self.kernel_fit["K_HINGE"]["feats"], self.kernel_fit["K_HINGE"]["coef"]))
            im = [i for i, f in enumerate(self.feats) if f in GROUPS["match"]]
            self.wm = np.zeros(len(self.feats))  # base match weights of the full model: chosen_match
            self.wm[im] = [cb.get(self.feats[i], 0.0) for i in im]
        elif net in W_NETS:
            R = self.kernel_fit["K_HINGE"]
            c = dict(zip(R["feats"], R["coef"]))
            k_fit = pickle.load(open(CDIR / "v2_mech" / "fit_scale.pkl", "rb"))["k"] if net == "W_FITX" else 1.0
            w, keep_hinge = world_weights(self.feats, c, net, k_fit)
            if keep_hinge:
                self.basis = (self.BASES["hinge"], np.array([c.get(x, 0.0) for x in self.HINGE]))
            im = [i for i, f in enumerate(self.feats) if f in GROUPS["match"]]
            self.wm = np.zeros(len(self.feats))  # base match weights of the full model: chosen_match
            self.wm[im] = [c.get(self.feats[i], 0.0) for i in im]
        elif net in WFE_NETS:
            R = self.kernel_fit["K_HINGE_FE"]
            c = dict(zip(R["feats"], R["coef"]))
            w, keep_hinge = world_weights(self.feats, c, "W_POP" if net == "W1FE" else "W_FIT")
            if keep_hinge:
                self.basis = (self.BASES["hinge"], np.array([c.get(x, 0.0) for x in self.HINGE]))
            fe = {"W1FE": np.zeros(501), "W3Q3": np.asarray(R["fe"], np.float64),
                  "W3Q2": np.load(CDIR / "v2_mech" / "q_ext_hinge.npy")}[net]
            assert len(fe) == 501 and fe[0] == 0
            im = [i for i, x in enumerate(self.feats) if x in GROUPS["match"]]
            self.wm = np.zeros(len(self.feats))
            self.wm[im] = [c.get(self.feats[i], 0.0) for i in im]
        elif net in TL_NETS:
            import json
            _, q, rs = net.split("_")
            f = json.load(open(CDIR / "v2_mech" / "tilt_f.json"))[f"{q}_{rs}"]
            R = self.kernel_fit["K_HINGE" if q == "Q0" else "K_HINGE_FE"]
            c = dict(zip(R["feats"], R["coef"]))
            w = f * popweight_weights(self.feats, c, float(rs), 1.0)
            fe = f * np.asarray(R["fe"], np.float64) if q == "Q3" else np.zeros(501)
            self.basis = (self.BASES["hinge"], f * float(rs) * np.array([c.get(x, 0.0) for x in self.HINGE]))
            im = [i for i, x in enumerate(self.feats) if x in GROUPS["match"]]
            self.wm = np.zeros(len(self.feats))
            self.wm[im] = [c.get(self.feats[i], 0.0) for i in im]
        elif net in PWQ2_NETS:
            R = self.kernel_fit["K_HINGE"]
            c = dict(zip(R["feats"], R["coef"]))
            cs = net.split("_")[1]
            w = popweight_weights(self.feats, c, float(cs), 1.0)
            fe = np.load(CDIR / "v2_mech" / "q_ext_hinge.npy")
            assert len(fe) == 501 and fe[0] == 0
            self.basis = (self.BASES["hinge"], float(cs) * np.array([c.get(x, 0.0) for x in self.HINGE]))
            im = [i for i, x in enumerate(self.feats) if x in GROUPS["match"]]
            self.wm = np.zeros(len(self.feats))
            self.wm[im] = [c.get(self.feats[i], 0.0) for i in im]
        elif net in PW_NETS or net in PWQ_NETS:
            if net in PWQ_NETS:
                fs, cs = "F1", net.split("_")[1]
                R = self.kernel_fit["K_HINGE_FE"]
            else:
                _, fs, cs = net.split("_")
                R = self.kernel_fit["K_HINGE"]
            c = dict(zip(R["feats"], R["coef"]))
            f = pickle.load(open(CDIR / "v2_mech" / "fit_scale.pkl", "rb"))["k"] if fs == "FK" else PW_FITS[fs]
            w = popweight_weights(self.feats, c, float(cs), f)
            fe = np.asarray(R["fe"], np.float64)
            self.basis = (self.BASES["hinge"], float(cs) * np.array([c.get(x, 0.0) for x in self.HINGE]))
            im = [i for i, x in enumerate(self.feats) if x in GROUPS["match"]]
            self.wm = np.zeros(len(self.feats))  # base match weights of the full hinge model: chosen_match
            self.wm[im] = [c.get(self.feats[i], 0.0) for i in im]
        elif net == "K_BC":
            R = self.bc_fit
            c = dict(zip(R["feats"], R["coef"]))
            w = np.array([c.get(f, 0.0) for f in self.feats])  # log_deg / lrec30 are not in the fit: weight 0
            ld, lr = R["lam_d"], R["lam_r"]
            bd = [f for f in R["feats"] if f.startswith("bcd_")][0]
            br = [f for f in R["feats"] if f.startswith("bcr_")][0]

            def bc_basis(log_deg, lrec30, ld=ld, lr=lr):
                f = lambda x, lam: np.log(x) if abs(lam) < 1e-9 else (x ** lam - 1) / lam
                return np.column_stack([f(np.exp(log_deg), ld), f(np.exp(lrec30), lr)]), [bd, br]
            self.basis = (bc_basis, np.array([c[bd], c[br]]))
        elif net in PH_NETS:
            _, k, cs = net.split("_")
            R = self.kernel_fit["K_" + k]
            c = dict(zip(R["feats"], R["coef"]))
            w = np.array([c.get(f, 0.0) for f in self.feats])
            ik = [i for i, f in enumerate(self.feats) if f in PH_KERNEL]
            w[ik] *= float(cs)
            if k == "HINGE":
                self.basis = (self.BASES["hinge"], float(cs) * np.array([c.get(x, 0.0) for x in self.HINGE]))
        elif net in R_NETS or net in KR_NETS:
            name, bn = R_NETS[net] if net in R_NETS else KR_NETS[net]
            R = self.rpar_fit[(name, 0.5, 0)] if net in R_NETS else self.rpar_full[(name, 1.0, 0)]
            c = dict(zip(R["feats"], R["coef"]))
            w = np.array([c.get(f, 0.0) for f in self.feats])  # lrec30 is not in the fit: weight 0
            fn = self.BASES[bn]
            _, names = fn(np.zeros(1), np.zeros(1))
            self.basis = (fn, np.array([c.get(x, 0.0) for x in names]))
        elif net in NP_MODELS:
            nm = NP_MODELS[net]
            R = self.np_fit[("np", nm, 0.5, 0)]
            c = dict(zip(R["feats"], R["coef"]))
            w = np.array([c.get(f, 0.0) for f in self.feats])
            if nm in self.BASES:
                fn = self.BASES[nm]
                _, names = fn(np.zeros(1), np.zeros(1))
                self.basis = (fn, np.array([c.get(x, 0.0) for x in names]))
        elif net in ("SAT_BASE", "SAT_SPL"):
            R = self.sat_fit[(0.5, 0, "base" if net == "SAT_BASE" else "spline")]
            c = dict(zip(R["feats"], R["coef"]))
            w = np.array([c.get(f, 0.0) for f in self.feats])
            if net == "SAT_SPL":
                self.hw = np.array([c.get(f, 0.0) for f in self.HINGE])
        elif net in ("SUCC_FULL", "SUCC_POP"):
            R = self.succ_fit[net]
            c = dict(zip(R["feats"], R["coef"]))
            w = np.array([c.get(f, 0.0) for f in self.feats])
            self.wx = np.array([c.get(f, 0.0) for f in self.SUCC])
        elif net.startswith("S5_"):
            S = [g for g, bit in zip(P5_ORDER, net[3:]) if bit == "1"]
            gr, f5 = self.p5["groups"], self.p5["feats"]
            cols = [f for f in f5 if any(f in gr[g] for g in S)]
            c = dict(zip(cols, self.p5["fits"][frozenset(S)]["coef"]))
            w = np.array([c.get(f, 0.0) for f in self.feats])
        elif net in REFIT_NETS:
            rc = self.refit[REFIT_NETS[net]]["coef"]
            ip = gi(["pop"])
            w[ip] = [rc.get(self.feats[i], 0.0) for i in ip]
        return w, fe

    # ------------------------------------------------------------ state
    def reset(self):
        N = self.N
        self.deg = np.zeros(N, np.int64)
        self.quant = np.zeros(N, np.int64)
        self.rec = np.zeros(N, np.int64)
        self.recq = deque()  # (t, parent) of degree edges, for the 30-day window
        self.dcnt = [np.zeros(20_000, np.int64) for _ in range(self.M)]
        self.pos = [np.empty(len(x), np.int64) for x in self.mod_nodes]
        self.npos = np.zeros(self.M, np.int64)
        self.parents = defaultdict(set)  # author -> parents (any modality) = author_reuse
        self.roots = defaultdict(set)  # author -> roots of its parents = author_family
        self.hist = Hist()
        self.cidx = Couse()
        self.sim_par = np.full(len(self.pair_first_of), -1, np.int64)
        self.done_t, self.done_a, self.done_p = [], [], []  # main edges so far (two-hop index)
        self.th_month, self.th_cache = None, {}

    def add_edge(self, i, p):
        """Apply edge i of the real sequence with parent p (simulated for choice edges)."""
        t, c = int(self.e_t[i]), int(self.e_child[i])
        if not self.e_main[i]:
            self.quant[p] += 1
            return
        m = self.mod[p]
        if self.deg[p] == 0:
            self.pos[m][self.npos[m]] = p
            self.npos[m] += 1
        else:
            self.dcnt[m][self.deg[p]] -= 1
        if self.deg[p] + 2 >= len(self.dcnt[m]):
            self.dcnt[m] = np.r_[self.dcnt[m], np.zeros(len(self.dcnt[m]), np.int64)]
        self.deg[p] += 1
        self.dcnt[m][self.deg[p]] += 1
        self.rec[p] += 1
        self.recq.append((t, p))
        a = int(self.author[c])
        self.parents[a].add(p)
        self.roots[a].add(int(self.root[p]))
        self.done_t.append(t)
        self.done_a.append(a)
        self.done_p.append(p)
        k = self.e_cid[i]
        if k >= 0:  # a choice: author history and co-use index (as author_history / couse_index_v2 on choices)
            self.hist.add(a, t, p)
            D = self.A["ds"][c]
            if D is not None:
                for d in set(D):
                    self.cidx.add(d, p, t, a, c)

    def twohop_index(self, t):
        """v2_features.twohop_month on the simulated edges before the month start of t."""
        mon = pd.Timestamp(t, unit="s").strftime("%Y-%m")
        if mon == self.th_month:
            return
        t0 = int(pd.Period(mon, "M").to_timestamp().tz_localize("UTC").timestamp())
        et, ea, ep = (np.asarray(x) for x in (self.done_t, self.done_a, self.done_p))
        pre = et < t0
        NA = int(self.author.max()) + 1
        dpre = np.bincount(ep[pre], minlength=self.N)
        hubs = np.argsort(-dpre, kind="stable")[:500]
        self.th_hub = np.zeros(self.N, bool)
        self.th_hub[hubs] = True
        A = sp.csr_matrix((np.ones(pre.sum()), (ea[pre], ep[pre])), shape=(NA, self.N))
        A.sum_duplicates()
        A.data[:] = 1.0
        niche = pre & ~self.th_hub[ep]
        Ant = sp.csr_matrix((np.ones(niche.sum()), (ep[niche], ea[niche])), shape=(self.N, NA))
        Ant.sum_duplicates()
        self.th_A, self.th_Ant, self.th_month, self.th_cache = A, Ant, mon, {}

    def twohop(self, a, J):
        r = self.th_cache.get(a)
        if r is None:
            S = self.th_A[a].indices
            S = S[~self.th_hub[S]]
            r = (np.empty(0, np.int64), np.empty(0, np.int64))
            if len(S):
                users = np.unique(self.th_Ant[S].indices)
                users = users[users != a]
                if len(users):
                    r = np.unique(self.th_A[users].indices, return_counts=True)
            self.th_cache[a] = r
        used, cnt = r
        co = np.zeros(len(J), np.float32)
        if len(used):
            pos = np.minimum(np.searchsorted(used, J), len(used) - 1)
            hit = used[pos] == J
            co[hit] = cnt[pos[hit]]
        return co

    # ------------------------------------------------------------ candidate sets
    def sample(self, m, t, a, rng, cache):
        """(d+1) Poisson PPS on the simulated degrees; the author's earlier parents removed (plan A)."""
        na = int(np.searchsorted(self.mod_birth[m], t, "left"))
        n1 = int(self.npos[m])
        if m not in cache:
            cache[m] = pps_c(self.dcnt[m], na - n1)
        c = cache[m]
        P = self.pos[m][:n1]
        pi1 = np.minimum(1.0, c * (self.deg[P] + 1.0))
        take = rng.random(n1) < pi1
        pool1, lq1 = P[take], np.log(pi1[take])
        n0 = na - n1
        pi0 = min(1.0, c)
        k0 = int(rng.binomial(n0, pi0)) if n0 > 0 else 0
        alive = self.mod_nodes[m][:na]
        if k0 == 0:
            pool0 = np.empty(0, np.int64)
        elif k0 > 0.3 * n0 or n0 < 0.1 * na:
            z = alive[self.deg[alive] == 0]
            pool0 = z[rng.choice(len(z), k0, replace=False)]
        else:
            got = {}
            while len(got) < k0:
                dd = alive[rng.integers(0, na, size=2 * k0 + 8)]
                for j in dd[self.deg[dd] == 0]:
                    got.setdefault(int(j), None)
            pool0 = np.fromiter(got, np.int64)[:k0]
        J = np.concatenate([pool1, pool0])
        lq = np.concatenate([lq1, np.full(len(pool0), np.log(pi0))])
        H = self.parents.get(a)
        if H:
            keep = ~np.isin(J, np.fromiter(H, np.int64, len(H)))
            J, lq = J[keep], lq[keep]
        return J, lq

    # ------------------------------------------------------------ features
    def features(self, ks, Js, lqs):
        """Feature matrix (rows of all choices ks, in order) in the order of self.feats + fe ids."""
        cid = np.concatenate([np.full(len(J), k) for k, J in zip(ks, Js)])
        J = np.concatenate(Js).astype(np.int64)
        rows = pd.DataFrame({"choice_id": cid, "cand_id": J})
        ch = self.ch
        t = ch.t.loc[cid].to_numpy()
        kid = ch.child.loc[cid].to_numpy()
        a = self.author[kid]
        f = {}
        d = self.deg[J]
        f["log_deg"] = np.log(np.maximum(d, 1))
        f["has_deg"] = (d > 0).astype(np.float32)
        f["log_age"] = np.log1p(np.maximum((t - self.birth[J]) / DAY, 0))
        f["lrec30"] = np.log1p(self.rec[J])
        f["lquant"] = np.log1p(self.quant[J])
        for k, v in self.static.items():
            f[k] = v[J]
        f["same_author"] = (self.author[J] == a).astype(np.float32)
        fam = np.zeros(len(J), np.float32)
        lco = np.zeros(len(J), np.float32)
        s = 0
        for k, Jk in zip(ks, Js):
            e = s + len(Jk)
            ak = int(self.author[ch.child.at[k]])
            R = self.roots.get(ak)
            if R:
                fam[s:e] = np.isin(self.root[Jk], np.fromiter(R, np.int64, len(R)))
            lco[s:e] = self.twohop(ak, Jk)
            s = e
        f["author_family"] = fam
        f["lco2"] = np.log1p(lco)
        M = build_v2(rows, ch, self.A, None, self.author, self.prof, self.cidx, hist=self.hist)
        for k in M.columns:
            f[k] = M[k].to_numpy(np.float32)
        ra, rb = self.crow[kid], self.prow[J]
        nt = np.minimum(self.ntc[kid], self.ntp[J])
        nt[(ra < 0) | (rb < 0)] = 0
        ok = nt >= 1
        sim = np.zeros(len(J), np.float32)
        if ok.any():
            sim[ok] = row_cosine(self.X, ra[ok], rb[ok])
        na_ = nt < MIN_TOKENS
        f["txt_na"] = na_.astype(np.float32)
        f["txt_sim"] = np.where(na_, 0, sim).astype(np.float32)
        Xf = np.column_stack([np.asarray(f[k], np.float64) for k in self.feats])
        return Xf, self.fe[J], rows

    def welfare_setup(self):
        """Weights of the closed-loop logsum parts (as v2_experience_worlds.kernel_arrays): B0 and Soc of the K_HINGE
        (q0) and K_HINGE_FE (fe) models over self.feats + the hinge terms, the hub FE phi and its explained part q_ext."""
        from hfpa.features.groups import GROUPS5
        MISS3 = ["size_na", "txt_na", "bench_na"]
        W, P = {}, {}
        for fam, key in (("q0", "K_HINGE"), ("fe", "K_HINGE_FE")):
            R = self.kernel_fit[key]
            extra = set(R["feats"]) - set(self.feats) - set(self.HINGE)
            assert not extra, f"{key} features outside the simulator: {extra}"
            c = dict(zip(R["feats"], R["coef"]))
            w0 = popweight_weights(self.feats, c, 0.0, 1.0)
            W[fam] = (w0, popweight_weights(self.feats, c, 1.0, 1.0) - w0,
                      np.array([c.get(x, 0.0) for x in self.HINGE]))
            groups = {"match": set(GROUPS5["match"]), "qual": set(GROUPS5["qual"]), "miss": set(MISS3),
                      "thr": {"has_deg"}, "vis": set(W_FIT_KEEP) - set(MISS3) - {"has_deg"},
                      "inert": set(GROUPS5["self"]) | set(GROUPS5["habit"])}
            masks = {q: np.array([f in groups[q] for f in self.feats]) for q in WEL_PARTS}
            cover = np.logical_or.reduce(list(masks.values()))
            assert not np.any((w0 != 0) & ~cover), [f for f, w, m in zip(self.feats, w0, cover) if w != 0 and not m]
            P[fam] = {q: np.where(m, w0, 0.0) for q, m in masks.items()}
        phi = np.asarray(self.kernel_fit["K_HINGE_FE"]["fe"], np.float64)
        qx = np.load(CDIR / "v2_mech" / "q_ext_hinge.npy")
        assert len(phi) == len(qx) == 501
        return W, phi, qx, P

    # ------------------------------------------------------------ main loop
    def run(self, net=None, seed=0, check_months=None, save_rows=False, until=None, welfare=False, welfare_parts=False):
        """net=None with check_months: validation (real parents, real candidate sets). welfare: also record, per
        simulated choice, E_p[B0], E_p[Soc] (q0 / fe models), E_p[phi], E_p[q_ext] and H = ln sum exp(V^d - ln pi) -
        E_p[V^d] under the network's own choice probabilities (WEL_COLS; does not touch the random stream)."""
        self.reset()
        rng = np.random.default_rng(1000 + seed)
        wel_w, wel = (self.welfare_setup() if welfare or welfare_parts else None), []
        wcols = WEL_COLS + (WEL_PART_COLS if welfare_parts else [])
        if net is not None:
            w, fe_u = self.utility(net)
        starts = np.r_[0, np.flatnonzero(np.diff(self.e_t)) + 1]
        ends = np.r_[starts[1:], len(self.e_t)]
        out, saved, checks = [], [], []
        real_rows, real_mon = None, None
        nsim = 0
        last_log = time.time()
        for g0, g1 in zip(starts, ends):
            t = int(self.e_t[g0])
            if until is not None and pd.Timestamp(t, unit="s").strftime("%Y-%m") > until:
                break
            while self.recq and self.recq[0][0] <= t - 30 * DAY:
                _, p = self.recq.popleft()
                self.rec[p] -= 1
            sims = [i for i in range(g0, g1) if self.e_cid[i] >= 0 and self.sim_choice[self.e_cid[i]]] \
                if t > self.t_start else []
            if check_months is not None:
                mon = pd.Timestamp(t, unit="s").strftime("%Y-%m")
                if mon > max(check_months):
                    break
                sims = sims if mon in check_months else []
            if sims:
                self.twohop_index(t)
                ks = [int(self.e_cid[i]) for i in sims]
                if check_months is not None:
                    if real_mon != mon:
                        real_rows = pd.read_parquet(CDIR / "feats" / f"{mon}.parquet")
                        real_rows = real_rows[real_rows.author_reuse == 0]
                        real_rows = {k: g for k, g in real_rows.groupby("choice_id")}
                        real_mon = mon
                    Js = [real_rows[k].cand_id.to_numpy() for k in ks]
                    lqs = [real_rows[k].log_q.to_numpy() for k in ks]
                else:
                    cache = {}
                    Js, lqs = [], []
                    for k in ks:
                        J, lq = self.sample(int(self.ch.modality.at[k]), t, int(self.ch.author.at[k]), rng, cache)
                        Js.append(J)
                        lqs.append(lq)
                ok = [len(J) > 0 for J in Js]
                ks2 = [k for k, o in zip(ks, ok) if o]
                Js2 = [J for J, o in zip(Js, ok) if o]
                lq2 = [l for l, o in zip(lqs, ok) if o]
                if ks2:
                    Xf, fe, rows = self.features(ks2, Js2, lq2)
                    if check_months is not None:
                        R = pd.concat([real_rows[k] for k in ks2], ignore_index=True)
                        checks.append((R, pd.DataFrame(Xf, columns=self.feats)))
                        for k in ks2:
                            self.sim_par[k] = int(self.ch.parent.at[k])
                    else:
                        imatch = Xf @ self.wm if self.wm is not None else np.full(len(Xf), np.nan)
                        ipop5, imat5 = Xf @ self.wpop, Xf @ self.wmat5
                        if wel_w is not None:  # welfare parts at the displayed (uncapped) features
                            Wf, phi_w, qx_w, Pf = wel_w
                            Hm = self.hinge(Xf[:, self.feats.index("log_deg")], Xf[:, self.feats.index("lrec30")])
                            wparts = {"E_phi": phi_w[fe], "E_qx": qx_w[fe]}
                            for fam, (w0, ws, hc) in Wf.items():
                                wparts[f"E_B0_{fam}"] = Xf @ w0
                                wparts[f"E_soc_{fam}"] = Xf @ ws + Hm @ hc
                                if welfare_parts:
                                    for q, wq in Pf[fam].items():
                                        wparts[f"E_{q}_{fam}"] = Xf @ wq
                        if self.pf == "PF_CAP":
                            Xf = Xf.copy()
                            ild, ilr = self.feats.index("log_deg"), self.feats.index("lrec30")
                            Xf[:, ild] = np.minimum(Xf[:, ild], np.log(100))
                            Xf[:, ilr] = np.minimum(Xf[:, ilr], np.log1p(30))
                        v = Xf @ w + fe_u[fe] - np.concatenate(lq2)
                        if self.pf == "PFB":
                            dd = np.where(Xf[:, self.feats.index("has_deg")] > 0, np.exp(Xf[:, self.feats.index("log_deg")]), 0)
                            age = np.expm1(Xf[:, self.feats.index("log_age")])
                            v = v + self.pfb[0] * ((dd < self.pfb[1]) & (age < self.pfb[2]))
                        if self.pf in ("PF_BOOST", "PF_DEMOTE"):
                            dd = np.where(Xf[:, self.feats.index("has_deg")] > 0, np.exp(Xf[:, self.feats.index("log_deg")]), 0)
                            if self.pf == "PF_BOOST":
                                age = np.expm1(Xf[:, self.feats.index("log_age")])
                                v = v + PF_SHIFT * ((dd < 10) & (age < 90))
                            else:
                                v = v - PF_SHIFT * (dd >= 1000)
                        if self.basis is not None:
                            B, _ = self.basis[0](Xf[:, self.feats.index("log_deg")], Xf[:, self.feats.index("lrec30")])
                            v = v + B @ self.basis[1]
                        if self.hw is not None:
                            v = v + self.hinge(Xf[:, self.feats.index("log_deg")], Xf[:, self.feats.index("lrec30")]) @ self.hw
                        if self.mix is not None:  # each choice with its (relabelled) type's model
                            Wm, Hw, lab = self.mix
                            tix = np.repeat(lab[np.asarray(ks2)], [len(J) for J in Js2])
                            Bh, _ = self.BASES["hinge"](Xf[:, self.feats.index("log_deg")], Xf[:, self.feats.index("lrec30")])
                            V3 = Xf @ Wm + Bh @ Hw
                            v = v + V3[np.arange(len(v)), tix]
                        if self.wx is not None:
                            v = v + self.succ.matrix(rows.cand_id.to_numpy(), self.ch.t.loc[rows.choice_id].to_numpy()) @ self.wx
                        if wel_w is not None:  # v = V^d - ln pi; same probabilities as the draw below
                            lens_ = np.array([len(J) for J in Js2])
                            st_ = np.r_[0, np.cumsum(lens_)[:-1]]
                            mx_ = np.maximum.reduceat(v, st_)
                            e_ = np.exp(v - np.repeat(mx_, lens_))
                            s_ = np.add.reduceat(e_, st_)
                            p_ = e_ / np.repeat(s_, lens_)
                            wst = {k: np.add.reduceat(p_ * x, st_) for k, x in wparts.items()}
                            wst["H"] = mx_ + np.log(s_) - np.add.reduceat(p_ * (v + np.concatenate(lq2)), st_)
                        s = 0
                        for kk, (k, J) in enumerate(zip(ks2, Js2)):
                            e = s + len(J)
                            vv = v[s:e]
                            p = np.exp(vv - vv.max())
                            j = int(rng.choice(len(J), p=p / p.sum()))
                            self.sim_par[k] = int(J[j])
                            out.append((k, int(J[j]), int(self.ch.parent.at[k]), len(J), float(imatch[s + j]),
                                        float(ipop5[s + j]), float(imat5[s + j])))
                            if wel_w is not None:
                                wel.append([float(wst[c_][kk]) for c_ in wcols])
                            if save_rows:
                                saved.append(pd.DataFrame(
                                    {"choice_id": np.full(len(J), k, np.int32), "cand_id": J.astype(np.int32),
                                     "chosen": (np.arange(len(J)) == j).astype(np.int8),
                                     "log_q": lq2[kk].astype(np.float32), "fe": fe[s:e].astype(np.int16),
                                     **{c: Xf[s:e, i].astype(np.float32) for i, c in enumerate(self.feats)}}))
                            s = e
                        nsim += len(ks2)
                for k, o in zip(ks, ok):
                    if not o:  # no candidate left: keep the real parent
                        self.sim_par[k] = int(self.ch.parent.at[k])
            # apply the group
            for i in range(g0, g1):
                k = self.e_cid[i]
                if k < 0 or t <= self.t_start or check_months is not None:
                    p = int(self.e_par[i])
                else:
                    f0 = self.pair_first_of[k]
                    p = int(self.sim_par[f0]) if self.sim_par[f0] >= 0 else int(self.e_par[i])
                    if self.sim_par[k] < 0:
                        self.sim_par[k] = p
                self.add_edge(i, p)
            if time.time() - last_log > float(os.environ.get("GROW_LOG_S", 300)):
                log(f"{pd.Timestamp(t, unit='s').date()}: simulated {nsim:,} first choices")
                last_log = time.time()
        if check_months is not None:
            return checks
        rows = pd.concat(saved, ignore_index=True) if saved else None
        res = pd.DataFrame(out, columns=["choice_id", "sim_parent", "real_parent", "n_cands", "chosen_match",
                                         "chosen_ipop", "chosen_imatch"])
        if wel_w is not None:
            res[wcols] = np.array(wel, np.float64).reshape(len(res), len(wcols))
        return res, rows


def check(months):
    g = Grow()
    checks = g.run(check_months=months)
    R = pd.concat([c[0] for c in checks], ignore_index=True)
    S = pd.concat([c[1] for c in checks], ignore_index=True)
    res = []
    for f in g.feats:
        a, b = R[f].to_numpy(np.float64), S[f].to_numpy(np.float64)
        res.append(dict(feature=f, rows=len(a), agree=float(np.mean(np.isclose(a, b, atol=1e-4))),
                        max_abs_diff=float(np.max(np.abs(a - b))), mean_real=a.mean(), mean_sim=b.mean()))
    T = pd.DataFrame(res)
    print(T.to_string(), flush=True)
    (paths.TABLES / "v2").mkdir(parents=True, exist_ok=True)
    T.to_csv(paths.TABLES / "v2" / "v2_grow_check.csv", index=False)
    return T


def simulate(net, seed, save_rows, until=None, welfare=False, welfare_parts=False):
    g = Grow()
    od = WELPD if welfare_parts else WELD if welfare else MECHD if (until or net.startswith(("S5_", "H5_", "PH_", "R_", "NP_", "PW_", "PWQ_", "PWQ2_", "T_", "PFB_", "MIX"))) else OUTD  # W_* full runs: OUTD
    od.mkdir(parents=True, exist_ok=True)
    log(f"=== {net} seed {seed} until {until or 'end'}")
    res, rows = g.run(net=net, seed=seed, save_rows=save_rows, until=until, welfare=welfare, welfare_parts=welfare_parts)
    tag = f"{net}__{until or 'full'}__{seed}" if od in (MECHD, WELD, WELPD) else f"{net}_{seed}"
    res.to_parquet(od / f"{tag}.parquet", index=False)
    if rows is not None:
        rows.to_parquet(OUTD / f"{net}_{seed}_rows.parquet", index=False)
    log(f"{net} seed {seed}: {len(res):,} simulated choices; same parent as real {np.mean(res.sim_parent == res.real_parent):.3f}")


def collect():
    sys.path.insert(0, str(paths.REPO / "scripts"))
    from v2_networks import metrics
    from hfpa.v2data import write
    ch = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "t", "parent"]).set_index("choice_id")
    res = []
    files = sorted(glob.glob(str(OUTD / "*_[0-9].parquet")) + glob.glob(str(OUTD / "*_[0-9][0-9].parquet")))
    for f in files:
        net, seed = os.path.basename(f)[:-8].rsplit("_", 1)
        r = pd.read_parquet(f)
        res.append(dict(network=net, seed=int(seed), **metrics(r.sim_parent.to_numpy(), ch.t.loc[r.choice_id].to_numpy())))
    r = pd.read_parquet(files[0])
    res.append(dict(network="REAL", seed=0, **metrics(r.real_parent.to_numpy(), ch.t.loc[r.choice_id].to_numpy())))
    D = pd.DataFrame(res)
    order = {n: i for i, n in enumerate(["SF", "SF_NOMOM", "SF_CUM", "SUCC_POP", "SF_FE", "EST", "SUCC_FULL", "EST_FE",
                                         "REAL", "QF"])}
    S = D.groupby("network").agg(["mean", "std"])
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    S = S.drop(columns=["seed_mean", "seed_std"]).reset_index()
    S["n_seeds"] = D.groupby("network").size().reindex(S.network).to_numpy()
    S = S.sort_values("network", key=lambda s: s.map(order)).reset_index(drop=True)
    write(S, "v2_grow", "Growth networks with feedback on the full market (PPS candidate sets drawn from the simulated "
          "degrees; plan-A first adoptions; mean and SD over seeds)",
          "SF = popularity group, EST = all four groups (no-FE fit), QF = quality + match + externally explained FE; "
          "_FE = with hub FE (FE fit); SF_NOMOM / SF_CUM = popularity group re-estimated without momentum / with "
          "cumulative degree only. REAL = the observed first adoptions of the same events.")
    print(S.to_string())


def recovery():
    """Four-group Shapley re-estimated on the simulated choices of seed 0 (training period): does the
    decomposition recover the mechanism that grew the network?"""
    import torch
    from hfpa.features.groups import NAMES
    from hfpa.models.clogit import to_buckets
    from hfpa.v2data import shapley_fits, shares, write
    hold = pd.read_parquet(CDIR / "decisions.parquet", columns=["choice_id", "holdout"]).set_index("choice_id").holdout
    rec = []
    for net in ("SF", "QF", "EST"):
        f = OUTD / f"{net}_0_rows.parquet"
        if not f.exists():
            continue
        R = pd.read_parquet(f)
        R = R[~hold.reindex(R.choice_id).to_numpy()].reset_index(drop=True)
        feats = [c for c in R.columns if c not in ("choice_id", "cand_id", "chosen", "log_q", "fe") and R[c].std() > 0]
        D = to_buckets(R, feats)
        fits = shapley_fits(D, feats, log=None)
        for pname, part in [("four groups", None),
                            ("pop / fit / inertia", {"popularity": ["pop"], "fit (quality + match)": ["qual", "match"],
                                                     "inertia": ["inertia"]})]:
            sh, tot = shares(fits, list(GROUPS), part)
            for g, v in sh.items():
                rec.append(dict(network=net, partition=pname, group=NAMES.get(g, g), share=v["share"], total_gain=tot))
        log(f"recovery {net} done")
        del D
        torch.cuda.empty_cache()
    write(pd.DataFrame(rec), "v2_grow_recovery", "Share recovery on the growth networks with feedback (seed 0, "
          "training period): four-group Shapley re-estimated on the simulated choices and their PPS candidate sets")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", nargs="*")
    ap.add_argument("--net", choices=NETS + S5_NETS + H5_NETS + PH_NETS + PW_NETS + PWQ_NETS + PWQ2_NETS + PFB_NETS + WFE_NETS + TL_NETS + list(MIX_NETS))
    ap.add_argument("--ph-task", type=int, help="array id -> PH net id // n, seed id % n (n = --s5-nseeds)")
    ap.add_argument("--h5-task", type=int, help="array id -> H5 subset id // n, seed id % n (n = --s5-nseeds)")
    ap.add_argument("--until", help="stop after this month (YYYY-MM); output in grow/mech/")
    ap.add_argument("--s5-task", type=int, help="array id -> S5 subset id // n, seed id % n (n = --s5-nseeds)")
    ap.add_argument("--s5-nseeds", type=int, default=2)
    ap.add_argument("--nseeds", type=int, default=5, help="--task: seeds per network")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", type=int, help="array task id -> (net, seed): net = NETS[id // 5], seed = id % 5")
    ap.add_argument("--save-rows", action="store_true")
    ap.add_argument("--welfare", action="store_true", help="record the closed-loop logsum parts -> grow/wel/")
    ap.add_argument("--welfare-parts", action="store_true",
                    help="as --welfare, with E_p[B0] split by part (WEL_PART_COLS) -> grow/wel_parts/")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--recovery", action="store_true")
    a = ap.parse_args()
    if a.check is not None:
        check(a.check)
    elif a.collect:
        collect()
    elif a.recovery:
        recovery()
    else:
        if a.task is not None:
            a.net, a.seed = NETS[a.task // a.nseeds], a.task % a.nseeds
        if a.ph_task is not None:
            a.net, a.seed = PH_NETS[a.ph_task // a.s5_nseeds], a.ph_task % a.s5_nseeds
        if a.h5_task is not None:
            a.net, a.seed = H5_NETS[a.h5_task // a.s5_nseeds], a.h5_task % a.s5_nseeds
        if a.s5_task is not None:
            a.net, a.seed = S5_NETS[a.s5_task // a.s5_nseeds], a.s5_task % a.s5_nseeds
        simulate(a.net, a.seed, a.save_rows or (a.seed == 0 and a.net in ("SF", "QF", "EST") and not a.until), a.until,
                 a.welfare, a.welfare_parts)
