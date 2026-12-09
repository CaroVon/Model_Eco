"""Match-index robustness (2026-12-04): alternative match indices of the parents chosen in the closed loops.

Question: is "world 3 (fit only) chooses parents with a lower match index than world 2" a property of the choices or
of how the match index is built? The current index I_match = theta' x over six components (task_hist, lang_hist,
size_dist, ds_task, ds_lang, txt_sim; theta = plan-A no-FE coefficients, clogit.pkl) codes missing information as
numbers: no task / language / card -> 0 ("no match"), unknown size -> size_dist = 0 ("perfect match"). Models that
are rarely adopted have less metadata, and world 3 spreads its choices over them.

A saved closed-loop run (sim_parent of every simulated first choice) is REPLAYED through v2_grow.Grow's state updates
(degrees, author history, co-use index), so the chosen parent's features are computed at exactly the simulated state
(the author-history part of the demand differs across worlds; the dataset demand and the child's card do not).
Per choice it records:
  comps       the six components of the chosen parent (as in the run; m0 must equal the saved chosen_imatch)
  av_*        availability of each component: demand side and supply side both observed
              task_hist / lang_hist / size_dist: the author has an earlier parent (other than the candidate) with a
              known task / language / size and the candidate's is known; ds_task / ds_lang: the child's datasets give a
              demand profile (ds_has) and the candidate's task / language is known; txt_sim: both cards >= 5 tokens
  *_imp       the components with the candidate's (and history parents') missing task / language / size imputed from
              the nearest ancestor that has it (lineage edges; ancestors are older than the candidate, so nothing
              after the choice time is used)                                                         (M4-b)
  pct_*       --m3: within-market percentile of the chosen parent's index among a fresh (d+1) PPS candidate set
              drawn at the same simulated state, weights 1 / pi, ties at mid-rank                        (M3)
Indices built in --collect (per run, then mean / SD over seeds):
  M0 current index; M1 without txt_sim; M2 components one by one and an equal-weight index of the z-scored
  components (size_dist sign-flipped); M3 percentiles; M4-a sum_m theta_m E[x_m | available_m]; M4-b M0 on the
  imputed components; plus availability shares and quality of the chosen parents (bench_z, hub FE of K_HINGE_FE).

usage:
  python scripts/v2_match_robust.py --run PF_BASE_0 --frac 0.1 [--m3]     (run = file stem in grow/ or grow/mech/)
  python scripts/v2_match_robust.py --run real --frac 0.1 [--m3]
  python scripts/v2_match_robust.py --collect [--frac 0.1]     (-> results/tables/v2/v2m_match_robust[_f10])
  python scripts/v2_match_robust.py --figure --frac 0.1       (-> results/figures/v2/fig_match_robust_f10, fig_match_components_f10)
"""
import argparse
import glob
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_grow import CDIR, DAY, MECHD, OUTD, Grow, log  # noqa: E402

from hfpa import paths  # noqa: E402
from hfpa.features.groups import GROUPS, MIN_TOKENS  # noqa: E402
from hfpa.features.match import build_v2  # noqa: E402
from hfpa.features.text import row_cosine  # noqa: E402
from hfpa.v2data import write  # noqa: E402

COMPS = ["task_hist", "lang_hist", "size_dist", "ds_task", "ds_lang", "txt_sim"]
OUT = CDIR / "v2_mech" / "match_robust"
WORLD = {"W_POP": "1 popularity only", "PF_BASE": "2 all features", "W_FIT": "3 fit only", "W_FITX": "3x fit x k",
         "K_HINGE_FE": "2Q all features + hub FE", "PWQ_0.00__full": "3Q fit + hub FE (c = 0, self / habit kept)",
         "PWQ2_0.00__full": "3Q2 fit + external hub FE (c = 0, self / habit kept)",
         "PWQ2_1.00__full": "2Q2 all features + external hub FE", "real": "real"}


def author_keep(author, frac):
    """Nested author subsample: hash of the author code below frac (10% inside 25% inside 50%)."""
    h = (author.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32)
    return h.astype(np.float64) / 2 ** 32 < frac


def impute_lineage(A, nodes_birth):
    """Copy of A with task / lang / logp filled from the nearest ancestor that has them (one parent per child:
    finetune / adapter / quantized edges first, merges last; parents are older, so a pass in birth order suffices)."""
    E = pd.read_parquet(paths.PROCESSED / "edges" / "edges.parquet", columns=["child_idx", "parent_idx", "rel_type"])
    pri = E.rel_type.map({"finetune": 0, "adapter": 1, "quantized": 2, "merge": 3}).fillna(4)
    E = E.assign(pri=pri).sort_values(["child_idx", "pri"], kind="stable").drop_duplicates("child_idx")
    par = np.full(len(A["task"]), -1, np.int64)
    par[E.child_idx.to_numpy()] = E.parent_idx.to_numpy()
    task, lang, logp = A["task"].copy(), A["lang"].copy(), A["logp"].copy()
    before = (task >= 0).mean(), (lang != 0).mean(), np.isfinite(logp).mean()
    order = np.argsort(nodes_birth, kind="stable")
    # iterate along generations: a child takes its parent's value once the parent has one (vectorised per depth)
    for _ in range(30):
        c = order[par[order] >= 0]
        p = par[c]
        ch = 0
        m = (task[c] < 0) & (task[p] >= 0)
        task[c[m]] = task[p[m]]
        ch += m.sum()
        m = (lang[c] == 0) & (lang[p] != 0)
        lang[c[m]] = lang[p[m]]
        ch += m.sum()
        m = ~np.isfinite(logp[c]) & np.isfinite(logp[p])
        logp[c[m]] = logp[p[m]]
        ch += m.sum()
        if ch == 0:
            break
    after = (task >= 0).mean(), (lang != 0).mean(), np.isfinite(logp).mean()
    log(f"lineage imputation, share known (task, lang, size): {np.round(before, 3)} -> {np.round(after, 3)}")
    return {**A, "task": task, "lang": lang, "logp": logp}


class Replay(Grow):
    def __init__(self):
        super().__init__()
        Cf = pickle.load(open(CDIR / "v2_est" / "clogit.pkl", "rb"))
        coef = dict(zip(Cf["feats"], np.asarray(Cf["nofe"]["coef"])))
        assert set(COMPS) == set(GROUPS["match"]), GROUPS["match"]
        self.theta = np.array([coef[c] for c in COMPS])
        nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet", columns=["birth"])
        self.Aimp = impute_lineage(self.A, nodes.birth.to_numpy())

    # ------------------------------------------------------------ components of (choice, candidate) rows
    def comps(self, ks, Js, A, avail=False):
        cid = np.concatenate([np.full(len(J), k) for k, J in zip(ks, Js)])
        J = np.concatenate(Js).astype(np.int64)
        rows = pd.DataFrame({"choice_id": cid, "cand_id": J})
        M = build_v2(rows, self.ch, A, None, self.author, self.prof, self.cidx, hist=self.hist)
        kid = self.ch.child.loc[cid].to_numpy()
        ra, rb = self.crow[kid], self.prow[J]
        nt = np.minimum(self.ntc[kid], self.ntp[J])
        nt[(ra < 0) | (rb < 0)] = 0
        ok = nt >= 1
        sim = np.zeros(len(J), np.float32)
        if ok.any():
            sim[ok] = row_cosine(self.X, ra[ok], rb[ok])
        txt_ok = nt >= MIN_TOKENS
        X = np.column_stack([M[c].to_numpy(np.float64) for c in COMPS[:5]] + [np.where(txt_ok, sim, 0)])
        if not avail:
            return X, None
        # availability: supply side of the candidate, demand side of the author history / child's datasets
        t_ok, l_ok, s_ok = A["task"][J] >= 0, A["lang"][J] != 0, np.isfinite(A["logp"][J])
        dt, dl, ds_ = (np.zeros(len(J), bool) for _ in range(3))
        t = self.ch.t.loc[cid].to_numpy()
        for i in range(len(J)):
            ht, hp = self.hist.get(int(self.author[kid[i]]), (np.empty(0), np.empty(0, int)))
            H = np.unique(hp[ht < t[i]])
            H = H[H != J[i]]
            if len(H):
                dt[i] = (A["task"][H] >= 0).any()
                dl[i] = (A["lang"][H] != 0).any()
                ds_[i] = np.isfinite(A["logp"][H]).any()
        dds = M["ds_has"].to_numpy() > 0
        V = np.column_stack([t_ok & dt, l_ok & dl, s_ok & ds_, t_ok & dds, l_ok & dds, txt_ok])
        return X, V

    def measure(self, ks, simpar, t, rng, m3):
        J = simpar[ks]
        X, V = self.comps(ks, [np.array([j]) for j in J], self.A, avail=True)
        Xi, Vi = self.comps(ks, [np.array([j]) for j in J], self.Aimp, avail=True)
        R = {"choice_id": np.asarray(ks), "parent": J}
        for i, c in enumerate(COMPS):
            R[c], R[f"{c}_imp"], R[f"av_{c}"], R[f"av_{c}_imp"] = X[:, i], Xi[:, i], V[:, i], Vi[:, i]
        R["m0"], R["m0_imp"] = X @ self.theta, Xi @ self.theta
        if m3:
            cache, Js, lqs = {}, [], []
            for k in ks:
                Jc, lq = self.sample(int(self.ch.modality.at[k]), t, int(self.ch.author.at[k]), rng, cache)
                keep = Jc != simpar[k]
                Js.append(Jc[keep])
                lqs.append(lq[keep])
            nonempty = [len(x) > 0 for x in Js]
            pct = {n: np.full(len(ks), np.nan) for n in ("pct_m0", "pct_m1", "pct_m0_imp")}
            if any(nonempty):
                kk = [k for k, o in zip(ks, nonempty) if o]
                JJ = [x for x, o in zip(Js, nonempty) if o]
                Xc, _ = self.comps(kk, JJ, self.A)
                Xci, _ = self.comps(kk, JJ, self.Aimp)
                th1 = self.theta * (np.array(COMPS) != "txt_sim")
                s, pos = 0, np.flatnonzero(nonempty)
                for q, (Jc, lq) in zip(pos, zip(JJ, [l for l, o in zip(lqs, nonempty) if o])):
                    e = s + len(Jc)
                    w = np.exp(-lq.astype(np.float64))
                    for name, mc, m_ch in (("pct_m0", Xc[s:e] @ self.theta, R["m0"][q]),
                                           ("pct_m1", Xc[s:e] @ th1, X[q] @ th1),
                                           ("pct_m0_imp", Xci[s:e] @ self.theta, R["m0_imp"][q])):
                        pct[name][q] = (w[mc < m_ch - 1e-9].sum() + 0.5 * w[np.abs(mc - m_ch) <= 1e-9].sum()) / w.sum()
                    s = e
            R.update(pct)
        return pd.DataFrame(R)

    # ------------------------------------------------------------ replay of a saved run
    def replay(self, simpar, keep, m3=False, seed=0):
        self.reset()
        rng = np.random.default_rng(5000 + seed)
        starts = np.r_[0, np.flatnonzero(np.diff(self.e_t)) + 1]
        ends = np.r_[starts[1:], len(self.e_t)]
        out, last = [], time.time()
        for g0, g1 in zip(starts, ends):
            t = int(self.e_t[g0])
            while self.recq and self.recq[0][0] <= t - 30 * DAY:
                _, p = self.recq.popleft()
                self.rec[p] -= 1
            if t > self.t_start:
                ks = [int(self.e_cid[i]) for i in range(g0, g1) if self.e_cid[i] >= 0
                      and self.sim_choice[self.e_cid[i]] and keep[self.e_cid[i]] and simpar[self.e_cid[i]] >= 0]
                if ks:
                    out.append(self.measure(ks, simpar, t, rng, m3))
            for i in range(g0, g1):
                k = self.e_cid[i]
                if k < 0 or t <= self.t_start:
                    p = int(self.e_par[i])
                else:
                    f0 = self.pair_first_of[k]
                    p = int(simpar[f0]) if simpar[f0] >= 0 else int(self.e_par[i])
                self.add_edge(i, p)
            if time.time() - last > 300:
                log(f"{pd.Timestamp(t, unit='s').date()}: {sum(len(x) for x in out):,} choices measured")
                last = time.time()
        return pd.concat(out, ignore_index=True)


def run_file(run):
    for f in (OUTD / f"{run}.parquet", MECHD / f"{run}.parquet"):
        if f.exists():
            return f
    raise FileNotFoundError(run)


def main_run(run, frac, m3):
    g = Replay()
    n = len(g.pair_first_of)
    simpar = np.full(n, -1, np.int64)
    if run == "real":
        S = np.flatnonzero(g.sim_choice)
        simpar[S] = g.ch.parent.loc[S].to_numpy()
        saved = None
    else:
        saved = pd.read_parquet(run_file(run))
        simpar[saved.choice_id.to_numpy()] = saved.sim_parent.to_numpy()
    keep = np.zeros(n, bool)
    cids = g.ch.choice_id.to_numpy()
    keep[cids] = author_keep(g.ch.author.to_numpy(), frac)
    log(f"replay {run}: frac {frac}, {(keep & g.sim_choice & (simpar >= 0)).sum():,} choices, m3 {m3}")
    D = g.replay(simpar, keep, m3=m3, seed=0)
    if saved is not None and "chosen_imatch" in saved:
        chk = D.merge(saved[["choice_id", "chosen_imatch"]], on="choice_id")
        err = np.abs(chk.m0 - chk.chosen_imatch).max()
        log(f"check m0 vs saved chosen_imatch: max abs diff {err:.2e} over {len(chk):,} choices")
        D["chosen_imatch_saved"] = D.choice_id.map(saved.set_index("choice_id").chosen_imatch)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_parquet(OUT / f"{run}__f{frac}{'__m3' if m3 else ''}.parquet", index=False)
    log(f"saved {len(D):,} rows")


# ------------------------------------------------------------ collect
def z_moments():
    """Market moments of the components (1 / pi weighted training candidate rows, every 6th month file)."""
    fs = [f for f in sorted(glob.glob(str(CDIR / "feats" / "*.parquet"))) if not f.endswith(".notext.parquet")]
    m = []
    for f in fs[::6]:
        x = pd.read_parquet(f, columns=COMPS + ["log_q", "author_reuse"])
        x = x[x.author_reuse == 0]
        m.append(x)
    x = pd.concat(m, ignore_index=True)
    w = np.exp(-x.log_q.to_numpy(np.float64))
    mu = {c: np.average(x[c], weights=w) for c in COMPS}
    sd = {c: np.sqrt(np.average((x[c] - mu[c]) ** 2, weights=w)) for c in COMPS}
    return mu, sd


def fe_ids():
    """node -> hub FE id (1..500, 0 = no hub), read from the candidate rows (hubs are in almost every PPS set)."""
    fe_id = np.zeros(1_860_413, np.int64)
    fs = [f for f in sorted(glob.glob(str(CDIR / "feats" / "*.parquet"))) if not f.endswith(".notext.parquet")]
    for f in fs[::-1]:
        y = pd.read_parquet(f, columns=["cand_id", "fe"])
        y = y[y.fe > 0]
        fe_id[y.cand_id.to_numpy()] = y.fe.to_numpy()
        if (fe_id > 0).sum() >= 500:
            break
    log(f"hub FE ids: {(fe_id > 0).sum()} hubs")
    return fe_id


STEM = re.compile(r"^(?P<run>.+)__f(?P<frac>[0-9.]+)(?P<m3>__m3)?$")


def world_of(stem):
    run = STEM.match(stem)["run"]
    if run == "real":
        return "real", run
    for key in sorted(WORLD, key=len, reverse=True):
        if run.startswith(key):
            return WORLD[key], run
    if run.startswith(("PW_F1_", "PWQ_")):
        return run.rsplit("__", 1)[0], run
    return run, run


def main_collect(frac=None):
    Cf = pickle.load(open(CDIR / "v2_est" / "clogit.pkl", "rb"))
    coef = dict(zip(Cf["feats"], np.asarray(Cf["nofe"]["coef"])))
    theta = np.array([coef[c] for c in COMPS])
    mu, sd = z_moments()
    sign = np.array([-1.0 if c == "size_dist" else 1.0 for c in COMPS])
    fe_coef = np.asarray(pickle.load(open(CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))["K_HINGE_FE"]["fe"])  # [0] = no hub
    fe_id = fe_ids()
    B = pd.read_parquet(paths.PROCESSED / "nodes" / "bench.parquet")
    bz = pd.Series(B.bench_z.to_numpy(), index=B.node.to_numpy())
    rows = []
    for f in sorted(glob.glob(str(OUT / "*.parquet"))):
        stem = Path(f).stem
        fr = float(STEM.match(stem)["frac"])
        if frac is not None and abs(fr - frac) > 1e-9:
            continue
        D = pd.read_parquet(f)
        world, run = world_of(stem)
        X = D[COMPS].to_numpy()
        Xi = D[[f"{c}_imp" for c in COMPS]].to_numpy()
        Vv = D[[f"av_{c}" for c in COMPS]].to_numpy().astype(bool)
        r = dict(world=world, run=run, frac=fr, m3="__m3" in stem, choices=len(D),
                 M0=D.m0.mean(), M1=(X @ (theta * (np.array(COMPS) != "txt_sim"))).mean(),
                 M1_txt_only=(X[:, COMPS.index("txt_sim")] * theta[COMPS.index("txt_sim")]).mean(),
                 M2_eq=(((X - np.array([mu[c] for c in COMPS])) / np.array([sd[c] for c in COMPS])) * sign).mean(1).mean(),
                 M4a=sum(theta[i] * X[Vv[:, i], i].mean() for i in range(len(COMPS)) if Vv[:, i].any()),
                 M4b=D.m0_imp.mean())
        for i, c in enumerate(COMPS):
            r[f"x_{c}"] = X[:, i].mean()
            r[f"xa_{c}"] = X[Vv[:, i], i].mean() if Vv[:, i].any() else np.nan
            r[f"av_{c}"] = Vv[:, i].mean()
            r[f"xi_{c}"] = Xi[:, i].mean()
        if "pct_m0" in D:
            r.update(M3_m0=D.pct_m0.mean(), M3_m1=D.pct_m1.mean(), M3_m0_imp=D.pct_m0_imp.mean())
        r["q_bench_cov"] = D.parent.isin(bz.index).mean()
        r["q_hubfe"] = fe_coef[fe_id[D.parent.to_numpy()]].mean()
        r["q_hub_share"] = (fe_id[D.parent.to_numpy()] > 0).mean()
        if "chosen_imatch_saved" in D:
            r["check_m0"] = np.abs(D.m0 - D.chosen_imatch_saved).max()
        rows.append(r)
    T = pd.DataFrame(rows)
    num = [c for c in T.columns if c not in ("world", "run", "frac", "m3")]
    S = T.groupby(["world", "frac", "m3"])[num].agg(["mean", "std"])
    S.columns = [f"{a}_{b}" if b == "std" else a for a, b in S.columns]
    S["seeds"] = T.groupby(["world", "frac", "m3"]).size()
    S = S.reset_index()
    keep_sd = {"M0", "M1", "M2_eq", "M4a", "M4b", "M3_m0", "M3_m1", "M3_m0_imp"}
    S = S[[c for c in S.columns if not c.endswith("_std") or c[:-4] in keep_sd]]
    tag = "" if frac is None else f"_f{int(round(frac * 100))}"
    write(S, f"v2m_match_robust{tag}",
          "Match-index robustness: alternative match indices of the parents chosen in the closed-loop worlds",
          "Replay of saved closed loops at the simulated state. M0 = current index (plan-A no-FE match weights); M1 = "
          "without txt_sim; M2_eq = equal-weight mean of the z-scored components (market moments, size_dist "
          "sign-flipped); M3_* = within-market percentile of the chosen parent (fresh PPS set, 1/pi weights); M4a = "
          "sum of theta_m x mean of component m where both sides are observed; M4b = M0 with the supply side imputed "
          "from the lineage. x_* = component means, xa_* = means where available, av_* = availability shares, xi_* = "
          "imputed means. q_* = quality of the chosen parents (bench_z coverage, mean hub FE of K_HINGE_FE, hub share). "
          "*_std = SD over seeds; frac = nested author subsample.")
    return S


# ------------------------------------------------------------ figures (one pair per tier)
ORDER = ["1 popularity only", "2 all features", "3 fit only", "3x fit x k", "2Q all features + hub FE",
         "3Q fit + hub FE (c = 0, self / habit kept)", "real"]
LABEL = {"1 popularity only": "1: popularity only", "2 all features": "2: all features", "3 fit only": "3: fit only",
         "3x fit x k": "3x: fit $\\times k$", "2Q all features + hub FE": "2Q: all + hub FE",
         "3Q fit + hub FE (c = 0, self / habit kept)": "3Q: fit + hub FE",
         "3Q2 fit + external hub FE (c = 0, self / habit kept)": "3Q2: fit + external FE",
         "2Q2 all features + external hub FE": "2Q2: all + external FE", "real": "Real choices"}
INDICES = [("M0", "M0 current index"), ("M1", "M1 without txt_sim"), ("M2_eq", "M2 equal-weight z"),
           ("M3_m0", "M3 percentile in market"), ("M4a", "M4-a where available"), ("M4b", "M4-b lineage-imputed"),
           ("M3_m0_imp", "M3 percentile, imputed")]


def main_figure(frac):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(paths.REPO / "scripts"))
    from paper_figures_kernel import C, INK, MUTED, W
    col = {ORDER[0]: C[0], ORDER[1]: C[2], ORDER[2]: C[3], ORDER[3]: C[1], ORDER[4]: C[2], ORDER[5]: C[3], ORDER[6]: INK}
    hatch = {ORDER[4]: "////", ORDER[5]: "////"}
    tag = f"_f{int(round(frac * 100))}"
    S = pd.read_csv(paths.TABLES / "v2" / f"v2m_match_robust{tag}.csv")
    S = S[S.world.isin(ORDER)].set_index("world").reindex([w for w in ORDER if w in set(S.world)])
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                         "axes.axisbelow": True, "pdf.fonttype": 42})
    out = paths.FIGURES / "v2"
    out.mkdir(parents=True, exist_ok=True)

    def bars(ax, vals, sds, title, ref=None):
        y = np.arange(len(S))
        for i, w in enumerate(S.index):
            ax.barh(i, vals[w], height=0.64, color=col[w], alpha=0.55 if w == "real" else 0.9,
                    hatch=hatch.get(w), edgecolor="white", linewidth=0.0)
            if sds is not None and np.isfinite(sds.get(w, np.nan)):
                ax.errorbar(vals[w], i, xerr=sds[w], fmt="none", ecolor=INK, lw=0.7, capsize=1.5)
        if ref is not None:
            ax.axvline(ref, color=MUTED, lw=0.7, ls=":")
        ax.set_title(title, fontsize=7, loc="left")
        ax.grid(axis="x")
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[w] for w in S.index], fontsize=6.5)
        ax.invert_yaxis()

    # 1. the indices, one small multiple each; dotted line = world 2
    fig, axes = plt.subplots(2, 4, figsize=(W * 1.45, 3.6), sharey=True)
    axes = axes.ravel()
    for ax, (m, t) in zip(axes, INDICES):
        if m not in S:
            ax.set_visible(False)
            continue
        sd = S.get(f"{m}_std")
        bars(ax, S[m], sd, t, ref=S[m].get("2 all features"))
    ax = axes[len(INDICES)]
    bars(ax, S["av_txt_sim"], None, "Share with card text (both >= 5 tokens)")
    fig.suptitle(f"Match indices of the chosen parents by world (author subsample {frac:.0%}; whisker = SD over seeds)",
                 fontsize=7.5, x=0.01, ha="left")
    fig.tight_layout(w_pad=0.5, h_pad=0.9)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_match_robust{tag}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)

    # 2. the six components: mean (bar) and mean where available (dot), availability share in the title row below
    fig, axes = plt.subplots(2, 6, figsize=(W * 1.6, 3.6), sharey=True)
    for j, c in enumerate(COMPS):
        ax = axes[0, j]
        bars(ax, S[f"x_{c}"], None, f"{c}: mean" + (" (↓ closer)" if c == "size_dist" else ""))
        for i, w in enumerate(S.index):
            ax.plot(S[f"xi_{c}"][w], i, "o", ms=3, mfc="white", mec=INK, mew=0.8)
        ax = axes[1, j]
        bars(ax, S[f"av_{c}"], None, f"{c}: share available")
        ax.set_xlim(0, 1)
    h = axes[0, 0].plot([], [], "o", ms=3, mfc="white", mec=INK, mew=0.8)[0]
    fig.legend([h], ["dot = mean with the supply side lineage-imputed (M4-b)"], frameon=False, fontsize=6.5,
               loc="upper right")
    fig.suptitle(f"Match components of the chosen parents by world (author subsample {frac:.0%})", fontsize=7.5,
                 x=0.01, ha="left")
    fig.tight_layout(w_pad=0.4, h_pad=0.9)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_match_components{tag}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    log(f"figures -> {out}/fig_match_robust{tag}, fig_match_components{tag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--frac", type=float, help="nested author subsample (run: required; collect: one tier only)")
    ap.add_argument("--m3", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--figure", action="store_true", help="figures of one tier (--frac), after --collect --frac")
    a = ap.parse_args()
    if a.collect:
        main_collect(a.frac)
    elif a.figure:
        main_figure(a.frac)
    else:
        main_run(a.run, a.frac, a.m3)
