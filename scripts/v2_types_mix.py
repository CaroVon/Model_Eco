"""What the popularity weight means and how it works (2026-12-22, approved: "3项实验全跑"). Section 7 follow-up.

World 3 is always "fit + quality", with quality Q0 (benchmark only, lower bound), Q2 (+ externally explained hub FE)
or Q3 (+ all hub FE, upper bound).

1. Type worlds in the closed loop with welfare: TF_NOV / TF_EXP / TF_ORG (everyone chooses with one author type's
   full-sample fit) rerun with v2_grow.py --welfare-parts; developer welfare against today (PW_F1_1.00, the same
   Q0-family decision model) under the paper and the symmetric valuation, as v2_welfare_decomp._closed_parts.
2. Static vs feedback along the popularity weight c: the replay at the real states (every real choice on its real PPS
   candidate set, no feedback) for the families Q0 (K_HINGE; = PW_F1_c), Q2 (K_HINGE + explained hub FE; = PWQ2_c)
   and Q3 (K_HINGE_FE + all hub FE; = PWQ_c): aggregate choice probability -> top-10 share, new-model share (parents
   younger than 90 days), effective parents, share of the choice probability by the candidate's adoptions, mean
   within-set entropy. Compared with the closed-loop scans (v2m_popweight).
3. Mixed-type closed loop (v2_grow.py MIX_*): every choice uses its author's type model; composition counterfactuals
   move a share of one type's choices to another type's model. Composition-weighted popularity weight
   c_mix = sum_t share_t c_t, with c_t from the placement of the type models on the (c, f) plane (v2m_types_fit_full),
   compared with the uniform scan at c_mix.

--part check    MIX_ALLN / MIX_ALLO (test horizon) reproduce TF_NOV / TF_ORG choice by choice; the --welfare-parts rerun
                of TF_* reproduces the earlier TF_* runs
--part replay   (2) -> v2x_mech_replay_<frac>
--part collect  (1) + (3) -> v2x_types_closed (market, composition, c_mix, scan prediction; by horizon),
                v2x_types_welfare (d_W against today)
--part figs     fig_types_scan_<horizon>, fig_mech_chain_<frac>, fig_types_frontier
"""
import argparse
import glob
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_experience as VX  # noqa: E402
from hfpa import paths  # noqa: E402
from hfpa.v2data import load_rows, write  # noqa: E402

T = paths.TABLES / "v2"
FIG = Path(os.environ.get("TYPES_FIG", str(paths.FIGURES / "v2")))  # override: shared disk over quota
GROW = VX.CDIR / "v2_est" / "grow"
WELPD = GROW / "wel_parts"
CS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
TF = {"TF_NOV": "novice individuals", "TF_EXP": "experienced individuals", "TF_ORG": "organizations"}
MIXN = ["MIX", "MIX_N2E50", "MIX_N2E", "MIX_N2O", "MIX_E2N"]
MIXLAB = {"MIX": "real composition", "MIX_N2E50": "half of novices choose as experienced",
          "MIX_N2E": "novices choose as experienced", "MIX_N2O": "novices choose as organizations",
          "MIX_E2N": "experienced choose as novices"}
DBINS = [(-1, 0, "0"), (1, 9, "1-9"), (10, 99, "10-99"), (100, 999, "100-999"), (1000, np.inf, "1000+")]
AT_GROUPS = {"indiv_light": "novice individuals", "indiv_mid": "experienced individuals",
             "indiv_heavy": "experienced individuals", "org_other": "organizations",
             "org_redistributor": "organizations", "org_major": "organizations"}


def author_types():
    return pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(AT_GROUPS)


def placement():
    """c_t, f_t of the full-sample type fits on the (c, f) plane (v2m_types_fit_full)."""
    P = pd.read_csv(T / "v2m_types_fit_full.csv")
    P = P[P.scenario.isin(TF)].set_index("scenario")
    return {TF[n]: (float(P.at[n, "c_ols"]), float(P.at[n, "f_ols"]), float(P.at[n, "r2"])) for n in TF}


# ---------------------------------------------------------------- (2) replay along c
def part_replay(fracs, seeds):
    import v2_mech as VM
    from v2_explore import subsample
    rows, ch = load_rows(VX.SPEC, "planA")
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(VM.HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(VX.CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))
    qx_all = np.load(VX.CDIR / "v2_mech" / "q_ext_hinge.npy")
    for fr in fracs:
        out = []
        for sd in seeds:
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            rs = lambda x: np.add.reduceat(x, starts)
            lq = R.log_q.to_numpy(np.float64)
            cand = R.cand_id.to_numpy()
            young = (np.expm1(R.log_age.to_numpy(np.float64)) < 90).astype(np.float64)
            d = np.where(R.has_deg.to_numpy() > 0, np.rint(np.exp(R.log_deg.to_numpy(np.float64))), 0)
            dbin = {lab: ((d >= lo) & (d <= hi)).astype(np.float64) for lo, hi, lab in DBINS}
            fid = R.fe.to_numpy()
            fam = {}
            for name, key, fe in (("Q0", "K_HINGE", None), ("Q2", "K_HINGE", qx_all), ("Q3", "K_HINGE_FE", "own")):
                M = K[key]
                feats = list(M["feats"])
                coef = dict(zip(feats, M["coef"]))
                X = R[feats].to_numpy(np.float64)
                w0 = VM.replay_weights(feats, coef, 0.0, 1.0)
                ws = VM.replay_weights(feats, coef, 1.0, 1.0) - w0
                base = X @ w0 + (0.0 if fe is None else (np.asarray(M["fe"], np.float64)[fid] if isinstance(fe, str) else fe[fid]))
                fam[name] = (base, X @ ws)
                del X
            for name, (base, soc) in fam.items():
                # popularity rank inside the set: candidate with the highest social index
                mxs = np.repeat(np.maximum.reduceat(soc, starts), lens)
                top1 = (soc >= mxs - 1e-12).astype(np.float64)
                top1 = top1 / np.repeat(rs(top1), lens)
                for c in CS:
                    vd = base + c * soc
                    v = vd - lq
                    mx = np.maximum.reduceat(v, starts)
                    e = np.exp(v - np.repeat(mx, lens))
                    s = rs(e)
                    p = e / np.repeat(s, lens)
                    agg = pd.Series(p).groupby(cand).sum().to_numpy()
                    agg = agg / agg.sum()
                    srt = np.sort(agg)[::-1]
                    Hs = mx + np.log(s) - rs(p * vd)
                    out.append(dict(frac=fr, seed=sd, family=name, c=c, choices=len(starts),
                                    eff_replay=float(np.exp(-(agg[agg > 0] * np.log(agg[agg > 0])).sum())),
                                    top10_replay=float(srt[:10].sum()), young90_replay=float(rs(p * young).mean()),
                                    p_top_pop=float(rs(p * top1).mean()), H_within=float(Hs.mean()),
                                    **{f"mass_d{lab}": float(rs(p * m).mean()) for lab, m in dbin.items()}))
                VX.log(f"replay {fr} {sd} {name} done")
            del R, fam
        O = pd.DataFrame(out)
        if fr >= 1:  # Q0 at c = 1 must reproduce the earlier full-sample replay (v2m_replay_welfare_b_full, F1)
            B = pd.read_csv(T / "v2m_replay_welfare_b_full.csv")
            b = B[(B.scenario == "F1") & (B.c.astype(str) == "1.0")].iloc[0]
            o = O[(O.family == "Q0") & (O.c == 1.0) & (O.seed == seeds[0])].iloc[0]
            for k in ("eff_replay", "top10_replay", "young90_replay"):
                assert abs(o[k] / b[k] - 1) < 1e-3, (k, o[k], b[k])
            print("Q0 replay at c = 1 reproduces v2m_replay_welfare_b_full")
        write(O, f"v2x_mech_replay_{fr:g}", "Replay at the real states along the popularity weight (no feedback)",
              "Every real plan-A choice on its real PPS candidate set and real state; V^d = B0 + c Soc (Q0: K_HINGE; "
              "Q2: K_HINGE + explained hub FE; Q3: K_HINGE_FE + all hub FE), as the closed-loop scans PW_F1_c / PWQ2_c "
              "/ PWQ_c. Aggregate choice probability -> eff_replay (exp entropy), top10_replay, young90_replay "
              "(parents younger than 90 days); mass_d<bin> = share of the choice probability on candidates with that "
              "many adoptions; p_top_pop = probability on the set's most popular candidate (highest Soc); H_within = "
              "mean within-set entropy term ln sum exp(V^d - ln pi) - E_p[V^d].")


# ---------------------------------------------------------------- (1) + (3) closed loop
def mix_labels(net, ch, AT):
    """As v2_grow.Grow.mix_labels, on the decisions table: type index per choice_id."""
    from v2_grow import MIX_NETS, MIX_SEED, MIX_TYPES
    ids = ch.choice_id.to_numpy()
    g = AT.reindex(ch.author.to_numpy()).map({t: i for i, t in enumerate(MIX_TYPES)}).to_numpy()
    lab = np.full(int(ids.max()) + 1, -1, np.int64)
    lab[ids] = np.nan_to_num(np.asarray(g, np.float64), nan=-1).astype(np.int64)
    spec = MIX_NETS[net]
    if spec is not None and spec[0] == "all":
        lab[:] = spec[1]
    elif spec is not None:
        fr, to, share = spec
        u = np.random.default_rng(MIX_SEED).random(len(lab))
        lab[(lab == fr) & (u < share)] = to
    return lab


def part_check():
    """MIX_ALL<N|O> on the test horizon = TF_NOV / TF_ORG (earlier full runs) choice by choice; TF_* reruns with
    --welfare-parts = the earlier TF_* runs."""
    rec = []
    for mix, tf in (("MIX_ALLN", "TF_NOV"), ("MIX_ALLO", "TF_ORG")):
        for f in sorted(glob.glob(str(GROW / "mech" / f"{mix}__*__*.parquet")) + sorted(glob.glob(str(WELPD / f"{mix}__*__*.parquet")))):
            _, until, sd = os.path.basename(f)[:-8].split("__")
            a = pd.read_parquet(f, columns=["choice_id", "sim_parent"])
            b = pd.read_parquet(GROW / f"{tf}_{sd}.parquet", columns=["choice_id", "sim_parent"]).set_index("choice_id")
            same = a.sim_parent.to_numpy() == b.sim_parent.reindex(a.choice_id).to_numpy()
            rec.append(dict(check=f"{mix} vs {tf}", until=until, seed=int(sd), choices=len(a), identical=float(same.mean())))
    for tf in TF:
        for f in sorted(glob.glob(str(WELPD / f"{tf}__full__*.parquet"))):
            sd = os.path.basename(f)[:-8].split("__")[2]
            a = pd.read_parquet(f, columns=["choice_id", "sim_parent"])
            b = pd.read_parquet(GROW / f"{tf}_{sd}.parquet", columns=["choice_id", "sim_parent"])
            same = len(a) == len(b) and bool((a.choice_id.to_numpy() == b.choice_id.to_numpy()).all())
            rec.append(dict(check=f"{tf} rerun vs earlier", until="full", seed=int(sd), choices=len(a),
                            identical=float((a.sim_parent.to_numpy() == b.sim_parent.to_numpy()).mean()) if same else np.nan))
    D = pd.DataFrame(rec)
    print(D.to_string())
    write(D, "v2x_types_check", "Checks of the mixed-type closed loop",
          "identical = share of simulated choices with the same parent as the reference run (must be 1).")
    return D


def market(par, t, birth, org):
    from v2_networks import metrics
    m = metrics(par, t)
    return dict(gini=m["gini"], eff_parents=m["eff_parents"], top10=m["top10"], turnover=m["turnover"],
                org_top10=metrics(org[par], t)["top10"], young90=float(np.mean((t - birth[par]) < 90 * 86400)))


def part_collect():
    nodes = pd.read_parquet(paths.PROCESSED / "nodes" / "nodes.parquet", columns=["root", "author", "birth"])
    org = pd.factorize(nodes.author)[0][nodes.root.to_numpy()]
    birth = nodes.birth.to_numpy(np.float64)
    ch = pd.read_parquet(VX.CDIR / "decisions.parquet", columns=["choice_id", "t", "author"])
    tch = ch.set_index("choice_id").t
    AT = author_types()
    PL = placement()
    cvec = np.array([PL[t][0] for t in VX.GN])
    fvec = np.array([PL[t][1] for t in VX.GN])
    real_lab = mix_labels("MIX", ch, AT)
    rec = []
    pats = [("scan", f"PW_F1_{c:.2f}") for c in CS] + [("type", n) for n in TF] + [("mix", n) for n in MIXN]
    end03 = pd.Timestamp("2024-04-01", tz="UTC").timestamp()
    for kind, net in pats:
        # full-horizon runs (wel_parts), else the test runs to 2024-03; every run also gives the 2024-03 horizon
        full = {os.path.basename(f)[:-8].split("__")[2]: f for f in glob.glob(str(WELPD / f"{net}__full__*.parquet"))}
        test = {os.path.basename(f)[:-8].split("__")[2]: f for f in glob.glob(str(WELPD / f"{net}__2024-03__*.parquet"))}
        if kind == "type":  # earlier TF_* runs without welfare parts (identical markets) for seeds not rerun yet
            full = {f[:-8].rsplit("_", 1)[1]: str(GROW / f) for f in os.listdir(GROW)
                    if f.startswith(net + "_") and f[len(net) + 1:-8].isdigit()} | full
        if kind == "scan":  # earlier popularity-weight runs to 2024-03 (grow/mech) for seeds without a full run
            test |= {os.path.basename(f)[:-8].split("__")[2]: f for f in glob.glob(str(GROW / "mech" / f"{net}__2024-03__*.parquet"))}
        files = [(sd, f, True) for sd, f in full.items()] + [(sd, f, False) for sd, f in test.items() if sd not in full]
        for sd, f, is_full in sorted(files):
            r0 = pd.read_parquet(f, columns=["choice_id", "sim_parent", "real_parent"])
            t0 = tch.reindex(r0.choice_id).to_numpy()
            for until in (["2024-03", "full"] if is_full else ["2024-03"]):
                keep = t0 < end03 if until == "2024-03" else np.ones(len(r0), bool)
                r, t = r0[keep], t0[keep]
                if kind == "type":
                    lab = np.full(len(r), VX.GN.index(TF[net]))
                elif kind == "mix":
                    lab = mix_labels(net, ch, AT)[r.choice_id.to_numpy()]
                else:
                    lab = None
                sh = np.bincount(lab, minlength=3) / len(lab) if lab is not None else np.full(3, np.nan)
                rec.append(dict(kind=kind, network=net, until=until, seed=int(sd), choices=len(r), source=os.path.basename(f),
                                **market(r.sim_parent.to_numpy(), t, birth, org),
                                **{f"share_{g.split()[0]}": float(s) for g, s in zip(VX.GN, sh)},
                                c_mix=float(sh @ cvec) if lab is not None else np.nan,
                                f_mix=float(sh @ fvec) if lab is not None else np.nan))
                if kind == "scan" and net == "PW_F1_1.00" and sd == "0":
                    rl = real_lab[r.choice_id.to_numpy()]
                    shr = np.bincount(rl[rl >= 0], minlength=3) / (rl >= 0).sum()
                    rec.append(dict(kind="real", network="REAL", until=until, seed=0, choices=len(r), source="real",
                                    **market(r.real_parent.to_numpy(), t, birth, org),
                                    **{f"share_{g.split()[0]}": float(s) for g, s in zip(VX.GN, shr)},
                                    c_mix=float(shr @ cvec), f_mix=float(shr @ fvec)))
        VX.log(f"collect {net}")
    D = pd.DataFrame(rec)
    meas = ["gini", "eff_parents", "top10", "turnover", "org_top10", "young90"]
    S = D.groupby(["kind", "network", "until"], sort=False).agg(
        n_seeds=("seed", "nunique"), **{f"{m}": (m, "mean") for m in meas}, **{f"{m}_sd": (m, "std") for m in meas},
        **{k: (k, "mean") for k in ["share_novice", "share_experienced", "share_organizations", "c_mix", "f_mix"]}).reset_index()
    # prediction of the uniform scan at c_mix (Q0, fit x 1), same horizon
    for until in S.until.unique():
        sc = S[(S.kind == "scan") & (S.until == until)].copy()
        if len(sc) < 3:
            continue
        sc["c"] = sc.network.str[6:].astype(float)
        sc = sc.sort_values("c")
        sel = (S.until == until) & S.c_mix.notna()
        for m in meas:
            y = np.log(sc[m].to_numpy()) if m == "eff_parents" else sc[m].to_numpy()
            pr = np.interp(S.loc[sel, "c_mix"].to_numpy(), sc.c.to_numpy(), y)
            S.loc[sel, f"{m}_scan_at_cmix"] = np.exp(pr) if m == "eff_parents" else pr
    write(S, "v2x_types_closed", "Type worlds and mixed-type closed loops against the popularity-weight scan (Q0)",
          "kind: scan = PW_F1_c (fit x 1); type = TF_* (everyone with one type's model); mix = MIX_* (each choice with "
          "its author's type model; counterfactuals relabel a share of one type's choices); real = observed first "
          "adoptions. share_* = share of simulated choices made with each type's model; c_mix / f_mix = share-weighted "
          "placement of the type models (v2m_types_fit_full: c_t, f_t). *_scan_at_cmix = the uniform scan interpolated "
          "at c_mix (effective parents in logs). young90 = share of first adoptions to parents younger than 90 days; "
          "org_top10 = top-10 share of lineage owners; turnover = quarterly top-10 replacement.")
    # welfare against today (PW_F1_1.00) under both valuations
    import v2_welfare_decomp as WD
    Dw, Sv, W = WD._closed_parts()
    nets = set(Dw.index.get_level_values("network"))
    seeds = sorted(Dw.index.get_level_values("seed").unique())
    out = []
    today = "PW_F1_1.00"
    for tier in ("Q0", "Q2", "Q3"):
        cells = {g: [g] for g in WD.GROUPS} | {"population (type estimates)": VX.GN}
        for cell, gs in cells.items():
            if any((tier, g) not in Sv.index for g in gs):
                continue
            for kind, net in pats:
                if net not in nets:
                    continue
                for val in ("paper", "symmetric"):
                    dw = []
                    for sd in seeds:
                        if (net, sd, gs[0]) not in Dw.index or (today, sd, gs[0]) not in Dw.index:
                            continue
                        num = sum(Dw.loc[(net, sd, g)].choices * (W(Dw.loc[(net, sd, g)], tier, g, val)
                                                                  - W(Dw.loc[(today, sd, g)], tier, g, val)) for g in gs)
                        dw.append(num / sum(Dw.loc[(net, sd, g)].choices for g in gs))
                    e0 = np.mean([Dw.loc[(today, s, "all")].eff_parents for s in seeds if (today, s, "all") in Dw.index])
                    e1 = np.mean([Dw.loc[(net, s, "all")].eff_parents for s in seeds if (net, s, "all") in Dw.index])
                    out.append(dict(tier=tier, cell=cell, kind=kind, network=net, valuation=val, d_W=float(np.mean(dw)),
                                    d_W_sd=float(np.std(dw, ddof=1)) if len(dw) > 1 else np.nan, n_seeds=len(dw),
                                    eff_parents=e1, d_log_eff=float(np.log(e1 / e0))))
    O = pd.DataFrame(out)
    write(O, "v2x_types_welfare", "Developer welfare of the type worlds and mixed-type closed loops (closed loop, full horizon)",
          "d_W = W(network) - W(today = PW_F1_1.00), utils per decision, mean (SD) over seeds; all networks are Q0-family "
          "decision models; tier = how quality is valued (Q0 benchmark; Q2 + explained hub FE; Q3 + all hub FE), as "
          "v2_welfare_decomp._closed_parts (paper: popularity at c_e; symmetric: every index at its surviving share). "
          "Popularity grown in the loop credited at c_e.")
    return S, O


# ---------------------------------------------------------------- figures
INK, MUTED, GRID = "#1f1f1d", "#5c5b57", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#eb6834"
TMARK = {"organizations": ("s", "organizations"), "experienced individuals": ("D", "experienced"),
         "novice individuals": ("^", "novices")}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "axes.titlesize": 7, "axes.titlelocation": "left", "legend.fontsize": 6.5,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                         "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5})
    return plt


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print("->", FIG / f"{name}.png")


def fig_types_scan(S, until):
    plt = _style()
    S = S[S.until == until]
    sc = S[S.kind == "scan"].copy()
    sc["c"] = sc.network.str[6:].astype(float)
    sc = sc.sort_values("c")
    real = S[S.kind == "real"]
    meas = [("gini", "(a) Gini coefficient", False), ("eff_parents", "(b) Effective parents (log scale)", True),
            ("young90", "(c) Share of first adoptions to models < 90 days old", False)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    PL = placement()
    for ax, (m, title, logy) in zip(axes, meas):
        ax.axvspan(0.75, 1.0, color="#f2f2f2", zorder=0, lw=0)
        ax.plot(sc.c, sc[m], color=BLUE, lw=1.6, zorder=2, label="uniform popularity weight c (Q0, fit × 1)")
        lo, hi = sc[m] - sc[f"{m}_sd"].fillna(0), sc[m] + sc[f"{m}_sd"].fillna(0)
        ax.fill_between(sc.c, lo, hi, color=BLUE, alpha=0.18, lw=0, zorder=1)
        if len(real):
            ax.axhline(float(real[m].iloc[0]), color=MUTED, lw=0.9, ls="--", zorder=1)
        for _, r in S[S.kind == "type"].iterrows():
            tname = TF[r.network]
            mk, lab = TMARK[tname]
            x = PL[tname][0]
            ax.errorbar(x, r[m], yerr=r[f"{m}_sd"] if r.n_seeds > 1 else None, fmt=mk, ms=6, color=INK, mfc=INK,
                        mec="white", mew=0.8, zorder=4, capsize=0)
            if m == "gini":
                ax.annotate(f"everyone as\n{lab}", (x, r[m]), xytext=(0, -24 if lab != "novices" else 9),
                            textcoords="offset points", ha="center", fontsize=6, color=INK)
        for _, r in S[S.kind == "mix"].iterrows():
            ax.plot(r.c_mix, r[m], "o", ms=5.5, mfc="white", mec=INK, mew=1.0, zorder=5)
        ax.set_title(title)
        if logy:
            ax.set_yscale("log")
        ax.set_xlim(-0.03, 1.55)
        ax.set_xticks(CS)
        ax.set_xticklabels([f"{c:g}" for c in CS])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=BLUE, lw=1.6), Line2D([], [], color=MUTED, lw=0.9, ls="--"),
         Line2D([], [], marker="s", ls="", color=INK, mec="white", ms=6),
         Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=5.5)]
    l = ["uniform popularity weight c (quality Q0, fit × 1; band ±1 SD over seeds)", "real market",
         "everyone chooses as one author type (placed at its c)", "mixed types: real composition and counterfactuals (placed at the share-weighted c)"]
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.13), fontsize=6.3)
    fig.supxlabel("popularity weight c (today = 1; shaded: 0.75 to 1)", y=0.04, fontsize=7)
    n = int(S[S.kind == "scan"].n_seeds.max())
    fig.suptitle(f"Who chooses sets where the market sits on the popularity-weight curve (closed loop, {n} seeds, until {until})",
                 x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    _save(fig, f"fig_types_scan_{until}")
    plt.close(fig)


def fig_mech_chain(frac):
    plt = _style()
    Rp = pd.read_csv(T / f"v2x_mech_replay_{frac:g}.csv").groupby(["family", "c"], as_index=False).mean(numeric_only=True)
    P = pd.read_csv(T / "v2m_popweight.csv")
    P = P[P.until == "full"].groupby(["fit_scale", "c"], as_index=False)[["top10", "share_young90"]].agg(["mean", "std"])
    P.columns = ["_".join(x).strip("_") for x in P.columns]
    fams = [("Q0", "F1", BLUE, "Q0 (benchmark only)"), ("Q3", "Q", ORANGE, "Q3 (all hub FE as quality)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axes[0]
    for fam, _, col, lab in fams:
        r = Rp[Rp.family == fam].sort_values("c")
        ax.plot(r.c, r["mass_d1000+"] + r["mass_d100-999"], color=col, lw=1.6)
        ax.plot(r.c, r["mass_d0"] + r["mass_d1-9"], color=col, lw=1.6, ls=":")
    ax.set_title("(a) Each choice, at the real states:\nprobability on models with ≥ 100 (solid)\nor < 10 adoptions (dotted)")
    for i, (key, rkey, title) in enumerate([("top10", "top10_replay", "(b) Top-10 share"),
                                            ("share_young90", "young90_replay", "(c) Share to models < 90 days old")]):
        ax = axes[i + 1]
        for fam, fs, col, lab in fams:
            r = Rp[Rp.family == fam].sort_values("c")
            ax.plot(r.c, r[rkey], color=col, lw=1.2, ls="--")
            q = P[P.fit_scale == fs].sort_values("c")
            ax.plot(q.c, q[f"{key}_mean"], color=col, lw=1.8)
            ax.fill_between(q.c, q[f"{key}_mean"] - q[f"{key}_std"], q[f"{key}_mean"] + q[f"{key}_std"], color=col,
                            alpha=0.18, lw=0)
        ax.set_title(title + ":\nwithout feedback (dashed, replay)\nand with feedback (solid, closed loop)")
    for ax in axes:
        ax.axvspan(0.75, 1.0, color="#f2f2f2", zorder=0, lw=0)
        ax.set_xticks(CS)
        ax.set_xticklabels([f"{c:g}" for c in CS])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=BLUE, lw=1.8), Line2D([], [], color=ORANGE, lw=1.8)]
    fig.legend(h, ["quality Q0: benchmark only", "quality Q3: all hub FE as quality"], loc="lower center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.supxlabel("popularity weight c (today = 1; shaded: 0.75 to 1)", y=0.05, fontsize=7)
    fig.suptitle(f"How the popularity weight works: once in each choice, again through the market it grows "
                 f"(replay {frac:g} sample; closed loop 5 seeds, full horizon)", x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    _save(fig, f"fig_mech_chain_{frac:g}")
    plt.close(fig)


def fig_types_frontier():
    plt = _style()
    O = pd.read_csv(T / "v2x_types_welfare.csv")
    O = O[(O.tier == "Q0") & (O.cell == "all")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=False)
    PL = placement()
    for ax, val in zip(axes, ("paper", "symmetric")):
        o = O[O.valuation == val]
        sc = o[o.kind == "scan"].copy()
        sc["c"] = sc.network.str[6:].astype(float)
        sc = sc.sort_values("c")
        ax.plot(np.exp(sc.d_log_eff) * 100 - 100, sc.d_W, color=BLUE, lw=1.6, marker=".", ms=4, zorder=2)
        for _, r in sc.iterrows():
            if r.c in (0.0, 0.5, 0.75, 1.25, 1.5):
                ax.annotate(f"c={r.c:g}", (np.exp(r.d_log_eff) * 100 - 100, r.d_W), xytext=(3, 3),
                            textcoords="offset points", fontsize=5.8, color=MUTED)
        for _, r in o[o.kind == "type"].iterrows():
            mk, lab = TMARK[TF[r.network]]
            x = np.exp(r.d_log_eff) * 100 - 100
            ax.errorbar(x, r.d_W, yerr=r.d_W_sd, fmt=mk, ms=6, color=INK, mec="white", mew=0.8, zorder=4)
            ax.annotate(f"everyone as {lab}", (x, r.d_W), xytext=(5, -9), textcoords="offset points", fontsize=6)
        for _, r in o[o.kind == "mix"].iterrows():
            ax.plot(np.exp(r.d_log_eff) * 100 - 100, r.d_W, "o", ms=5.5, mfc="white", mec=INK, mew=1.0, zorder=5)
        ax.axhline(0, color=MUTED, lw=0.7)
        ax.axvline(0, color=MUTED, lw=0.7)
        ax.set_xscale("symlog", linthresh=100)
        ax.set_xlabel("effective parents, % change vs today")
        ax.set_ylabel("developer welfare vs today (utils per decision)")
        ax.set_title(f"({'a' if val == 'paper' else 'b'}) {val} valuation, quality Q0, all authors")
    fig.suptitle("Where each composition of developers sits on the developer-vs-ecosystem frontier (closed loop, 5 seeds)",
                 x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, "fig_types_frontier")
    plt.close(fig)


def part_figs(frac):
    S = pd.read_csv(T / "v2x_types_closed.csv")
    for until in S.until.unique():
        if (S[(S.until == until)].kind == "scan").sum() >= 3:
            fig_types_scan(S, until)
    if (T / f"v2x_mech_replay_{frac:g}.csv").exists():
        fig_mech_chain(frac)
    if (T / "v2x_types_welfare.csv").exists():
        fig_types_frontier()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["check", "replay", "collect", "figs"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--frac", type=float, default=1.0)
    a = ap.parse_args()
    if a.part == "check":
        part_check()
    elif a.part == "replay":
        part_replay(a.fracs, a.seeds)
    elif a.part == "collect":
        part_collect()
    else:
        part_figs(a.frac)
