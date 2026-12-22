"""Does the welfare ordering of the worlds depend on how the match index is coded? (2026-12-18)

The welfare-relevant utility V^e (scripts/v2_experience_worlds.py) contains B0 = every non-social term at the
estimated weights, including the six demand-match components, whose missing metadata are coded as "no match" (size:
"perfect match"), and the missing-signal indicators size_na / txt_na / bench_na. The match index cannot rank worlds 2
and 3 (paper app:welfare), so we check that the welfare ordering world 2 > world 1 > world 3 does not rest on it.

--part replay   same replay as v2_experience_worlds --part replay (same subsample, kernel models, scenarios), with
                E_p[B0] split by feature group:
                  match  size_dist, task_hist, lang_hist, ds_lang, ds_task, txt_sim
                  qual   bench_z
                  miss   size_na, txt_na, bench_na (missing-signal indicators)
                  thr    the threshold 1[d > 0] (has_deg): "adopted at least once", kept in world 3, valued at full weight
                  vis    the other visibility terms kept in world 3 (legacy, log_age, lquant, lib_*)
                  inert  self-supply and habit
                (asserted to add up to B0) -> v2x_welfare_decomp_replay
--part summary  W(world) - W(world 2) split into the contributions of each part, c_e x Soc, the tier's FE term and
                rho x H, with (c_e, rho) of v2x_rob_worlds_1 (the paper's full-sample estimates); and the ordering with
                the match term (and the missing-signal terms) removed from V^e, and the multiple of the match term at
                which world 3 would reach world 2 -> v2x_welfare_decomp_<frac>, fig_welfare_decomp_<frac>

--grid          (with --part replay) keep every point of the c grid -> v2x_welfare_decomp_grid_replay, for the
                c curve under the paper's and the symmetric valuation (see v2_welfare_curve in the summary notes)
--part twolever          (2026-12-19) logsum replay over V^d = f (B + r Soc) with E_p[B0] split by part
                         -> v2x_welfare_twolever_replay
--part twolever_summary  single lever / sharpness / tilt at constant dispersion under the paper's and the symmetric
                         valuation -> v2x_welfare_twolever_<frac>, fig_welfare_twolever_<frac>
usage (slurm, the replay loads all plan-A rows):
  sbatch slurm/cpu_wdecomp.sbatch --part replay --fracs 0.1 --seeds 0 1
  python scripts/v2_welfare_decomp.py --part summary --frac 0.1
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_experience as VX  # noqa: E402
import v2_experience_worlds as VW  # noqa: E402
from hfpa import paths  # noqa: E402
from hfpa.v2data import load_rows, write, write_merge  # noqa: E402

T = paths.TABLES / "v2"
FIG = paths.FIGURES / "v2"
FAMILIES = ["Q0", "FE"]
MISS = ["size_na", "txt_na", "bench_na"]
PARTS = ["match", "qual", "miss", "thr", "vis", "inert"]
TIER_FAM = {"Q0": "Q0", "Q2": "FE", "Q3": "FE"}
GROUPS = ["all"] + VX.GN
# 2026-12-19: c grid past 2 for the curve (c* sat at the edge of VW.C_GRID = 0..2 in the 10% run)
C_EXT = (2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)


def part_masks(feats):
    from hfpa.features.groups import GROUPS5
    from v2_grow import W_FIT_KEEP
    g = {"match": set(GROUPS5["match"]), "qual": set(GROUPS5["qual"]), "miss": set(MISS),
         "thr": {"has_deg"}, "vis": set(W_FIT_KEEP) - set(MISS) - {"has_deg"}, "inert": set(GROUPS5["self"]) | set(GROUPS5["habit"])}
    return {k: np.array([f in s for f in feats]) for k, s in g.items()}


def part_replay(fracs, seeds, grid=False):
    import v2_experience_repr as VR
    import v2_mech as VM
    from v2_explore import subsample
    _, _, AT, _, _ = VR.author_tables()
    rows, ch = load_rows(VX.SPEC, "planA")
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(VM.HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(VX.CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))
    qx_all = np.load(VX.CDIR / "v2_mech" / "q_ext_hinge.npy")
    fe_all = np.asarray(K["K_HINGE_FE"]["fe"], np.float64)
    for fr in fracs:
        out = []
        for sd in seeds:
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            grp = ch.author.reindex(cid[starts]).map(AT).to_numpy()
            gsel = {"all": np.ones(len(starts), bool)} | {g: grp == g for g in VX.GN}
            lq = R.log_q.to_numpy(np.float64)
            fid = R.fe.to_numpy()
            qx = qx_all[fid]
            for fam in FAMILIES:
                M = K["K_HINGE" if fam == "Q0" else "K_HINGE_FE"]
                feats = list(M["feats"])
                coef = dict(zip(feats, M["coef"]))
                B0, soc, d1, d3 = VW.kernel_arrays(R, M, fam != "Q0")
                w0 = VM.replay_weights(feats, coef, 0.0, 1.0)
                X = R[feats].to_numpy(np.float64)
                masks = part_masks(feats)
                cover = np.zeros(len(feats), bool)
                parts = {}
                for k, m in masks.items():
                    parts[f"E_{k}"] = X @ np.where(m, w0, 0.0)
                    cover |= m
                rest = X @ np.where(cover, 0.0, w0)
                assert np.abs(rest).max() < 1e-8, [f for f, c, w in zip(feats, cover, w0) if not c and w != 0]
                assert np.allclose(sum(parts.values()), B0)
                del X
                phi = np.zeros(len(R)) if fam == "Q0" else fe_all[fid]
                parts |= {"E_B0": B0, "E_soc": soc, "E_phi": phi, "E_qx": qx}
                scen = VW.scenarios(fam, B0, soc, d1, d3, phi, qx)
                if grid:  # same V^d as the c=... scenarios of VW.scenarios (Q0: B0 + c Soc; FE: B0 + phi + c Soc)
                    scen += [(f"c={c:.2f}", c, (B0 if fam == "Q0" else B0 + phi) + c * soc) for c in C_EXT]
                for name, c, vd in scen:
                    if not grid and name not in ("c=1.00", "c=0.00", "W1", "W3", "W3_Q2", "W3_Q3"):
                        continue
                    st = VW.stats(vd, starts, lens, lq, parts)
                    for g, m in gsel.items():
                        out.append(dict(frac=fr, seed=sd, family=fam, scenario=name, group=g, choices=int(m.sum()),
                                        **{k: float(x[m].mean()) for k, x in st.items()}))
                VX.log(f"decomp replay {fr} {sd} {fam} done")
            del R
        write_merge(pd.DataFrame(out), "v2x_welfare_decomp_grid_replay" if grid else "v2x_welfare_decomp_replay", "Logsum replay of the worlds with E_p[B0] split by "
                    "feature group", "E_match / E_qual / E_miss / E_vis / E_inert add up to E_B0 (asserted); E_soc, "
                    "E_phi, E_qx, H as in v2x_rob_worlds_replay. Scenarios: c=1.00 (world 2), c=0.00, W1, W3 "
                    "(Q0), W3_Q2, W3_Q3 (FE family).", keys=("frac", "family"))


# ---------------------------------------------------------------- summary
def contributions(r, w2r, tier, ce, rho):
    """W(world) - W(world 2) by component (Q2: o_w = 0, so only the externally explained FE q_ext counts)."""
    d = {p: r[f"E_{p}"] - w2r[f"E_{p}"] for p in PARTS}
    d["social (c_e x Soc)"] = ce * (r.E_soc - w2r.E_soc)
    d["hub FE as quality"] = {"Q0": 0.0, "Q2": r.E_qx - w2r.E_qx, "Q3": r.E_phi - w2r.E_phi}[tier]
    d["variety (rho x H)"] = rho * (r.H - w2r.H)
    return d


def part_summary(frac):
    D = pd.read_csv(T / "v2x_welfare_decomp_replay.csv")
    D = D[D.frac == frac]
    nseed = D.seed.nunique()
    num = [c for c in D.columns if c.startswith("E_") or c in ("H", "choices")]
    S = D.groupby(["seed", "family", "scenario", "group"], as_index=False)[num].mean()
    E = pd.read_csv(T / "v2x_rob_worlds_1.csv").set_index(["tier", "cell"])
    Sv = pd.read_csv(T / "v2x_est_1.0_full.csv")  # surviving shares of every index in repeat decisions (main spec)
    Sv = Sv[Sv.spec == "main"].groupby(["tier", "group"])[["c_e", "f_old", "r_old", "a_old"]].mean()
    rows = []
    for (sd, fam, g), Sg in S.groupby(["seed", "family", "group"]):
        idx = Sg.set_index("scenario")
        for tier, f in TIER_FAM.items():
            if f != fam or (tier, g) not in E.index:
                continue
            ce, rho = E.loc[(tier, g), "c_e"], E.loc[(tier, g), "rho"]
            w3 = {"Q0": "W3", "Q2": "W3_Q2", "Q3": "W3_Q3"}[tier]
            for world, scen in (("world 1", "W1"), ("world 3", w3)):
                d = contributions(idx.loc[scen], idx.loc["c=1.00"], tier, ce, rho)
                tot = sum(d.values())
                no_match = tot - d["match"]
                no_doc = no_match - d["miss"]
                k_star = (1.0 - no_match / d["match"] if world == "world 3" and d["match"] > 0 else np.nan)
                sv = Sv.loc[(tier, g)]  # symmetric: every index at its own surviving share (S at c_e, as in the paper)
                sym = (d["social (c_e x Soc)"] + sv.f_old * (d["match"] + d["qual"] + d["hub FE as quality"])
                       + sv.r_old * (d["thr"] + d["vis"] + d["miss"]) + sv.a_old * d["inert"] + d["variety (rho x H)"])
                rows.append(dict(frac=frac, seed=sd, tier=tier, cell=g, world=world, c_e=ce, rho=rho, **d,
                                 total=tot, total_no_match=no_match, total_no_doc=no_doc, match_multiple_to_tie=k_star,
                                 total_symmetric=sym, f_old=sv.f_old, r_old=sv.r_old, a_old=sv.a_old,
                                 paper_full=E.loc[(tier, g), "d_W1" if world == "world 1" else "d_W3_closed"]))
    O = pd.DataFrame(rows)
    write(O, f"v2x_welfare_decomp_{frac:g}", f"Welfare of worlds 1 and 3 relative to world 2, split by component ({frac:.0%} "
          f"authors, {nseed} seeds)", "Utils per decision, W(world) - W(world 2), replay at the real states; (c_e, rho) = "
          "the paper's full-sample estimates (v2x_rob_worlds_1); Q2 values the unexplained hub FE at 0. total_no_match = "
          "without the demand-match term in V^e; total_no_doc = also without the missing-signal terms; "
          "match_multiple_to_tie = multiple of the match term at which world 3 reaches world 2 (only if world 3 has the "
          "higher match term); total_symmetric = every index valued at its own surviving share in repeat decisions (fit f_old, "
          "visibility incl. the threshold r_old, self-supply + habit a_old; popularity c_e as in the paper); paper_full = "
          "the full-sample value in the paper.")
    return O


def fig_summary(O, frac):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    comp = ["social (c_e x Soc)", "thr", "hub FE as quality", "variety (rho x H)", "match", "miss", "qual", "vis", "inert"]
    lab = {"social (c_e x Soc)": "popularity (c_e x Soc)", "hub FE as quality": "hub FE as quality (Q2 / Q3)",
           "variety (rho x H)": "variety (rho x H)", "match": "demand match", "miss": "missing-signal terms",
           "qual": "benchmark quality", "thr": "threshold: adopted at least once", "vis": "other visibility",
           "inert": "self-supply and habit"}
    col = {"social (c_e x Soc)": "#eb6834", "hub FE as quality": "#12427f", "variety (rho x H)": "#1baf7a",
           "match": "#2a78d6", "miss": "#7fb0ea", "qual": "#b5b4af", "thr": "#eda100", "vis": "#666666", "inert": "#d9d8d3"}
    A = O[O.cell == "all"].groupby(["tier", "world"], as_index=False)[comp + ["total", "total_no_doc"]].mean()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharex=True)
    for ax, tier in zip(axes, ["Q0", "Q2", "Q3"]):
        for i, world in enumerate(["world 1", "world 3"]):
            r = A[(A.tier == tier) & (A.world == world)].iloc[0]
            pos, neg_ = 0.0, 0.0
            for c in comp:
                v = r[c]
                left = pos if v >= 0 else neg_ + v
                ax.barh(i, abs(v), left=left, color=col[c], height=0.55, edgecolor="white", lw=0.6,
                        label=lab[c] if tier == "Q0" and i == 0 else None)
                pos, neg_ = (pos + v, neg_) if v >= 0 else (pos, neg_ + v)
            ax.plot(r.total, i, marker="D", color="#191919", ms=4.5, zorder=5)
            ax.plot(r.total_no_doc, i, marker="o", mfc="white", mec="#191919", ms=4.5, zorder=5)
        ax.axvline(0, color="#191919", lw=0.6)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["world 1: popularity only", "world 3: fit + quality"] if tier == "Q0" else [])
        ax.invert_yaxis()
        ax.set_title({"Q0": "Q0: benchmark only (lower bound)", "Q2": "Q2: + explained hub FE",
                      "Q3": "Q3: + all hub FE (upper bound)"}[tier], fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel("W(world) - W(world 2), utils per decision", fontsize=6.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], marker="D", color="#191919", ls="none", ms=4.5),
          plt.Line2D([], [], marker="o", mfc="white", mec="#191919", ls="none", ms=4.5)]
    l += ["total", "total without match and missing-signal terms"]
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle(f"Developer welfare of worlds 1 and 3 relative to world 2, by component (all authors, {frac:.0%} sample)",
                 fontsize=7.5, y=1.02)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"fig_welfare_decomp_{frac:g}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / f"fig_welfare_decomp_{frac:g}.pdf", bbox_inches="tight")
    print("wrote", FIG / f"fig_welfare_decomp_{frac:g}.png")


# ---------------------------------------------------------------- c curve under two valuations
def part_curve(frac):
    """Developer welfare along the popularity weight c (V^d = B0 [+ hub FE] + c Soc), relative to c = 1, under the
    paper's valuation (only popularity discounted, by c_e) and the symmetric one (every index at its own surviving
    share) -> v2x_welfare_curve_<frac>, fig_welfare_curve_<frac>."""
    D = pd.read_csv(T / "v2x_welfare_decomp_grid_replay.csv")
    D = D[(D.frac == frac) & D.scenario.str.startswith("c=")].copy()
    D["c"] = D.scenario.str[2:].astype(float)
    E = pd.read_csv(T / "v2x_rob_worlds_1.csv").set_index(["tier", "cell"])
    Sv = pd.read_csv(T / "v2x_est_1.0_full.csv")
    Sv = Sv[Sv.spec == "main"].groupby(["tier", "group"])[["f_old", "r_old", "a_old"]].mean()
    rows = []
    for tier, fam in TIER_FAM.items():
        for (sd, g), G in D[D.family == fam].groupby(["seed", "group"]):
            if (tier, g) not in E.index:
                continue
            ce, rho = E.loc[(tier, g), "c_e"], E.loc[(tier, g), "rho"]
            sv = Sv.loc[(tier, g)]
            fe = {"Q0": 0.0 * G.E_phi, "Q2": G.E_qx, "Q3": G.E_phi}[tier]
            asym = G.E_B0 + fe + ce * G.E_soc + rho * G.H
            sym = (sv.f_old * (G.E_match + G.E_qual + fe) + sv.r_old * (G.E_thr + G.E_vis + G.E_miss)
                   + sv.a_old * G.E_inert + ce * G.E_soc + rho * G.H)
            base = G.c.sub(1.0).abs().idxmin()
            for i in G.index:
                rows.append(dict(frac=frac, seed=sd, tier=tier, cell=g, c=G.c[i], dW_paper=asym[i] - asym[base],
                                 dW_symmetric=sym[i] - sym[base]))
    C = pd.DataFrame(rows)
    M = C.groupby(["tier", "cell", "c"], as_index=False)[["dW_paper", "dW_symmetric"]].mean()
    summ = []
    for (tier, g), G in M.groupby(["tier", "cell"]):
        G = G.set_index("c")
        for v in ("paper", "symmetric"):
            col = G[f"dW_{v}"]
            summ.append(dict(tier=tier, cell=g, valuation=v, c_star=float(col.idxmax()), gain=float(col.max()),
                             c_star_at_edge=bool(col.idxmax() == col.index.max()), c_max=float(col.index.max()),
                             removal=float(col.loc[0.0]), at_075=float(col.loc[0.75]), at_125=float(col.loc[1.25]),
                             at_150=float(col.loc[1.5]), at_200=float(col.loc[2.0]),
                             at_300=float(col.get(3.0, np.nan)), at_400=float(col.get(4.0, np.nan))))
    Sm = pd.DataFrame(summ)
    write(Sm, f"v2x_welfare_curve_{frac:g}", f"Developer welfare along the popularity weight c, paper vs symmetric valuation "
          f"({frac:.0%} authors, {C.seed.nunique()} seeds)", "W(c) - W(1), utils per decision, replay; V^d = B0 (+ hub "
          "FE at Q2 / Q3) + c Soc. paper: V^e = B0 + c_e Soc (+ FE); symmetric: fit (incl. FE) x f_old, visibility incl. "
          "the threshold x r_old, self-supply + habit x a_old, popularity x c_e. (c_e, rho) from v2x_rob_worlds_1; "
          "surviving shares from v2x_est_1.0_full. c_star = argmax on the grid (0-2 by 0.05, then C_EXT up to c_max); "
          "c_star_at_edge = the maximum is at the largest c on the grid; removal = W(0) - W(1).")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, tier in zip(axes, ["Q0", "Q2", "Q3"]):
        G = M[(M.tier == tier) & (M.cell == "all") & (M.c <= 4.0)]
        ax.axhline(0, color="#b5b4af", lw=0.6)
        ax.axvline(1, color="#b5b4af", lw=0.6, ls=":")
        ax.plot(G.c, G.dW_paper, color="#2a78d6", lw=1.6, label="paper valuation (only popularity discounted)")
        ax.plot(G.c, G.dW_symmetric, color="#eb6834", lw=1.6, ls="--", label="symmetric (each index at its surviving share)")
        ax.set_title({"Q0": "Q0 (lower bound)", "Q2": "Q2", "Q3": "Q3 (upper bound)"}[tier], fontsize=7)
        ax.set_xlabel("popularity weight c (1 = estimated)", fontsize=6.5)
        ax.tick_params(labelsize=6.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("W(c) - W(1), utils per decision", fontsize=6.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"Developer welfare along the popularity weight, two valuations (all authors, {frac:.0%} sample)",
                 fontsize=7.5, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_welfare_curve_{frac:g}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / f"fig_welfare_curve_{frac:g}.pdf", bbox_inches="tight")
    print("wrote", FIG / f"fig_welfare_curve_{frac:g}.png")
    return Sm


# ---------------------------------------------------------------- two levers under two valuations (2026-12-19)
def part_twolever(fracs, seeds):
    """Logsum replay over V^d = f (B + r Soc) (v2_experience_robust --part twolever: f = sharpness of the whole decision
    utility, r = popularity weight relative to the rest; B = B0 at Q0, B0 + hub FE in the FE family), keeping E_p[B0]
    split by part so that the symmetric valuation can be applied -> v2x_welfare_twolever_replay."""
    import v2_experience_repr as VR
    import v2_mech as VM
    from v2_experience_robust import F_GRID, R_GRID
    from v2_explore import subsample
    _, _, AT, _, _ = VR.author_tables()
    rows, ch = load_rows(VX.SPEC, "planA")
    H = VM.hinge(rows.log_deg.to_numpy(), rows.lrec30.to_numpy())
    for i, c in enumerate(VM.HINGE):
        rows[c] = H[:, i].astype(np.float32)
    del H
    K = pickle.load(open(VX.CDIR / "v2_mech" / "kernel_fit.pkl", "rb"))
    qx_all = np.load(VX.CDIR / "v2_mech" / "q_ext_hinge.npy")
    fe_all = np.asarray(K["K_HINGE_FE"]["fe"], np.float64)
    for fr in fracs:
        out = []
        for sd in seeds:
            R = subsample(rows, ch, fr, sd).sort_values("choice_id", kind="stable").reset_index(drop=True)
            cid = R.choice_id.to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(cid)) + 1]
            lens = np.diff(np.r_[starts, len(cid)])
            grp = ch.author.reindex(cid[starts]).map(AT).to_numpy()
            gsel = {"all": np.ones(len(starts), bool)} | {g: grp == g for g in VX.GN}
            lq = R.log_q.to_numpy(np.float64)
            fid = R.fe.to_numpy()
            for fam in FAMILIES:
                M = K["K_HINGE" if fam == "Q0" else "K_HINGE_FE"]
                feats = list(M["feats"])
                w0 = VM.replay_weights(feats, dict(zip(feats, M["coef"])), 0.0, 1.0)
                B0, soc, _, _ = VW.kernel_arrays(R, M, fam != "Q0")
                X = R[feats].to_numpy(np.float64)
                parts = {f"E_{k}": X @ np.where(m, w0, 0.0) for k, m in part_masks(feats).items()}
                del X
                assert np.allclose(sum(parts.values()), B0)
                phi = np.zeros(len(R)) if fam == "Q0" else fe_all[fid]
                parts |= {"E_soc": soc, "E_phi": phi, "E_qx": qx_all[fid]}
                B = B0 + phi
                for f in F_GRID:
                    for r in R_GRID:
                        st = VW.stats(f * (B + r * soc), starts, lens, lq, parts)
                        for g, m in gsel.items():
                            out.append(dict(frac=fr, seed=sd, family=fam, group=g, f=float(f), r=float(r),
                                            choices=int(m.sum()), **{k: float(x[m].mean()) for k, x in st.items()}))
                VX.log(f"twolever decomp {fr} {sd} {fam} done")
            del R
        write_merge(pd.DataFrame(out), "v2x_welfare_twolever_replay", "Logsum replay over two levers, V^d = f (B + r Soc), "
                    "with E_p[B0] split by part", "f = sharpness, r = relative popularity weight (f = 1: the single lever "
                    "c = r). E_match ... E_inert add up to E_B0 (asserted); E_phi = hub FE (FE family), E_qx = its "
                    "externally explained part; H = entropy of the choice (logsum minus E_p[V^d]).", keys=("frac",))


def part_twolever_summary(frac):
    """Single lever, sharpness only, tilt at constant dispersion and both, under the paper's valuation (only popularity
    discounted) and the symmetric one, at the paper's full-sample (c_e, rho) and surviving shares (as part_curve)
    -> v2x_welfare_twolever_<frac>, fig_welfare_twolever_<frac>."""
    D = pd.read_csv(T / "v2x_welfare_twolever_replay.csv")
    D = D[D.frac == frac]
    nseed = D.seed.nunique()
    num = [c for c in D.columns if c.startswith("E_") or c == "H"]
    D = D.groupby(["family", "group", "f", "r"], as_index=False)[num].mean()  # mean over seeds, then interpolate
    E = pd.read_csv(T / "v2x_rob_worlds_1.csv").set_index(["tier", "cell"])
    Sv = pd.read_csv(T / "v2x_est_1.0_full.csv")
    Sv = Sv[Sv.spec == "main"].groupby(["tier", "group"])[["f_old", "r_old", "a_old"]].mean()
    out, curves = [], {}
    for tier, fam in TIER_FAM.items():
        for g in GROUPS:
            d = D[(D.family == fam) & (D.group == g)]
            if d.empty or (tier, g) not in E.index or (tier, g) not in Sv.index:
                continue
            ce, rho = E.loc[(tier, g), "c_e"], E.loc[(tier, g), "rho"]
            sv = Sv.loc[(tier, g)]
            P = {k: d.pivot(index="f", columns="r", values=k) for k in num}
            fs, rs = P["H"].index.to_numpy(), P["H"].columns.to_numpy()
            A = {k: v.to_numpy() for k, v in P.items()}
            A["E_B0"] = sum(A[f"E_{p}"] for p in PARTS)  # the parts add up to B0 (asserted in the replay)
            fe ={"Q0": 0.0 * A["E_phi"], "Q2": A["E_qx"], "Q3": A["E_phi"]}[tier]
            Wv = {"paper": A["E_B0"] + fe + ce * A["E_soc"] + rho * A["H"],
                  "symmetric": (sv.f_old * (A["E_match"] + A["E_qual"] + fe)
                                + sv.r_old * (A["E_thr"] + A["E_vis"] + A["E_miss"]) + sv.a_old * A["E_inert"]
                                + ce * A["E_soc"] + rho * A["H"])}
            i1, j1 = int(np.argmin(np.abs(fs - 1))), int(np.argmin(np.abs(rs - 1)))
            Hm, H0 = A["H"], A["H"][i1, j1]
            lfs = np.log(fs)
            # f(r) with H(f, r) = H0 (H falls in f), interpolated in log f; valuation-free
            f_r = np.full(len(rs), np.nan)
            for j in range(len(rs)):
                h = Hm[:, j]
                if h.min() <= H0 <= h.max():
                    assert np.all(np.diff(h) <= 1e-9), (tier, g, rs[j])
                    f_r[j] = np.exp(np.interp(H0, h[::-1], lfs[::-1]))
            for v, W in Wv.items():
                W0 = W[i1, j1]
                single, sharp = W[i1] - W0, W[:, j1] - W0
                tilt = np.array([np.interp(np.log(f_r[j]), lfs, W[:, j]) - W0 if np.isfinite(f_r[j]) else np.nan
                                 for j in range(len(rs))])
                ks, kf, kt = int(np.argmax(single)), int(np.argmax(sharp)), int(np.nanargmax(tilt))
                ib, jb = np.unravel_index(int(np.argmax(W)), W.shape)
                out.append(dict(frac=frac, tier=tier, cell=g, valuation=v, c_e=ce, rho=rho,
                                single_c_star=rs[ks], single_gain=single[ks], single_at_edge=bool(ks == len(rs) - 1),
                                sharp_f_star=fs[kf], sharp_gain=sharp[kf], sharp_at_edge=bool(kf in (0, len(fs) - 1)),
                                tilt_r_star=rs[kt], tilt_f_at_r_star=f_r[kt], tilt_gain=tilt[kt],
                                tilt_at_r05=tilt[int(np.argmin(np.abs(rs - 0.5)))],
                                tilt_gain_r0=tilt[0] if np.isfinite(tilt[0]) else np.nan,
                                both_f_star=fs[ib], both_r_star=rs[jb], both_gain=W[ib, jb] - W0))
                curves[(tier, g, v)] = (rs, tilt, single)
    S = pd.DataFrame(out)
    write(S, f"v2x_welfare_twolever_{frac:g}", f"Two levers, paper vs symmetric valuation ({frac:.0%} authors, {nseed} seeds)",
          "Utils per decision relative to f = r = 1. single = r alone at f = 1 (grid 0-2); sharp = f alone at r = 1 "
          "(grid 0.25-16); tilt = r at the f that keeps the entropy H at its estimated value (constant dispersion); both "
          "= max over the (f, r) grid. paper: V^e = B0 (+ FE) + c_e Soc + rho H; symmetric: fit (incl. FE) x f_old, "
          "visibility incl. the threshold x r_old, self-supply + habit x a_old, popularity x c_e. (c_e, rho) from "
          "v2x_rob_worlds_1, surviving shares from v2x_est_1.0_full; Q2 values the unexplained hub FE at 0.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, tier in zip(axes, ["Q0", "Q2", "Q3"]):
        ax.axhline(0, color="#b5b4af", lw=0.6)
        ax.axvline(1, color="#b5b4af", lw=0.6, ls=":")
        for v, col, ls in (("paper", "#2a78d6", "-"), ("symmetric", "#eb6834", "--")):
            if (tier, "all", v) not in curves:
                continue
            rs, tilt, _ = curves[(tier, "all", v)]
            ax.plot(rs, tilt, color=col, lw=1.6, ls=ls,
                    label={"paper": "paper valuation (only popularity discounted)",
                           "symmetric": "symmetric (each index at its surviving share)"}[v])
        ax.set_title({"Q0": "Q0 (lower bound)", "Q2": "Q2", "Q3": "Q3 (upper bound)"}[tier], fontsize=7)
        ax.set_xlabel("relative popularity weight r", fontsize=6.5)
        ax.tick_params(labelsize=6.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("W - W(estimated), utils per decision", fontsize=6.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"Tilting popularity at constant dispersion, two valuations (all authors, {frac:.0%} sample)",
                 fontsize=7.5, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_welfare_twolever_{frac:g}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / f"fig_welfare_twolever_{frac:g}.pdf", bbox_inches="tight")
    print("wrote", FIG / f"fig_welfare_twolever_{frac:g}.png")
    return S


# ---------------------------------------------------------------- closed-loop tilt under two valuations (2026-12-19)
CL_NETS = {"Q0": ("PW_F1_1.00", "TL_Q0_"), "Q2": ("PWQ_1.00", "TL_Q3_"), "Q3": ("PWQ_1.00", "TL_Q3_")}


def _closed_parts():
    """Per network, seed and author group: the closed-loop welfare parts of grow/wel_parts/ (full horizon), checked
    against the earlier --welfare runs, and W(row, tier, group, valuation) under the paper and symmetric valuation."""
    import glob
    import os
    import v2_mech as VM
    from v2_grow import WEL_COLS, WEL_PART_COLS, WELD, WELPD
    from v2_networks import metrics
    ch = pd.read_parquet(VX.CDIR / "decisions.parquet", columns=["choice_id", "t", "author"]).set_index("choice_id")
    AT = pd.read_parquet(paths.INTERIM / "v2_author_types.parquet").set_index("author_code").atype.map(VM.AT_GROUPS)
    rows, diffs = [], []
    for f in sorted(glob.glob(str(WELPD / "*__full__*.parquet"))):
        net, _, sd = os.path.basename(f)[:-8].split("__")
        r = pd.read_parquet(f)
        for fam in ("q0", "fe"):  # parts add up to B0
            gap = np.abs(sum(r[f"E_{q}_{fam}"] for q in PARTS) - r[f"E_B0_{fam}"]).max()
            assert gap < 1e-6, (f, fam, gap)
        old = WELD / os.path.basename(f)  # same network and seed from the earlier --welfare run: must be identical
        if old.exists():
            o = pd.read_parquet(old)
            same = len(o) == len(r) and bool((o.sim_parent.to_numpy() == r.sim_parent.to_numpy()).all())
            diffs.append(dict(network=net, seed=int(sd), same_parents=same,
                              max_abs_diff=float(max(np.abs(o[c].to_numpy() - r[c].to_numpy()).max() for c in WEL_COLS))
                              if same else np.nan))
        grp = ch.author.reindex(r.choice_id).map(AT).to_numpy()
        eff = metrics(r.sim_parent.to_numpy(), ch.t.reindex(r.choice_id).to_numpy())["eff_parents"]
        for g in GROUPS:
            m = (grp == g) if g != "all" else np.ones(len(r), bool)
            rows.append(dict(network=net, seed=int(sd), group=g, choices=int(m.sum()), eff_parents=eff,
                             **{c: float(r[c].to_numpy()[m].mean()) for c in WEL_COLS + WEL_PART_COLS}))
    D = pd.DataFrame(rows).set_index(["network", "seed", "group"])
    Dd = pd.DataFrame(diffs)
    if len(Dd):
        print("check against grow/wel:", Dd.same_parents.all(), "max |diff|", Dd.max_abs_diff.max())
        assert Dd.same_parents.all() and Dd.max_abs_diff.max() < 1e-6, Dd  # same markets; ~1e-8 float noise across nodes
    Sv = pd.read_csv(T / "v2x_est_1.0_full.csv")
    Sv = Sv[Sv.spec == "main"].groupby(["tier", "group"])[["c_e", "rho", "f_old", "r_old", "a_old"]].mean()

    def W(r, tier, g, val):
        fam = "q0" if tier == "Q0" else "fe"
        fe = {"Q0": 0.0, "Q2": r.E_qx, "Q3": r.E_phi}[tier]
        e = Sv.loc[(tier, g)]
        if val == "paper":
            return r[f"E_B0_{fam}"] + fe + e.c_e * r[f"E_soc_{fam}"] + e.rho * r.H
        return (e.f_old * (r[f"E_match_{fam}"] + r[f"E_qual_{fam}"] + fe)
                + e.r_old * (r[f"E_thr_{fam}"] + r[f"E_vis_{fam}"] + r[f"E_miss_{fam}"])
                + e.a_old * r[f"E_inert_{fam}"] + e.c_e * r[f"E_soc_{fam}"] + e.rho * r.H)

    return D, Sv, W


def part_closed_tilt():
    """Tilt at today's dispersion in the closed loop (v2_grow.py --welfare-parts -> grow/wel_parts/), full horizon:
    W(TL_r) - W(today) per seed under the paper's valuation (as v2_experience_eco.wel, credit 1, o_w = 0) and the
    symmetric one, (c_e, rho) and surviving shares from v2x_est_1.0_full (as v2_experience_eco.part_collect)
    -> v2x_welfare_closed_tilt."""
    D, Sv, W = _closed_parts()
    out = []
    seeds = sorted(D.index.get_level_values("seed").unique())
    for tier, (today, tl) in CL_NETS.items():
        cells = {g: [g] for g in GROUPS} | {"population (type estimates)": VX.GN}
        for cell, gs in cells.items():
            if any((tier, g) not in Sv.index for g in gs):
                continue
            for net in sorted({n for n in D.index.get_level_values("network") if n.startswith(tl)}):
                for val in ("paper", "symmetric"):
                    dw = []
                    for sd in seeds:
                        if (net, sd, gs[0]) not in D.index or (today, sd, gs[0]) not in D.index:
                            continue
                        num = sum(D.loc[(net, sd, g)].choices * (W(D.loc[(net, sd, g)], tier, g, val)
                                                                 - W(D.loc[(today, sd, g)], tier, g, val)) for g in gs)
                        dw.append(num / sum(D.loc[(net, sd, g)].choices for g in gs))
                    if not dw:
                        continue
                    e0 = np.mean([D.loc[(today, s, "all")].eff_parents for s in seeds if (today, s, "all") in D.index])
                    e1 = np.mean([D.loc[(net, s, "all")].eff_parents for s in seeds if (net, s, "all") in D.index])
                    out.append(dict(tier=tier, cell=cell, network=net, r=float(net[len(tl):]), valuation=val,
                                    d_W=float(np.mean(dw)), d_W_sd=float(np.std(dw, ddof=1)) if len(dw) > 1 else np.nan,
                                    n_seeds=len(dw), eff_today=e0, eff_tilt=e1, d_log_eff=float(np.log(e1 / e0))))
    O = pd.DataFrame(out)
    write(O, "v2x_welfare_closed_tilt", f"Closed-loop tilt at today's dispersion, paper vs symmetric valuation "
          f"({O.n_seeds.max()} seeds, full horizon)", "d_W = W(tilt r) - W(today), utils per decision, mean over "
          "seeds (SD over seeds); today = PW_F1_1.00 (Q0) / PWQ_1.00 (Q2, Q3); tilt = TL_Q0_r (Q0) / TL_Q3_r (Q2, Q3). "
          "paper: V^e = B0 (+ q_ext at Q2, + phi at Q3) + c_e Soc + rho H (= v2_experience_eco.wel, credit 1, o_w = 0); "
          "symmetric: fit (incl. FE) x f_old, visibility incl. the threshold x r_old, self-supply + habit x a_old, "
          "popularity x c_e. (c_e, rho, surviving shares) from v2x_est_1.0_full. d_log_eff = log effective parents "
          "(all authors) vs today.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, tier in zip(axes, ["Q0", "Q2", "Q3"]):
        ax.axhline(0, color="#b5b4af", lw=0.6)
        for val, col, ls, dx in (("paper", "#2a78d6", "-", -0.008), ("symmetric", "#eb6834", "--", 0.008)):
            G = O[(O.tier == tier) & (O.cell == "all") & (O.valuation == val)].sort_values("r")
            ax.errorbar(G.r + dx, G.d_W, yerr=G.d_W_sd, color=col, ls=ls, lw=1.6, marker="o", ms=3.5, capsize=2,
                        label={"paper": "paper valuation (only popularity discounted)",
                               "symmetric": "symmetric (each index at its surviving share)"}[val])
        ax.set_title({"Q0": "Q0 (lower bound)", "Q2": "Q2", "Q3": "Q3 (upper bound)"}[tier], fontsize=7)
        ax.set_xlabel("relative popularity weight r (1 = today)", fontsize=6.5)
        ax.set_xticks([0, 0.3, 0.5, 0.7])
        ax.tick_params(labelsize=6.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("W(tilt) - W(today), utils per decision", fontsize=6.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"Closed-loop tilt at today's dispersion, two valuations (all authors, {O.n_seeds.max()} seeds; "
                 "whisker: SD over seeds)", fontsize=7.5, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "fig_welfare_closed_tilt.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / "fig_welfare_closed_tilt.pdf", bbox_inches="tight")
    print("wrote", FIG / "fig_welfare_closed_tilt.png")
    return O



# closed-loop worlds and c scan under both valuations (2026-12-22); today and networks as v2_experience_eco
CL_WORLDS = {"Q0": {"world 1": "W_POP", "world 3": "W_FIT"}, "Q2": {"world 1": "W1FE", "world 3": "W3Q2"},
             "Q3": {"world 1": "W1FE", "world 3": "W3Q3"}}
CL_SCAN = {"Q0": "PW_F1_", "Q2": "PWQ_", "Q3": "PWQ_"}


def part_closed_worlds():
    """Worlds 1 and 3 and the popularity-weight scan in the closed loop (grow/wel_parts/, full horizon): W(net) -
    W(today) per seed under the paper and the symmetric valuation. The paper valuation must reproduce
    v2x_eco_frontier (horizon full) -> v2x_welfare_closed_worlds."""
    D, Sv, W = _closed_parts()
    F = pd.read_csv(T / "v2x_eco_frontier.csv")
    F = F[F.horizon == "full"]
    nets = set(D.index.get_level_values("network"))
    seeds = sorted(D.index.get_level_values("seed").unique())
    out = []
    for tier, (today, _) in CL_NETS.items():
        todo = [(k, n, np.nan) for k, n in CL_WORLDS[tier].items()]
        todo += [("scan", n, float(n[len(CL_SCAN[tier]):])) for n in sorted(nets) if n.startswith(CL_SCAN[tier])]
        cells = {g: [g] for g in GROUPS} | {"population (type estimates)": VX.GN}
        for cell, gs in cells.items():
            if any((tier, g) not in Sv.index for g in gs):
                continue
            for kind, net, c in todo:
                if net not in nets:
                    continue
                for val in ("paper", "symmetric"):
                    dw = []
                    for sd in seeds:
                        if (net, sd, gs[0]) not in D.index or (today, sd, gs[0]) not in D.index:
                            continue
                        num = sum(D.loc[(net, sd, g)].choices * (W(D.loc[(net, sd, g)], tier, g, val)
                                                                 - W(D.loc[(today, sd, g)], tier, g, val)) for g in gs)
                        dw.append(num / sum(D.loc[(net, sd, g)].choices for g in gs))
                    e0 = np.mean([D.loc[(today, s, "all")].eff_parents for s in seeds if (today, s, "all") in D.index])
                    e1 = np.mean([D.loc[(net, s, "all")].eff_parents for s in seeds if (net, s, "all") in D.index])
                    out.append(dict(tier=tier, cell=cell, kind=kind, network=net, c=c, valuation=val,
                                    d_W=float(np.mean(dw)), d_W_sd=float(np.std(dw, ddof=1)) if len(dw) > 1 else np.nan,
                                    n_seeds=len(dw), eff_parents=e1, d_log_eff=float(np.log(e1 / e0))))
    O = pd.DataFrame(out)
    # the paper valuation reproduces the saved closed-loop frontier (same markets, same estimates)
    scen = {"all": "all authors", "population (type estimates)": "population (type estimates)"}
    n_chk = 0
    for _, o in O[(O.valuation == "paper") & O.cell.isin(scen)].iterrows():
        f = F[(F.tier == o.tier) & (F.scenario == scen[o.cell]) & (F.network == o.network)]
        if len(f) and o.n_seeds == 5:
            assert abs(f.iloc[0].d_W_closed - o.d_W) < 1e-6, (o.tier, o.cell, o.network, f.iloc[0].d_W_closed, o.d_W)
            n_chk += 1
    print("paper valuation reproduces v2x_eco_frontier for", n_chk, "rows")
    write(O, "v2x_welfare_closed_worlds", f"Closed-loop worlds and popularity-weight scan, paper vs symmetric valuation "
          f"({O.n_seeds.max()} seeds, full horizon)", "d_W = W(network) - W(today), utils per decision, mean over seeds "
          "(SD over seeds); today = PW_F1_1.00 (Q0) / PWQ_1.00 (Q2, Q3). Worlds: W_POP / W_FIT (Q0), W1FE / W3Q2 (Q2), "
          "W1FE / W3Q3 (Q3); scan: PW_F1_c (Q0), PWQ_c (Q2, Q3). paper: = v2x_eco_frontier d_W_closed (asserted); "
          "symmetric: fit (incl. FE) x f_old, visibility incl. the threshold x r_old, self-supply + habit x a_old, "
          "popularity x c_e (v2x_est_1.0_full). Popularity grown in the loop valued at c_e (credit 1).")
    return O

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["replay", "summary", "curve", "twolever", "twolever_summary",
                                                      "closed_tilt", "closed_worlds"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.1])
    ap.add_argument("--frac", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--grid", action="store_true", help="replay: keep the whole c grid (-> *_grid_replay)")
    a = ap.parse_args()
    if a.part == "replay":
        part_replay(a.fracs, a.seeds, a.grid)
    elif a.part == "curve":
        print(part_curve(a.frac).round(3).to_string(index=False))
    elif a.part == "twolever":
        part_twolever(a.fracs, a.seeds)
    elif a.part == "twolever_summary":
        print(part_twolever_summary(a.frac).round(3).to_string(index=False))
    elif a.part == "closed_tilt":
        print(part_closed_tilt().round(3).to_string(index=False))
    elif a.part == "closed_worlds":
        O = part_closed_worlds()
        print(O[O.cell == "all"].round(3).to_string(index=False))
    else:
        fig_summary(part_summary(a.frac), a.frac)
