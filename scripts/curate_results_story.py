"""Curates the results that serve the research-story narrative (2026-12-03) into
/net/spaces/jevans/klab/caroyf/data/ACMEC/results_story/<section>/ (copies; originals untouched) and writes
results_story/INDEX.md: per section the tables and figures with their titles, and the list of results deliberately
left out with the reason. Re-run after new results are produced (new tables are picked up by the MAP below).

Usage: python scripts/curate_results_story.py"""
import shutil
from pathlib import Path

ROOT = Path("/net/spaces/jevans/klab/caroyf/data/ACMEC")
TAB = ROOT / "results" / "tables" / "v2"
FIGPDF = Path("/home/caroyf/myproject/ACMEC/paper/TODO-Foundation Model Race/figures")
FIGPNG = ROOT / "results_story" / "_png"  # PNG renders of every paper figure (scripts/render_png_figures.py)
FIGV2 = ROOT / "results" / "figures" / "v2"  # analysis figures of the 2026-12-04 revision (pdf + png)
OUT = ROOT / "results_story"

SECTIONS = {
    "01_fact": ("Fact: popularity dominates base-model choice",
                ["v2s_P5_shapley", "v2s_P5_clogit", "v2_pps_shapley", "v2_pps_shapley_boot", "v2_pps_clogit",
                 "v2_pps_clogit_fit", "v2_pps_clogit_boot", "v2x_popsplit_full", "v2x_popsplit", "v2x_within", "v2x_ties",
                 "v2x_margin", "v2_placebo", "v2_placebo_joint", "v2_placebo_joint_coef", "v2_bounds", "v2_quality_ext",
                 "v2_identical_pairs", "v2_mrs", "v2_classify", "v2_author_types", "v2s_hetero", "v2s_robustness",
                 "v2s_ladder", "v2_signal_samples", "v2s_P5_indiv_light_shapley", "v2s_P5_indiv_mid_shapley",
                 "v2s_P5_indiv_heavy_shapley", "v2s_P5_org_other_shapley", "v2s_P5_org_redistributor_shapley",
                 "v2s_P5_org_major_shapley", "v2s_P5top_shapley", "v2s_P5a_shapley", "v2s_D5_shapley", "v2s_U5_shapley",
                 "v2s_P4_shapley", "p26_hub_shares", "p26_hub_coef", "p24_wb_coverage"],
                ["fig_shares", "fig_popsplit", "fig_types"]),
    "02_worlds": ("Test: three worlds grown from the estimated choices",
                  ["v2m_worlds", "v2m_worlds_traj", "v2_grow", "v2m_traj_kernels", "v2m_networks", "v2_networks", "v2m_mech_nets",
                   "v2m_h5_nets", "v2m_s5_nets", "v2m_rerun", "v2m_levels", "v2m_support",
                   # revision 2026-12-04: R1 world 3 quality tiers, R2 five match indices
                   "v2r_world3_tiers", "v2r_q2_ext", "v2r_q2_closed", "v2r_q2_closed_traj", "v2r_match_tiers", "v2m_match_robust_f50", "v2m_match_robust_f25",
                   "v2m_match_robust_f10"],
                  ["fig_worlds", "fig_worlds_bars", "fig_traj", "fig_puzzle",
                   "fig_match_robust_f50", "fig_match_components_f50", "fig_q2_tiers_full", "fig_q2_tiers_2024-09"]),
    "03_tradeoff": ("Costs and benefits: welfare along the popularity weight",
                    ["v2m_replay_welfare_full", "v2m_replay_welfare", "v2m_replay_welfare_bytype_full",
                     "v2m_replay_welfare_bytype", "v2m_popweight", "v2m_popweight_summary", "v2m_popweight_bytype",
                     "v2m_parent_outcomes", "v2m_child_outcome_full", "v2m_child_outcome", "v2s_retention_bytype",
                     "v2s_retention_welfare", "v2s_retention_bytype_outcomes", "v2_retention_binary",
                     "v2_retention_outcomes", "v2_welfare", "v2m_fit_scale"],
                    ["fig_replay_curves", "fig_replay_frontier", "fig_popweight_curves", "fig_popweight_frontier",
                     "fig_popweight_surface", "fig_popweight_bytype", "fig_child_outcome"]),
    "04_mechanism": ("Why: the shape of the response to popularity and the other channels",
                     ["v2m_kernel_full", "v2m_shape_np_full", "v2m_shape_np", "v2m_shape_bc_full", "v2m_shape_bc",
                      "v2m_bc_kernel", "v2m_bc_ext", "v2m_bc_traj", "v2m_eta", "v2m_eta_trend", "v2m_phase",
                      "v2m_phase_traj", "v2m_shape_rank", "v2m_shape_conf", "v2m_shape_type", "v2m_top", "v2m_top_desc",
                      "v2m_xi", "v2m_novice", "v2m_brake_fit", "v2m_brake_fit2", "v2m_succ_full", "v2m_h5_shapley",
                      "v2m_s5_shapley", "v2m_corr", "v2m_match_by_deg", "v2m_sat_fit", "v2m_rpar_full", "v2m_rpar_fe_full",
                      "v2m_rpar_full_nets", "v2m_rpar_full_traj", "v2m_rpar", "v2m_rpar_fe", "v2m_rpar_nets",
                      "v2m_mech_diag_takeoff", "v2m_mech_diag_reuse", "v2m_mech_diag_hubmass", "v2m_mech_diag_crowding", "v2m_mech_diag_discrim",
                      "v2m_parent_twfe", "v2m_parent_twfe_full", "v2m_shape_type_full"],
                     ["fig_kernel", "fig_boxcox", "fig_eta", "fig_phase", "fig_phase_sum", "fig_flowstock",
                      "fig_typekernel", "fig_mech_takeoff", "fig_mech_reuse", "fig_mech_hubshift", "fig_mech_crowding"]),
    "05_position": ("Position: where platform levers act",
                    ["v2m_platform_closed", "v2x_platform_full", "v2x_platform", "v2m_pareto", "v2m_types_worlds",
                     "v2m_types_worlds_traj", "v2m_types_fit", "v2m_types_fit_full", "v2m_replay_welfare_b",
                     "v2m_replay_welfare_b_full", "v2m_replay_welfare_b_bytype", "v2m_replay_welfare_b_bytype_full"],
                    ["fig_pareto", "fig_types_worlds"]),
    "06_limits": ("Limits of the closed loop and of the welfare measures",
                  ["v2_old_cards", "v2_text_threshold", "p26_hub_coef_all"], []),
    "07_methods": ("Method checks behind the results (sampling design, recovery, validation)",
                   ["v2_strat_clogit", "v2_strat_clogit_fit", "v2_strat_shapley", "v2_strat_clogit_boot",
                    "v2_strat_shapley_boot", "v2_unif_clogit", "v2_unif_clogit_fit", "v2_unif_shapley", "v2_unif_clogit_boot",
                    "v2_unif_shapley_boot", "v2_grow_recovery", "v2_networks_recovery", "v2_grow_check", "v2_verify_fe",
                    "v2_validate_10pct", "v2_nested", "v2_nested_check", "v2_mixture_planA", "v2_mixture_decisions",
                    "v2_mixsim_planA", "v2_selfdeg_check", "v2_selfdeg_check_up", "v2_sessions", "v2_inherit",
                    "v2_concentration_cf", "v2_rarefied_concentration", "v2x_refit", "v2x_sfrefit", "v2x_sfvar",
                    "v2s_conc_P5", "v2s_conc_D5", "v2s_P4_clogit", "v2s_P5a_clogit", "v2s_P5top_clogit", "v2s_D5_clogit",
                    "v2s_D5raw_clogit", "v2s_D5raw_shapley", "v2s_D5a_clogit", "v2s_D5a_shapley", "v2s_D5top_clogit",
                    "v2s_D5top_shapley", "v2s_U5_clogit"], []),
}
EXCLUDED = {
    "p26dev_hub_coef_all, p26dev_hub_coef, p26dev_hub_shares": "development run of P26 superseded by p26_hub_* (same design, final data)",
    "v2x_pioneers, v2x_pioneers_profile": "pioneer analysis dropped from the paper (note4 §9)",
    "v2s_*_<type>_clogit (P5 and D5 by author type), v2s_D5_<type>_shapley": "coefficient-level detail behind the type shares in 01_fact (v2s_P5_<type>_shapley); kept in results/tables/v2",
    "v2r_seeds, v2r_b1, v2r_replay, v2r_within, v2r_frontier, v2r_q1, v2r_pfb_closed, v2r_pfb_closed_traj": "risk checks of 2026-12-04 (scripts/v2_risk_checks.py): no change to the story; appendix candidates, not yet adopted",
    "v2m_match_robust_f1": "1% pipeline test tier of the match-index robustness (superseded by f10 / f25 / f50)",
}


def title(name):
    md = TAB / f"{name}.md"
    if md.exists():
        line = md.read_text().splitlines()[0]
        return line.lstrip("# ").strip()
    return ""


def main():
    OUT.mkdir(exist_ok=True)
    lines = ["# results_story: results behind the research-story narrative", "",
             "Copies of the result tables (csv + md) and figures (pdf + png) used by the narrative of 2026-12-03, by "
             "section of the story. Originals stay in `results/tables/v2/` and the paper figure folders. Built by "
             "`scripts/curate_results_story.py`; claims and key numbers per section are in `CLAIMS.md`.", "",
             "Revisions of 2026-12-04 (numbered R1, R2 in `CLAIMS.md`): R1 world 3 with quality tiers Q0 / Q2 / Q3 (`v2r_world3_tiers`, "
             "`v2r_q2_ext`, `v2r_q2_closed`, `fig_q2_tiers_full`), world 2 kept without hub FE; R2 match claim from five indices (`v2r_match_tiers`, "
             "`v2m_match_robust_f*`, `fig_match_robust_f50`, `fig_match_components_f50`). All in 02_worlds.", ""]
    used, missing = set(), []
    for sec, (head, tabs, figs) in SECTIONS.items():
        d = OUT / sec
        d.mkdir(exist_ok=True)
        lines += [f"## {sec}: {head}", "", "| file | title |", "|---|---|"]
        for t in tabs:
            if not (TAB / f"{t}.csv").exists():
                missing.append(f"{sec}/{t}")
                continue
            for ext in (".csv", ".md"):
                if (TAB / f"{t}{ext}").exists():
                    shutil.copy2(TAB / f"{t}{ext}", d / f"{t}{ext}")
            used.add(t)
            lines.append(f"| `{t}` | {title(t).replace('|', '/')} |")
        for f in figs:
            got = []
            for src, ext in ((FIGPDF, ".pdf"), (FIGPNG, ".png"), (FIGV2, ".pdf"), (FIGV2, ".png")):
                if ext in got:
                    continue
                if (src / f"{f}{ext}").exists():
                    shutil.copy2(src / f"{f}{ext}", d / f"{f}{ext}")
                    got.append(ext)
            if got:
                lines.append(f"| `{f}` ({', '.join(got)}) | figure |")
            else:
                missing.append(f"{sec}/{f} (figure)")
        lines.append("")
    alltabs = {p.stem for p in TAB.glob("*.csv")}
    left = sorted(alltabs - used)
    lines += ["## Not copied", "", "| result | reason |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in EXCLUDED.items()]
    covered = {t for t in left if t.startswith(("p26dev_", "v2x_pioneers", "v2r_")) or t == "v2m_match_robust_f1" or
               (t.startswith(("v2s_P5_", "v2s_D5_")) and t.endswith("_clogit")) or
               (t.startswith("v2s_D5_") and t.endswith("_shapley"))}
    other = [t for t in left if t not in covered]
    if other:
        lines.append(f"| {', '.join(other)} | not yet assigned (check) |")
    lines += ["", f"Not produced yet (expected from the 2026-12-03 analyses): {', '.join(missing) if missing else 'none'}", ""]
    (OUT / "INDEX.md").write_text("\n".join(lines))
    print(f"copied {len(used)} tables; unassigned: {other}; pending: {missing}")


if __name__ == "__main__":
    main()
