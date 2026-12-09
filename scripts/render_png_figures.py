"""Renders every paper figure as PNG (dpi 200) into results_story/_png/ for notes, slides and browsing.
Usage: python scripts/render_png_figures.py"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import paper_figures as P  # noqa: E402
import paper_figures_kernel as K  # noqa: E402

OUT = Path("/net/spaces/jevans/klab/caroyf/data/ACMEC/results_story/_png")


def save(fig, name, outs):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    orig = P.save
    P.save = save  # fig_shares / fig_popsplit / fig_types call the module-level save(fig, name, outs)
    for f in (P.fig_shares, P.fig_popsplit, P.fig_types):
        f(None)
    P.save = orig
    K.all_figures(save, None)
    for f in (K.fig_mech_takeoff, K.fig_mech_hubshift, K.fig_pareto, K.fig_types_worlds):  # wide versions for the slides
        f(save, None, wide=True)
    print(sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
