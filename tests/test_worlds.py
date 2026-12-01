"""Three worlds of the paper (scripts/v2_grow.py world_weights): which coefficients are kept and which are zeroed."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hfpa.features.groups import GROUPS5  # noqa: E402
from v2_grow import W_FIT_KEEP, world_weights  # noqa: E402

FEATS = sum(GROUPS5.values(), [])
COEF = {f: float(i + 1) for i, f in enumerate(FEATS)}  # every coefficient non-zero


def test_world_pop():
    w, keep_hinge = world_weights(FEATS, COEF, "W_POP")
    assert keep_hinge
    for f, x in zip(FEATS, w):
        assert (x != 0) == (f in GROUPS5["pop"]), f


def test_world_fit_keeps_threshold_drops_counts():
    w, keep_hinge = world_weights(FEATS, COEF, "W_FIT")
    assert not keep_hinge
    d = dict(zip(FEATS, w))
    for f in GROUPS5["qual"] + GROUPS5["match"] + W_FIT_KEEP:
        if f in d:
            assert d[f] == COEF[f], f
    for f in ["log_deg", "lrec30", "major_org", "lco2", "ds_couse", "redistributor"] + GROUPS5["self"] + GROUPS5["habit"]:
        assert d[f] == 0.0, f
    assert d["has_deg"] != 0.0
    assert np.count_nonzero(w) == len([f for f in FEATS if f in set(GROUPS5["qual"] + GROUPS5["match"] + W_FIT_KEEP)])


def test_world_fitx_scales_only_fit():
    w1, _ = world_weights(FEATS, COEF, "W_FIT")
    w2, _ = world_weights(FEATS, COEF, "W_FITX", k_fit=3.0)
    fit = set(GROUPS5["qual"] + GROUPS5["match"])
    for f, a, b in zip(FEATS, w1, w2):
        assert b == (3.0 * a if f in fit else a), f
