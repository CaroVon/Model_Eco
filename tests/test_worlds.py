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


def test_popweight_endpoints():
    from v2_grow import popweight_weights
    full = np.array([COEF[f] for f in FEATS])
    assert np.array_equal(popweight_weights(FEATS, COEF, 1.0, 1.0), full)
    w0 = dict(zip(FEATS, popweight_weights(FEATS, COEF, 0.0, 1.0)))
    social = set(GROUPS5["pop"]) - set(W_FIT_KEEP)
    for f in FEATS:
        assert (w0[f] == 0.0) == (f in social), f
    assert w0["has_deg"] != 0.0 and w0["same_author"] != 0.0
    wk = dict(zip(FEATS, popweight_weights(FEATS, COEF, 1.0, 5.0)))
    for f in FEATS:
        assert wk[f] == COEF[f] * (5.0 if f in GROUPS5["qual"] + GROUPS5["match"] else 1.0), f


def test_pw_net_names():
    from v2_grow import PW_FITS, PW_NETS, PWQ_NETS
    assert "PW_F1_1.00" in PW_NETS and "PW_FK_0.00" in PW_NETS and "PW_F05_1.50" in PW_NETS
    assert len(PW_NETS) == 7 * len(PW_FITS) and len(PWQ_NETS) == 7
    for n in PW_NETS:
        _, fs, cs = n.split("_")
        assert fs in PW_FITS and 0.0 <= float(cs) <= 1.5


def test_eb_shrink():
    from v2_mech import eb_shrink
    v = eb_shrink([0.0, 10.0, 1000.0], [0, 10, 1000], mu=0.5, sig2=0.25, tau2=0.05)
    assert v[0] == 0.5                                # no observations: the prior mean
    assert 0.5 < v[1] < 1.0                           # mean 1.0 with 10 observations: shrunk toward 0.5
    assert abs(v[2] - 1.0) < 0.01                     # many observations: close to the raw mean


def test_replay_weights_scale_hinge():
    from v2_mech import HINGE, replay_weights
    feats = FEATS + HINGE
    coef = {**COEF, **{h: 0.5 for h in HINGE}}
    w = dict(zip(feats, replay_weights(feats, coef, 0.25, 2.0)))
    for h in HINGE:
        assert w[h] == 0.125, h
    assert w["log_deg"] == COEF["log_deg"] * 0.25 and w["has_deg"] == COEF["has_deg"]
    assert w["txt_sim"] == COEF["txt_sim"] * 2.0
