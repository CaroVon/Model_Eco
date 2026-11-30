"""Momentum parametrization 1[r > 0] + log r (scripts/v2_mech.py rec_basis, elasticities)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v2_mech import HINGE_R, HINGE_RD, KNOTS, KNOTS_R, RPAR, elasticities, rec_basis  # noqa: E402


def test_rec_basis_values():
    r = np.array([0, 1, 2, 3, 5, 10, 150])
    d = np.array([1, 1, 5, 12, 200, 2000, 5000])
    B, names = rec_basis(np.log(np.maximum(d, 1)), np.log1p(r), "hinge")
    assert names == RPAR + HINGE_RD + HINGE_R
    assert np.array_equal(B[:, 0], (r > 0).astype(float))
    np.testing.assert_allclose(B[:, 1], np.log(np.maximum(r, 1)), atol=1e-12)
    for i, k in enumerate(KNOTS_R):
        np.testing.assert_allclose(B[:, 2 + len(HINGE_RD) + i], np.maximum(np.log(np.maximum(r, 1)) - k, 0), atol=1e-12)
    for i, k in enumerate(KNOTS["log_deg"]):
        np.testing.assert_allclose(B[:, 2 + i], np.maximum(np.log(d) - k, 0), atol=1e-12)
    B1, n1 = rec_basis(np.zeros(3), np.log1p([0, 1, 4]), "linear")
    assert n1 == RPAR and B1.shape == (3, 2)


def test_share_elasticity_log1p_and_logr():
    # linear kernel alpha log d + gamma log(1 + r): kernel e = alpha + gamma everywhere; share e at r = 1 is
    # alpha + gamma / 2 and at the head tends to alpha + gamma
    c = {"log_deg": 0.3, "lrec30": 0.6}
    e = elasticities(c, "log1p")
    assert np.isclose(e["e_kernel_takeoff"], 0.9) and np.isclose(e["rho_kernel"], 1.0)
    assert np.isclose(e["e_share_takeoff"], 0.6) and np.isclose(e["e_share_head"], 0.9)
    # same numbers under log r: kernel and share elasticities coincide
    e2 = elasticities({"log_deg": 0.3, "lrec": 0.6}, "logr")
    assert np.isclose(e2["e_kernel_takeoff"], e2["e_share_takeoff"]) and np.isclose(e2["rho_share"], 1.0)
