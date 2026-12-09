"""logsum_welfare (scripts/v2_logsum_welfare.py): Train (2015) CS with V^e != V^d is maximised at V^d = V^e, equals the
plain logsum when V^e = V^d, and the PPS correction only enters the choice probability."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v2_logsum_welfare import logsum_welfare  # noqa: E402


def _sets(rng, n_sets=50, size=30):
    lens = rng.integers(5, size, n_sets)
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    n = lens.sum()
    return starts, rng.normal(size=n), rng.normal(size=n), rng.normal(scale=0.5, size=n)


def test_equals_logsum_when_aligned():
    rng = np.random.default_rng(0)
    starts, a, _, lq = _sets(rng)
    W, Ee, H, p = logsum_welfare(a, a, lq, starts)
    L = np.log(np.add.reduceat(np.exp(a - lq), starts))
    assert np.allclose(W, L)
    assert np.allclose(np.add.reduceat(p, starts), 1)
    assert np.allclose(W, Ee + H)


def test_max_at_ce():
    rng = np.random.default_rng(1)
    starts, soc, fit, lq = _sets(rng)
    ce = 0.6
    ve = ce * soc + fit
    grid = np.linspace(0, 1.5, 31)
    W = [logsum_welfare(c * soc + fit, ve, lq, starts)[0].mean() for c in grid]
    assert abs(grid[int(np.argmax(W))] - ce) < 0.051
