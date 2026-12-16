"""Cross-check the local variational generator in the full Fock basis."""

from fractions import Fraction as F
import numpy as np
from interface_energy.resolvent import (
    stress,
    constants,
    flux_cube,
    cube_formula,
    cube_energy,
    dimer_slack,
)


def test_weak_limit_and_strong_limit():
    # Check both powers with the full finite-U correction, not an asymptotic fit.
    for u in (F(1, 10**6), F(1), F(10**6)):
        expected = u**2 / (24**2 * (1152 + 25 * u) ** 2 * 72 * (24 + u))
        assert constants(3, F(3), u)[-1] == expected
        assert dimer_slack(u) > 0
    assert dimer_slack(F(1, 4)) > 0


def test_uniform_gapped_cube_at_zero_and_weak_coupling():
    h = flux_cube()
    e = np.linalg.eigvalsh(h)
    assert np.allclose(e, np.sort([v * np.sqrt(2) + w for v in (-1, 1) for w in (-1, 1)] * 2))
    assert np.count_nonzero(h, axis=1).tolist() == 8 * [3]
    assert abs(cube_energy(0)) < 1e-11
    assert cube_formula() == F(3, 128)
    a = cube_energy(0.04) / 0.04**2
    b = cube_energy(0.02) / 0.02**2
    assert abs((4 * b - a) / 3 - 3 * np.sqrt(2) / 128) < 1e-7


def test_positivity_and_local_rotation():
    rows = list(stress())
    assert len(rows) >= 20
    for x in rows:
        assert x["derivative"] <= -x["required"]
        assert x["gap"] >= x["lower"] > 0
        assert x["variation_error"] < 2e-9
        assert x["resolvent_error"] < 2e-9
        assert x["pairing"] >= x["pair_floor"]
        assert abs(x["curvature"]) < x["curvature_limit"]
