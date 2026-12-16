"""Integer variational construction in the untransformed electron basis."""

from fractions import Fraction as F
import pytest
import numpy as np
from interface_energy.graph import rectangle
from interface_energy.spectrum import bracket
from interface_energy.tiles import trial, quotient


@pytest.mark.parametrize("flux", [False, True])
def test_tile_rayleigh_and_spin_conventions(flux):
    g = rectangle(2, 3, flux)
    c = trial(g, 4)
    a, b, _ = bracket(g, 4)
    q = quotient(g, 4, c)
    assert a <= q <= b + F(1, 10**8)
    assert quotient(rectangle(2, 3, not flux), 4, c) > q
    with pytest.raises(ValueError):
        quotient(g, 4, np.zeros_like(c))
    with pytest.raises(ValueError):
        quotient(g, 4, c.astype(float))
    with pytest.raises(ValueError):
        quotient(g, 4, c.astype(np.int64) * 2**26)
    with pytest.raises(ValueError):
        quotient(g, 4, c[:-1])


def test_nontrivial_thermal_and_exact_depth_check(tmp_path):
    from interface_energy.tiles import margins

    e = F(-17, 25)
    ans = margins(e, F(-33, 50), F(-681, 1000), F(1, 100))
    assert ans > 0
    with pytest.raises(ValueError):
        margins(e, F(-33, 50), F(-681, 1000), F(2, 100))
    with pytest.raises(ValueError):
        margins(e, F(-69, 100), F(-70, 100), F(0))
