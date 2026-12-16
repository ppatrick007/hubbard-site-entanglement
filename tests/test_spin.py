from fractions import Fraction as F
import numpy as np
from interface_energy.spin import tensors, basis_lower, enclosure, dual_check


def test_shifted_singlet_chain_and_uniform_spin():
    assert np.linalg.eigvalsh(tensors(2, 1)[0] / 2).tolist() == [-1.0, 0.0]
    assert basis_lower(2, F(-10001, 10000))
    assert not basis_lower(2, F(-1) + F(1, 10**30))
    assert not basis_lower(2, F(-1))
    # A staggered field lowers the true dimer energy.
    assert not basis_lower(2, F(-1), F(1, 4), F(1, 4))


def test_dual_square_is_a_one_sided_proof():
    assert dual_check(3, F(1), F(-163, 100)) > 0
    assert dual_check(3, F(1), F(-162, 100)) == 0


def test_eight_site_spin_order_and_reference():
    a = enclosure()
    assert all(lo <= hi and hi - lo < F(1, 10000) for lo, hi in a.values())
    assert a[2][1] < min(a[i][0] for i in (1, 3, 4))
    # Figure 3 of Siloi and Troiani, qubit panel, shifted energy differences.
    for i, reading in [(1, 0.526), (2, 0.408), (3, 0.509), (4, 0.419)]:
        assert abs(float(a[i][0] - a[0][1]) - reading) < 0.002
