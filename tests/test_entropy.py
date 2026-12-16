"""Compare the two-orbital reduction to full stars in the physical occupation basis."""

from fractions import Fraction as F
import numpy as np
import pytest
from scipy.linalg import expm
from interface_energy.entropy import envelope, local_proof, star_grid
from interface_energy.thermal import FLOORS


def full_star(d):
    # Explicit center-last Fock ordering with complex phases and no down-hole transform.
    n = 4 ** (d + 1)
    mask = 3 << (2 * d)
    h = np.zeros((n, n), complex)
    for j in range(n):
        h[j, j] = 2 * int((j & mask) in (0, mask))
        for left in range(2 * d):
            r = 2 * d + (left % 2)
            if ((j >> left) ^ (j >> r)) & 1:
                minus = (-1) ** (j & ((1 << r) - (1 << (left + 1)))).bit_count()
                h[j ^ (1 << left) ^ (1 << r), j] = -minus * np.exp(
                    0.61j * (left // 2 + 1) * (1 if (j >> left) & 1 else -1)
                )
    return h


@pytest.mark.parametrize("d", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("flux", [0, 1])
def test_star_trace_against_full_occupation_basis(d, flux):
    a, b, c = envelope(flux)
    h = full_star(d)
    m = 4**d
    partial = np.einsum("abad->bd", expm(-float(a) * h).reshape(4, m, 4, m))
    log = np.log(np.linalg.eigvalsh(partial)[-1])
    assert log < float(b + (d - 2) * c)
    dual = local_proof(d, a, b + (d - 2) * c)
    assert min(dual) > 0
    assert len(dual) == 4
    with pytest.raises(ValueError):
        local_proof(d, a, F(str(log - 0.001)))


def test_star_grid_strictly_beats_plaquettes():
    from interface_energy.thermal import cutoff

    for p, q, expected in [(0, F("-.77152945"), 106), (1, F("-.95573176"), 172)]:
        theta, margin = star_grid(q, FLOORS[p], p)
        a, b, c = envelope(p)
        assert theta == F(expected, 1000)
        assert theta > cutoff(q, FLOORS[p], p)
        assert margin > 0 and margin <= (b + a * FLOORS[p]) / 1000
    with pytest.raises(ValueError):
        star_grid(FLOORS[0], FLOORS[0], 0)
    with pytest.raises(ValueError):
        envelope(2)
    with pytest.raises(ValueError):
        local_proof(5, F(7, 10), F(2))


def test_boundary_correction_only_applies_to_the_whole_open_rectangle():
    from interface_energy.entropy import box_grid

    for p, q, temp in [(0, F("-.77152945"), 112), (1, F("-.95573176"), 187)]:
        t, r = box_grid(q, FLOORS[p], p, 18, 6)
        assert t == F(temp, 1000) and r > 0
        assert box_grid(q, FLOORS[p], p, 6, 18) == (t, r)
        assert box_grid(q, FLOORS[p], p, 18000, 6000)[0] == star_grid(q, FLOORS[p], p)[0]
    with pytest.raises(ValueError):
        box_grid(F(-1), FLOORS[0], 0, 0, 6)
