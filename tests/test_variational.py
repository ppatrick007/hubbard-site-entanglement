"""Compare signed-matrix-product contraction with ordinary, untransformed Fock space."""

from fractions import Fraction as F
from itertools import product
import numpy as np
import pytest

from interface_energy.variational import quotient, search
from interface_energy.graph import rectangle
from interface_energy.spectrum import bracket


def tree():
    # Four sites. The MPS position ordering may permute the physical sites.
    c = [np.eye(4 ** (j + 1), dtype=int).reshape(4**j, 4, 4 ** (j + 1)) for j in range(3)]
    last = np.zeros((64, 4, 1), dtype=int)
    for j, x in enumerate(product(range(4), repeat=4)):
        if sum(s % 2 for s in x) == sum(s // 2 for s in x) == 2:
            last[j // 4, j % 4, 0] = j % 13 - 5
    c.append(last)
    return c


def direct(c, order, g, u):
    labels = list(product(range(4), repeat=4))
    amps = {sum(x << 2 * i for i, x in enumerate(s)): int(y) for s, y in zip(labels, c[-1].ravel()) if y}
    den = sum(x * x for x in amps.values())
    num = 0
    for b, v in amps.items():
        num += u * v * v * sum((b >> (2 * i)) & 3 == 3 for i in range(4))
        for i, j, t in g.edges:
            for spin in (0, 1):
                a, d = 2 * order.index(i) + spin, 2 * order.index(j) + spin
                if ((b >> a) ^ (b >> d)) & 1:
                    small, big = sorted([a, d])
                    z = b ^ ((1 << a) | (1 << d))
                    num += (
                        v
                        * amps.get(z, 0)
                        * t
                        * (-1) ** (1 + (b & ((1 << big) - (1 << (small + 1)))).bit_count())
                    )
    return F(num, den)


@pytest.mark.parametrize("order", [[0, 1, 3, 2], [2, 3, 0, 1], [3, 0, 1, 2]])
@pytest.mark.parametrize("flux", [0, 1])
def test_fermion_signs(order, flux):
    g = rectangle(2, 2, flux)
    c = tree()
    assert quotient(g, 4, c, order) == direct(c, order, g, 4)
    with pytest.raises(ValueError):
        quotient(g, 4, c, [0, 0, 2, 3])
    c[-1][0, 0, 0] = 1
    with pytest.raises(ValueError):
        quotient(g, 4, c, order)


def test_tiny_search():
    pytest.importorskip("tenpy")
    for flux in (0, 1):
        c, order, estimate = search(2, 2, flux, 16, 4)
        g = rectangle(2, 2, flux)
        e = quotient(g, 4, c, order)
        lo, hi, _ = bracket(g, 4)
        assert lo <= e and abs(float(hi - e)) < 1e-5 and abs(estimate - float(e)) < 1e-6


@pytest.mark.parametrize("flux", [False, True])
def test_charge_block_contraction_matches_dense(flux):
    from interface_energy.variational import block_quotient

    g = rectangle(2, 2, flux)
    c = tree()
    for order in ([0, 1, 2, 3], [1, 2, 0, 3], [0, 3, 2, 1]):
        assert block_quotient(g, 4, c, order) == quotient(g, 4, c, order)
    c[-1] *= 0
    with pytest.raises(ValueError):
        block_quotient(g, 4, c, [0, 1, 2, 3])
