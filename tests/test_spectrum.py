"""Checks against the original site Fock space with the conventional positive-U term."""

from itertools import combinations
from fractions import Fraction

import numpy as np
import pytest

from interface_energy.graph import Graph, path, cycle
from interface_energy.spectrum import bracket, certify


def fock_minimum(graph, u, number):
    n = graph.n
    basis = [sum(1 << i for i in s) for s in combinations(range(2 * n), number)]
    index = {x: j for j, x in enumerate(basis)}
    h = np.zeros((len(basis), len(basis)), complex)
    for j, x in enumerate(basis):
        h[j, j] = u / 2 * sum((x >> (2 * i)) & 3 in (0, 3) for i in range(n))
        for a, b, t in graph.edges:
            for spin in (0, 1):
                src, dst = 2 * a + spin, 2 * b + spin
                if (x >> src) & 1 and not (x >> dst) & 1:
                    y = x ^ (1 << src)
                    sign = (-1) ** ((x % (1 << src)).bit_count() + (y % (1 << dst)).bit_count())
                    i = index[y ^ (1 << dst)]
                    h[i, j] -= sign * t
                    h[j, i] -= sign * t
    return np.linalg.eigvalsh(h)[0]


@pytest.mark.parametrize(
    "graph",
    [
        path(1),
        path(2),
        path(3),
        cycle(4),
        cycle(4, -1),
        Graph(4, ((0, 1, 1), (0, 2, -1), (0, 3, 2))),
        path(5),
    ],
)
@pytest.mark.parametrize("u", [2, 4, 8])
def test_dual_bracket_against_all_charges(graph, u):
    values = [fock_minimum(graph, u, q) for q in range(2 * graph.n + 1)]
    assert abs(min(values) - values[graph.n]) < 1e-10
    lo, hi, cert = bracket(graph, u, digits=7)
    assert float(lo) <= min(values) + 1e-10 <= float(hi) + 2e-10
    assert hi - lo < Fraction(1, 10**6)
    assert certify(graph, u, cert) == (lo, hi)


def test_dimer_analytic_floor_and_anti_tamper():
    lo, hi, cert = bracket(path(2), 4, 7)
    assert (2 - lo) ** 2 > 8 and (2 - hi) ** 2 <= 8
    with pytest.raises(ValueError):
        certify(path(2), 4, dict(cert, lower=str(hi + Fraction(1, 10**30))))
    with pytest.raises(ValueError):
        certify(path(2), 4, dict(cert, vector=[0] * 3))
    with pytest.raises(ValueError):
        certify(path(2), 4.0, cert)


def test_graph_input_rejects_odd_cycle_or_duplicate_edge():
    with pytest.raises(ValueError):
        cycle(3)
    with pytest.raises(ValueError):
        Graph(2, ((0, 1, 1), (1, 0, 1)))


def test_exact_gram_residual_check_disallows_nonpositive_big_matrices():
    from flint import fmpz_mat
    from interface_energy.spectrum import fast_positive

    n = 32
    a = fmpz_mat([[1 + int(i == j) for i in range(n)] for j in range(n)])
    assert fast_positive(2**120 * a)
    b = a * 2**120
    b[1, 0] += 1
    assert not fast_positive(b)
    # The lowest eigenvalue is negative even though a float conversion hides the sign.
    b = fmpz_mat([[2**100 for i in range(n)] for j in range(n)])
    b[0, 0] -= 1
    assert not fast_positive(b)
