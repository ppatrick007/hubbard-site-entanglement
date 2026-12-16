"""Sharp-number counterexamples to identifying electronic depth with extracted spins."""

from fractions import Fraction as F
import pytest
from interface_energy.projection import dressing, cases
from interface_energy.inventory import BASE


def test_analytic_one_hop_norm_and_quotient():
    r = dressing(24, "dimers", 1, 24)
    assert r["energy"] == F(-120, 149)
    assert r["success"] == F(144, 149)
    assert r["projected_depth"] == 2
    for u in (2, 4, 8, 16, 32, 64, 128):
        d = dressing(u, "dimers", 1, u)
        assert d["energy"] == -F(20 * u, u * u + 20)
        assert d["success"] == F(u * u, u * u + 20)


def test_three_product_filters_are_strict():
    result = cases(BASE)
    assert [r["projected_depth"] for r in result] == [1, 2, 2]
    assert all(r["energy"] < r["bisep_floor"] and r["success"] > F(1, 10) for r in result)
    with pytest.raises(ValueError):
        dressing(4, "bad vector", 1, 3)
