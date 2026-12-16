"""Examples of using global energy without overclaiming finite periodic coverage."""

import pytest
from fractions import Fraction as F
from interface_energy.experiment import certify, model_error, table


def test_compatible_sample_and_strict_uncertainty():
    data = table(0)
    assert certify(data, 6, 6, False, F("-0.671"), F(".005"))["at_least"] == 12
    assert certify(data, 6, 6, False, data[11], F(0))["at_least"] == 11
    assert certify(data, 6, 6, False, F("-.7382"), F(0))["at_least"] == 13
    assert certify(data, 6, 6, False, F("-4"), F(0))["consistent"] is False
    assert certify(data, 6, 6, False, F("-.737"), F(".1"))["at_least"] == 9


def test_narrow_torus_guard():
    # Three disjoint winding eight-site cubes violate the planar depth-eleven floor.
    e = -F(10564, 14843)
    r = certify(table(0), 4, 6, True, e, F(0))
    assert r["largest_k_checked"] == 3
    assert r["at_least"] <= 8
    assert certify(table(0), 14, 14, True, e, F(0))["at_least"] == 13
    for dims in [(5, 4), (4, 2)]:
        with pytest.raises(ValueError):
            certify(table(0), *dims, True, e, F(0))


def test_disorder_budget_and_invalid_inputs():
    assert model_error(24, F(3, 10), F(6, 10)) == F(3, 80)
    for h in (F(-1), -0.1):
        with pytest.raises(ValueError):
            certify(table(1), 6, 6, False, F(-1), h)
    with pytest.raises(ValueError):
        table(0.2)
