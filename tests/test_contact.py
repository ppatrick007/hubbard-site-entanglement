"""Algebraic spin reference and fixed-size Hubbard checks."""

from fractions import Fraction as F

from interface_energy.contact import even_squares, reference, ring_record, ring_intervals


def test_diagonal_end_fields_exact():
    for m in [2, 4, 6]:
        s = even_squares(m)
        assert s["all_strict_above_quadratic"]
        assert s["vanishing"] == [(m // 2, 0), (m // 2, 1)]


def test_spin_and_electronic_order():
    result = reference()
    assert result["open_minimizer"] == result["spin_minimizer"] == 2
    assert result["mismatch"] == F(1, 2)
    assert result["el_gap"][0] > F("0.90751")
    assert result["el_gap"][1] < F("0.90752")


def test_finite_u_comparison():
    for u in [2, 4, 16]:
        d = ring_intervals(u, ring_record(u))
        assert d[2][1] < min(d[m][0] for m in (1, 3, 4))


def test_spin_replay_without_diagonalizing(monkeypatch):
    import numpy as np
    import pytest
    from interface_energy.spin import spin_vectors

    vectors = spin_vectors()
    expected = reference()

    def forbidden(*a, **kw):
        raise AssertionError("the archived replay must not need an eigensolver for the spin trial")

    monkeypatch.setattr(np.linalg, "eigh", forbidden)
    assert reference(vectors) == expected
    vectors["cycle8"]["amplitudes"] = [0]
    with pytest.raises(ValueError):
        reference(vectors)
