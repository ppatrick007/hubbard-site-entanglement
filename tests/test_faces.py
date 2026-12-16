"""The curve is a prescribed bipartition, with all four joining bonds cut."""

from fractions import Fraction as F
from math import sqrt
import pytest
from interface_energy.faces import cases, cube
from interface_energy.inventory import BASE
from interface_energy.resolvent import balanced_ed, flux_cube


def test_fixed_face_cut():
    rows = cases(BASE)
    assert len(rows) == 32
    for p in (0, 1):
        h = flux_cube()
        if not p:
            h = -abs(h)
        seq = [r for r in rows if r["flux"] == p]
        for row in seq:
            assert 0 < row["lower"] < row["upper"]
            assert row["upper"] - row["lower"] < row["lower"] / 300
        u = 1 / 8
        q = 2 * balanced_ed(h[:4, :4], u) - balanced_ed(h, u)
        assert seq[0]["lower"] <= q <= seq[0]["upper"]
        if p:
            assert abs(q / u**2 - 3 * sqrt(2) / 128) < 0.00002
        else:
            assert q > 3.9
        assert seq[-1]["u"] == 128


def test_face_graph_rejects_unrecognized_parameters():
    for p, u in [(2, F(1)), (1, 2.5), (0, F(0))]:
        with pytest.raises(ValueError):
            cube(u, p)
