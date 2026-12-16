from fractions import Fraction as F
from interface_energy.defect import arcs, calculate, isolations
from interface_energy.graph import cycle


def test_ring_cuts_count_and_an_isolated_weak_site(tmp_path):
    assert len(list(arcs(8))) == 28
    rows = calculate(tmp_path, True)
    assert rows == calculate(tmp_path, False)
    weak = next(r for r in rows if r["ratio"] == F(1, 2))
    homogeneous = next(r for r in rows if r["ratio"] == 1)
    assert weak["split"] == 1 and weak["at"] == 0
    assert homogeneous["split"] == 2
    assert weak["gap_hi"] < F(26, 100)
    assert all(weak[f"iso_{i}_lo"] > weak["gap_hi"] for i in range(1, 5))
    assert homogeneous["iso_0_lo"] > homogeneous["gap_hi"]


def test_crossing_bonds_have_empty_expectations_regardless_of_flux():
    a, b = isolations(cycle(8), 4), isolations(cycle(8, -1), 4)
    for x, y in zip(a, b):
        assert max(x[0], y[0]) <= min(x[1], y[1])
