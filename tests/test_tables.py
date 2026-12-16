from fractions import Fraction as F
from interface_energy.inventory import BASE
from interface_energy.tables import render, outward


def test_directed_rounding_and_manuscript_thresholds(tmp_path):
    a = F(-7, 13)
    assert F(outward(a, False, 6)) <= a <= F(outward(a, True, 6))
    render(BASE, tmp_path)
    r = (tmp_path / "square_table.tex").read_text()
    assert "-0.6539046" in r and "-0.7957031" in r
    assert len(r.splitlines()) == 12
    assert "0.9075162" in (tmp_path / "ring_table.tex").read_text()
