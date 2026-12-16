from fractions import Fraction as F
from interface_energy.seam import cube_trial
from interface_energy.spectrum import bracket
from interface_energy.tiles import quotient


def test_planar_witness_excludes_winding_cases():
    g, c = cube_trial()
    e = quotient(g, 4, c) / 8
    assert e == F(-10564, 14843)
    assert e < F("-.6539046")
    low, high, _ = bracket(g, 4)
    assert low < high <= 8 * e
