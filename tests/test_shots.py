"""Single-state coverage, energy conventions and strict decisions for the five settings."""

from fractions import Fraction as F
import pytest
from interface_energy.shots import settings, trial_plan, bound, estimate, read, plans


def test_cover_and_degrees():
    w = settings(18, 6)
    assert w == dict(charge=108, x0=108, x1=96, y0=108, y1=72)
    assert sum(w.values()) == 492
    assert settings(1, 1) == dict(charge=1)
    assert settings(2, 3) == dict(charge=6, x0=6, y0=4, y1=4)
    for a in (0, 1.2, True):
        with pytest.raises(ValueError):
            settings(a, 6)


def test_power_and_size_bound():
    counts = trial_plan(18, 6, 200)
    assert sum(counts.values()) == 98400
    r = F(45, 1000)
    risk = bound(18, 6, counts, r)
    assert 0 < risk < F(1, 100)
    assert bound(18, 6, counts, r - F(1, 100)) > F(1, 100)
    rows = plans()
    assert [d["flux"] for d in rows] == [0, 1]
    assert all(d["headroom"] > 0 and d["risk_upper"] < F(1, 100) for d in rows)
    for v in (0, -2, 0.04):
        with pytest.raises(ValueError):
            bound(18, 6, counts, v)


def test_read_centered_totals(tmp_path):
    p = tmp_path / "data.csv"
    # A single isolated spin-balanced dimer in its bonding orbital carries
    # shifted interaction 2, hopping -2 and hence zero mean reference energy.
    p.write_text("setting,shots,centered_total\ncharge,10,0\nx0,10,-20\n")
    counts, tot = read(p)
    assert estimate(2, 1, counts, tot) == 0
    assert estimate(2, 1, counts, dict(charge=-20, x0=0)) == 0
    for data in [
        dict(charge=0),
        dict(charge=0, x0=21),
        dict(charge=1, x0=0),
        dict(charge=0, x0=0, fake=0),
    ]:
        with pytest.raises(ValueError):
            estimate(2, 1, counts, data)
    p.write_text("setting,shots,centered_total\ncharge,10,0\ncharge,10,0\n")
    with pytest.raises(ValueError):
        read(p)
    with pytest.raises(ValueError):
        bound(18, 6, counts, F(1, 20))


def test_half_filled_totals_must_be_attainable():
    # Each half-filled image has the same number of holes and doublons.
    counts = trial_plan(18, 6, 200)
    totals = dict(charge=-1620002, x0=-615600, x1=-547200, y0=-615600, y1=-410400)
    with pytest.raises(ValueError):
        estimate(18, 6, counts, totals)
    totals["charge"] = -1620000
    assert estimate(18, 6, counts, totals) < 0
    # x0 covers every site. N particles split between the two eigenmodes.
    with pytest.raises(ValueError):
        estimate(18, 6, counts, dict(totals, x0=-615599))
    with pytest.raises(ValueError):
        estimate(1, 1, dict(charge=2), dict(charge=2))
    for d, known in zip(plans(), (F(".0008437"), F(".0196036")), strict=True):
        assert d["bias_safe"] == known
        assert 0 < d["headroom"] - 2 * known <= F(2, 10**7)
