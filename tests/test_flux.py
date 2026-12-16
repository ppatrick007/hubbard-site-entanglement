"""Complex arithmetic, signed special cases, and interpolation safeguards."""

from fractions import Fraction as F
from itertools import product
import pytest

from interface_energy.graph import rectangle
from interface_energy.spectrum import bracket
from interface_energy.magnetic import gauge, phase, point, prove, numeric, curvature


def test_integer_gauge_is_flux_faithful():
    cell = tuple(product(range(2), range(2)))
    g = gauge(cell)
    assert g == gauge(tuple((y + 19, 5 - x) for x, y in reversed(cell)))
    assert sum(abs(m) for _, _, m in g.edges) == 1
    loop = tuple(p for p in product(range(3), range(3)) if p != (1, 1))
    assert sum(abs(m) for _, _, m in gauge(loop).edges) >= 4
    assert phase(F(0))[:2] == (1, 0)
    assert phase(F(1))[:2] == (0, 1)
    assert phase(F(2))[:2] == (-1, 0)


@pytest.mark.parametrize("shape", [(2, 2), (2, 3)])
def test_endpoints_and_trial_slopes(shape):
    g = gauge(tuple(product(*(range(x) for x in shape))))
    for p in [F(0), F(2)]:
        d = point(g, p)
        a, b = bracket(rectangle(*shape, pi_flux=p == 2), 4)[:2]
        assert d.lo <= b / g.n and d.hi >= a / g.n
    p = F(9, 10)
    mid = point(g, p)
    step = F(1, 10000)
    assert 0 < mid.hi - mid.lo < F(1, 10**6)
    assert mid.lo <= numeric(g, float(p))[0] <= mid.hi
    forward = numeric(g, float(p + step))[0]
    backward = numeric(g, float(p - step))[0]
    assert abs((forward - backward) / float(2 * step) - float(mid.slope)) < 2e-6
    assert forward <= float(mid.hi + mid.slope * step + curvature(g) * step**2 / 2)
    with pytest.raises(ValueError):
        prove(g, p, dict(mid.data, lower="1"))
    with pytest.raises(ValueError):
        prove(g, p, dict(mid.data, real=[1]))


def test_continuum_bounds_reject_false_bracket():
    from interface_energy.flux_scan import slopes, left, right, phi_ratio
    from functools import lru_cache

    cached = lru_cache(None)(lambda g, p: point(g, p, 8))
    gap = slopes(cached, left, right)
    assert gap > F(1, 50)
    # Cells entirely before the switch cannot bracket the sign change.
    with pytest.raises(ValueError):
        slopes(cached, F("1.0700"), F("1.070001"))
    assert F("0.52313") < phi_ratio(left)[0] < phi_ratio(right)[1] < F("0.52314")


def test_interval_rejects_insufficient_support_or_wrong_side():
    from interface_energy.flux_scan import strict, square, ladder

    mid = F("1.071")

    def fn(g, p):
        return point(g, p, 8)

    a, b = mid - F(1, 10000), mid + F(1, 10000)
    low = [fn(square, p).lo for p in (a, b)]
    assert strict(square, low, ladder, fn(ladder, mid), a, b) > 0
    assert strict(square, [F(-10), F(-10)], ladder, fn(ladder, mid), a, b) < 0


def test_published_secants_can_be_recovered_from_four_outward_endpoints():
    from interface_energy.flux_scan import certify_rendered_secants
    from interface_energy.inventory import BASE
    import csv

    with (BASE / "flux_secants.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert certify_rendered_secants(rows) > F("0.02165")
    rows[0]["outward"] = "-9"
    with pytest.raises(ValueError):
        certify_rendered_secants(rows)
