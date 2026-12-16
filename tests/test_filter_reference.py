"""Reconstruct the published recurrence with all up modes before all down modes.

Separate from the site-interleaved action in projection.py. Off-site hopping
within each spin uses an open-chain minus sign and a plus sign across the
seam, since three occupied sites intervene in a four-fermion sector.
"""

from fractions import Fraction as F
from itertools import combinations
import csv
import pytest
from flint import fmpz_mat
from interface_energy.inventory import BASE
from interface_energy.projection import dressing


def reference(u, seed, steps, scale, *, include_doublons=True):
    basis = [frozenset(a) for a in combinations(range(8), 4)]
    n = len(basis)
    h = fmpz_mat(n, n)
    d = []
    start = []
    for i, up in enumerate(basis):
        d.append([len(up & dn) for dn in basis])
        for j, other in enumerate(basis):
            diff = sorted(up ^ other)
            if len(diff) == 2:
                h[i, j] = {1: -1, 7: 1}.get(diff[1] - diff[0], 0)
        # A local singlet gives equal signs in the two-species ordering.
        ok = (
            up == {0, 2, 4, 6}
            if seed == "neel"
            else all(len(up & {k, k + 1}) == 1 for k in range(0, 8, 2))
        )
        start.append([int(ok and not up & dn) for dn in basis])

    def dot(x, y):
        return sum(a * b for s, t in zip(x, y, strict=True) for a, b in zip(s, t, strict=True))

    def apply(state, interaction):
        v = fmpz_mat(state)
        hop = h * v + v * h
        return [
            [int(hop[i, j]) + interaction * d[i][j] * state[i][j] for j in range(n)] for i in range(n)
        ]

    size = dot(start, start)
    x = start
    for _ in range(steps):
        y = apply(x, u if include_doublons else 0)
        z = [[scale * a - b for a, b in zip(v, w, strict=True)] for v, w in zip(x, y, strict=True)]
        a = dot(start, z)
        x = [[z[i][j] * size if d[i][j] else start[i][j] * a for j in range(n)] for i in range(n)]
    norm = dot(x, x)
    probability = F(sum(x[i][j] ** 2 for i in range(n) for j in range(n) if d[i][j] == 0), norm)
    return F(dot(x, apply(x, u)), norm), probability


@pytest.mark.parametrize(
    "u,seed,steps,scale", [(2, "neel", 16, 10), (4, "dimers", 8, 20), (24, "dimers", 1, 24)]
)
def test_full_hamiltonian_filter_matches_exact_archived_fractions(u, seed, steps, scale):
    with (BASE / "projection.csv").open() as src:
        row = next(r for r in csv.DictReader(src) if int(r["u"]) == u)
    target = F(row["energy"]), F(row["success"])
    assert reference(u, seed, steps, scale) == target
    if steps > 1:
        second = dressing(u, seed, 2, scale)
        assert reference(u, seed, 2, scale) == (second["energy"], second["success"])
        wrong = reference(u, seed, steps, scale, include_doublons=False)
        assert wrong != target
        if u == 2:
            assert wrong[0] > F("-5.78238")
