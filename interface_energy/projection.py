"""Exact eight-site states separated by the electron and spin witnesses.

The operator F fixes the singly occupied component to a chosen direction
and allows arbitrary charge excitations. Only its algebraic action is used.
There is no numerical diagonalization in constructing these states.
"""

import gzip
import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations

from .contact import RATIOS
from .graph import path
from .inventory import BASE, write_csv
from .spectrum import certify


@lru_cache(None)
def ring_basis():
    strings = [sum(1 << (2 * i) for i in support) for support in combinations(range(8), 4)]
    states = tuple(a | (b << 1) for a in strings for b in strings)
    index = {s: i for i, s in enumerate(states)}
    sites = [[(s >> (2 * i)) & 3 for i in range(8)] for s in states]
    pairs = [occ.count(3) for occ in sites]
    hopping = []
    for j, x in enumerate(states):
        neighbors = []
        for src in range(16):
            dst = (src + 2) % 16
            if ((x >> src) ^ (x >> dst)) & 1:
                a, b = sorted([src, dst])
                y = index[x ^ (1 << a) ^ (1 << b)]
                sign = 1 if (x & ((1 << b) - (1 << (a + 1)))).bit_count() % 2 else -1
                neighbors.append((y, sign))
        hopping.append(neighbors)
    return sites, pairs, hopping


def dressing(u, seed, steps, scale):
    if any(type(x) is not int or x < 1 for x in (u, steps, scale)):
        raise ValueError("positive integer parameters required")
    sites, pairs, hopping = ring_basis()
    if seed == "dimers":
        # Site-ordered product of four normalized singlets, up to its common factor.
        start = [
            (-1) ** o[::2].count(2) if all({o[i], o[i + 1]} == {1, 2} for i in range(0, 8, 2)) else 0
            for o in sites
        ]
        depth = 2
    elif seed == "neel":
        start = [int(o == [1, 2] * 4) for o in sites]
        depth = 1
    else:
        raise ValueError("unknown projected spin state")

    def dot(x, y):
        return sum(v * w for v, w in zip(x, y, strict=True))

    def act(x):
        return [u * p * x[i] + sum(sign * x[j] for j, sign in hopping[i]) for i, p in enumerate(pairs)]

    d = dot(start, start)
    x = start
    for _ in range(steps):
        y = [scale * v - w for v, w in zip(x, act(x), strict=True)]
        overlap = dot(start, y)
        x = [v * d if p else s * overlap for v, s, p in zip(y, start, pairs, strict=True)]
    z = dot(x, x)
    success = F(dot(start, x) ** 2, d * z)
    if not (0 < success < 1) or success != F(sum(v * v for v, p in zip(x, pairs) if not p), z):
        raise ValueError("projection check failed")
    return dict(
        u=u,
        seed=seed,
        steps=steps,
        scale=scale,
        energy=F(dot(x, act(x)), z),
        success=success,
        projected_depth=depth,
    )


def cases(folder):
    with gzip.open(folder / "ring8.json.gz", "rt") as f:
        records = dict(zip(RATIOS, json.load(f), strict=True))
    rows = []
    for u, seed, r, s in [(2, "neel", 16, 10), (4, "dimers", 8, 20), (24, "dimers", 1, 24)]:
        row = dressing(u, seed, r, s)
        p = {m: certify(path(m), u, records[u][m])[0] for m in range(1, 8)}
        low = min(p[m] + p[8 - m] for m in range(1, 5))
        if row["energy"] >= low:
            raise ValueError("electronic witness not violated")
        row.update(bisep_floor=low, margin=low - row["energy"])
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = cases(BASE)
    write_csv(BASE / "projection.csv", rows)
    for row in rows:
        print({k: float(v) if type(v) is F else v for k, v in row.items()})
