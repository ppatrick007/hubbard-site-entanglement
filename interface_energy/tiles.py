"""Variational upper bounds using untransformed repulsive half-filled electrons.

The problem registry fixes the tile, hopping signs, charge, repulsion and
basis order. Each file contributes only integer amplitudes. Hopping across
different tiles has zero expectation because each tile has sharp charge.
"""

import argparse
from fractions import Fraction
from itertools import combinations
from math import comb
import csv

import numpy as np

from .graph import rectangle
from .inventory import BASE, decimal, write_csv

TILE = (3, 4)
U = 4


def terms(graph):
    from scipy.sparse import csr_matrix

    if graph.n % 2:
        raise ValueError("the trial requires an even number of sites")
    configurations = [c for c in combinations(range(graph.n), graph.n // 2)]
    positions = {c: i for i, c in enumerate(configurations)}
    # Apply each single hop by removing an occupied site and inserting another.
    # Its sign is the parity of this reordering in the ordered list.
    rows, cols, values = [], [], []
    for col, c in enumerate(configurations):
        for a, b, t in graph.edges:
            if (a in c) == (b in c):
                continue
            src, dst = (a, b) if a in c else (b, a)
            y = tuple(sorted((set(c) - {src}) | {dst}))
            rows.append(positions[y])
            cols.append(col)
            values.append(t if (c.index(src) + y.index(dst)) % 2 else -t)
    n = len(configurations)
    hopping = csr_matrix((values, (rows, cols)), shape=(n, n), dtype=np.int64)
    masks = np.array([sum(1 << i for i in c) for c in configurations], dtype=np.int64)
    doubles = np.bitwise_count(np.bitwise_and.outer(masks, masks)).astype(np.int64)
    return hopping, doubles


def trial(g, u):
    from scipy.sparse.linalg import LinearOperator, eigsh

    h, d = terms(g)
    h = h.astype(float)
    m = d.size

    def apply(v):
        x = v.reshape(d.shape)
        return (h @ x + (h @ x.T).T + u * d * x).ravel()

    op = LinearOperator((m, m), matvec=apply, dtype=float)
    v0 = np.random.default_rng(187).standard_normal(m)
    _, v = eigsh(op, v0=v0, k=1, which="SA", tol=1e-11)
    return np.rint(v[:, 0].reshape(d.shape) * (2**24 / np.max(np.abs(v)))).astype(np.int32)


def quotient(g, u, amplitudes):
    n = comb(g.n, g.n // 2)
    if (
        type(u) is not int
        or u <= 0
        or amplitudes.shape != (n, n)
        or amplitudes.dtype.kind != "i"
        or amplitudes.dtype.itemsize > 8
    ):
        raise ValueError("invalid trial coefficients")
    c = amplitudes.astype(np.int64)
    limit = max(int(c.max()), -int(c.min()))
    # Absolute row sums also bound intermediate sums in either spin sector.
    rowsum = 2 * sum(abs(t) for i, j, t in g.edges) + u * g.n
    if limit == 0 or rowsum * limit * limit >= 2**63:
        raise ValueError("trial has zero norm or unsafe integer range")
    h, d = terms(g)
    hc = h @ c + (h @ c.T).T + (d * u) * c
    numerator = sum(map(int, (c * hc).flat))
    denominator = sum(map(int, (c * c).flat))
    return Fraction(numerator, denominator)


def margins(energy, floor11, floor12, temp):
    """Check an exact electronic depth of twelve for a product of tiles.

    The canonical entropy per site is at most ln(4). The Taylor polynomial
    for exp(1.387) below proves the rational upper bound on ln(4).
    """
    from math import factorial

    log4 = Fraction(1387, 1000)
    if sum(log4**i / factorial(i) for i in range(12)) <= 4:
        raise ValueError("logarithm inequality")
    if temp < 0 or not floor12 <= energy < floor11 or energy + temp * log4 >= floor11:
        raise ValueError("thermal or zero-temperature depth bound failed")
    return floor11 - energy - temp * log4


def run(folder, search=False, output_dir=None):
    import math

    with (folder / "thresholds.csv").open() as f:
        floors = {(int(row["k"]), int(row["flux"])): Fraction(row["lower"]) for row in csv.DictReader(f)}
    rows = []
    for flux in (0, 1):
        g = rectangle(*TILE, flux)
        path = folder / f"tile_3x4_flux{flux}.npz"
        if search:
            x = trial(g, U)
            with path.open("xb") as f:
                np.savez_compressed(f, x=x)
        with np.load(path, allow_pickle=False) as z:
            e = quotient(g, U, z["x"]) / g.n
        margin = floors[11, flux] - e
        temp = Fraction(18 if flux == 0 else 22, 1000)
        surplus = margins(e, floors[11, flux], floors[12, flux], temp)
        rows.append(
            dict(
                flux=flux,
                energy=e,
                upper=decimal(e, math.ceil, 8),
                separation=margin,
                margin=decimal(margin, math.floor, 7),
                temperature=temp,
                thermal_surplus=surplus,
            )
        )
        print(f"flux {flux} pi: upper {float(e):.10f}, gap {float(margin):.10f} per site")
    write_csv((output_dir or folder) / "tiles.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true")
    run(BASE, parser.parse_args().search)
