"""Direct repulsive-sector checks of the plotted spectral differences.

Run from the project root with Python 3.12, NumPy and SciPy. These are
floating-point cross-checks. The bounds come from interface_energy.verify.
"""

import csv
from ast import literal_eval
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

from interface_energy.independent import physical_energy

DATA = Path("data")
TOL = 1e-9


def rows(name):
    with (DATA / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def check(value, row, lo="lower", hi="upper"):
    a, b = map(lambda k: float(F(row[k])), (lo, hi))
    if not a - TOL <= value <= b + TOL:
        raise ArithmeticError((value, a, b))


@lru_cache(None)
def hopping(n, edges, count):
    basis = [sum(1 << j for j in occ) for occ in combinations(range(n), count)]
    pos = {s: i for i, s in enumerate(basis)}
    ii, jj, vv = [], [], []
    for col, s in enumerate(basis):
        for a, b, weight in edges:
            lo, hi = sorted((a, b))
            if ((s >> lo) ^ (s >> hi)) & 1:
                parity = (s & ((1 << hi) - (2 << lo))).bit_count() % 2
                ii.append(pos[s ^ (1 << lo) ^ (1 << hi)])
                jj.append(col)
                vv.append(weight if parity else -weight)
    return csr_matrix((vv, (ii, jj)), shape=(len(basis),) * 2), basis


@lru_cache(None)
def energy(n, edges, u):
    if n == 1:
        return 0.0
    ku, up = hopping(n, edges, n // 2)
    kd, down = hopping(n, edges, n - n // 2)
    diag = np.array([[(a & b).bit_count() * u for b in down] for a in up])

    def action(x):
        v = x.reshape(diag.shape)
        return (ku @ v + (kd @ v.T).T + diag * v).ravel()

    op = LinearOperator((diag.size,) * 2, matvec=action, dtype=float)
    # Fixed generic starting vector for Lanczos, independent of the bounds.
    seed = np.random.default_rng(12501).normal(size=diag.size)
    val, vec = eigsh(op, k=1, which="SA", v0=seed, tol=1e-13)
    if np.linalg.norm(action(vec[:, 0]) - val[0] * vec[:, 0]) > 1e-9:
        raise ArithmeticError("Lanczos residual")
    return float(val[0])


def ring(r, u):
    t = [r] + [1.0] * 6 + [r]
    e0 = energy(8, tuple((i, (i + 1) % 8, w) for i, w in enumerate(t)), u)

    def arc(a, m):
        return energy(m, tuple((i, i + 1, t[(a + i) % 8]) for i in range(m - 1)), u)

    def cost(a, m):
        return arc(a, m) + arc(a + m, 8 - m) - e0

    return cost


def run():
    for rec in rows("ring8"):
        if rec["system"] in ("spin", "electronic"):
            continue
        u = float(F(rec["system"]))
        m = int(rec["cut"])
        gap = ring(1.0, u)(0, m) * u / 4
        check(gap, rec)
        print("ring U/t, smaller arc, gap/J", u, m, f"{gap:.11f}")
    for rec in rows("defect"):
        r = float(F(rec["ratio"]))
        cost = ring(r, 4.0)
        cuts = [cost(a, m) for m in range(1, 5) for a in range(8 if m < 4 else 4)]
        check(min(cuts), rec, "gap_lo", "gap_hi")
        for j in range(5):
            check(cuts[j], rec, f"iso_{j}_lo", f"iso_{j}_hi")
        print("defect r, minimum over 28 cuts, gap/t", r, f"{min(cuts):.11f}")
    for rec in rows("flux_curve"):
        x = float(F(rec["p"]))
        phi = 2 * np.arctan(x) if x <= 1 else np.pi - 2 * np.arctan(2 - x)
        results = []
        for name, a, b in (("square", 3, 3), ("ladder", 2, 4)):
            shape = [(i, j) for i in range(a) for j in range(b)]
            val = physical_energy(shape, phi)
            check(val, rec, name + "_low", name + "_high")
            results.append(val)
        print("flux x, signed difference/t", rec["p"], f"{results[0] - results[1]:.12f}")
    for flux in (0, 1):
        vals = []
        for other in (0, 1):
            shape = next(
                r["shape"]
                for r in rows("thresholds")
                if int(r["k"]) == 10 and int(r["flux"]) == other
            )
            (rec,) = [
                r for r in rows("spectra") if r["example"] == shape and int(r["flux"]) == flux
            ]
            value = physical_energy(literal_eval(shape), flux * np.pi)
            check(value * 10, rec)
            vals.append((F(rec["lower"]) / 10, F(rec["upper"]) / 10))
        limits = vals[0][0] - vals[1][1], vals[0][1] - vals[1][0]
        print("10 sites: flux/pi, (corner - ladder)/t per site", flux, *map(float, limits))
    print("Passed independent comparisons (absolute tolerance 1e-9).")


if __name__ == "__main__":
    run()
