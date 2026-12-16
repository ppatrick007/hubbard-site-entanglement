"""Cross-check the geometry and the winning-cluster spectra by different methods.

Neither floating-point diagonalization nor the counts used by this check enter
the interval inference. Here the vectors live in the original physical sector.
"""

from ast import literal_eval
import csv
from fractions import Fraction as F
from itertools import combinations
import numpy as np

from .clusters import free_shapes
from .inventory import BASE


def grow(animals, width):
    children = set()
    for s in animals:
        a = s << width
        add = ((a << 1) | (a >> 1) | (a << width) | (a >> width)) & ~a
        while add:
            b = add & -add
            u = a | b
            children.add(u // (u & -u))
            add -= b
    return children


def fixed_animals(n):
    animals = {1}
    for _ in range(n - 1):
        animals = grow(animals, 2 * n + 1)
    return animals


def all_placements(shapes, n):
    width = 2 * n + 1
    known = set()
    for s in shapes:
        orbit = set()
        for a, b in [(1, width), (-1, width), (1, -width), (-1, -width)]:
            for dx, dy in ((a, b), (b, a)):
                loc = [dx * x + dy * y for x, y in s]
                offset = min(loc)
                orbit.add(sum(1 << (x - offset) for x in loc))
        if orbit & known:
            raise ValueError("overlapping lattice orbits")
        known.update(orbit)
    return known


def check_orbits(n):
    # Generate fixed shapes by growth in a single integer, quotienting only
    # by translation. Compare the entire set to the union of dihedral orbits.
    # Width > 2*n prevents any wraparound identification.
    shapes = free_shapes(n)
    animals = {1}
    counts = []
    for j in range(1, n + 1):
        if j > 1:
            animals = grow(animals, 2 * n + 1)
        if animals != all_placements(shapes[j], n):
            raise ValueError(f"incomplete lattice geometry for {j} sites")
        counts.append((j, len(shapes[j]), len(animals)))
    return counts


def physical_energy(s, flux):
    """Direct repulsive diagonalization using independent creation signs."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import LinearOperator, eigsh

    n = len(s)
    if n == 1:
        return 0.0

    def species(q):
        states = list(combinations(range(n), q))
        ranks = {x: i for i, x in enumerate(states)}
        rows, cols, z = [], [], []
        for j, a in enumerate(states):
            for k, old in enumerate(a):
                for new in set(range(n)) - set(a):
                    x, y = s[old]
                    u, v = s[new]
                    if abs(x - u) + abs(y - v) != 1:
                        continue
                    b = tuple(sorted((set(a) - {old}) | {new}))
                    amplitude = -np.exp(1j * flux * x * (v - y)) * (-1) ** (k + b.index(new))
                    rows.append(ranks[b])
                    cols.append(j)
                    z.append(amplitude)
        h = csr_matrix((z, (rows, cols)), shape=(len(states),) * 2)
        if flux == 0 or flux == np.pi:
            h = h.real
        return h, np.array([[i in a for i in range(n)] for a in states], dtype=np.float64)

    u, x = species(n // 2)
    d, y = species(n - n // 2)
    v = 4 * (x @ y.T)

    def apply(b):
        a = b.reshape(v.shape)
        return (u @ a + (d @ a.T).T + v * a).ravel()

    h = LinearOperator((v.size, v.size), matvec=apply, dtype=u.dtype)
    v0 = np.random.default_rng(1216).standard_normal(v.size)
    val = eigsh(h, k=1, which="SA", tol=1e-11, v0=v0, return_eigenvectors=False)[0]
    return float(val / n)


def run():
    from .resolvent import balanced_ed, flux_cube

    h = flux_cube()
    with (BASE / "faces.csv").open() as f:
        for row in csv.DictReader(f):
            m = h if int(row["flux"]) else -abs(h)
            u = float(F(row["u"]))
            value = 2 * balanced_ed(m[:4, :4], u) - balanced_ed(m, u)
            if not float(F(row["lower"])) - 1e-9 <= value <= float(F(row["upper"])) + 1e-9:
                raise ValueError("cube check disagrees")
            print("repulsive cube", row["flux"], row["u"], f"{value:.12f}", flush=True)
    counts = check_orbits(12)
    print("Sites / free shapes / oriented shapes", flush=True)
    for a, b, c in counts:
        print(a, b, c, flush=True)
    print("Totals", sum(r[1] for r in counts), sum(r[2] for r in counts), flush=True)
    with (BASE / "thresholds.csv").open() as f:
        for row in csv.DictReader(f):
            shape = literal_eval(row["shape"])
            v = physical_energy(shape, int(row["flux"]) * np.pi)
            low, high = float(F(row["lower"])), float(F(row["upper"]))
            if not low - 1e-9 <= v <= high + 1e-9:
                raise ValueError(f"disagreement for {row}")
            print("repulsive", row["k"], row["flux"], f"{v:.12f}", flush=True)
    if (BASE / "flux_curve.csv").is_file():
        with (BASE / "flux_curve.csv").open() as f:
            for i, row in enumerate(csv.DictReader(f)):
                if i % 8 and row["p"] not in ("21403/20000", "13377/12500"):
                    continue
                t = float(F(row["p"]))
                phi = 2 * np.arctan(t) if t <= 1 else np.pi - 2 * np.arctan(2 - t)
                for name, width, height in (("ladder", 2, 4), ("square", 3, 3)):
                    shape = tuple((x, y) for x in range(width) for y in range(height))
                    val = physical_energy(shape, phi)
                    if (
                        not float(F(row[name + "_low"])) - 1e-9
                        <= val
                        <= float(F(row[name + "_high"])) + 1e-9
                    ):
                        raise ValueError(f"unsupported flux result at {t}")
                    print("repulsive", name, t, f"{val:.12f}", flush=True)


if __name__ == "__main__":
    run()
