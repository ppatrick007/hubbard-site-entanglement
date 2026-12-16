"""Compare the electronic product constraint with the effective spin constraint.

All spin energies are measured for sum(S_i.S_j - 1/4). The interval tests
also establish the exact zero-field optimum for the relevant even cuts.
"""

import argparse
import json
import math
from fractions import Fraction as F
from flint import fmpz_poly

from .spin import sector, trial, basis_lower, enclosure, spin_vectors
from .graph import cycle, path
from .spectrum import certify, bracket
from .inventory import BASE, write_csv

RATIOS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
FACTORS = {2: [-2, 1], 4: [6, -6, 1], 6: [92, -164, 84, -16, 1]}


def determinant(m, k, h):
    """det(2 H_m - 2 h (S_1^z-S_m^z) + (q+2 h^2)I), a polynomial in q."""
    mat, left, right = sector(m, k, False)
    a = -mat
    for j in range(len(left)):
        a[j, j] += (left[j] + right[j]) * h - 2 * h * h
    return a.charpoly()


def coefficients(m, k):
    """Interpolate the coefficients in y=h^2 by exact divided differences."""
    size = math.comb(m, k)
    poly = [determinant(m, k, h) for h in range(size + 1)]
    ans = [poly[0]]
    base = [1]
    for j in range(1, size + 1):
        following = []
        for i in range(len(poly) - 1):
            t = (i + j) ** 2 - i**2
            numerator = poly[i + 1] - poly[i]
            quotient = numerator // t
            if t * quotient != numerator:
                raise ValueError("nonintegral polynomial divided difference")
            following.append(quotient)
        poly = following
        q = (j - 1) ** 2
        base = [a - b * q for a, b in zip([0] + base, base + [0])]
        ans.append(fmpz_poly())
        for i, t in enumerate(base):
            ans[i] += poly[0] * t
    return ans


def interval(poly, lo, hi):
    """Rational Horner enclosure over an interval."""
    a = b = F(0)
    for v in reversed(poly.coeffs()):
        ends = a * lo, a * hi, b * lo, b * hi
        a, b = min(ends) + int(v), max(ends) + int(v)
    return a, b


def open_bounds(m, vectors=None):
    hi = trial(m, vectors=vectors)[0]
    lo = F(math.floor(hi * 10**14) - 1, 10**14)
    if not basis_lower(m, lo):
        raise ValueError("unverified open-chain lower endpoint")
    return lo, hi


def even_squares(m, vectors=None):
    """Prove e_m(h,h)+h^2 >= e_m(0,0) for all real h, for m=2,4,6."""
    factor = fmpz_poly(FACTORS[m])
    e_lo, e_hi = open_bounds(m, vectors)
    qlo, qhi = -2 * e_hi, -2 * e_lo
    zeros = []
    for k in range(m // 2 + 1):
        parts = coefficients(m, k)
        # At h=0 some sector contains the ground root. Exclude every factor
        # except the one stated, throughout its rational enclosing interval.
        rest = parts[0]
        while not rest % factor:
            rest = rest // factor
        a, b = interval(rest, qlo, qhi)
        if a <= 0 <= b:
            raise ValueError("ground polynomial ambiguous")
        for j, p in enumerate(parts):
            r = p % factor
            if not r:
                zeros.append((k, j))
            elif interval(r, qlo, qhi)[0] <= 0:
                raise ValueError(f"nonpositive coefficient at m={m}, k={k}, j={j}")
        if parts[-1] != fmpz_poly([2 ** math.comb(m, k)]):
            raise ValueError("wrong leading coefficient")
    return dict(vanishing=zeros, all_strict_above_quadratic=all(j <= 1 for _, j in zeros))


def winner(bounds):
    m = min(bounds, key=lambda k: bounds[k][1])
    if any(bounds[k][0] <= bounds[m][1] for k in bounds if k != m):
        raise ValueError("intervals do not resolve the minimizing partition")
    return m


def reference(vectors=None):
    open_min = {m: open_bounds(m, vectors) for m in range(1, 8)}
    spin = enclosure(vectors=vectors)
    e0 = spin.pop(0)
    electronic = {}
    for m in range(1, 5):
        electronic[m] = tuple(open_min[m][i] + open_min[8 - m][i] for i in (0, 1))
    checks = {m: even_squares(m, vectors) for m in (2, 4, 6)}
    if any(not x["all_strict_above_quadratic"] for x in checks.values()):
        raise ValueError("incomplete even-field check")
    for m in (2, 4):
        sharp = tuple(v - F(1, 2) for v in electronic[m])
        if not (spin[m][0] <= sharp[0] and sharp[1] <= spin[m][1] + F(1, 10**13)):
            raise ValueError("inconsistent spin enclosures")
        spin[m] = sharp
    a, b = winner(electronic), winner(spin)
    if a != 2 or b != 2:
        raise ValueError("winning cut not verified")

    def change(e):
        return (e[0] - e0[1], e[1] - e0[0])

    return dict(
        open_minimizer=a,
        spin_minimizer=b,
        el_gap=change(electronic[a]),
        spin_gap=change(spin[b]),
        mismatch=F(1, 2),
        electronic={m: change(e) for m, e in electronic.items()},
        spin={m: change(e) for m, e in spin.items()},
    )


def ring_record(u):
    return [bracket(g, u, digits=8)[2] for g in [cycle(8)] + [path(m) for m in range(1, 8)]]


def ring_intervals(u, records):
    if len(records) != 8:
        raise ValueError("incomplete graph registry")
    vals = [certify(g, u, p) for g, p in zip([cycle(8)] + [path(m) for m in range(1, 8)], records)]
    gaps = {
        m: tuple((vals[m][j] + vals[8 - m][j] - vals[0][1 - j]) * F(u, 4) for j in (0, 1))
        for m in range(1, 5)
    }
    if winner(gaps) != 2:
        raise ValueError("unresolved split")
    return gaps


def run(folder, search=False, output_dir=None):
    import gzip

    spin_file = folder / "spin.json"
    if search:
        with spin_file.open("x") as f:
            json.dump(spin_vectors(), f)
    comp = reference(json.loads(spin_file.read_text()))
    print("Spin benchmark and electronic strong-coupling limit in exchange units")
    rows = []

    def record(tag, gaps):
        for m, (lo, hi) in gaps.items():
            rows.append(dict(system=tag, cut=m, lower=lo, upper=hi))

    for tag in ("spin", "electronic"):
        record(tag, comp[tag])
        print(tag, [(i, round(float(a), 10), round(float(b), 10)) for i, (a, b) in comp[tag].items()])
    path = folder / "ring8.json.gz"
    if search:
        raw = json.dumps([ring_record(u) for u in RATIOS], separators=(",", ":")).encode()
        with path.open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=5, mtime=0))
    with gzip.open(path, "rt") as f:
        records = json.load(f)
    for u, p in zip(RATIOS, records, strict=True):
        gaps = ring_intervals(u, p)
        record(str(u), gaps)
        print(f"U/t={u}, winning 2+6 gap [{float(gaps[2][0]):.10f}, {float(gaps[2][1]):.10f}]")
    write_csv((output_dir or folder) / "ring8.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    run(BASE, args.search)
