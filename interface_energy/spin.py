"""Independent spin-1/2 benchmark for the four connected cuts of the eight-site ring.

Energies use sum(S_i.S_j - 1/4) throughout. The physical excitation of an
interface is unchanged by this uniform shift. No equal-field assumption
is made in the lower bound. All global decisions have rational checks.
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import lcm

import numpy as np
from flint import fmpz_mat
from .spectrum import positive


@lru_cache(None)
def tensors(n, k, ring=False):
    """Twice the spin Hamiltonian and twice the two staggered magnetizations."""
    states = [sum(1 << i for i in occ) for occ in combinations(range(n), k)]
    lookup = {s: i for i, s in enumerate(states)}
    h = np.zeros((len(states), len(states)), dtype=np.int64)
    for i, s in enumerate(states):
        for a in range(n - 1 + ring):
            b = (a + 1) % n
            if ((s >> a) ^ (s >> b)) & 1:
                h[i, i] -= 1
                h[i, lookup[s ^ (1 << a) ^ (1 << b)]] += 1
    left = tuple(2 * (s & 1) - 1 for s in states)
    right = tuple((2 * ((s >> (n - 1)) & 1) - 1) * (-1) ** (n - 1) for s in states)
    return h, left, right


@lru_cache(None)
def sector(n, k, ring):
    h, left, r = tensors(n, k, ring)
    return fmpz_mat(h.tolist()), left, r


def basis_lower(n, floor, x=F(0), y=F(0), ring=False):
    """Verify the floor in every S_z block for two staggered end fields x,y."""
    d = lcm(floor.denominator, x.denominator, y.denominator)
    a, b, c = int(x * d), int(y * d), 2 * int(floor * d)
    for k in sorted(range(n + 1), key=lambda v: abs(2 * v - n)):
        h, left, r = sector(n, k, ring)
        shifted = d * h
        for j, (u, v) in enumerate(zip(left, r)):
            shifted[j, j] -= a * u + b * v + c
        if not positive(shifted):
            return False
    return True


def propose_spin(n, field=0, ring=False):
    """Propose an integer vector in a fixed-magnetization sector."""
    best = None
    for k in range(n + 1):
        a, left, r = tensors(n, k, ring)
        w, v = np.linalg.eigh((a - field * np.diag(np.add(left, r))) / 2)
        if best is None or w[0] < best[0]:
            best = (w[0], k, v[:, 0])
    _, k, v = best
    return dict(k=k, amplitudes=[round(float(t) * 2**38) for t in v])


def spin_vectors():
    v = {f"open{n}": propose_spin(n) for n in range(1, 8)}
    v.update({f"field{n}": propose_spin(n, x) for n, x in [(3, 0.34414262), (5, 0.37813413), (7, 0.5)]})
    v["cycle8"] = propose_spin(8, ring=True)
    return v


def trial(n, field=0, ring=False, vectors=None):
    if vectors is None:
        block = propose_spin(n, field, ring)
    else:
        key = ("cycle" if ring else "field" if field else "open") + str(n)
        block = vectors[key]
    k, z = block["k"], block["amplitudes"]
    if type(k) is not int or not 0 <= k <= n or any(type(t) is not int for t in z) or not any(z):
        raise ValueError("invalid integer spin amplitudes")
    h, left, r = sector(n, k, ring)
    if len(z) != h.ncols():
        raise ValueError("wrong dimension of spin vector")
    c = fmpz_mat([[v] for v in z])
    den = 2 * sum(t * t for t in z)
    mean = F(int((c.transpose() * h * c)[0, 0]), den)

    def mag(field):
        return F(sum(t * t * v for t, v in zip(z, field)), den)

    return mean, mag(left), mag(r)


def dual_check(n, beta, target, limit=17):
    """Enclose the full two-field square by concavity of its lowest eigenvalue.

    Subtract the worst interpolation error of (x^2+y^2)/(2 beta).
    A zero result reports failure and is never taken as a lower bound.
    """
    if beta <= 0:
        raise ValueError("positive Young parameter required")

    @lru_cache(None)
    def corner(i, j, level):
        width = beta / (2 << level)
        x, y = width * i, width * j
        floor = target - (x * x + y * y) / (2 * beta) + width * width / (4 * beta)
        return basis_lower(n, floor, x, y)

    # Interchanging endpoints is a reflection followed by a spin flip for even n.
    def region(i, j, p):
        if i > j:
            return True
        if all(corner(min(i + a, j + b), max(i + a, j + b), p) for a in (0, 1) for b in (0, 1)):
            return True
        return p < limit and all(region(2 * i + a, 2 * j + b, p + 1) for a in (0, 1) for b in (0, 1))

    valid = region(0, 0, 0)
    return corner.cache_info().currsize if valid else 0


def enclosure(report=None, vectors=None):
    """Return verified (lower,upper) total energies for uncut and all connected splits."""
    out = {}

    def verify(lo, hi, ok):
        if not (ok and lo <= hi and hi - lo <= F(1, 10**5)):
            raise ValueError(f"unverified spin interval {lo}, {hi}")
        return lo, hi

    hi = trial(8, ring=True, vectors=vectors)[0]
    lo = F("-5.65109341")
    out[0] = verify(lo, hi, basis_lower(8, lo, ring=True))
    e, left, r = trial(7, 0.5, vectors=vectors)
    hi = e - (left + r + 1) / 2
    lo = F("-5.12493261")
    out[1] = verify(lo, hi, basis_lower(7, lo + F(1, 2), F(1, 2), F(1, 2)))
    # The ratios and fields guide the search. The inequality is checked globally.
    pars = {
        2: (F(1), F("-1.000001"), F("-3.743578"), 0, 0),
        3: (F(9101, 10000), F("-1.615434"), F("-3.026950"), 0.34414262, 0.37813413),
        4: (F(1), F("-2.366026"), F("-2.366026"), 0, 0),
    }
    for m, (beta, g, h, x, y) in pars.items():
        a, left, r = trial(m, x, vectors=vectors)
        b, s, t = trial(8 - m, y, vectors=vectors)
        hi = a + b - left * s - r * t - F(1, 2)
        lo = g + h - F(1, 2)
        c1 = dual_check(m, beta, g)
        c2 = c1 if m == 4 else dual_check(8 - m, 1 / beta, h)
        if report is not None:
            report[m] = (c1, c2)
        out[m] = verify(lo, hi, c1 > 0 and c2 > 0)
    return out


if __name__ == "__main__":
    counts = {}
    vals = enclosure(counts)
    print("field certificates", counts)
    for m, (left, h) in vals.items():
        print(m, float(left), float(h), "margin", float(left - vals[0][1]), float(h - vals[0][0]))
