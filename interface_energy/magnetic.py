"""Exact enclosures over a continuous magnetic flux at U/t=4.

The parameter p ranges from 0 to 2. On [0,1] phi=2 atan p and on [1,2]
phi=pi-2 atan(2-p). The complex links are Gaussian rationals at every
rational p. No rounding assumptions on the eigensolver enter the verifier.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from math import floor
from flint import fmpz_mat

from .clusters import signature
from .graph import shape_graph
from .spectrum import basis, check_pd, unpack


@dataclass(frozen=True, order=True)
class Magnetic:
    n: int
    edges: tuple


def gauge(shape):
    """Encode powers of the flux in a tree gauge; global conjugation is harmless."""
    shape = tuple(sorted(shape))
    plain = shape_graph(shape)

    def power(i, j):
        return shape[i][0] * (shape[j][1] - shape[i][1])

    def code(order, nb):
        rank = {v: i for i, v in enumerate(order)}
        potential = {order[0]: 0}
        queue = [order[0]]
        for i in queue:
            for j in sorted(nb[i], key=rank.get):
                if j not in potential:
                    potential[j] = potential[i] + power(i, j)
                    queue.append(j)
        if len(potential) != len(order):
            raise ValueError("disconnected cluster")
        # Relabel and optimize the integer gauge by single-site changes.
        # Only strict improvements are used, so termination is automatic.
        again = True
        while again:
            again = False
            for i in order:
                if not nb[i]:
                    continue
                residual = sum(power(i, j) + potential[i] - potential[j] for j in nb[i])
                if abs(residual) * 2 > len(nb[i]):
                    potential[i] += -1 if residual > 0 else 1
                    again = True
        signed = tuple(
            sorted(
                (
                    min(rank[i], rank[j]),
                    max(rank[i], rank[j]),
                    (power(i, j) + potential[i] - potential[j]) * (1 if rank[i] < rank[j] else -1),
                )
                for i, j, t in plain.edges
            )
        )
        conjugate = tuple((a, b, -p) for a, b, p in signed)
        return sum(p * p for a, b, p in signed), min(signed, conjugate)

    _, edges = signature(plain, (1,) * plain.n, code)
    return Magnetic(plain.n, edges)


def phase(p):
    """Return exact (Re exp(i phi), Im exp(i phi), dphi/dp)."""
    if type(p) is not F or not 0 <= p <= 2:
        raise ValueError("rational flux coordinate in [0,2] required")
    x = min(p, 2 - p)
    den = 1 + x * x
    return (1 - x * x) / den * (1 if p <= 1 else -1), 2 * x / den, 2 / den


def curvature(g):
    return F(8 * sum(m * m for i, j, m in g.edges), g.n)


@lru_cache(maxsize=512)
def moves(g):
    conf = basis(g.n)
    ids = {x: i for i, x in enumerate(conf)}
    out = []
    for k, s in enumerate(conf):
        for i, j, m in g.edges:
            if (s >> i) & 1 and not (s >> j) & 1:
                sign = 1 if (s & ((1 << j) - (1 << (i + 1)))).bit_count() % 2 else -1
                out.append((ids[s ^ (1 << i) ^ (1 << j)], k, sign, m))
    return tuple(out)


def numeric(g, p):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import LinearOperator, eigsh

    if g.n == 1:
        return 0.0, np.eye(1, dtype=complex)
    angle = 2 * np.arctan(p) if p <= 1 else np.pi - 2 * np.arctan(2 - p)
    states = np.array(basis(g.n))
    n = len(states)
    v = 2.0 * np.bitwise_count(np.bitwise_xor.outer(states, states))
    a, b, s, e = map(np.asarray, zip(*moves(g)))
    h = csr_matrix((s * np.exp(1j * angle * e), (a, b)), shape=(n, n))
    h = h + h.getH()
    ht = h.conjugate()

    def apply(y):
        c = y.reshape(n, n)
        return (h @ c + (ht @ c.T).T + v * c).ravel()

    op = LinearOperator((n * n, n * n), matvec=apply, dtype=complex)
    vals, vecs = eigsh(op, v0=np.eye(n, dtype=complex).ravel(), which="SA", k=1, tol=1e-14)
    c = vecs[:, 0].reshape(n, n)
    c = c * np.exp(-1j * np.angle(np.trace(c)))
    return float(vals[0]) / g.n, (c + c.conj().T) / 2


def hopping(g, p):
    """Integer real/imaginary parts of K, its derivative with respect to phi and common scale."""
    re, im, slope = phase(p)
    max_power = max([0] + [abs(m) for _, _, m in g.edges])
    from math import lcm

    d = lcm(re.denominator, im.denominator)
    scale = d**max_power
    x, y = int(re * d), int(im * d)
    a, b = scale, 0
    powers = {0: (a, b)}
    for m in range(1, max_power + 1):
        a, b = (a * x - b * y) // d, (a * y + b * x) // d
        if a * a + b * b != scale * scale:
            raise ValueError("phase normalization")
        powers[m] = (a, b)
        powers[-m] = (a, -b)
    n = len(basis(g.n))
    hr, hi, dr, di = [fmpz_mat(n, n) for _ in range(4)]
    for i, j, sign, m in moves(g):
        a, b = powers[m]
        hr[i, j] = hr[j, i] = sign * a
        hi[i, j] = sign * b
        hi[j, i] = -sign * b
        dr[i, j] = dr[j, i] = -m * sign * b
        di[i, j] = m * sign * a
        di[j, i] = -m * sign * a
    return hr, hi, dr, di, scale, slope


def realify(x, y):
    if x != x.transpose() or y != -y.transpose():
        raise ValueError("non-Hermitian input")
    return fmpz_mat(
        [a + [-v for v in b] for a, b in zip(x.tolist(), y.tolist())]
        + [b + a for a, b in zip(x.tolist(), y.tolist())]
    )


def apply(x, y, a, b):
    left_r = a * x - b * y
    left_i = a * y + b * x
    return left_r + left_r.transpose(), left_i - left_i.transpose()


def inner(x, y, a, b):
    return int(
        sum(v * r for v, r in zip(x.entries(), a.entries()))
        + sum(v * r for v, r in zip(y.entries(), b.entries()))
    )


@dataclass(frozen=True)
class Sample:
    lo: F
    hi: F
    slope: F
    data: dict


def prove(g, p, data):
    states = basis(g.n)
    n = len(states)
    x = unpack(data["real"], n)
    y = fmpz_mat(n, n)
    imag = data["imag"]
    if len(imag) != n * (n - 1) // 2 or any(type(z) is not int for z in imag):
        raise ValueError("integer skew matrix required")
    k = 0
    for i in range(n):
        for j in range(i):
            y[i, j] = imag[k]
            y[j, i] = -imag[k]
            k += 1
    if not check_pd(realify(x, y)):
        raise ValueError("invalid positive matrix")
    hr, hi, dr, di, scale, rate = hopping(g, p)
    a, b = apply(x, y, hr, hi)
    for i, s in enumerate(states):
        for j, t in enumerate(states):
            v = scale * 2 * (s ^ t).bit_count()
            a[i, j] += v * x[i, j]
            b[i, j] += v * y[i, j]
    if type(data["lower"]) is not str:
        raise ValueError("exact lower bound required")
    lo = F(data["lower"])
    r = lo.denominator * a - lo.numerator * scale * x
    s = lo.denominator * b - lo.numerator * scale * y
    if not check_pd(realify(r, s)):
        raise ValueError("invalid complex-cone residual")
    denom = scale * g.n * inner(x, y, x, y)
    upper = F(inner(x, y, a, b), denom)
    slope = rate * F(inner(x, y, *apply(x, y, dr, di)), denom)
    if upper < lo / g.n:
        raise ValueError("crossed endpoints")
    return Sample(lo / g.n, upper, slope, data)


def point(g, p, digits=7):
    import numpy as np

    estimate, c = numeric(g, float(p))
    lower = F(floor(estimate * g.n * 10**digits) - 2, 10**digits)
    data = dict(
        real=[round(float(x) * 2**55) for x in c.real[np.tril_indices(len(c))]],
        imag=[round(float(x) * 2**55) for x in c.imag[np.tril_indices(len(c), -1)]],
        lower=str(lower),
    )
    return prove(g, p, data)
