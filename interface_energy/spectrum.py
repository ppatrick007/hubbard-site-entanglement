"""Sandwich the half-filled repulsive Hubbard ground energy in a matrix cone.

The optional search uses sparse floating point eigenvectors. certify() uses
exact matrix inequalities. Floating-point work only proposes a Gram factor. One proof
matrix C and a rational floor suffice, even on graphs with fermion signs.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import comb, floor
from flint import fmpz_mat


@lru_cache(maxsize=32)
def basis(n):
    return tuple(sum(1 << i for i in c) for c in combinations(range(n), n // 2))


def channels(graph):
    """Columns of the one-species hopping matrix in increasing site order."""
    states = basis(graph.n)
    index = {x: i for i, x in enumerate(states)}
    for x in states:
        moves = []
        for i, j, t in graph.edges:
            if ((x >> i) ^ (x >> j)) & 1:
                mask = (1 << j) - (1 << (i + 1))
                moves.append((index[x ^ (1 << i) ^ (1 << j)], t if (x & mask).bit_count() % 2 else -t))
        yield moves


def positive(m):
    """A = L D^{-1} L^T from exact pivot-free fraction-free elimination."""
    if not m.is_square() or m != m.transpose():
        return False
    p, factor, d, r = m.fflu()
    return (
        p.is_diagonal()
        and r == factor.transpose()
        and d.is_diagonal()
        and all(p[i, i] == 1 and factor[i, i] != 0 and d[i, i] > 0 for i in range(m.nrows()))
    )


def fast_positive(m):
    """An integer Gram matrix plus a strictly diagonally dominant remainder.

    Floating-point operations only propose a factor. The acceptance test
    contains no floating-point comparison. A failure can use positive(m).
    """
    import numpy as np

    if not m.is_square() or m != m.transpose():
        return False
    bound = max(int(m[i, i]) for i in range(m.nrows()))
    if bound <= 0 or any(m[i, i] <= 0 for i in range(m.nrows())):
        return False
    scale = 1 << bound.bit_length()
    a = np.array(m.tolist(), dtype=np.float64) / float(scale)
    shift = float(np.linalg.eigvalsh(a)[0]) * 0.5
    if shift <= 0:
        return False
    try:
        factor = np.linalg.cholesky(a - shift * np.eye(len(a)))
    except np.linalg.LinAlgError:
        return False
    r = fmpz_mat(np.rint(factor * 2**51).astype(np.int64).tolist())
    remainder = (2**102) * m - scale * (r * r.transpose())
    for i, row in enumerate(remainder.tolist()):
        if 2 * row[i] <= sum(map(abs, row)):
            return False
    return True


def check_pd(m):
    if m.nrows() < 24:
        return positive(m)
    # Avoid unbounded intermediate integer growth on untrusted large inputs.
    return fast_positive(m) or (m.nrows() <= 128 and positive(m))


def unpack(vector, n):
    if len(vector) != n * (n + 1) // 2 or any(type(x) is not int for x in vector):
        raise ValueError("one integer per lower-triangle entry required")
    c = fmpz_mat(n, n)
    k = 0
    for i in range(n):
        for j in range(i + 1):
            c[j, i] = c[i, j] = vector[k]
            k += 1
    return c


def repulsions(graph, u):
    if type(u) is int:
        u = (u,) * graph.n
    if type(u) is not tuple or len(u) != graph.n or any(type(v) is not int or v <= 0 for v in u):
        raise ValueError("expected positive integer repulsions")
    return u


def onsite(graph, u):
    values = [0]
    for x in repulsions(graph, u):
        values += [z + x for z in values]
    return values


def apply_twice(graph, u, c):
    """Twice the transformed Hamiltonian acting on an integer coefficient matrix."""
    states = basis(graph.n)
    n = len(states)
    h = fmpz_mat(n, n)
    for i, moves in enumerate(channels(graph)):
        for j, x in moves:
            h[j, i] = x
    hc = h * c
    product = 2 * (hc + hc.transpose())
    penalties = onsite(graph, u)
    for i, a in enumerate(states):
        for j in range(i + 1):
            if i != j:
                z = penalties[a ^ states[j]] * c[i, j]
                product[i, j] += z
                product[j, i] += z
    return product


def certify(graph, u, record):
    repulsions(graph, u)
    if type(record.get("lower")) is not str:
        raise ValueError("expected positive integer repulsion and rational energy")
    lo = Fraction(record["lower"])
    n = comb(graph.n, graph.n // 2)
    c = unpack(record["vector"], n)
    if not check_pd(c):
        raise ValueError("trial matrix is not positive definite")
    z = apply_twice(graph, u, c)
    residual = lo.denominator * z - 2 * lo.numerator * c
    if not check_pd(residual):
        raise ValueError("claimed spectral lower bound failed")
    hi = Fraction(
        int(sum(x * y for x, y in zip(c.entries(), z.entries()))),
        2 * int(sum(x * x for x in c.entries())),
    )
    if hi < lo:
        raise ValueError("inverted energy interval")
    return lo, hi


def sparse_action(graph, u):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import LinearOperator

    states = np.array(basis(graph.n))
    n = len(states)
    hops = [(j, i, z) for i, moves in enumerate(channels(graph)) for j, z in moves]
    if hops:
        a, b, t = zip(*hops)
        h = csr_matrix((t, (a, b)), shape=(n, n), dtype=float)
    else:
        h = csr_matrix((n, n), dtype=float)
    v = np.asarray(onsite(graph, u), dtype=float)[np.bitwise_xor.outer(states, states)] / 2

    def apply(x):
        c = x.reshape(n, n)
        return ((h @ c) + (h @ c.T).T + v * c).ravel()

    return LinearOperator((n * n, n * n), matvec=apply, dtype=float)


def search(graph, u):
    """Symmetric starting matrix and deterministic Lanczos search."""
    import numpy as np
    from scipy.sparse.linalg import eigsh

    n = len(basis(graph.n))
    a = sparse_action(graph, u)
    if n == 1:
        return 0.0, np.eye(1)
    w, x = eigsh(a, k=1, which="SA", v0=np.eye(n).ravel(), tol=1e-14)
    x = x[:, 0].reshape(n, n)
    if np.trace(x) < 0:
        x = -x
    return float(w[0]), (x + x.T) * 0.5


def bracket(graph, u, digits=7):
    """A failed matrix inequality is an error, never an accepted estimate."""
    import numpy as np

    approx, c = search(graph, u)
    unit = 10**digits
    lower = Fraction(floor(approx * unit) - 2, unit)
    record = {
        "lower": str(lower),
        "vector": [round(float(x) * 2**54) for x in c[np.tril_indices(len(c))]],
    }
    lo, hi = certify(graph, u, record)
    return lo, hi, record
