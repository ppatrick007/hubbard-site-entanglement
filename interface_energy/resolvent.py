"""Independent small-graph checks of the phase-uniform boundary estimate.

The local test and the variational derivative are evaluated in the ordinary
Fock basis of both transformed species. Floating point is diagnostic only.
The prefactor and the coefficient multiplying sqrt(2) in the flux-cube
Taylor series can separately be evaluated on rational inputs.
"""

from fractions import Fraction as F
from itertools import product, combinations
from math import sqrt
import numpy as np
from scipy.sparse import csr_matrix, eye, kron
from scipy.sparse.linalg import eigsh
from .response import component, repulsive, inner, norm2, single


def constants(z, tau, U):
    if z < 1 or tau <= 0 or U <= 0:
        raise ValueError("need a bond and positive interaction")
    u = U / 4
    b = 2 * tau + u
    shift = u + 8 * z * (4 * tau + u)
    delta = u / (8 * z * shift)
    denom = 4 * z * (z + 1) * (z + 3) * b
    return shift, delta, delta**2 / denom


def dimer_slack(U):
    # The exact loss x in the t=1 dimer solves x(x+U)=4.
    c = constants(1, F(1), U)[-1]
    return 4 - c * (U + c)


def flux_cube():
    """Same pi-flux face at both ends, joined by ordinary hopping."""
    a = np.zeros((4, 4), int)
    for i in range(4):
        a[i, (i + 1) % 4] = a[(i + 1) % 4, i] = 1 if i == 3 else -1
    if not np.array_equal(a @ a, 2 * np.eye(4)):
        raise ArithmeticError("incorrect face")
    return np.block([[a, -np.eye(4, dtype=int)], [-np.eye(4, dtype=int), a]])


def cube_formula():
    """Rational coefficient of sqrt(2) in the U^2/t loss.

    The layer labels of the two holes and two particles must have product
    +1. Write the excitation denominator as 4*sqrt(2) + d. Its reciprocal
    has sqrt(2) coefficient 4/(32-d^2) and rational part -d/(32-d^2).
    """
    face = flux_cube()[:4, :4]
    w = sum(F(1, 16) if i == j else F(int(face[i, j]) ** 4, 64) for i, j in product(range(4), repeat=2))
    r = c = F(0)
    n = 0
    for i, j, a, b in product((-1, 1), repeat=4):
        if i * j * a * b != 1:
            continue
        d = a + b - i - j
        n += 1
        r += F(-d, 32 - d * d)
        c += F(4, 32 - d * d)
    if n != 8 or r or w != F(3, 8):
        raise ArithmeticError("incorrect layer sum")
    return w * c / 4 - 2 * w * F(1, 8)


def balanced_ed(h, U):
    """Direct spinful repulsive model, hopping with interleaved spin order."""
    n = len(h)
    basis = [sum(1 << (2 * i) for i in v) for v in combinations(range(n), n // 2)]
    states = [u + 2 * d for u in basis for d in basis]
    ids = {s: i for i, s in enumerate(states)}
    rows, cols, values = [], [], []
    edges = [(int(i), int(j), int(h[i, j])) for i, j in zip(*np.triu(h, 1).nonzero())]
    for j, s in enumerate(states):
        rows.append(j)
        cols.append(j)
        values.append(U * sum((s >> (2 * i)) & 3 == 3 for i in range(n)))
        for x, y, t in edges:
            for a, b in ((2 * x, 2 * y), (2 * x + 1, 2 * y + 1)):
                if ((s >> a) ^ (s >> b)) & 1:
                    rows.append(ids[s ^ (1 << a) ^ (1 << b)])
                    cols.append(j)
                    values.append(t * (-1) ** (s & ((1 << b) - (1 << (a + 1)))).bit_count())
    mat = csr_matrix((values, (rows, cols)), dtype=float)
    v0 = np.random.default_rng(842).normal(size=len(states))
    return float(eigsh(mat, k=1, which="SA", tol=1.0e-14, v0=v0, return_eigenvectors=False)[0])


def cube_energy(U):
    h = flux_cube()
    return 2 * balanced_ed(h[:4, :4], U) - balanced_ed(h, U)


def test_column(a0, psi, up, dn, i, f, U, z, tau):
    """Check trace identities, both inverse images and the contact term."""
    m = len(up)
    dim = 2**m
    shift, delta, _ = constants(z, tau, U)
    u = U / 4
    vf = np.conj(f[i]) / 2
    c = single(m)
    B = c[i].T @ sum(np.conj(x) * a for x, a in zip(f, c)) - vf * eye(dim)
    beta = dn[i].T @ sum(x * a for x, a in zip(f, dn)) - np.conj(vf) * eye(dim * dim)
    corr = up[i].T @ sum(np.conj(x) * a for x, a in zip(f, up)) - vf * eye(dim * dim)
    pair = inner(psi, corr @ beta @ psi)
    err = max(abs(inner(psi, corr @ psi)), abs(inner(psi, beta @ psi)), abs(pair.imag))
    averaged = contact = direct = 0
    for col in psi.T:
        # Reconstruct the original positive block, or its particle-hole image.
        v = col.reshape((dim, dim))
        q = int(np.diag(v).real.argmax()).bit_count()
        states = np.array([s for s in range(dim) if s.bit_count() == q])
        ids = (states[:, None] * dim + states[None, :]).ravel()
        C = v[np.ix_(states, states)] * sqrt(2)
        b = B.toarray()[np.ix_(states, states)]
        sign = 2 * ((states >> i) & 1) - 1
        zz = np.outer(sign, sign)
        M = zz * C
        W = b.conj().T @ C @ b
        R = a0[ids][:, ids].toarray() + u * np.diag(zz.ravel())
        inv = np.linalg.inv(R + shift * np.eye(R.shape[0]))
        P = (inv @ C.ravel()).reshape(C.shape)
        Q = (inv @ M.ravel()).reshape(M.shape)
        err = max(
            err,
            abs(np.linalg.norm(C) - 1),
            np.linalg.norm(R @ C.ravel() - u * M.ravel()),
            np.linalg.norm(C - shift * P - u * Q),
            np.linalg.norm(shift * Q - M) - 1 / (8 * z),
            -np.linalg.eigvalsh(P)[0],
            -np.linalg.eigvalsh(Q)[0],
            -np.linalg.eigvalsh(C)[0],
            np.linalg.norm(R @ M.ravel()) - (4 * tau + u),
        )
        direct += inner(W, C) / 2
        contact += inner(W, M) / 2
        averaged += np.trace(C @ C @ b @ np.diag(sign)) / 2
    err = max(
        err, abs(direct - pair), abs(averaged - vf), abs(vf) ** 2 - contact.real, delta - pair.real
    )
    return beta, float(pair.real), float(err)


def assess(h, k, t, U, sa, sb):
    whole = np.block([[h, t], [t.conj().T, k]])
    z = int(np.count_nonzero(whole, axis=1).max())
    tau = float(np.max(np.abs(whole).sum(axis=1)))
    _, floor, constant = constants(z, tau, U)
    a, e1, x, au, ad, parity, *_ = component(h, sa, U)
    b, e2, y, bu, bd, _, *_ = component(k, sb, U)
    psi = np.kron(x, y)
    local = kron(a, eye(b.shape[0]), format="csr") + kron(eye(a.shape[0]), b, format="csr")
    hop = csr_matrix(local.shape, dtype=complex)
    step = csr_matrix(local.shape, dtype=complex)
    response = err = 0.0
    for iu, ju, c in [(au, bu, t), (ad, bd, t.conj())]:
        for i, j in zip(*c.nonzero()):
            hop += c[i, j] * kron(iu[i].T @ parity, ju[j], format="csr")
    for j, row in enumerate(t.T):
        weight = np.linalg.norm(row)
        if not weight:
            continue
        f = row / weight
        i = int(np.argmax(abs(f)))
        beta, pair, error = test_column(a, x, au, ad, i, f, U, z, tau)
        err = max(err, error)
        response += pair * weight**2
        step += weight * kron(au[i].T @ beta @ parity, bu[j], format="csr")
    Y = step - step.getH()
    H = local + hop + hop.getH()
    yp = Y @ psi
    derivative = float(2 * inner(H @ psi, yp).real)
    curvature = float(2 * (inner(yp, H @ yp) + inner(H @ psi, Y @ yp)).real)
    S = norm2(t)
    return dict(
        U=U,
        sites=len(whole),
        cut=S,
        pairing=response / S,
        pair_floor=floor,
        derivative=derivative,
        required=2 * floor * S,
        variation_error=abs(derivative + 2 * response),
        resolvent_error=err,
        curvature=curvature,
        curvature_limit=8 * z * (z + 1) * (z + 3) * (2 * tau + U / 4) * S,
        gap=e1 + e2 - repulsive(whole, U),
        lower=constant * S,
    )


def stress():
    rng = np.random.default_rng(161226)
    for U in (0.125, 1.0, 4.0, 16.0):
        for sa, sb in [
            ([1], [-1]),
            ([1, -1], [1, -1]),
            ([1, -1, 1], [1, -1]),
            ([1, -1, 1], [-1, -1, 1]),
            ([1, -1, 1, -1], [1, -1]),
            ([1, 1, -1], [-1]),
        ]:
            colors = np.array(sa + sb)
            n = len(colors)
            h = np.triu(
                (0.2 + rng.random((n, n)))
                * np.exp(2j * np.pi * rng.random((n, n)))
                * (np.outer(colors, colors) == -1),
                1,
            )
            h += h.conj().T
            i = len(sa)
            yield assess(h[:i, :i], h[i:, i:], h[:i, i:], U, sa, sb)


def diagnostic(folder):
    from .inventory import write_csv

    values = list(stress())
    write_csv(folder / "resolvent_checks.csv", values)
    print(
        len(values),
        "complex tests. Maximum differences from resolvent and derivative identities",
        max(row["resolvent_error"] for row in values),
        max(row["variation_error"] for row in values),
    )
    rows = []
    for u in [1.0 / 2**i for i in range(8)]:
        gap = cube_energy(u)
        rows.append(dict(U=u, gap=gap, ratio=gap / u**2, leading=sqrt(2) * float(cube_formula())))
    write_csv(folder / "cube_checks.csv", rows)
    print("Cube at U/t=1/128", rows[-1])


if __name__ == "__main__":
    from .inventory import BASE

    diagnostic(BASE)
