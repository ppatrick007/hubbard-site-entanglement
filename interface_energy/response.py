"""Independent finite Fock checks of the analytic response inequalities.

These floating-point diagnostics exercise the proof on complex graphs.
They are not used as numerical certificates or fitted constants.
"""

from functools import lru_cache
import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron
from .inventory import BASE, write_csv


def kernel(h, u):
    z = int(np.count_nonzero(h, axis=1).max())
    tau = float(np.abs(h).sum(axis=1).max())
    b = 2 * tau + u / 4
    lam = tau + u / 2
    eta = (u / (16 * z * (tau + lam))) ** 2
    gamma = (u / 2) ** 3 / (lam**2 + 2 * np.sqrt(2) * u * tau)
    return eta, gamma, gamma**2 * eta**2 / (320 * z * b**3)


@lru_cache(None)
def single(m):
    size = 1 << m
    fields = []
    for i in range(m):
        c = [s for s in range(size) if s >> i & 1]
        r = [s ^ (1 << i) for s in c]
        vals = [(-1) ** (s % (1 << i)).bit_count() for s in c]
        fields.append(csr_matrix((vals, (r, c)), shape=(size, size)))
    return fields


def hopping(h):
    a = single(len(h))
    return sum(h[i, j] * (a[i].T @ a[j]) for i in range(len(h)) for j in range(len(h)))


def mask(k, m):
    return np.flatnonzero([x.bit_count() == k for x in range(1 << m)])


def repulsive(h, u):
    """Original hopping for each species and a positive double-occupation term."""
    m = len(h)
    k = hopping(h)
    up_ids, r = mask(m // 2, m), mask(m - m // 2, m)
    a = k[up_ids][:, up_ids].toarray()
    b = k[r][:, r].toarray()
    d = u * np.bitwise_count(up_ids[:, None] & r[None, :]).astype(float)
    mat = np.kron(a, np.eye(len(r))) + np.kron(np.eye(len(up_ids)), b) + np.diag(d.ravel())
    return float(np.linalg.eigvalsh(mat)[0])


def inner(x, y):
    return np.vdot(x, y)


def gram(arr):
    return np.array([[inner(x, y) for y in arr] for x in arr])


def norm2(x):
    return float(inner(x, x).real)


def component(h, signs, u):
    """Create a minimizing ensemble by projecting the identity and adding its PH image."""
    m = len(h)
    n = 1 << m
    k = hopping(h)
    digits = np.arange(n)
    d = u / 2 * np.bitwise_count(digits[:, None] ^ digits[None, :])
    a = kron(k, eye(n), format="csr") + kron(eye(n), k.conjugate(), format="csr") + diags(d.ravel())
    conf = mask(m // 2, m)
    indices = (conf[:, None] * n + conf[None, :]).ravel()
    w, v = np.linalg.eigh(a[indices][:, indices].toarray())
    v = v[:, w < w[0] + 1e-10]
    c = v @ (v.conj().T @ np.eye(len(conf)).ravel())
    if norm2(c) < 1e-10:
        raise ArithmeticError("projection vanished")
    mat = np.zeros((n, n), complex)
    mat.flat[indices] = c / np.linalg.norm(c)
    if np.linalg.eigvalsh(mat).min() < -1e-10 or not np.allclose(mat, mat.conj().T):
        raise ArithmeticError("unresolved positive ground block")
    # P maps occupation x to its complement with site particle-hole signs.
    phase = [np.prod([(-1) ** i * signs[i] for i in range(m) if x >> i & 1]) for x in digits]
    ph = (mat.conj() * np.outer(phase, phase))[::-1, ::-1]
    psi = np.stack([mat.ravel(), ph.ravel()], axis=1) / np.sqrt(2)
    e = float(w[0])
    a0 = a - e * eye(n * n)
    charge_err = max(np.linalg.norm(a0 @ psi), abs(e - repulsive(h, u)))
    parity = diags((-1.0) ** np.bitwise_count(digits))
    up = [kron(x, eye(n), format="csr") for x in single(m)]
    dn = [kron(parity, x, format="csr") for x in single(m)]
    pairs = [(y @ x) @ psi for x, y in zip(up, dn)]
    pair = gram(pairs)
    pair_err = max(
        abs(pair.imag).max(), max(0.0, -pair.real.min()), max(0.0, 0.25 - np.diag(pair.real).min())
    )
    statistics = []
    errors = []
    for s, cells in enumerate((up, dn)):
        rem = [x @ psi for x in cells]
        add = [x.T @ psi for x in cells]
        g = gram(rem).T
        cplus = gram(add)
        wrem = [a0 @ r for r in rem]
        wadd = [a0 @ r for r in add]
        rminus = np.array([[inner(x, y) for y in wrem] for x in rem]).T
        rplus = np.array([[inner(x, y) for y in wadd] for x in add])
        target = h.conj() if s else h
        err = gram(wadd) + gram(wrem).T - target @ target - u**2 / 4 * np.eye(m)
        errors.extend(
            [
                abs(err).max(),
                abs(g + cplus - np.eye(m)).max(),
                abs(g + np.outer(signs, signs) * g - np.eye(m)).max(),
            ]
        )
        statistics.append((g, rplus, rminus))
    if max(errors) > 1e-8:
        raise ArithmeticError(f"sum rules violated {errors}")
    return (
        a0,
        e,
        psi,
        up,
        dn,
        kron(parity, parity, format="csr"),
        statistics,
        float(charge_err),
        float(pair_err),
        float(max(errors)),
    )


def two_groups(h, k, t, u, sa, sb):
    whole = np.block([[h, t], [t.conj().T, k]])
    if (
        not np.allclose(whole, whole.conj().T)
        or np.max(abs(whole * (1 + np.outer(sa + sb, sa + sb)))) > 1e-11
    ):
        raise ValueError("not a bipartite Hermitian example")
    eta, gamma, constant = kernel(whole, u)
    a, e1, x, au, ad, parity, ast, ca, pa, ma = component(h, sa, u)
    b, e2, y, bu, bd, _, bst, cb, pb, mb = component(k, sb, u)
    psi = np.kron(x, y)
    h0 = kron(a, eye(b.shape[0]), format="csr") + kron(eye(a.shape[0]), b, format="csr")
    cut = csr_matrix(h0.shape, dtype=complex)
    traced = 0.0
    depletion = 1.0
    for s, (aa, bb) in enumerate(((au, bu), (ad, bd))):
        c = t.conjugate() if s else t
        for i, j in zip(*c.nonzero()):
            cut += c[i, j] * kron(aa[i].T @ parity, bb[j], format="csr")
        for (_, plus, minus), (g, *rest), transfer in [
            (ast[s], bst[s], c),
            (bst[s], ast[s], c.conj().T),
        ]:
            if np.linalg.eigvalsh(plus + minus).min() < gamma - 1e-10:
                raise ArithmeticError("first moment below theorem")
            star = transfer.conj().T
            traced += np.trace(
                plus @ transfer @ g @ star + minus @ transfer @ (np.eye(len(g)) - g) @ star
            ).real
            for vec in star.T:
                if norm2(vec) > 0:
                    depletion = min(depletion, float(inner(vec, g @ (vec - g @ vec)).real) / norm2(vec))
    cut = cut + cut.getH()
    xp = cut @ psi
    variance = norm2(xp)
    derivative = inner(xp, h0 @ xp).real
    generator = h0 @ cut - cut @ h0
    fprime = 2 * inner((h0 + cut) @ psi, -generator @ psi).real
    err = max(abs(derivative - traced), abs(fprime + 2 * derivative))
    s = norm2(t)
    return dict(
        u=float(u),
        sites=len(whole),
        cut_weight=s,
        variance=variance,
        derivative=float(derivative),
        required=4 * eta * gamma * s,
        direct_gap=e1 + e2 - repulsive(whole, u),
        analytic_gap=constant * s,
        eta=eta,
        depletion=depletion,
        transfer_err=float(err),
        moment_err=max(ma, mb),
        pair_err=max(pa, pb),
        charge_err=max(ca, cb),
    )


def stress():
    rng = np.random.default_rng(60416)
    for u in (0.125, 1.0, 4.0, 16.0):
        for sa, sb in [
            ([1], [-1]),
            ([1, -1], [1, -1]),
            ([1, -1, 1], [1, -1]),
            ([1, -1, 1], [1, -1, -1]),
            ([1, -1, 1, -1], [1, -1]),
        ]:
            colors = np.array(sa + sb)
            n = len(colors)
            h = np.triu(
                (0.4 + rng.random((n, n)))
                * np.exp(2j * np.pi * rng.random((n, n)))
                * (np.outer(colors, colors) == -1),
                1,
            )
            h = h + h.conj().T
            i = len(sa)
            yield two_groups(h[:i, :i], h[i:, i:], h[:i, i:], u, sa, sb)


if __name__ == "__main__":
    rows = list(stress())
    write_csv(BASE / "complex_checks.csv", rows)
    print(len(rows), "small-system diagnostics")
    for k in ("transfer_err", "moment_err", "charge_err", "pair_err"):
        print(k, max(row[k] for row in rows))
