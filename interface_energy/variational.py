"""Optional larger open tiles and exact transfer for spinful integer matrix product states.

Only the search requires TeNPy. The checker reconstructs signed bonds from
the graph and rejects inconsistent local charges or a vanishing state.
"""

from pathlib import Path
from fractions import Fraction as F
import argparse
import numpy as np
from flint import fmpz_mat

from .graph import rectangle


def search(width, height, flux, chi, sweeps):
    from tenpy.models.hubbard import FermiHubbardModel
    from tenpy.networks.mps import MPS
    from tenpy.algorithms import dmrg

    class OpenSquare(FermiHubbardModel):
        def init_terms(self, model_params):
            strength = model_params.get("U", 4.0)
            self.add_onsite(strength, 0, "NuNd")
            for left_site, r, delta in self.lat.pairs["nearest_neighbors"]:
                sign = -1.0
                if flux and delta[1]:
                    sign = -((-1.0) ** np.arange(width)[:, None])
                for spin in ("u", "d"):
                    self.add_coupling(sign, left_site, "Cd" + spin, r, "C" + spin, delta, plus_hc=True)

    model = OpenSquare(
        dict(
            U=4.0,
            lattice="Square",
            Lx=width,
            Ly=height,
            bc_x="open",
            bc_y="open",
            bc_MPS="finite",
            order="snake",
            cons_N="N",
            cons_Sz="Sz",
        )
    )
    sites = model.lat.mps_sites()
    initial = ["up" if (x + y) % 2 == 0 else "down" for x, y, _ in model.lat.order]
    psi = MPS.from_product_state(
        sites, initial, bc="finite", unit_cell_width=model.lat.mps_unit_cell_width
    )
    schedule = {
        i: min(chi, k) for i, k in [(0, 32), (2, 64), (4, 128), (6, 256), (8, chi)] if i < sweeps
    }
    stats = dmrg.run(
        psi,
        model,
        dict(
            mixer=True,
            max_E_err=1e-9,
            max_sweeps=sweeps,
            chi_list=schedule,
            trunc_params=dict(chi_max=chi, svd_min=1e-12),
            max_trunc_err=1.0,
        ),
    )
    order = [int(x * height + y) for x, y, _ in model.lat.order]
    indices = [sites[0].state_labels[k] for k in ("empty", "up", "down", "full")]
    arrays = []
    for j in range(len(sites)):
        a = psi.get_B(j, form="B").transpose(["vL", "p", "vR"]).to_ndarray()[:, indices, :]
        if np.iscomplexobj(a):
            raise ValueError("expected real tensor")
        arrays.append(np.rint(a * 2**19).astype(np.int32))
    return arrays, order, float(stats["E"])


def charged(arrays):
    n = len(arrays)
    dl = 1
    previous = {0: (0, 0)}
    assignments = [[previous[0]]]
    for x in arrays:
        if x.dtype.kind != "i" or x.ndim != 3 or x.shape[:2] != (dl, 4):
            raise ValueError("one signed integer tensor per site required")
        current = {}
        for i, k, j in zip(*x.nonzero()):
            if i in previous:
                u, d = previous[i]
                value = u + int(k % 2), d + int(k // 2)
                if current.setdefault(j, value) != value:
                    raise ValueError("bond has more than one charge")
        dl = x.shape[2]
        assignments.append([current.get(j) for j in range(dl)])
        previous = current
    if dl != 1 or n % 2 or previous.get(0) != (n // 2, n // 2):
        raise ValueError("trial is outside the half-filled balanced sector")
    return assignments


def quotient(g, u, tensors, order):
    if (
        len(tensors) != g.n
        or any(type(v) is not int for v in order)
        or sorted(order) != list(range(g.n))
    ):
        raise ValueError("incorrect sites or permutation")
    if type(u) is not int:
        raise ValueError("use exact integer repulsion")
    charged(tensors)
    future = [[] for _ in order]
    for a, b, t in g.edges:
        i, j = sorted([order.index(a), order.index(b)])
        future[i].append((j, t))

    # In |up down> the down annihilator contributes a minus sign.
    norm = fmpz_mat([[1]])
    total = fmpz_mat([[0]])
    strings = {}
    for i, tensor in enumerate(tensors):
        a = [fmpz_mat(tensor[:, n, :].tolist()) for n in range(4)]
        t = [z.transpose() for z in a]

        def leg(x, parity=False):
            even = t[0] * x * a[0] + t[3] * x * a[3]
            odd = t[1] * x * a[1] + t[2] * x * a[2]
            return even - odd if parity else even + odd

        total = leg(total) + u * (t[3] * norm * a[3])
        if i in strings:
            up, dn = strings.pop(i)
            hop = t[0] * up * a[1] + t[2] * up * a[3] + t[0] * dn * a[2] - t[1] * dn * a[3]
            total = total - hop - hop.transpose()
        strings = {j: (leg(up, True), leg(dn, True)) for j, (up, dn) in strings.items()}
        if future[i]:
            up = t[1] * norm * a[0] - t[3] * norm * a[2]
            dn = t[2] * norm * a[0] + t[3] * norm * a[1]
            for j, w in future[i]:
                if j in strings:
                    p, q = strings[j]
                    strings[j] = (p + w * up, q + w * dn)
                else:
                    strings[j] = (w * up, w * dn)
        norm = leg(norm)
    if strings or norm[0, 0] <= 0:
        raise ValueError("incomplete or zero-norm trial")
    return F(int(total[0, 0]), int(norm[0, 0]))


def block_quotient(g, u, tensors, order):
    """Exact MPO transfer using a dictionary of nonzero charge blocks."""
    if (
        type(u) is not int
        or len(tensors) != g.n
        or any(type(v) is not int for v in order)
        or sorted(order) != list(range(g.n))
    ):
        raise ValueError("invalid trial registry")
    sectors = charged(tensors)

    def groups(charges):
        out = {}
        for j, v in enumerate(charges):
            if v is not None:
                out.setdefault(v, []).append(j)
        return out

    def add(dest, ij, z):
        dest[ij] = dest[ij] + z if ij in dest else z

    # Environments carry identity, Hamiltonian and two open strings for
    # each pending right endpoint. For the hopping, add the adjoint at closure.
    endpoints = [[] for _ in range(g.n)]
    for i, j, w in g.edges:
        p, q = sorted((order.index(i), order.index(j)))
        endpoints[p].append((q, w))
    norm = {((0, 0), (0, 0)): fmpz_mat([[1]])}
    energy = {}
    strings = {}
    for j, c in enumerate(tensors):
        blocks = {}
        left, right = groups(sectors[j]), groups(sectors[j + 1])
        for v, indices in left.items():
            for k in range(4):
                out = (v[0] + (k & 1), v[1] + (k >> 1))
                if out in right:
                    arr = c[:, k, :][np.ix_(indices, right[out])]
                    if arr.any():
                        z = fmpz_mat(arr.tolist())
                        blocks[v, k] = (out, z, z.transpose())

        def step(dest, source, weights, transpose=False):
            for (a, b), env in source.items():
                for i, k, w in weights:
                    if (a, i) not in blocks or (b, k) not in blocks:
                        continue
                    pa, _, ta = blocks[a, i]
                    pb, zb, _ = blocks[b, k]
                    z = (ta * env * zb) * w
                    add(dest, (pa, pb), z)
                    if transpose:
                        add(dest, (pb, pa), z.transpose())

        identity = [(i, i, 1) for i in range(4)]
        parity = [(0, 0, 1), (1, 1, -1), (2, 2, -1), (3, 3, 1)]
        nxt = {}
        step(nxt, energy, identity)
        step(nxt, norm, [(3, 3, u)])
        if j in strings:
            up, dn = strings.pop(j)
            step(nxt, up, [(0, 1, -1), (2, 3, -1)], True)
            step(nxt, dn, [(0, 2, -1), (1, 3, 1)], True)
        future = {}
        for q, (up, dn) in strings.items():
            v, z = {}, {}
            step(v, up, parity)
            step(z, dn, parity)
            future[q] = v, z
        for q, w in endpoints[j]:
            v, z = future.setdefault(q, ({}, {}))
            step(v, norm, [(1, 0, w), (3, 2, -w)])
            step(z, norm, [(2, 0, w), (3, 1, w)])
        energy = nxt
        strings = future
        old, norm = norm, {}
        step(norm, old, identity)
    target = (g.n // 2, g.n // 2)
    key = (target, target)
    if strings or key not in norm or norm[key][0, 0] <= 0:
        raise ValueError("null trial or incomplete contraction")
    return F(int(energy[key][0, 0]) if key in energy else 0, int(norm[key][0, 0]))


def write(path, tensors, order):
    with path.open("xb") as f:
        np.savez_compressed(f, order=order, **{f"A{i}": x for i, x in enumerate(tensors)})


def read(path, n):
    with np.load(path, allow_pickle=False) as z:
        return [z[f"A{i}"] for i in range(n)], z["order"].tolist()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--size", type=int, default=6)
    p.add_argument("--flux", type=int, choices=[0, 1], default=0)
    p.add_argument("--chi", type=int, default=128)
    p.add_argument("--sweeps", type=int, default=12)
    p.add_argument("--search", action="store_true")
    p.add_argument("--search-only", action="store_true")
    args = p.parse_args()
    if args.search or args.search_only:
        arrays, order, energy = search(args.size, args.size, args.flux, args.chi, args.sweeps)
        write(args.path, arrays, order)
        print(args.path, "optimizer estimate", energy / len(arrays), flush=True)
    if not args.search_only:
        g = rectangle(args.size, args.size, args.flux)
        arrays, order = read(args.path, g.n)
        print("integer quotient per site", float(block_quotient(g, 4, arrays, order) / g.n), flush=True)
