"""Exact open-tile trials and two certified entropy bounds. All scalar tests use rationals."""

from fractions import Fraction as F
from functools import lru_cache
from math import factorial
from flint import fmpz_mat
from .graph import rectangle
from .entropy import star_grid, box_grid, envelope
from .inventory import decimal
from math import ceil, floor


def blocks(flux):
    """Four-site plaquette with twice the physical hopping and unchanged U=4."""
    if flux not in (0, 1):
        raise ValueError("the auxiliary matrix uses real signs")
    g = rectangle(2, 2, flux)
    for ku in range(5):
        for kd in range(5):
            basis = [s for s in range(256) if (s & 85).bit_count() == ku and (s & 170).bit_count() == kd]
            index = {s: i for i, s in enumerate(basis)}
            a = fmpz_mat(len(basis), len(basis))
            for j, x in enumerate(basis):
                a[j, j] = 2 * sum((x >> (2 * v)) & 3 in (0, 3) for v in range(4))
                for v, w, t in g.edges:
                    for spin in (0, 1):
                        start, end = 2 * v + spin, 2 * w + spin
                        if ((x >> start) ^ (x >> end)) & 1:
                            i = index[x ^ (1 << start) ^ (1 << end)]
                            odd = (x & ((1 << end) - (1 << (start + 1)))).bit_count() % 2
                            a[i, j] = 2 * t if odd else -2 * t
            yield a


def exponential(x, n):
    return sum(x**k / factorial(k) for k in range(n + 1))


@lru_cache(None)
def local_bound(flux):
    """Prove log Tr exp(-H_aux/2) / 4 < cap, using 96 Taylor powers."""
    cap = F(13971 if flux == 0 else 14216, 10000)
    n = 96
    traces = [0] * (n + 1)
    for h in blocks(flux):
        d = h.nrows()
        eye = fmpz_mat(d, d)
        for j in range(d):
            eye[j, j] = 1
        a = 24 * eye - h
        power = eye
        for j in range(n + 1):
            traces[j] += int(sum(power[k, k] for k in range(d)))
            if j < n:
                power = power * a
    if traces[0] != 256:
        raise ValueError("missing occupation sectors")
    # Eigenvalues of a/2 lie in [0,20] by the single-bond norm bound.
    approx = sum(F(t, 2**k * factorial(k)) for k, t in enumerate(traces))
    tail = F(256 * 20 ** (n + 1), factorial(n + 1)) / (1 - F(20, n + 2))
    if approx + tail >= exponential(12 + 4 * cap, n):
        raise ValueError("plaquette partition function not certified")
    return cap


def thermal_test(q, floor, flux, temperature):
    if not 0 <= temperature < 2:
        raise ValueError("temperature outside the variational criterion")
    margin = floor - q - temperature * (local_bound(flux) + floor / 2)
    if margin <= 0:
        raise ValueError("temperature not certified")
    return margin


def cutoff(q, floor, flux):
    """Largest multiple of 0.001 with strictly positive energy separation."""

    bound = (floor - q) / (local_bound(flux) + floor / 2)
    result = F(ceil(1000 * bound) - 1, 1000)
    thermal_test(q, floor, flux, result)
    return result


# Geometries, bond dimensions and Hamiltonians are fixed outside the files.
TILES = ((6, 128, 12), (6, 512, 20), (18, 512, 20))
FLOORS = (F("-.6798420"), F("-.8265245"))


def filename(width, chi, flux):
    return f"electron_{width}x6_chi{chi}_flux{flux}.npz"


def evaluate(folder, width, chi, flux, limit):
    from .variational import read, block_quotient

    g = rectangle(width, 6, flux)
    tensors, order = read(folder / filename(width, chi, flux), g.n)
    if max(x.shape[2] for x in tensors) > chi:
        raise ValueError("unexpected bond dimension")
    q = block_quotient(g, 4, tensors, order) / g.n
    result = certificate(width, chi, flux, limit, q)
    print(
        f"{width}x6 flux={flux} chi={chi} E/site <= {result['upper']} "
        f"tiled theta={float(result['star_theta']):.3f} slack >= {result['star_margin_out']} "
        f"single-box theta={float(result['single_box_theta']):.3f}",
        flush=True,
    )
    return result


def certificate(width, chi, flux, limit, q):
    """Rational comparisons, kept separate from the integer tensor contraction."""
    alpha, g, slope = envelope(flux)
    star_theta, star_margin = star_grid(q, limit, flux)
    single_box_theta, single_box_margin = box_grid(q, limit, flux, width, 6)
    cap = local_bound(flux)
    theta = cutoff(q, limit, flux)
    margin = thermal_test(q, limit, flux, theta)
    result = dict(
        width=width,
        height=6,
        flux=flux,
        chi=chi,
        quotient=q,
        upper=decimal(q, ceil, 8),
        log_cap=cap,
        depth12_floor=limit,
        theta=theta,
        gap=limit - q,
        thermal_margin=margin,
        margin_out=decimal(margin, floor, 8),
        star_alpha=alpha,
        star_cap=g,
        star_slope=slope,
        star_theta=star_theta,
        star_margin=star_margin,
        star_margin_out=decimal(star_margin, floor, 8),
        single_box_theta=single_box_theta,
        single_box_margin=single_box_margin,
        single_box_margin_out=decimal(single_box_margin, floor, 8),
    )
    return result


def build(folder):
    from .variational import search, write

    folder.mkdir(exist_ok=True, parents=True)
    for width, chi, sweeps in TILES:
        for flux in (0, 1):
            path = folder / filename(width, chi, flux)
            if path.exists():
                raise FileExistsError(path)
            tensors, order, estimate = search(width, 6, flux, chi, sweeps)
            write(path, tensors, order)
            print(path.name, estimate / len(order), flush=True)


def run(source, out, workers=1):
    from .inventory import write_csv
    import csv

    with (source / "thresholds.csv").open() as f:
        table = {int(r["flux"]): F(r["lower"]) for r in csv.DictReader(f) if int(r["k"]) == 12}
    if any(table[i] < FLOORS[i] for i in (0, 1)):
        raise ValueError("insufficient cluster floors for the stated application")
    if workers < 1:
        raise ValueError("positive worker count required")
    tasks = [(source / "thermal", w, c, p, FLOORS[p]) for w, c, _ in TILES for p in (0, 1)]
    if workers == 1:
        results = [evaluate(*args) for args in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(len(tasks), workers)) as pool:
            # Start the largest contractions first but preserve table order.
            jobs = [pool.submit(evaluate, *args) for args in reversed(tasks)]
            results = [job.result() for job in reversed(jobs)]
    write_csv(out / "thermal.csv", results)
