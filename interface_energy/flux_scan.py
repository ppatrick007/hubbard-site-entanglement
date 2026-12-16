"""Prove the full flux envelope for square-lattice site depth nine.

Subdivide until a lower chord minus its curvature penalty exceeds an
upper quadratic at both endpoints. The resulting proof covers intervals.
The location and uniqueness of the remaining switch use rational tests.
"""

import argparse
from fractions import Fraction as F
import gzip
import json
from itertools import product
from time import perf_counter

from .clusters import free_shapes
from .inventory import BASE, write_csv, key
from .magnetic import curvature, gauge, point, prove, Sample

square = gauge(tuple(product(range(3), range(3))))
ladder = gauge(tuple(product(range(2), range(4))))
left = F("1.07015")
right = F("1.07016")


def atan_interval(q):
    """Consecutive alternating partial sums on [0,1)."""
    if not 0 <= q < 1:
        raise ValueError("invalid argument")
    a = sum((-1) ** i * q ** (2 * i + 1) / (2 * i + 1) for i in range(10))
    return a, a + q**21 / 21


def phi_ratio(p):
    """Enclose phi/pi near the crossing using Machin's identity."""
    a, b = atan_interval(F(1, 5))
    c, d = atan_interval(F(1, 239))
    pi_lo, pi_hi = 16 * a - 4 * d, 16 * b - 4 * c
    lo, hi = atan_interval((p - 1) / (3 - p))
    return F(1, 2) + 2 * lo / pi_hi, F(1, 2) + 2 * hi / pi_lo


def strict(g, lows, w, center, a, b):
    """Minimum certified separation on [a,b]. Center is a trial for w."""
    half = (b - a) / 2
    error = (curvature(g) + curvature(w)) * half**2 / 2
    return (
        min(lows[0] - center.hi + center.slope * half, lows[1] - center.hi - center.slope * half) - error
    )


def slopes(sample, a, b):
    """At the bracket endpoints certify opposite orderings and throughout a slope gap."""
    if not a < b or not (
        sample(square, a).hi < sample(ladder, a).lo and sample(ladder, b).hi < sample(square, b).lo
    ):
        raise ValueError("unresolved crossing")
    h = F(1, 10000)
    lower = (sample(square, b + h).lo - sample(square, b).hi) / h - curvature(square) * (b - a + h / 2)
    upper = (sample(ladder, a).hi - sample(ladder, a - h).lo) / h + curvature(ladder) * (b - a + h / 2)
    if lower <= upper:
        raise ValueError("unresolved slope gap")
    return lower - upper


class Records:
    def __init__(self, folder, generate):
        self.folder = folder
        self.generate = generate
        self.payload = {}
        self.samples = {}
        self.uses = {}

    def path(self, g):
        return self.folder / (key(g) + ".json.gz")

    def __call__(self, g, p):
        if curvature(g) == 0:
            p = F(0)
        if (g, p) in self.samples:
            return self.samples[g, p]
        if g not in self.payload:
            if self.path(g).exists():
                with gzip.open(self.path(g), "rt") as f:
                    self.payload[g] = json.load(f)
            elif not self.generate:
                raise FileNotFoundError(self.path(g))
            else:
                self.payload[g] = {}
        data = self.payload[g]
        if str(p) in data:
            v = prove(g, p, data[str(p)])
        elif self.generate:
            v = point(g, p, 8 if g in (square, ladder) else 5)
            data[str(p)] = v.data
        else:
            raise ValueError(f"missing point {p} for {key(g)}")
        self.samples[g, p] = Sample(v.lo, v.hi, v.slope, {})
        self.uses[g] = self.uses.get(g, 0) + 1
        return self.samples[g, p]

    def close(self, g):
        data = self.payload.pop(g)
        if self.uses[g] != len(data):
            raise ValueError("unused certificate entries")
        if self.generate and not self.path(g).exists():
            raw = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
            with self.path(g).open("xb") as f:
                f.write(gzip.compress(raw, compresslevel=2, mtime=0))


def compare(sample, g, w, a, b, level=0):
    """Certify e_g(p) > e_w(p) throughout a closed interval."""
    c = (a + b) / 2
    lows = [sample(g, p).lo for p in (a, b)]
    gap = strict(g, lows, w, sample(w, c), a, b)
    if gap > 0:
        return 1, gap
    if level >= 22:
        raise ValueError(f"unresolved {g}, {a}, {b}, {float(gap)}")
    n1, d1 = compare(sample, g, w, a, c, level + 1)
    n2, d2 = compare(sample, g, w, c, b, level + 1)
    return n1 + n2, min(d1, d2)


def secant_inputs(sample):
    import math
    from .inventory import decimal

    h = F(1, 10000)
    result = []
    for cluster, p, which in (
        (square, right + h, "lo"),
        (square, right, "hi"),
        (ladder, left, "hi"),
        (ladder, left - h, "lo"),
    ):
        x = getattr(sample(cluster, p), which)
        mode = math.floor if which == "lo" else math.ceil
        result.append(
            dict(
                shape="3x3" if cluster == square else "2x4",
                p=str(p),
                bound=which,
                exact=str(x),
                outward=decimal(x, mode, 12),
            )
        )
    return result


def certify_rendered_secants(rows):
    for row in rows:
        x, y = F(row["outward"]), F(row["exact"])
        if not 0 <= (y - x if row["bound"] == "lo" else x - y) < F(1, 10**12):
            raise ValueError("inward or imprecise secant rounding")
    u, v, w, z = (F(row["outward"]) for row in rows)
    h = F(1, 10000)
    lower = (u - v - w + z) / h - (curvature(square) + curvature(ladder)) * (right - left + h / 2)
    if lower <= F("0.02165"):
        raise ValueError("displayed secants are insufficient")
    return lower


def run(folder=BASE, generate=False):
    start = perf_counter()
    classes = {gauge(s) for shapes in free_shapes(9).values() for s in shapes}
    if len({key(g) for g in classes}) != len(classes):
        raise ValueError("geometry name collision")
    store = folder / "flux"
    if generate:
        store.mkdir(parents=True, exist_ok=True)
    sample = Records(store, generate)
    speed = slopes(sample, left, right)
    secants = secant_inputs(sample)
    certify_rendered_secants(secants)
    print(
        "unique switch",
        float(phi_ratio(left)[0]),
        float(phi_ratio(right)[1]),
        "derivative separation",
        float(speed),
        flush=True,
    )
    leaves = []
    for j, g in enumerate(sorted(classes), 1):
        intervals = [(square, F(0), left), (ladder, right, F(2))]
        if g not in (square, ladder):
            intervals.append((square, left, right))
        for w, a, b in intervals:
            if g == w:
                continue
            count, gap = compare(sample, g, w, a, b)
            leaves.append(
                dict(g=key(g), n=g.n, winner=key(w), left=a, right=b, subdivisions=count, lower_gap=gap)
            )
        if g not in (square, ladder):
            sample.close(g)
        if j % 10 == 0 or j == len(classes):
            print(
                j,
                "/",
                len(classes),
                "cases,",
                len(sample.samples),
                "individual checks,",
                round(perf_counter() - start, 2),
                "seconds",
                flush=True,
            )
    series = []
    for p in sorted({F(i, 32) for i in range(65)} | {left, right}):
        a, b = sample(square, p), sample(ladder, p)
        series.append(dict(p=p, square_low=a.lo, square_high=a.hi, ladder_low=b.lo, ladder_high=b.hi))
    for g in (square, ladder):
        sample.close(g)
    summary = dict(
        graphs=len(classes),
        samples=len(sample.samples),
        intervals=sum(row["subdivisions"] for row in leaves),
        derivative_lower=str(speed),
        bracket=[str(left), str(right)],
        phi_over_pi=[str(phi_ratio(left)[0]), str(phi_ratio(right)[1])],
    )
    print("samples", summary["samples"], "intervals", summary["intervals"], flush=True)
    if generate:
        write_csv(folder / "flux_curve.csv", series)
        write_csv(folder / "flux_secants.csv", secants)
        write_csv(folder / "flux_cover.csv", leaves)
        (folder / "flux_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    else:
        import csv

        for name, records in [("flux_cover", leaves), ("flux_curve", series), ("flux_secants", secants)]:
            with (folder / (name + ".csv")).open() as f:
                if list(csv.DictReader(f)) != [{k: str(v) for k, v in row.items()} for row in records]:
                    raise ValueError(f"{name}: mismatch")
        if summary != json.loads((folder / "flux_summary.json").read_text()):
            raise ValueError("flux certificate summary mismatch")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true")
    run(BASE, parser.parse_args().search)
