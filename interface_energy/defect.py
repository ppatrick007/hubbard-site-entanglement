import argparse
import gzip
import json
from fractions import Fraction as F

from .clusters import canonical_graph
from .graph import Graph
from .inventory import BASE, write_csv, key
from .spectrum import bracket, certify


def arcs(n):
    for m in range(1, n // 2 + 1):
        for start in range(n if 2 * m < n else n // 2):
            yield m, start, tuple((start + i) % n for i in range(m))


def direct(g, u):
    return bracket(g, u, 6)[:2]


def fixed_split(g, u, part, level=direct):
    left = level(g.induced(part), u)
    right = level(g.induced(set(range(g.n)) - set(part)), u)
    return left[0] + right[0], left[1] + right[1]


def isolations(g, u, level=direct):
    return [fixed_split(g, u, [i], level) for i in range(g.n)]


def calculate(folder, search=False):
    path = folder / "defect.json.gz"
    if search:
        records = {}
    else:
        with gzip.open(path, "rt") as f:
            records = json.load(f)
    cache = {}

    def level(g, u):
        if u != 16:
            raise ValueError("unexpected scaled repulsion")
        if g.n == 1:
            return F(0), F(0)
        h = canonical_graph(g)
        if h not in cache:
            if search:
                a, b, c = bracket(h, u, 6)
                records[key(h)] = c
            else:
                a, b = certify(h, u, records[key(h)])
            cache[h] = (a / 4, b / 4)
        return cache[h]

    rows = []
    for w in (1, 2, 3, 4, 5, 6, 7, 8):
        g = Graph(8, tuple((i, (i + 1) % 8, w if i in (0, 7) else 4) for i in range(8)))
        gl, gh = level(g, 16)
        options = [(fixed_split(g, 16, a, level), m, j) for m, j, a in arcs(8)]
        ((a, b), d, start) = min(options, key=lambda z: (z[0][1], z[2]))
        if any(lo <= b and m != d for (lo, r), m, j in options):
            raise ValueError("unresolved winning length")
        low = min(lo for (lo, r), m, j in options)
        row = dict(
            ratio=F(w, 4),
            split=d,
            at=start,
            ground_lo=gl,
            ground_hi=gh,
            threshold_lo=low,
            threshold_hi=b,
            gap_lo=low - gh,
            gap_hi=b - gl,
        )
        for i, (lo, r) in enumerate(isolations(g, 16, level)[:5]):
            row[f"iso_{i}_lo"] = lo - gh
            row[f"iso_{i}_hi"] = r - gl
        rows.append(row)
    if len(cache) != len(records):
        raise ValueError("extraneous or colliding defect entries")
    if search:
        with path.open("xb") as f:
            f.write(gzip.compress(json.dumps(records, sort_keys=True).encode(), mtime=0))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Inequivalent sites on an eight-site Hubbard ring.\n"
            "\n"
            "In units t=1 the two bonds incident to site zero have hopping r, all\n"
            "others have hopping one. Scale all energies by four before checking\n"
            "rational quarter steps. The chosen sites and cuts are fixed by the code.\n"
        )
    )
    parser.add_argument("--search", action="store_true")
    rows = calculate(BASE, parser.parse_args().search)
    write_csv(BASE / "defect.csv", rows)
    print("r, split length, ground, biseparable lower endpoint, certified gap, five site gaps")
    for row in rows:
        print(
            row["ratio"],
            row["split"],
            *[
                round(float(row[k]), 8)
                for k in ["ground_hi", "threshold_lo", "gap_lo"] + [f"iso_{i}_lo" for i in range(5)]
            ],
        )
