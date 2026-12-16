"""Generate and replay a complete inventory of square-lattice depth thresholds."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from .clusters import classify, tile_witness
from .spectrum import bracket, certify

BASE = Path(__file__).resolve().parents[1] / "data"


def key(graph):
    raw = json.dumps([graph.n, graph.edges], separators=(",", ":")).encode()
    return f"{graph.n:02d}-" + hashlib.sha256(raw).hexdigest()[:24]


def graphs(groups):
    return sorted(set().union(*groups.values()), key=key)


def info(g, u):
    return dict(n=g.n, edges=[list(e) for e in g.edges], u=u)


def load(folder, g, u):
    path = folder / (key(g) + ".json.gz")
    with gzip.open(path, "rt") as f:
        obj = json.load(f)
    if obj["problem"] != info(g, u):
        raise ValueError(f"wrong input {path.name}")
    return certify(g, u, obj["proof"])


def produce(folder, max_size, u):
    t = perf_counter()
    groups = classify(max_size)
    folder.mkdir(exist_ok=True, parents=True)
    cases = graphs(groups)
    for j, g in enumerate(cases, 1):
        out = folder / (key(g) + ".json.gz")
        if out.exists():
            load(folder, g, u)
        else:
            lo, hi, proof = bracket(g, u, 6)
            raw = json.dumps(dict(problem=info(g, u), proof=proof), separators=(",", ":")).encode()
            with NamedTemporaryFile(dir=folder) as f:
                f.write(gzip.compress(raw, compresslevel=2, mtime=0))
                f.flush()
                os.link(f.name, out)
        if j % 40 == 0 or j == len(cases):
            print(f"{j}/{len(cases)} search and check {perf_counter() - t:.1f}s", flush=True)


def replay(folder, max_size, u):
    groups = classify(max_size)
    cases = graphs(groups)
    energy = {}
    start = perf_counter()
    for j, g in enumerate(cases, 1):
        energy[g] = load(folder, g, u)
        if j % 100 == 0 or j == len(cases):
            print(f"{j}/{len(cases)} verified {perf_counter() - start:.1f}s", flush=True)
    return groups, energy


def thresholds(data, max_size):
    groups, energy = data
    rows = []
    for k in range(1, max_size + 1):
        for flux in (0, 1):
            eligible = {g: ss for m in range(1, k + 1) for g, ss in groups[m, flux].items()}
            lower = min(energy[g][0] / g.n for g in eligible)
            # One translation tiling suffices for an upper bound on the optimum.
            ordered = sorted(eligible, key=lambda g: (energy[g][1] / g.n, key(g)))
            for g in ordered:
                pair = next(
                    ((s, tile_witness(s)) for s in eligible[g] if tile_witness(s) is not None), None
                )
                if pair:
                    shape, coeff = pair
                    break
            upper = energy[g][1] / g.n
            gap = min((energy[h][0] / h.n - upper for h in eligible if h != g), default=None)
            rows.append(
                dict(
                    k=k,
                    flux=flux,
                    lower=lower,
                    upper=upper,
                    graph=key(g),
                    sites=g.n,
                    edges=len(g.edges),
                    shape=shape,
                    coeff=coeff,
                    other_gap=gap,
                )
            )
    return rows


def decimal(x, mode, places=7):
    q = mode(x * 10**places)
    return ("-" if q < 0 else "") + f"{abs(q) // 10**places}.{abs(q) % 10**places:0{places}d}"


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def output(folder, data, max_size):
    groups, energy = data
    rows = thresholds(data, max_size)
    for r in rows:
        r["lower_out"] = decimal(r["lower"], math.floor)
        r["upper_out"] = decimal(r["upper"], math.ceil)
        print(
            r["k"],
            r["flux"],
            r["lower_out"],
            r["upper_out"],
            r["sites"],
            r["edges"],
            r["shape"],
            r["coeff"],
            f"{float(r['other_gap'] or 0):.5f}",
            flush=True,
        )
    write_csv(folder / "thresholds.csv", rows)
    records = []
    for (m, phi), clusters in groups.items():
        for g, shapes in sorted(clusters.items(), key=lambda pair: key(pair[0])):
            lo, hi = energy[g]
            records.append(
                dict(
                    m=m,
                    flux=phi,
                    graph=key(g),
                    n_shapes=len(shapes),
                    edges=len(g.edges),
                    example=shapes[0],
                    lower=lo,
                    upper=hi,
                )
            )
    write_csv(folder / "spectra.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--out", type=Path, required=True, help="separate output directory")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--u", type=int, default=4)
    args = parser.parse_args()
    if args.out.resolve() == BASE.resolve():
        parser.error("choose a scratch directory, or use interface_energy.verify for the published data")
    proofs = args.out / f"clusters_U{args.u}"
    if args.search:
        produce(proofs, args.k, args.u)
    data = replay(proofs, args.k, args.u)
    output(args.out, data, args.k)
