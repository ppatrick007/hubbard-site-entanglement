"""Larger cluster floors by direct or overlapping proofs.

The manifest is untrusted. The verifier regenerates every geometry, constructs
each factor on its stated edges and splits the shifted on-site term at each
shared vertex. No equality between two graph problems relies on a hash.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
import gzip
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from time import perf_counter

from .clusters import classify
from .covers import pieces, splits
from .inventory import BASE, graphs, key
from .spectrum import bracket, certify, search


def propose(groups):
    """Use estimates to select small subgraphs. Checks never use the estimates."""

    @lru_cache(None)
    def pilot(graph, weights):
        return search(graph, weights)[0]

    plans = {}
    for m in (11, 12):
        cases = sorted(set(groups[m, 0]) | set(groups[m, 1]), key=key)
        for g in cases:
            # Targets only prioritize which matrices to generate. A cover has
            # to clear the runner-up test with its actual checked lower bound.
            cutoff = m * (
                {11: -0.65389, 12: -0.67983}[m] if g in groups[m, 0] else {11: -0.79569, 12: -0.82651}[m]
            )
            choice = None
            for n, cap, limit in (
                (1, 7, 5),
                (1, 8, 5),
                (2, 7, 6),
                (2, 8, 6),
                (1, 9, 5),
                (2, 9, 8),
                (3, 8, 6),
                (3, 9, 10),
                (1, 10, 6),
                (2, 10, 8),
                (3, 10, 9),
            ):
                options = list(splits(g, n, cap))
                for spec in dict.fromkeys(options[:limit] + options[-limit:]):
                    labels = pieces(g, spec, 4)
                    if max(h.n for h, _ in labels) != cap and cap > (8 if n == 3 else 7):
                        continue
                    if sum(pilot(h, w) for h, w in labels) > cutoff:
                        choice = spec
                        break
                if choice is not None:
                    break
            plans[g] = choice
    return plans


def jobs(cases, plans):
    if set(plans) != set(cases):
        raise ValueError("wrong geometry set")
    for g in cases:
        spec = plans[g]
        yield (g, ((g, (4,) * g.n),) if spec is None else pieces(g, spec, 4))


def names(h, w):
    return dict(vertices=h.n, edges=[list(e) for e in h.edges], onsite=list(w))


def filename(h, w):
    name = hashlib.sha256(json.dumps(names(h, w)).encode()).hexdigest()[:24]
    return f"{h.n:02}-{name}.json.gz"


def read_one(task):
    folder, (h, w) = task
    with gzip.open(folder / filename(h, w), "rt") as f:
        raw = json.load(f)
    if raw["input"] != names(h, w):
        raise ValueError("wrong subproblem")
    return certify(h, w, raw["proof"])


def create_one(task):
    folder, (h, w) = task
    out = folder / filename(h, w)
    if out.exists():
        return read_one(task)
    try:
        low, hi, cert = bracket(h, w, digits=6)
    except ValueError as exc:
        raise ValueError(f"failed {out.name} {names(h, w)}") from exc
    record = dict(input=names(h, w), proof=cert)
    raw = json.dumps(record, separators=(",", ":")).encode()
    with NamedTemporaryFile(dir=folder) as tmp:
        tmp.write(gzip.compress(raw, compresslevel=2, mtime=0))
        tmp.flush()
        os.link(tmp.name, out)
    return low, hi


def compute(folder, problem_map, fn, workers):
    start = perf_counter()
    cases = sorted(set(pair for _, ps in problem_map for pair in ps), key=lambda item: filename(*item))
    if len({filename(*item) for item in cases}) != len(cases):
        raise ValueError("subproblem naming collision")
    known = {}

    def consume(results):
        for i, (spec, val) in enumerate(zip(cases, results, strict=True), 1):
            known[spec] = val
            if i % 100 == 0 or i == len(cases):
                print(f"{fn.__name__}: {i}/{len(cases)} in {perf_counter() - start:.1f}s", flush=True)

    tasks = ((folder, case) for case in cases)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            consume(pool.map(fn, tasks))
    else:
        consume(map(fn, tasks))
    return known


def build(folder, cases, plans, workers=1):
    folder.mkdir(exist_ok=True, parents=True)
    mapping = list(jobs(cases, plans))
    if len({key(g) for g in cases}) != len(cases):
        raise ValueError("graph naming collision")
    manifest = {key(g): plans[g] for g in cases}
    outfile = folder / "covers.json"
    if outfile.exists():
        if json.loads(outfile.read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError("another cover is stored here")
    else:
        with outfile.open("x") as f:
            json.dump(manifest, f, sort_keys=True, separators=(",", ":"))
            f.write("\n")
    compute(folder, mapping, create_one, workers)


def verify_extra(folder, cases, workers=1):
    raw = json.loads((folder / "covers.json").read_text())
    if len(raw) != len(cases) or set(raw) != {key(g) for g in cases}:
        raise ValueError("incomplete or extraneous cluster list")
    mapping = list(jobs(cases, {g: raw[key(g)] for g in cases}))
    vals = compute(folder, mapping, read_one, workers)
    out = {}
    for g, parts in mapping:
        # For a split, independent lower bounds add. A singly occupied
        # product has energy zero. We never add the pieces' upper bounds.
        out[g] = (
            vals[parts[0]] if len(parts) == 1 else (sum(vals[item][0] for item in parts), Fraction(0))
        )
    return out


def large_graphs(groups):
    return [g for g in graphs(groups) if g.n in (11, 12)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    directory = BASE / "extended"
    groups = classify(12)
    cases = large_graphs(groups)
    if args.search:
        if (directory / "covers.json").is_file():
            raw = json.loads((directory / "covers.json").read_text())
            plan = {g: raw[key(g)] for g in cases}
        else:
            plan = propose(groups)
        build(directory, cases, plan, args.workers)
    verify_extra(directory, cases, args.workers)
