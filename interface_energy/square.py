import argparse
from fractions import Fraction

from .inventory import BASE, load, graphs, thresholds, output
from .extend import large_graphs, verify_extra
from .clusters import classify


def check_direct(task):
    folder, g = task
    return load(folder / "clusters_U4", g, 4)


def verify(folder=BASE, workers=1):
    groups = classify(12)
    energies = {}
    small = [g for g in graphs(groups) if g.n <= 10]
    print("direct clusters", len(small), flush=True)
    if workers < 1:
        raise ValueError("positive worker count required")
    tasks = ((folder, g) for g in small)

    def collect(results):
        for j, (g, result) in enumerate(zip(small, results, strict=True), 1):
            energies[g] = result
            if j % 200 == 0 or j == len(small):
                print(f"verified {j}/{len(small)}", flush=True)

    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(check_direct, tasks))
    else:
        collect(map(check_direct, tasks))
    extra = large_graphs(groups)
    print("additional clusters", len(extra), flush=True)
    energies.update(verify_extra(folder / "extended", extra, workers))
    data = groups, energies
    rows = thresholds(data, 12)
    for row in rows:
        if row["k"] > 1 and (
            row["other_gap"] <= 0 or row["upper"] - row["lower"] >= Fraction(1, 500000)
        ):
            raise ValueError(f"threshold not uniquely resolved at {row}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Replay all square clusters and prove lower and attainable upper thresholds."
        )
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    data = verify(BASE, args.workers)
    output(BASE, data, 12)
