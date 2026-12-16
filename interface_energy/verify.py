import argparse
import csv
import json
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import (
    thermal,
    shots,
    projection,
    seam,
    clusters,
    contact,
    defect,
    faces,
    extend,
    flux_scan,
    inventory,
    square,
    tiles,
)


def strict_inventory(folder, names):
    if folder.is_symlink() or any(not p.is_file() or p.is_symlink() for p in folder.iterdir()):
        raise ValueError("expected only regular proof files in a real directory")
    files = {p.name for p in folder.iterdir()}
    if files != names:
        raise ValueError(
            f"wrong proof inventory in {folder.name}: "
            f"missing {sorted(names - files)[:3]}, extra {sorted(files - names)[:3]}"
        )


def compare_csv(expected, actual):
    with expected.open(newline="") as a, actual.open(newline="") as b:
        if list(csv.reader(a)) != list(csv.reader(b)):
            raise ValueError(f"{expected.name} differs from the verified data")


def replay_rings(folder):
    with TemporaryDirectory() as name:
        out = Path(name)
        contact.run(folder, output_dir=out)
        inventory.write_csv(out / "defect.csv", defect.calculate(folder))
        inventory.write_csv(out / "projection.csv", projection.cases(folder))
        inventory.write_csv(out / "faces.csv", faces.cases(folder))
        g, state = seam.cube_trial()
        if tiles.quotient(g, 4, state) / g.n != F(-10564, 14843):
            raise ValueError("incorrect winding-cube counterexample")
        for f in ("ring8.csv", "defect.csv", "projection.csv", "faces.csv"):
            compare_csv(folder / f, out / f)
    print("Verified eight-site spin, electronic, cube and defect results.")


def replay_square(folder, workers):
    data = square.verify(folder, workers)
    groups, energies = data
    strict_inventory(
        folder / "clusters_U4", {inventory.key(g) + ".json.gz" for g in energies if g.n <= 10}
    )
    extra = extend.large_graphs(groups)
    raw = json.loads((folder / "extended" / "covers.json").read_text())
    plans = {g: raw[inventory.key(g)] for g in extra}
    names = {extend.filename(h, w) for _, pairs in extend.jobs(extra, plans) for h, w in pairs}
    strict_inventory(folder / "extended", names | {"covers.json"})
    with TemporaryDirectory() as name:
        out = Path(name)
        inventory.output(out, data, 12)
        for f in ("thresholds.csv", "spectra.csv"):
            compare_csv(folder / f, out / f)
        tiles.run(folder, output_dir=out)
        compare_csv(folder / "tiles.csv", out / "tiles.csv")
    print("Verified 24 cluster thresholds and both tiled trials.")


def replay_flux(folder):
    specs = {flux_scan.gauge(s) for shapes in clusters.free_shapes(9).values() for s in shapes}
    strict_inventory(folder / "flux", {inventory.key(g) + ".json.gz" for g in specs})
    report = flux_scan.run(folder)
    lo, hi = map(F, report["phi_over_pi"])
    if not (F("0.5231309") < lo < hi < F("0.5231344") and F(report["derivative_lower"]) > F(1, 50)):
        raise ValueError("the printed switch bracket or slope bound was not certified")
    print("Verified full flux interval, including the unique crossing.")


def replay_thermal(folder, workers=1):
    names = {thermal.filename(w, c, f) for w, c, s in thermal.TILES for f in (0, 1)}
    strict_inventory(folder / "thermal", names)
    with TemporaryDirectory() as name:
        out = Path(name)
        thermal.run(folder, out, workers)
        compare_csv(folder / "thermal.csv", out / "thermal.csv")
        inventory.write_csv(out / "measurement.csv", shots.plans(folder))
        compare_csv(folder / "measurement.csv", out / "measurement.csv")
    print("Verified integer trials, both entropy tests and the five-setting plan against k=12 floors.")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Read-only replay of every numerical acceptance decision in the Letter.\n"
            "\n"
            "The rings comparison is self-contained in the checkout. The other\n"
            "checks need the corresponding release archives. Search and\n"
            "numerical cross-checks live in separate modules.\n"
        )
    )
    parser.add_argument("--part", choices=["all", "rings", "square", "flux", "thermal"], default="all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--data", type=Path, default=inventory.BASE)
    args = parser.parse_args()
    start = perf_counter()
    if args.workers < 1:
        parser.error("positive worker count required")
    if args.part in ("all", "rings"):
        replay_rings(args.data)
    if args.part == "all" and args.workers >= 3:
        from concurrent.futures import ProcessPoolExecutor

        thermal_workers = min(2, args.workers - 2)
        with ProcessPoolExecutor(max_workers=2) as pool:
            other = pool.submit(replay_flux, args.data)
            tensor = pool.submit(replay_thermal, args.data, thermal_workers)
            replay_square(args.data, args.workers - thermal_workers - 1)
            other.result()
            tensor.result()
    else:
        if args.part in ("all", "square"):
            replay_square(args.data, args.workers)
        if args.part in ("all", "flux"):
            replay_flux(args.data)
        if args.part in ("all", "thermal"):
            replay_thermal(args.data, args.workers)
            if args.part == "thermal":
                print("For unconditional depth statements also run --part square on the same tables.")
    print(f"Passed [{args.part}] in {perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
