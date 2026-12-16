from argparse import ArgumentParser
from pathlib import Path
from . import (
    projection,
    shots,
    clusters,
    contact,
    defect,
    faces,
    extend,
    flux_scan,
    inventory,
    response,
    resolvent,
    square,
    thermal,
    tiles,
    verify,
)


def generate(folder, workers):
    if folder.exists():
        raise FileExistsError(f"Use an output directory that does not yet exist: {folder}")
    folder.mkdir(parents=True)
    contact.run(folder, search=True)
    inventory.write_csv(folder / "defect.csv", defect.calculate(folder, search=True))
    inventory.write_csv(folder / "projection.csv", projection.cases(folder))
    inventory.write_csv(folder / "faces.csv", faces.cases(folder, search=True))
    verify.replay_rings(folder)
    inventory.write_csv(folder / "complex_checks.csv", list(response.stress()))
    resolvent.diagnostic(folder)
    groups = clusters.classify(12)
    inventory.produce(folder / "clusters_U4", 10, 4)
    cases = extend.large_graphs(groups)
    plans = extend.propose(groups)
    extend.build(folder / "extended", cases, plans, workers)
    del groups
    data = square.verify(folder, workers)
    inventory.output(folder, data, 12)
    tiles.run(folder, search=True)
    flux_scan.run(folder, generate=True)
    verify.replay_flux(folder)
    print("Completed search and certificate checks.")


if __name__ == "__main__":
    parser = ArgumentParser(
        description=(
            "Optional independent search. Requires a new directory.\n"
            "\n"
            "Use interface_energy.verify for the paper's stored evidence. Candidate\n"
            "tensors can differ across hardware. Every accepted floor must pass the\n"
            "same integer tests and give a strictly separated optimal cluster.\n"
        )
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--include-thermal",
        action="store_true",
        help="also optimize the larger rectangular trials with TeNPy",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("positive worker count required")
    generate(args.output, args.workers)
    if args.include_thermal:
        thermal.build(args.output / "thermal")
        thermal.run(args.output, args.output, args.workers)
        inventory.write_csv(args.output / "measurement.csv", shots.plans(args.output))
        verify.replay_thermal(args.output, args.workers)
