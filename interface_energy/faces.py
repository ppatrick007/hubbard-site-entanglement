"""Fixed cut of a cube into its two horizontal faces. All hopping has magnitude t."""

from fractions import Fraction as F
import gzip
import json
from .graph import Graph
from .spectrum import bracket, certify


GRID = tuple(map(F, ("1/8", "1/4", "1/2", 1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 64, 128)))


def cube(u, flux):
    if type(u) is not F or u <= 0 or type(flux) is not int or flux not in (0, 1):
        raise ValueError("requires a positive rational U/t and integer flux label")
    # Scale hopping and U by the denominator. A negative link is placed
    # in the same position on both faces. The four vertical faces have zero flux.
    t = u.denominator
    links = [
        (layer + i, layer + (i + 1) % 4, -t if flux and i == 3 else t)
        for layer in (0, 4)
        for i in range(4)
    ]
    return Graph(8, tuple(links + [(j, 4 + j, t) for j in range(4)]))


def propose(g, U):
    # Small U produces poorly conditioned matrices. Loosen only the
    # lower proposal, and require the final relative width independently.
    for digits in range(9, 2, -1):
        try:
            return bracket(g, U, digits)[2]
        except ValueError:
            pass
    raise ValueError("could not propose a positive cube certificate")


def cases(folder, search=False):
    filename = folder / "faces.json.gz"
    if search:
        records = {}
    else:
        with gzip.open(filename, "rt") as src:
            records = json.load(src)
    result = []
    for flux in (0, 1):
        for u in GRID:
            g = cube(u, flux)
            face = g.induced(range(4))
            key = f"{flux}-{u}"
            if search:
                records[key] = [propose(h, u.numerator) for h in (face, g)]
            face_trial, whole_trial = records[key]
            lo, hi = certify(face, u.numerator, face_trial)
            a, b = certify(g, u.numerator, whole_trial)
            lower = (2 * lo - b) / u.denominator
            upper = (2 * hi - a) / u.denominator
            if lower <= 0 or not 0 < upper - lower < lower / 300:
                raise ValueError(f"face cost unresolved at flux={flux}, U/t={u}")
            result.append(dict(flux=flux, u=u, lower=lower, upper=upper))
    if len(records) != len(result):
        raise ValueError("unexpected cube records")
    if search:
        with filename.open("xb") as f:
            f.write(
                gzip.compress(
                    json.dumps(records, sort_keys=True, separators=(",", ":")).encode(), mtime=0
                )
            )
    return result
