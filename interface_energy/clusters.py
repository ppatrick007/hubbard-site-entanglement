"""Connected induced square-lattice clusters, reduced by congruence and signed-graph isomorphism."""

from collections import defaultdict
from itertools import product
from .graph import Graph, shape_graph


def normalize(points):
    """Quotient by translations and all eight square symmetries."""

    def translate(seq):
        a = min(x for x, _ in seq)
        b = min(y for _, y in seq)
        return tuple(sorted((x - a, y - b) for x, y in seq))

    return min(
        translate([(x * i, y * j) if direct else (y * j, x * i) for x, y in points])
        for i, j, direct in product((-1, 1), (-1, 1), (False, True))
    )


def free_shapes(max_size):
    """Growing all free polyominoes by one occupied boundary site is exhaustive."""
    sets = {1: {((0, 0),)}}
    offsets = ((-1, 0), (0, -1), (0, 1), (1, 0))
    for size in range(2, max_size + 1):
        new = set()
        for prev in sets[size - 1]:
            border = {(x + i, y + j) for x, y in prev for i, j in offsets} - set(prev)
            new.update(normalize(prev + (v,)) for v in border)
        sets[size] = new
    return sets


def signature(g, weights, label):
    """Minimize the signed adjacency code after relabeling and a spanning-tree gauge.

    Each candidate is an actual permutation and gauge of the input. A missed
    isomorphism would cost additional work, but cannot conflate distinct graphs.
    """
    nb = [{} for _ in range(g.n)]
    for i, j, t in g.edges:
        nb[i][j] = nb[j][i] = t

    def refine(cells):
        while True:
            color = {a: i for i, cell in enumerate(cells) for a in cell}
            new = []
            for cell in cells:
                buckets = defaultdict(list)
                for i in cell:
                    key = tuple(sorted((color[j], abs(t)) for j, t in nb[i].items()))
                    buckets[key].append(i)
                new.extend(tuple(buckets[k]) for k in sorted(buckets))
            if len(new) == len(cells):
                return new
            cells = new

    def canonical(cells):
        cells = refine(cells)
        if len(cells) < g.n:
            _, k = min((len(c), i) for i, c in enumerate(cells) if len(c) > 1)
            return min(
                canonical(cells[:k] + [(a,), tuple(v for v in cells[k] if v != a)] + cells[k + 1 :])
                for a in cells[k]
            )
        order = [v for (v,) in cells]
        return label(order, nb)

    initial = defaultdict(list)
    for i, weight in enumerate(weights):
        initial[weight].append(i)
    if len(weights) != g.n:
        raise ValueError("every vertex must have one weight")
    return canonical([tuple(initial[k]) for k in sorted(initial)])


def canonical_problem(g, weights):
    def signed_code(order, nb):
        rank = {v: i for i, v in enumerate(order)}
        gauge = {}
        for root in order:
            if root in gauge:
                continue
            gauge[root] = 1
            queue = [root]
            for i in queue:
                for j in sorted(nb[i], key=rank.get):
                    if j not in gauge:
                        gauge[j] = gauge[i] * (1 if nb[i][j] > 0 else -1)
                        queue.append(j)
        return tuple(
            sorted(
                (min(rank[i], rank[j]), max(rank[i], rank[j]), gauge[i] * t * gauge[j])
                for i, j, t in g.edges
            )
        )

    edges = signature(g, weights, signed_code)
    return Graph(g.n, edges), tuple(sorted(weights))


def canonical_graph(g):
    return canonical_problem(g, (1,) * g.n)[0]


def tile_witness(shape):
    """Translation tiling if the sites give a complete set of residues mod m."""
    m = len(shape)
    for a, b in product(range(m), repeat=2):
        if len({(a * x + b * y) % m for x, y in shape}) == m:
            return a, b
    return None


def classify(max_size):
    """Regenerate the representative of each shape and field without consulting saved data."""
    shapes = free_shapes(max_size)
    grouped = {}
    for m in range(1, max_size + 1):
        for flux in (0, 1):
            groups = defaultdict(list)
            for shape in sorted(shapes[m]):
                groups[canonical_graph(shape_graph(shape, bool(flux)))].append(shape)
            grouped[m, flux] = dict(groups)
    return grouped
