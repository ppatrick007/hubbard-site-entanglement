"""Disjoint edge sets with shared sites. The search heuristic is optional.

Split only the shifted repulsion at shared sites. Each full Fock-space
floor lifts to the entire lattice even for overlapping supports.
"""

from itertools import combinations, product
from .clusters import canonical_problem
from .graph import Graph
from .spectrum import certify


def pieces(g, spec, u):
    if (
        type(u) is not int
        or u <= 0
        or u % 2
        or not spec
        or len(spec) >= len(g.edges)
        or any(type(i) is not int or not 0 <= i < len(g.edges) for i in spec)
        or len(set(spec)) != len(spec)
    ):
        raise ValueError("invalid edge partition or repulsion")
    a = set(spec)
    parts = (a, set(range(len(g.edges))) - a)
    supports = [{v for e in part for v in g.edges[e][:2]} for part in parts]
    if len(supports[0] | supports[1]) != g.n:
        raise ValueError("isolated site in a split graph")
    shared = supports[0] & supports[1]
    result = []
    for part, vertices in zip(parts, supports):
        rank = {v: i for i, v in enumerate(sorted(vertices))}
        h = Graph(len(rank), tuple((rank[i], rank[j], t) for i, j, t in (g.edges[e] for e in part)))
        weights = tuple(u // 2 if i in shared else u for i in rank)
        result.append(canonical_problem(h, weights))
    return tuple(result)


def check_cover(g, u, spec, certificates):
    return sum(certify(h, w, certificates[h, w])[0] for h, w in pieces(g, spec, u))


def splits(g, order, cap):
    """Try all separators of the given size, smallest largest piece first."""
    neighbors = [0] * g.n
    for i, j, _ in g.edges:
        neighbors[i] |= 1 << j
        neighbors[j] |= 1 << i
    sites = (1 << g.n) - 1

    def components(mask):
        result = []
        while mask:
            current = mask & -mask
            seen = 0
            while current:
                v = current & -current
                seen |= v
                current = (current | neighbors[v.bit_length() - 1]) & mask & ~seen
            result.append(seen)
            mask ^= seen
        return result

    results = set()
    for sep in combinations(range(g.n), order):
        shared = sum(1 << i for i in sep)
        comp = components(sites ^ shared)
        if len(comp) < 2:
            continue
        for bits in range((1 << (len(comp) - 1)) - 1):
            left = comp[0] | sum(x for i, x in enumerate(comp[1:]) if (bits >> i) & 1)
            right = sites ^ left ^ shared
            short = min(left.bit_count(), right.bit_count())
            if g.n - short > cap:
                continue
            intr = []
            fixed = []
            for e, (i, j, t) in enumerate(g.edges):
                endpoints = (1 << i) | (1 << j)
                if endpoints & left:
                    fixed.append(e)
                elif not endpoints & right:
                    intr.append(e)
            for pick in product((False, True), repeat=len(intr)):
                a = tuple(sorted(fixed + [v for v, keep in zip(intr, pick) if keep]))
                valid = True
                for part, side in [(set(a), left), (set(range(len(g.edges))) - set(a), right)]:
                    seen = side & -side
                    prev = 0
                    while seen != prev:
                        prev = seen
                        for i in part:
                            x, y, _ = g.edges[i]
                            if seen & ((1 << x) | (1 << y)):
                                seen |= (1 << x) | (1 << y)
                    if seen != (side | shared):
                        valid = False
                        break
                if valid:
                    results.add((g.n - short, a))
    for _, spec in sorted(results):
        yield spec
