"""Simple bipartite graphs and signed integer hopping amplitudes."""

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Graph:
    n: int
    edges: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        if type(self.n) is not int or self.n < 1:
            raise ValueError("the number of sites must be positive")
        adjacency = [set() for _ in range(self.n)]
        edges = []
        for i, j, t in self.edges:
            if any(type(x) is not int for x in (i, j, t)) or not 0 <= i < self.n or not 0 <= j < self.n:
                raise ValueError("invalid edge")
            if i == j or t == 0 or j in adjacency[i]:
                raise ValueError("loop, zero bond or repeated edge")
            adjacency[i].add(j)
            adjacency[j].add(i)
            edges.append((min(i, j), max(i, j), t))
        color = {}
        for i in range(self.n):
            if i in color:
                continue
            stack = [i]
            color[i] = 0
            while stack:
                v = stack.pop()
                for w in adjacency[v]:
                    if w not in color:
                        color[w] = 1 - color[v]
                        stack.append(w)
                    elif color[v] == color[w]:
                        raise ValueError("the signed graph must be bipartite")
        object.__setattr__(self, "edges", tuple(sorted(edges)))

    def induced(self, sites):
        sites = tuple(sorted(sites))
        order = {v: i for i, v in enumerate(sites)}
        if len(sites) != len(order) or any(not 0 <= v < self.n for v in sites):
            raise ValueError("invalid subset of sites")
        return Graph(
            len(sites),
            tuple((order[i], order[j], t) for i, j, t in self.edges if i in order and j in order),
        )


def path(n):
    return Graph(n, tuple((j, j + 1, 1) for j in range(n - 1)))


def cycle(n, sign=1):
    return Graph(n, path(n).edges + ((0, n - 1, sign),))


def shape_graph(shape, pi_flux=False):
    """Open induced subgraph, with the optional gauge t_y(x)=(-1)^x."""
    sites = tuple(sorted(shape))
    ids = {p: i for i, p in enumerate(sites)}
    if len(sites) != len(ids):
        raise ValueError("duplicate site")
    edges = []
    for i, (x, y) in enumerate(sites):
        for dx, dy in ((1, 0), (0, 1)):
            q = x + dx, y + dy
            if q in ids:
                edges.append((i, ids[q], -1 if pi_flux and dy and x % 2 else 1))
    return Graph(len(sites), tuple(edges))


def rectangle(rows, cols, pi_flux=False):
    return shape_graph(tuple(product(range(rows), range(cols))), pi_flux)
