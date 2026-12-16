from itertools import combinations

import numpy as np
from flint import fmpz_mat
from .graph import Graph
from .tiles import quotient


def cube_trial():
    g = Graph(8, tuple((i, j + 4, 1) for i in range(4) for j in range(4) if i != j))
    cols = [[2 * int(i == j) for j in range(4)] for i in range(4)]
    cols += [[1 - 2 * int(i == j) for j in range(4)] for i in range(4)]
    configs = list(combinations(range(8), 4))
    minors = {a: int(fmpz_mat([cols[i] for i in a]).det()) for a in configs}
    c = np.array(
        [[minors[a] * minors[b] * 2 ** (4 - len(set(a) & set(b))) for a in configs] for b in configs],
        dtype=np.int64,
    )
    return g, c


if __name__ == "__main__":
    graph, state = cube_trial()
    print("Exact per-site energy of the winding octet", quotient(graph, 4, state) / 8)
