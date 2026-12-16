"""Completeness checks on the connected-cluster classification."""

from itertools import product
from interface_energy.graph import shape_graph
from interface_energy.clusters import free_shapes, canonical_graph, normalize, tile_witness


def test_all_growth_counts():
    seq = free_shapes(10)
    assert [len(seq[m]) for m in range(1, 11)] == [1, 1, 2, 5, 12, 35, 108, 369, 1285, 4655]


def test_tree_flux_and_plaquette():
    ss = free_shapes(5)
    for m in range(1, 6):
        for a in ss[m]:
            g = shape_graph(a)
            h = shape_graph(a, True)
            assert (canonical_graph(g) == canonical_graph(h)) == (len(g.edges) == m - 1)


def test_invariance_under_bond_gauge_relabel_and_translation():
    s = ((1, 1), (1, 2), (2, 1), (2, 2), (3, 1))
    a = shape_graph(s, True)
    b = shape_graph([(y + 1, -x + 3) for x, y in s], True)
    assert canonical_graph(a) == canonical_graph(b)
    assert normalize(s) == normalize([(y + 1, -x + 3) for x, y in s])


def test_sublattice_tiling():
    # A fundamental domain of the kernel of a homomorphism to Z/m.
    s = tuple(product(range(3), range(2)))
    a, b = tile_witness(s)
    assert len({(a * x + b * y) % 6 for x, y in s}) == 6
