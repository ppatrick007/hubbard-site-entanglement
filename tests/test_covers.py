"""Independent checks for splitting a graph Hamiltonian across shared sites."""

import pytest
from interface_energy.clusters import canonical_problem, classify
from interface_energy.covers import splits, pieces, check_cover
from interface_energy.graph import Graph, path, rectangle
from interface_energy.spectrum import bracket, certify
from test_spectrum import fock_minimum


def test_shared_vertex_certificate_and_nonuniform_diagonal():
    g = path(5)
    spec = next(splits(g, 1, 5))
    labels = pieces(g, spec, 4)
    assert len(labels) == 2
    assert sum(m.n for m, u in labels) == 6
    assert sum(sum(u) for m, u in labels) == 20
    loc = {k: bracket(*k, digits=6)[2] for k in labels}
    energy = check_cover(g, 4, spec, loc)
    assert float(energy) <= fock_minimum(g, 4, 5)
    assert float(energy) > -3.2
    with pytest.raises(ValueError):
        check_cover(g, 4, spec + (0,), loc)


def test_flux_and_site_weights_preserved_under_relabeling():
    g = rectangle(2, 3, True)
    u = (4, 2, 2, 4, 4, 2)
    nxt = [2, 0, 4, 1, 5, 3]
    h = Graph(g.n, tuple((nxt[i], nxt[j], t * (-1) ** (i + j)) for i, j, t in g.edges))
    v = tuple(u[nxt.index(i)] for i in range(g.n))
    assert canonical_problem(g, u) == canonical_problem(h, v)
    a, b, p = bracket(g, u, 6)
    assert certify(g, u, p) == (a, b)
    with pytest.raises(ValueError):
        certify(g, (2.0,) * g.n, p)


def test_edge_bipartition_is_complete():
    g = rectangle(3, 3)
    found = list(splits(g, 3, 7))
    assert found
    for spec in found[:20]:
        labels = pieces(g, spec, 4)
        assert sum(len(x.edges) for x, u in labels) == len(g.edges)
        assert max(x.n for x, u in labels) <= 7
    for bad in ((0, 0), (1, 1, 2), (100,), (), tuple(range(len(g.edges)))):
        with pytest.raises(ValueError):
            pieces(g, bad, 4)


def test_large_case_replay_rebuilds_graph_and_rejects_missing_files(tmp_path):
    from interface_energy.extend import build, verify_extra

    groups = classify(5)
    graphs = sorted(set(groups[5, 0]) | set(groups[5, 1]), key=lambda g: g.edges)
    small = {g: None for g in graphs}
    small[graphs[0]] = next(splits(graphs[0], 1, 4))
    build(tmp_path, graphs, small)
    result = verify_extra(tmp_path, graphs)
    for g in graphs:
        assert result[g][0] <= fock_minimum(g, 4, 5) <= result[g][1] + 1e-9
    with pytest.raises(ValueError):
        verify_extra(tmp_path, graphs[:-1])
    p = next(tmp_path.glob("*.json.gz"))
    p.rename(p.with_suffix(".wrong"))
    with pytest.raises(FileNotFoundError):
        verify_extra(tmp_path, graphs)
