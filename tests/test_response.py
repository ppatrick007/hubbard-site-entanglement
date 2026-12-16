import numpy as np
from interface_energy.response import two_groups, stress


def test_interference_counterexample_at_zero_repulsion():
    # The two bonding orbitals are Pauli blocked on the uniform four-cycle.
    a = np.array([[0.0, -1.0], [-1.0, 0.0]])
    t = a.copy()
    d = two_groups(a, a, t, 0.0, [1, -1], [1, -1])
    assert abs(d["derivative"]) < 1e-10
    assert abs(d["variance"]) < 1e-10
    seq = two_groups(a, a, t, 4.0, [1, -1], [1, -1])
    assert seq["derivative"] > 0.5
    assert seq["direct_gap"] > 0


def test_depletion_moments_and_interference_for_fluxes():
    for row in stress():
        assert row["derivative"] >= row["required"]
        assert row["variance"] > 0
        assert row["direct_gap"] >= row["analytic_gap"] > 0
        assert row["moment_err"] < 1e-8
        assert row["transfer_err"] < 1e-8
        assert row["pair_err"] < 1e-8
        assert row["charge_err"] < 1e-8
        assert row["depletion"] > row["eta"]
