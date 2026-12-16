import numpy as np
from fractions import Fraction as F
from scipy.special import logsumexp
import pytest
from interface_energy.thermal import local_bound, thermal_test, blocks


@pytest.mark.parametrize("flux", [0, 1])
def test_plaquette_log_partition_bounds(flux):
    energies = np.concatenate(
        [np.linalg.eigvalsh(np.array(a.tolist(), dtype=float)) for a in blocks(flux)]
    )
    assert len(energies) == 4**4
    numeric = logsumexp(-energies / 2) / 4
    assert numeric < float(local_bound(flux)) < numeric + 0.001
    assert energies.max() <= 24 and energies.min() >= -16


def test_temperature_criterion_is_strict():
    q = F("-0.73829620")
    floor = F("-0.6798420")
    assert thermal_test(q, floor, 0, F("0.055")) > 0
    with pytest.raises(ValueError):
        thermal_test(q, floor, 0, F("0.056"))


def test_rational_cutoff_is_safe_and_maximal_on_declared_grid():
    from interface_energy.thermal import cutoff

    q = F("-0.73829620")
    floor = F("-0.6798420")
    chosen = cutoff(q, floor, 0)
    assert chosen == F("0.055")
    assert thermal_test(q, floor, 0, chosen) > 0
    with pytest.raises(ValueError):
        thermal_test(q, floor, 0, chosen + F(1, 1000))


def test_rebuild_thermal_table_separately_from_optimizer(tmp_path):
    from interface_energy.thermal import certificate, run
    from interface_energy.inventory import write_csv
    import interface_energy.thermal as th
    from unittest.mock import patch

    q = F("-.77152945")
    row = certificate(18, 512, 0, F("-.6798420"), q)
    assert F(row["star_theta"]) == F("0.106")
    assert F(row["star_margin"]) > 0 and F(row["star_margin_out"]) <= F(row["star_margin"])
    assert F(row["theta"]) == F("0.086")
    write_csv(
        tmp_path / "thresholds.csv",
        [dict(k=12, flux=0, lower="-0.678"), dict(k=12, flux=1, lower="-0.825")],
    )
    with patch.object(th, "evaluate", return_value=row):
        run(tmp_path, tmp_path, workers=1)
        assert (tmp_path / "thermal.csv").is_file()
    write_csv(
        tmp_path / "thresholds.csv",
        [dict(k=12, flux=0, lower="-0.70"), dict(k=12, flux=1, lower="-0.85")],
    )
    with pytest.raises(ValueError):
        run(tmp_path, tmp_path, workers=1)
