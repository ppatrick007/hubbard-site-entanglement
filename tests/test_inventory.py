from fractions import Fraction as F

import pytest

from interface_energy.inventory import produce, replay, thresholds


def test_inventory_requires_all_spectra(tmp_path):
    src = tmp_path / "proof"
    produce(src, 5, 4)
    data = replay(src, 5, 4)
    rows = thresholds(data, 5)
    assert len(rows) == 10
    assert rows[0]["lower"] <= 0 and rows[0]["upper"] == 0
    assert rows[2]["lower"] == rows[3]["lower"]
    assert rows[7]["upper"] < rows[6]["lower"]
    for row in rows:
        assert isinstance(row["lower"], F)
        assert 0 <= row["upper"] - row["lower"] < F(1, 10**5)
    with pytest.raises(ValueError):
        replay(src, 5, 8)
    f = next(src.glob("*.json.gz"))
    f.rename(f.with_suffix(".miss"))
    with pytest.raises(FileNotFoundError):
        replay(src, 5, 4)
