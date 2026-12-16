"""The replay must fail closed if a witness or published result is altered."""

import shutil
import pytest

from interface_energy.inventory import BASE
from interface_energy.verify import replay_rings, compare_csv, strict_inventory


def test_ring_proof_replay_and_corruption(tmp_path):
    for name in [
        "projection.csv",
        "faces.csv",
        "faces.json.gz",
        "ring8.csv",
        "ring8.json.gz",
        "spin.json",
        "defect.json.gz",
        "defect.csv",
    ]:
        shutil.copyfile(BASE / name, tmp_path / name)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    replay_rings(tmp_path)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    f = tmp_path / "ring8.csv"
    f.write_bytes(f.read_bytes().replace(b"spin,2,", b"spin,9,"))
    with pytest.raises(ValueError):
        replay_rings(tmp_path)
    f.write_bytes(before[f.name])
    (tmp_path / "defect.json.gz").unlink()
    with pytest.raises(FileNotFoundError):
        replay_rings(tmp_path)


def test_detects_nonfile_and_duplicate_certificate(tmp_path):
    (tmp_path / "x.json.gz").mkdir()
    with pytest.raises(ValueError):
        strict_inventory(tmp_path, {"x.json.gz"})
    (tmp_path / "x.json.gz").rmdir()
    (tmp_path / "x.json.gz").touch()
    strict_inventory(tmp_path, {"x.json.gz"})
    (tmp_path / "y.json.gz").touch()
    with pytest.raises(ValueError):
        strict_inventory(tmp_path, {"x.json.gz"})


def test_readable_csv_comparison_across_platforms(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_bytes(b"energy,sites\n-1/2,5\n")
    b.write_bytes(b"energy,sites\r\n-1/2,5\r\n")
    compare_csv(a, b)
    b.write_bytes(b"energy,sites\n-1/2,6\n")
    with pytest.raises(ValueError):
        compare_csv(a, b)
