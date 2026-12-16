"""The release archive must reject unsafe members before extracting any file."""

from io import BytesIO
import hashlib
import tarfile
import pytest

from interface_energy.archive import checked_extract


def package(tmp_path, names):
    path = tmp_path / "input.tar"
    with tarfile.open(path, "w") as z:
        for name in names:
            member = tarfile.TarInfo(name)
            member.size = 3
            z.addfile(member, BytesIO(b"abc"))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "bad", ["../old", "data/test/a/../bad", "/etc/passwd", "data/wrong/a", "data/test/.abc"]
)
def test_extract_only_regular_expected_paths(tmp_path, bad):
    path, digest = package(tmp_path, ["data/test/ok.npz", bad])
    target = tmp_path / "checkout"
    target.mkdir()
    with pytest.raises(ValueError):
        checked_extract(path, digest, target, "test")
    assert not (target / "data/test").exists()


def test_digest_and_no_overwrite(tmp_path):
    path, digest = package(tmp_path, ["data/test/ok.npz"])
    with pytest.raises(ValueError):
        checked_extract(path, "0" * 64, tmp_path, "test")
    assert not (tmp_path / "data/test").exists()
    checked_extract(path, digest, tmp_path, "test")
    z = tmp_path / "data/test/ok.npz"
    assert z.read_bytes() == b"abc"
    z.write_bytes(b"other")
    with pytest.raises(FileExistsError):
        checked_extract(path, digest, tmp_path, "test")
    assert z.read_bytes() == b"other"
