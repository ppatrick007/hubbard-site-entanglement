"""Install or package the certificate archives, validating their SHA-256 digests.

Run python -m interface_energy.archive from the project root, or use
--part square, --part flux or --part thermal for selected data. All other
inputs are small enough to ship in the code repository.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .inventory import BASE

VERSION = "v2.1.0"
URL = f"https://github.com/ppatrick007/hubbard-site-entanglement/releases/download/{VERSION}"
PARTS = {"square": ("clusters_U4", "extended"), "flux": ("flux",), "thermal": ("thermal",)}
REGISTRY = BASE / "archives.json"


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe(name):
    return re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*[.](json([.]gz)?|npz)", name) is not None


def pack(out):
    """Create deterministic flat archives in an explicitly supplied directory."""
    out.mkdir(parents=True, exist_ok=True)
    registry = {}
    for part, labels in PARTS.items():
        for label in labels:
            folder = BASE / label
            name = "hubbard-" + label + ".tar"
            path = out / name
            files = sorted(folder.iterdir())
            if not files or any(not safe(f.name) or not f.is_file() or f.is_symlink() for f in files):
                raise ValueError(f"unexpected content in {label}")
            with tarfile.open(path, "x", format=tarfile.USTAR_FORMAT) as tar:
                for f in files:
                    item = tarfile.TarInfo(f"data/{label}/{f.name}")
                    item.mode = 0o644
                    item.mtime = 0
                    item.size = f.stat().st_size
                    with f.open("rb") as src:
                        tar.addfile(item, src)
            registry[label] = dict(
                part=part, name=name, size=path.stat().st_size, files=len(files), sha256=digest(path)
            )
            print(label, len(files), path.stat().st_size, registry[label]["sha256"], flush=True)
    (out / "archives.json").write_text(json.dumps(registry, indent=2) + "\n")
    (out / "SHA256SUMS").write_text("".join(f"{v['sha256']}  {v['name']}\n" for v in registry.values()))


def checked_extract(path, expected, root, label):
    """Verify first. Only regular files directly in the declared data folder are allowed."""
    if digest(path) != expected:
        raise ValueError(f"bad SHA-256 for {path.name}")
    if not re.fullmatch("[A-Za-z0-9_]+", label):
        raise ValueError("unexpected directory")
    base = root / "data"
    if base.is_symlink():
        raise ValueError("refusing symlinked data directory")
    dest = base / label
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    base.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:") as src, TemporaryDirectory(dir=base) as name:
        stage = Path(name) / label
        stage.mkdir()
        seen = set()
        for item in src:
            leaf = Path(item.name).name
            if (
                not item.isfile()
                or not safe(leaf)
                or item.name != f"data/{label}/{leaf}"
                or leaf in seen
            ):
                raise ValueError("bad archive member")
            seen.add(leaf)
            with src.extractfile(item) as a, (stage / leaf).open("xb") as b:
                shutil.copyfileobj(a, b)
        if not seen:
            raise ValueError("empty archive")
        # Stage completely before exposing any member.
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)


def fetch(part, source=None):
    registry = json.loads(REGISTRY.read_text())
    if set(registry) != {name for labels in PARTS.values() for name in labels}:
        raise ValueError("unrecognized archive manifest")
    for group, labels in PARTS.items():
        if part not in (group, "all"):
            continue
        for label in labels:
            name = "hubbard-" + label + ".tar"
            info = registry[label]
            if info["name"] != name or info["part"] != group:
                raise ValueError("release identification mismatch")
            if (BASE / label).exists():
                print(
                    f"Already present, leaving {label} intact. Run the verifier to check its contents."
                )
                continue
            print(f"Reading {name}", flush=True)
            with TemporaryDirectory() as tmp:
                if source is None:
                    path = Path(tmp) / name
                    with urlopen(f"{URL}/{name}", timeout=120) as response, path.open("xb") as out:
                        shutil.copyfileobj(response, out, 1024 * 1024)
                else:
                    path = source / name
                if path.stat().st_size != info["size"]:
                    raise ValueError("unexpected archive size")
                checked_extract(path, info["sha256"], BASE.parent, label)
            print(f"Installed {label} with matching SHA-256.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", choices=["all", *PARTS], default="all")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--from-dir", type=Path, help="read already downloaded files")
    options.add_argument("--pack", type=Path, help="create all archives instead of fetching")
    args = p.parse_args()
    if args.pack:
        pack(args.pack)
    else:
        fetch(args.part, args.from_dir)
