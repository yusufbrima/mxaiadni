"""Direct MIRIAD acquisition from UCL. Interactive login, no stored password."""

import gzip
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(os.environ.get("MIRIAD_ROOT", "/mnt/adni/MIRIAD")).expanduser()
URL = "https://miriad.drc.ion.ucl.ac.uk/atrophychallenge/data/projects/MIRIAD/resources/1682/files/MIRIAD.tgz"


def unpack(archive, root):
    target = root / "images"
    if target.exists():
        raise FileExistsError("Extraction directory exists; leaving it intact.")
    with gzip.open(archive) as f:
        while f.read(1024**2):
            pass
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        if not any(m.isfile() and m.size for m in members):
            raise ValueError("Empty archive")
        for m in members:
            if (
                not (m.isdir() or m.isfile())
                or Path(m.name).is_absolute()
                or ".." in Path(m.name).parts
            ):
                raise ValueError("Unexpected archive entry")
        if sum(m.size for m in members) + 20 * 1024**3 > shutil.disk_usage(root).free:
            raise ValueError("Insufficient free space for extraction")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "images"
            stage.mkdir()
            tar.extractall(stage, filter="data")
            stage.rename(target)
    print("Verified archive and extracted", len(members), "entries into", target)


def main():
    os.umask(0o077)
    if not ROOT.parent.is_mount():
        raise RuntimeError("Data disk is not mounted")
    final = ROOT / "MIRIAD.tgz"
    part = ROOT / "MIRIAD.tgz.part"
    if not final.exists():
        user = input("UCL MIRIAD XNAT username: ").strip()
        if not user or ":" in user:
            raise ValueError("Enter only your username")
        subprocess.run(
            [
                "curl",
                "-q",
                "-fL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--connect-timeout",
                "20",
                "-C",
                "-",
                "-u",
                user,
                "-o",
                str(part),
                URL,
            ],
            check=True,
        )
        with part.open("rb") as f:
            if f.read(2) != b"\x1f\x8b":
                part.rename(ROOT / "unexpected-response." + os.urandom(6).hex())
                raise ValueError("Expected gzip data. Check the account and UCL endpoint.")
        unpack(part, ROOT)
        part.rename(final)
    else:
        unpack(final, ROOT)


if __name__ == "__main__":
    main()
