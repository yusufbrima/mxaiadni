"""Accept an HTTPS curl stream over SSH. Validate and publish only complete archives."""

import fcntl
import os
import shutil
import sys
import tempfile
from pathlib import Path
from mxai.data.download_miriad import ROOT, unpack


def receive(stream, root):
    final = root / "MIRIAD.tgz"
    with (root / ".receive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists() or (root / "images").exists():
            raise FileExistsError("MIRIAD archive or image folder already exists")
        with tempfile.TemporaryDirectory(dir=root) as directory:
            archive = Path(directory) / "incoming.tgz"
            with archive.open("xb") as out:
                header = stream.read(2)
                if header != b"\x1f\x8b":
                    raise ValueError(
                        "No gzip archive received. Check HTTPS login and the archive URL."
                    )
                out.write(header)
                for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
                    if shutil.disk_usage(root).free < 20 * 1024**3 + len(chunk):
                        raise OSError("Insufficient disk space")
                    out.write(chunk)
            print("Checking archive and extracting on VM", flush=True)
            unpack(archive, root)
            archive.rename(final)
            print("Saved", final, final.stat().st_size, "bytes")


if __name__ == "__main__":
    os.umask(0o077)
    if not ROOT.parent.is_mount():
        raise SystemExit("Data disk is not mounted")
    receive(sys.stdin.buffer, ROOT)
