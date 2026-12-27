"""Private VM receiver. Accept only a verified ZIP, never extract it here."""

from pathlib import Path
import hashlib, os, re, shutil, sys, tempfile, zipfile, fcntl

ROOT = Path.home() / "Data/ADNI_expansion"
RESERVE = 20 * 1024**3


def receive(root, digest, size, stream):
    if not re.fullmatch("[a-f0-9]{64}", digest) or size <= 0:
        raise ValueError("Invalid transfer metadata")
    os.umask(0o077)
    root.mkdir(mode=0o700, exist_ok=True, parents=True)
    folder = root / "archives"
    folder.mkdir(mode=0o700, exist_ok=True)
    target = folder / (digest + ".zip")
    with (root / ".transfer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            if target.stat().st_size != size:
                raise ValueError("Unexpected existing file")
            return "ALREADY_VERIFIED"
        if shutil.disk_usage(folder).free - size < RESERVE:
            raise ValueError("Transfer would leave less than 20 GiB free")
        if stream is None:
            return "READY"
        h = hashlib.sha256()
        with tempfile.TemporaryDirectory(dir=folder) as stage:
            path = Path(stage) / "batch.part"
            with path.open("xb") as f:
                left = size
                while left:
                    data = stream.read(min(left, 1024**2))
                    if not data:
                        raise ValueError("Incomplete transfer")
                    f.write(data)
                    h.update(data)
                    left -= len(data)
                f.flush()
                os.fsync(f.fileno())
            if h.hexdigest() != digest:
                raise ValueError("SHA-256 mismatch")
            with zipfile.ZipFile(path) as archive:
                if sum(z.file_size for z in archive.infolist()) > 200 * 1024**3:
                    raise ValueError("Split this archive into smaller batches")
                if (
                    not any(not z.is_dir() and z.file_size for z in archive.infolist())
                    or archive.testzip()
                ):
                    raise ValueError("ZIP integrity check failed")
            path.replace(target)
    return "VERIFIED"


if __name__ == "__main__":
    action, digest, size = sys.argv[1:]
    if action not in ("check", "send"):
        raise SystemExit("Unknown action")
    print(receive(ROOT, digest, int(size), sys.stdin.buffer if action == "send" else None))
