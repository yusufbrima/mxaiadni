"""Anonymous HTTPS sync of SALD anatomical scans, matching sidecars and TSVs."""

import concurrent.futures, hashlib, time, os, shutil, csv, fnmatch, collections
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote
import requests

BASE = "https://fcp-indi.s3.amazonaws.com/"
PREFIX = "data/Projects/INDI/SALD/RawData_BIDS/"
ROOT = Path("/mnt/adni/SALD")
PATTERNS = ["*T1w.nii*", "*T1w.json", "*.tsv", "dataset_description.json"]


def inventory():
    params = {"list-type": "2", "prefix": PREFIX}
    while True:
        r = requests.get(BASE, params=params, timeout=45)
        r.raise_for_status()
        tree = ET.fromstring(r.content)
        for obj in tree.findall("{*}Contents"):
            key = obj.findtext("{*}Key")
            name = key.removeprefix(PREFIX)
            assert (
                key.startswith(PREFIX)
                and not Path(name).is_absolute()
                and ".." not in Path(name).parts
            )
            yield name, int(obj.findtext("{*}Size")), obj.findtext("{*}ETag").strip('"')
        if tree.findtext("{*}IsTruncated") == "false":
            return
        params["continuation-token"] = tree.findtext("{*}NextContinuationToken")


def sync(row):
    name, size, etag = row
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)

    def verify(f):
        if f.stat().st_size != size:
            return False
        with f.open("rb") as data:
            if "-" not in etag:
                return hashlib.file_digest(data, "md5").hexdigest() == etag
            parts = [hashlib.md5(b).digest() for b in iter(lambda: data.read(8 * 1024**2), b"")]
            return hashlib.md5(b"".join(parts)).hexdigest() + "-" + str(len(parts)) == etag

    if path.exists():
        if verify(path):
            return
        raise ValueError(f"Existing file mismatch: {name}")
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        try:
            with requests.get(BASE + quote(PREFIX + name), stream=True, timeout=(12, 100)) as r:
                r.raise_for_status()
                with part.open("wb") as f:
                    for block in r.raw.stream(1024**2, decode_content=False):
                        f.write(block)
            if not verify(part):
                raise ValueError(f"Bad size or checksum: {name}")
            part.replace(path)
            return
        except (requests.RequestException, ValueError, OSError) as exc:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    os.umask(0o077)
    assert ROOT.parent.is_mount()
    ROOT.mkdir(exist_ok=True)
    everything = list(inventory())
    print("All extensions", collections.Counter(Path(n).suffix for n, _, _ in everything))
    rows = [r for r in everything if any(fnmatch.fnmatchcase(r[0], p) for p in PATTERNS)]
    print(
        "Matched files",
        len(rows),
        "bytes",
        sum(r[1] for r in rows),
        "multipart",
        sum("-" in r[2] for r in rows),
    )
    print([r[0] for r in rows[:4]])
    assert rows and sum(r[1] for r in rows) + 20 * 1024**3 < shutil.disk_usage(ROOT).free
    with (ROOT / "inventory.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["path", "bytes", "etag"])
        w.writerows(rows)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for n, _ in enumerate(pool.map(sync, rows), 1):
            if n % 50 == 0:
                print(n, flush=True)
    print("Verified", n)
