"""Fetch the original MedicalNet releases. Verify against the pinned HF LFS hashes."""

import hashlib
from pathlib import Path
import subprocess

CACHE = Path.home() / ".cache" / "adni-medicalnet"
RELEASES = {
    18: (
        "758fe285bc8ab565eb4f9f965810f1d1a3f79491",
        "38b3a17444c5c18a795355a868e6a2d9ce9318054067f5373d337f55c0f61da3",
    ),
    10: (
        "deeeaa1e2a342b63e28b61e9d993b63e79c4b437",
        "2824951eaef30e115929b89bec72342380b08d14792bda1449974ac849e497c0",
    ),
}


def checkpoint(depth, download=False):
    revision, digest = RELEASES[depth]
    target = CACHE / f"resnet_{depth}.pth"
    source = target
    if not target.exists() and download:
        CACHE.mkdir(parents=True, exist_ok=True)
        source = target.with_suffix(".part")
        url = f"https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet{depth}/resolve/{revision}/{target.name}"
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(source)], check=True)
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Bad MedicalNet checksum for {source}")
    if source != target:
        source.replace(target)
    return target


if __name__ == "__main__":
    for depth in RELEASES:
        print(checkpoint(depth, True))
