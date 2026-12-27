"""Local IDA Advanced download list -> private VM archive. Python 3.9+."""

from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener, Request
from urllib.error import HTTPError, URLError
import argparse, hashlib, os, shutil, subprocess, sys, time, zipfile


def validate(url):
    u = urlsplit(url)
    if (
        u.scheme != "https"
        or not u.hostname
        or not u.hostname.endswith(".loni.usc.edu")
        or u.username is not None
        or u.password is not None
        or u.port not in (None, 443)
        or any(c.isspace() for c in url)
    ):
        raise ValueError(
            "Expected an HTTPS LONI URL per line. Check the IDA Advanced export locally."
        )
    return url


class Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, validate(newurl))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024**2), b""):
            h.update(data)
    return h.hexdigest()


def download(url, path, opener=None, reserve_gib=2):
    validate(url)
    if path.exists() and zipfile.is_zipfile(path):
        return
    opener = opener or build_opener(Redirect())
    part = path.with_suffix(".part")
    for attempt in range(4):
        try:
            with opener.open(Request(url), timeout=120) as response:
                if (
                    response.status != 200
                    or "html" in response.headers.get("Content-Type", "").lower()
                ):
                    raise ValueError(
                        "IDA returned a login or error page. Renew the Advanced export."
                    )
                length = int(response.headers.get("Content-Length") or 0)
                with part.open("wb") as f:
                    for data in iter(lambda: response.read(1024**2), b""):
                        if shutil.disk_usage(path.parent).free < reserve_gib * 1024**3 + len(data):
                            raise ValueError(
                                f"Less than {reserve_gib} GiB of local space would remain."
                            )
                        f.write(data)
                if length and part.stat().st_size != length:
                    raise OSError("Incomplete file")
            if not zipfile.is_zipfile(part):
                raise ValueError("Response was not a ZIP. Check IDA session and export.")
            with zipfile.ZipFile(part) as archive:
                if archive.testzip():
                    raise OSError("Corrupt archive")
            part.replace(path)
            return
        except HTTPError as e:
            if e.code not in (408, 429, 500, 502, 503, 504):
                raise ValueError(f"IDA HTTP {e.code}. Check the session and export.") from None
        except (OSError, URLError, zipfile.BadZipFile):
            pass
        if attempt < 3:
            time.sleep(5 * 2**attempt)
    raise ValueError("Download failed after retries. Re-run with a valid export.")


def remote(args, action, digest, size, source=None):
    cmd = f"python3 ~/Data/ADNI_expansion/tools/receive_adni.py {action} {digest} {size}"
    if args.ssh:
        command = ["ssh", "-T", args.ssh, cmd]
    else:
        cli = shutil.which("gcloud")
        if not cli:
            raise ValueError(
                "Install Google Cloud CLI or supply --ssh with your existing SSH alias."
            )
        target = os.environ.get("ADNI_GCE_TARGET")
        if not target:
            raise ValueError("Set ADNI_GCE_TARGET to user@instance or supply --ssh.")
        command = [cli, "compute", "ssh", target, "--ssh-flag=-T", "--command=" + cmd]
        if args.iap:
            command.append("--tunnel-through-iap")
    result = subprocess.run(
        command, stdin=source or subprocess.DEVNULL, stdout=subprocess.PIPE, check=True
    )
    return result.stdout.decode().strip().splitlines()[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", type=Path, help="Local IDA Advanced list, one HTTPS URL per line"
    )
    parser.add_argument("--ssh", help="SSH alias for the destination VM")
    parser.add_argument("--iap", action="store_true", help="Use Google Cloud IAP tunneling")
    parser.add_argument("--cache", type=Path, default=Path.home() / "ADNI_private_batches")
    parser.add_argument(
        "--discard-sent",
        action="store_true",
        help="Remove local cached ZIPs only after VM verification",
    )
    args = parser.parse_args()
    os.umask(0o077)
    urls = list(
        dict.fromkeys(
            validate(s.strip())
            for s in args.manifest.read_text(encoding="utf-8-sig").splitlines()
            if s.strip() and not s.strip().startswith("#")
        )
    )
    if not urls:
        raise ValueError("Empty URL list")
    args.cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    if remote(args, "check", "0" * 64, 1) != "READY":
        raise ValueError("VM receiver not ready")
    for i, url in enumerate(urls, 1):
        print(f"Batch {i}/{len(urls)}", flush=True)
        path = args.cache / (hashlib.sha256(url.encode()).hexdigest() + ".zip")
        receipt = path.with_suffix(".receipt")
        if receipt.exists():
            digest, size = receipt.read_text().split()
            if (
                len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or not size.isdecimal()
            ):
                raise ValueError("Invalid local receipt")
            if remote(args, "check", digest, int(size)) == "ALREADY_VERIFIED":
                print("Already verified on VM", flush=True)
                continue
        download(url, path)
        digest, size = sha(path), path.stat().st_size
        status = remote(args, "check", digest, size)
        if status == "READY":
            with path.open("rb") as f:
                status = remote(args, "send", digest, size, f)
        if status not in ("VERIFIED", "ALREADY_VERIFIED"):
            raise ValueError("Missing VM confirmation. Local ZIP retained.")
        receipt.write_text(f"{digest} {size}")
        print("Verified on VM", flush=True)
        if args.discard_sent:
            path.unlink()


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(str(exc))
    except Exception as exc:
        sys.exit(
            f"Stopped ({type(exc).__name__}). Check the VM connection and IDA export, then re-run."
        )
