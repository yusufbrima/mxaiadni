import hashlib
import io
import tempfile
import zipfile
from pathlib import Path
from unittest import TestCase, mock

import mxai.data.adni_sync as client
from mxai.data.receive_adni import receive


class TestSync(TestCase):
    def test_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mf = root / "urls.txt"
            mf.write_text("https://ida.loni.usc.edu/example.zip?token=synthetic")
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as archive:
                archive.writestr("dummy.nii", b"test")
            data = buf.getvalue()
            response = io.BytesIO(data)
            response.headers = {"Content-Length": str(len(data))}
            response.status = 200

            def remote(args, action, digest, size, source=None):
                return receive(root / "vm", digest, size, source)

            with (
                mock.patch(
                    "sys.argv", ["sync", str(mf), "--cache", str(root / "local"), "--discard-sent"]
                ),
                mock.patch.object(client, "remote", remote),
                mock.patch.object(client, "build_opener") as opener,
            ):
                opener.return_value.open.return_value = response
                client.main()
                client.main()
                self.assertEqual(opener.return_value.open.call_count, 1)
            self.assertEqual(next((root / "vm/archives").glob("*.zip")).read_bytes(), data)
            for bad in (data[:-1], b"z" * len(data)):
                with self.assertRaises(ValueError):
                    receive(
                        root / "bad", hashlib.sha256(data).hexdigest(), len(data), io.BytesIO(bad)
                    )
            self.assertFalse(list((root / "bad/archives").glob("*")))

    def test_hosts(self):
        for url in [
            "http://ida.loni.usc.edu/",
            "https://ida.loni.usc.edu.evil.org",
            "https://example.com",
        ]:
            with self.assertRaises(ValueError):
                client.validate(url)
