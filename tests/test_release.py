"""Checks independent of the base model and official evaluation passages."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from predict import ROOT, classify, read_input, save
from verify import packed, validate, verify_logs


class TestRelease(unittest.TestCase):
    def test_download_names_and_hashes(self):
        import download
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            with (
                patch("sys.argv", ["download.py", "--adapters-only", "--weights", tmp]),
                patch.object(download, "fetch") as mock,
            ):
                download.main()
            expected = {
                f"{k}.safetensors": v for k, v in download.SPEC["adapters"].items()
            }
            self.assertEqual(
                set(expected),
                {
                    "segment.safetensors",
                    "repeat2.safetensors",
                    "crops.safetensors",
                    "Q.safetensors",
                },
            )
            self.assertEqual(
                [c.args for c in mock.call_args_list],
                [(k, v, target) for k, v in expected.items()],
            )

    def test_inference_interface(self):
        rows = [
            {"id": "a", "text": "alpha", "language": "ignored"},
            {"id": "b", "text": "beta"},
        ]
        received = []

        def predict(text):
            received.append(text)
            return int(text == "beta")

        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "x"
            source.write_text(json.dumps(rows))
            dest = Path(d) / "result"
            save(classify(read_input(source), predict), dest)
            self.assertEqual(received, ["alpha", "beta"])
            self.assertEqual(
                dest.read_bytes(), b'[{"id":"a","label":0},{"id":"b","label":1}]\n'
            )
            with self.assertRaises(FileExistsError):
                save([], dest)
            with ZipFile(io.BytesIO(packed(dest.read_bytes()))) as z:
                self.assertEqual(z.namelist(), ["prediction.json"])
                self.assertEqual(z.read("prediction.json"), dest.read_bytes())

    def test_schema(self):
        for invalid in (False, True, 2, None, 1.0, "1"):
            with self.assertRaises(ValueError):
                validate([{"id": "a", "label": invalid}])
        row = {"id": "one", "label": 1}
        with self.assertRaises(ValueError):
            validate([row, row])
        with self.assertRaises(ValueError):
            validate([row], ["two"])
        with self.assertRaises(ValueError):
            validate([{**row, "language": "extra"}])

    def test_receipts(self):
        verify_logs()
        inf = json.loads((ROOT / "logs/inference.json").read_bytes())
        data = (ROOT / "prediction.json").read_bytes()
        self.assertEqual(len(validate(json.loads(data))), 7031)
        self.assertEqual(hashlib.sha256(data).hexdigest(), inf["payload_sha256"])


if __name__ == "__main__":
    unittest.main()
