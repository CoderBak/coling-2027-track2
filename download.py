"""Fetch the pinned model files for offline inference with predict.py."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "model.json").read_bytes())
RELEASE = "https://github.com/CoderBak/coling-2027-track2/releases/download/v1.0"


def fetch(name, digest, target):
    def check(path):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch in {name}")

    out = target / name
    if out.exists():
        check(out)
        return
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as tmp:
        part = Path(tmp) / name
        print("Downloading", name, flush=True)
        with (
            urlopen(f"{RELEASE}/{name}", timeout=180) as source,
            part.open("xb") as dest,
        ):
            copyfileobj(source, dest, length=1024 * 1024)
        check(part)
        part.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--base", type=Path, default=ROOT / "base")
    parser.add_argument("--adapters-only", action="store_true")
    args = parser.parse_args()
    for name, sha in SPEC["adapters"].items():
        fetch(name + ".safetensors", sha, args.weights)
    if not args.adapters_only:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=SPEC["source"],
            revision=SPEC["revision"],
            allow_patterns=list(SPEC["files"]),
            local_dir=args.base,
        )


if __name__ == "__main__":
    main()
