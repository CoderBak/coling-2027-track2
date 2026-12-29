"""Offline, single-passage CPU inference for Shared Task 2."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def read_input(path):
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected an array of records")
    seen = set()
    for r in rows:
        if (
            not isinstance(r, dict)
            or type(r.get("text")) is not str
            or not r["text"].strip()
        ):
            raise ValueError("Missing or empty text")
        if type(r.get("id")) is not str or not r["id"] or r["id"] in seen:
            raise ValueError("Missing, duplicate or invalid ID")
        seen.add(r["id"])
    return rows


def classify(rows, predict):
    for r in rows:
        label = predict(r["text"])
        if type(label) is not int or label not in (0, 1):
            raise ValueError("The classifier must return an integer 0 or 1")
        yield {"id": r["id"], "label": label}


def save(results, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "results"
        with part.open("w", encoding="utf-8") as f:
            f.write("[")
            for n, row in enumerate(results, 1):
                if n > 1:
                    f.write(",")
                json.dump(row, f, ensure_ascii=False, separators=(",", ":"))
                if n % 100 == 0:
                    print("Completed", n, file=sys.stderr, flush=True)
            f.write("]\n")
        os.link(part, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "base")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--input",
        type=Path,
        help="Official JSON file. Omit to classify one raw passage from stdin.",
    )
    parser.add_argument("--output", type=Path, default=Path("run/prediction.json"))
    parser.add_argument(
        "--verify", action="store_true", help="Hash all weights and exit"
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Set a positive number of threads")
    if args.input and not args.verify:
        if args.output.exists():
            parser.error("Output already exists. Select a new file.")
        rows = read_input(args.input)
    import detector as d

    if args.verify:
        d.verify_base(args.base, full=True)
        for stage in d.MANIFEST["adapters"]:
            d.checkpoint(args.weights, stage)
        print("Verified base model and all four adapter files")
        return
    predict = d.load_detector(args.base, args.weights)
    d.torch.set_num_threads(args.threads)
    if args.input:
        save(classify(rows, predict), args.output)
        print("Saved", len(rows), "decisions to", args.output, file=sys.stderr)
    else:
        print(predict(sys.stdin.read()))


if __name__ == "__main__":
    main()
