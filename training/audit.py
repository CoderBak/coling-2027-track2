"""Check training sources, API provenance, and retained transformations offline."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

from .prompts import LANG, OPS, check, prompt, review

LOGS = Path(__file__).resolve().parents[1] / "logs"
TRANSCRIPTS_SHA256 = "62c98927dfe4dd320e8610fcd7768d1c5b424dfc5290374cbded728ed607ea44"


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def text_hash(text):
    return sha(text.encode("utf-8"))


def read_gzip(path):
    with gzip.open(path, "rb") as f:
        for line in f:
            yield json.loads(line)


def sources(training_file):
    rows = list(read_gzip(LOGS / "sources.jsonl.gz"))
    by_hash = {row["human_sha256"]: row for row in rows}
    require(len(rows) == len(by_hash) == 2800, "Unexpected source count")
    require(
        Counter(x["lang"] for x in rows) == {v: 700 for v in LANG.values()},
        "Language totals",
    )
    if training_file is not None:
        raw = training_file.read_bytes()
        require(
            sha(raw)
            == json.loads((LOGS / "augmentation.json").read_bytes())["train_sha256"],
            "Changed training file",
        )
        generated = defaultdict(list)
        for r in json.loads(raw):
            key = text_hash(r["HWT"])
            if key not in by_hash:
                continue
            require(by_hash[key]["lang"] == LANG[r["language"]], "Wrong language")
            generated[key].append(text_hash(r["LGT"]))
        require(
            all(
                generated[k] == r["generated_sha256"] and len(generated[k]) == 5
                for k, r in by_hash.items()
            ),
            "Pair mismatch",
        )
        print(
            "Verified 2,800 originals and 14,000 matching generations against the official training set."
        )
    return by_hash


def payloads(path):
    rows = read_gzip(LOGS / "calls.jsonl.gz")
    if path is None:
        for row in rows:
            yield row, None
        return
    require(
        sha(path.read_bytes()) == TRANSCRIPTS_SHA256, "Transcript ZIP digest mismatch"
    )
    with ZipFile(path) as archive, archive.open("training.jsonl") as stream:
        for i, (row, raw) in enumerate(zip(rows, stream, strict=True), 1):
            item = json.loads(raw)
            require(
                item["row"] == i
                and all(row[k] == item[k] for k in ("category", "stage", "status")),
                f"Ledger mismatch on row {i}",
            )
            yield row, item


def verify(training_file=None, calls=None):
    if calls and not training_file:
        raise ValueError("Specify the official 2_train.json for a full audit")
    known = sources(training_file)
    frozen = datetime.fromisoformat(
        json.loads((LOGS / "frozen.json").read_bytes())["time"]
    ).timestamp()
    summary = json.loads((LOGS / "augmentation.json").read_bytes())
    stages = Counter()
    status = Counter()
    seen = set()
    reviewed = {}
    writer = {}
    passed = set()
    retained = {}
    used = set()
    for entry, item in payloads(calls):
        ref = entry["id"]
        key = entry["source_sha256"]
        stage = entry["stage"]
        require(
            ref not in seen and key in known and entry["created"] < frozen,
            "Invalid ID, source or time",
        )
        seen.add(ref)
        used.add(key)
        stages[stage] += 1
        status[entry["status"]] += 1
        meta = entry["retained"]
        if meta:
            require(
                meta["stage"] == stage == known[key]["span_partition"]
                and meta["group"] == key[:20],
                "Partition mismatch",
            )
            require(
                entry["status"] == "ok" and entry["category"] == "synthesis",
                "Missing rewrite",
            )
            retained[ref] = meta
        if item is None:
            continue
        req = item["request"]
        resp = item["response"]
        require(
            set(req)
            <= {
                "messages",
                "model",
                "max_tokens",
                "output_config",
                "thinking",
                "reasoning",
            }
            and req["model"] == entry["model"],
            "Unexpected request fields",
        )
        require(
            len(req["messages"]) == 1 and req["messages"][0]["role"] == "user",
            "Expected one user message",
        )
        body = req["messages"][0]["content"]
        original = body.split("\n<source>\n")[1].split("\n</source>")[0]
        require(text_hash(original) == key, "Unknown request source")
        row = {"h": original, "lang": known[key]["lang"]}
        if stage == "support":
            candidate = body.split("\n<candidate>\n")[1].removesuffix("\n</candidate>")
            require(
                entry["category"] == "review" and review(row, candidate) == body,
                "Unexpected review input",
            )
            reviewed[ref] = (key, text_hash(candidate))
        else:
            require(entry["category"] == "synthesis", "Unexpected type")
            if meta:
                require(
                    meta["writer"] == item["slug"]
                    and prompt(row, meta["op"], meta["variation"]) == body,
                    "Unexpected retained prompt",
                )
            else:
                require(
                    any(
                        prompt(row, op, i) == body
                        for op, variants in OPS.items()
                        for i in range(len(variants))
                    ),
                    "Unexpected instruction",
                )
        if entry["status"] != "ok":
            require(resp is None, "Unexpected response on failed call")
            continue
        require(
            resp["model"] == entry["served_model"]
            and resp["provider"] == entry["provider"],
            "Response mismatch",
        )
        if stage == "support":
            if resp["text"].strip().upper().rstrip(".") == "PASS" and resp[
                "finish"
            ] in ("stop", "end_turn"):
                passed.add(ref)
        else:
            writer[ref] = (key, text_hash(resp["text"].strip()))
            if meta:
                require(check(row, resp) == "ok", "Failed mechanical screening")
    require(len(seen) == 41189 and used == set(known), "Incomplete call ledger")
    require(
        stages == summary["requests_by_stage"] and status == summary["status"],
        "Call totals",
    )
    require(
        Counter(r["stage"] for r in retained.values())
        == {"span_fit": 12565, "span_valid": 735},
        "Retained totals",
    )
    require(all(r["review"] in seen for r in retained.values()), "Missing review ID")
    if calls:
        require(
            set(reviewed.values()) <= set(writer.values()), "Unlinked review candidate"
        )
        for ref, meta in retained.items():
            other = meta["review"]
            require(
                other in passed and writer[ref] == reviewed[other],
                "Review does not match retained item",
            )
        print(
            "Verified all request templates and responses recorded for successful calls."
        )
        print(
            "Linked 19,015 review inputs to writer outputs and 13,300 retained transformations to passing reviews."
        )
    print(
        "Verified",
        len(seen),
        "call records across",
        len(used),
        "training sources.",
        dict(status),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, help="Original 2_train.json")
    cli.add_argument(
        "--calls",
        type=Path,
        help="Training API archive (training-api.zip)",
    )
    args = cli.parse_args()
    verify(args.train, args.calls)
