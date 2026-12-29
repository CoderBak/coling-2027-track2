"""Linux CPU launcher for independent single-passage predictions.

Start in a fresh interpreter. One model is loaded with a single CPU thread before
forking. Workers inherit read-only weights and each score one string at a time.
"""

import argparse
import multiprocessing as mp
import os
from pathlib import Path

from predict import ROOT, read_input, save


def init_worker(cores, threads):
    import torch

    os.sched_setaffinity(0, cores.get())
    torch.set_num_threads(threads)


def one(text):
    return model(text)


def run(rows, workers, threads):
    ctx = mp.get_context("fork")
    available = sorted(os.sched_getaffinity(0))
    if workers < 1 or threads < 1 or workers * threads > len(available):
        raise ValueError("Each worker needs a separate set of CPU cores")
    assignments = ctx.SimpleQueue()
    for i in range(workers):
        assignments.put(available[i * threads : (i + 1) * threads])
    with ctx.Pool(
        workers, initializer=init_worker, initargs=(assignments, threads)
    ) as pool:
        labels = pool.imap(one, (row["text"] for row in rows), chunksize=1)
        for row, label in zip(rows, labels, strict=True):
            if type(label) is not int or label not in (0, 1):
                raise ValueError("Invalid model decision")
            yield dict(id=row["id"], label=label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "base")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("run/prediction.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Select a new path.")
    rows = read_input(args.input)
    from detector import load_detector

    model = load_detector(args.base, args.weights)
    print("Model loaded. Starting workers.", flush=True)
    save(run(rows, args.workers, args.threads), args.output)
    print("Saved", len(rows), "predictions", flush=True)
