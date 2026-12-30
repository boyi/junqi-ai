"""Compute decisions from masked historical prefixes before loading any targets."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.access import offers
from junqi.search.camp_reply import project
from junqi.search.intent import Forecast
from junqi.training.storage import append, records
from scripts.intent_rows import contexts


def start(path):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(path)


def row(job):
    (key, v, old, stage, j), z = job
    if (
        key != z["key"]
        or stage != tuple(z["move"])
        or j != z["target"]
        or old != tuple(z["old"])
    ):
        raise ValueError("misaligned pre-action data")
    forecast = Forecast(
        tuple(z["features"]),
        tuple((tuple(e), w, tuple(m)) for e, w, m in z["branches"]),
    )
    tree = project(actor.search, v, old, stage, j, forecast, offers(v, old))
    return dict(key=key, **asdict(tree))


def run(root, folder, split, dest, workers, verify):
    path = dest / (split + "-camp.jsonl")
    if verify:
        saved = records(path)
    else:
        path.touch(exist_ok=False)
    jobs = zip(
        contexts(folder, split),
        records(folder / (split + "-intent.jsonl")),
        strict=True,
    )
    with ProcessPoolExecutor(
        workers, initializer=start, initargs=(root / "086.pt",)
    ) as pool:
        for n, item in enumerate(pool.map(row, jobs), 1):
            if verify:
                if next(saved) != json.loads(json.dumps(item)):
                    raise ValueError("different response projection")
            else:
                append(path, [item])
            if n % 100 == 0:
                print(split, n, flush=True)
    if verify and next(saved, None) is not None:
        raise ValueError("extra projection rows")
    print("done", split, n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=("fit", "valid"))
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
