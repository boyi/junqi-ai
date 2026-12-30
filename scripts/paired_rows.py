"""Independent of the actual reply or outcome. Simulate both alternatives first."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.paired_reply import compare
from junqi.training.storage import append, records
from scripts.intent_rows import contexts


def setup(root):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(root / "086.pt")


def example(job):
    key, v, old, m, target = job
    pairs = compare(actor.search, actor, v, old, m, target)
    return {
        "key": key,
        "old": old,
        "move": m,
        "target": target,
        "pairs": [asdict(p) for p in pairs],
    }


def run(root, folder, split, dest, workers, verify):
    path = dest / (split + "-pairs.jsonl")
    if verify:
        saved = records(path)
    else:
        path.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for n, x in enumerate(pool.map(example, contexts(folder, split)), 1):
            if verify:
                if next(saved) != json.loads(json.dumps(x)):
                    raise ValueError("changed trajectory")
            else:
                append(path, [x])
            if n % 25 == 0:
                print(split, n, flush=True)
    if verify and next(saved, None) is not None:
        raise ValueError("unused trajectories")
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
