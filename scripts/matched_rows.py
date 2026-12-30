"""Build public paired predictions and separate training-only correction targets."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.matched import armies, fast
from junqi.training.storage import append, records
from scripts.intent_rows import contexts

PUBLIC_SEEDS = (86013, 86017)
LABEL_SEEDS = (86023, 86027, 86029, 86033)


def jobs(folder, split):
    games = {}
    for key, v, old, m, j in contexts(folder, split):
        name, i, f, t = key
        if name not in games:
            games[name] = list(records(folder / (name + ".jsonl")))
        r = games[name][i]["pair"][f]
        b = r["initial"]
        if r["events"][t][0]:
            b = [-r for r in reversed(b)]
        yield (key, v, old, m, j), b


def setup(root):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(root / "084.pt")


def simulate(agent, v, old, m, seed):
    # The recorded army is not even an argument of this function.
    boards = armies(agent.search, v, seed=seed)
    return {"seed": seed, "boards": boards, "pairs": fast(agent, v, old, m, boards)}


def one(job):
    (key, v, old, m, j), board = job
    inputs = [simulate(actor, v, old, m, seed) for seed in PUBLIC_SEEDS]
    labels = [simulate(actor, v, old, m, seed) for seed in LABEL_SEEDS]
    (observed,) = fast(actor, v, old, m, [board])
    return (
        {"key": key, "old": old, "stage": m, "target": j, "inputs": inputs},
        {"key": key, "simulated": labels, "observed": observed},
    )


def run(root, folder, split, dest, workers, verify):
    files = [dest / f"{split}-{s}.jsonl" for s in ("public", "labels")]
    if verify:
        saved = zip(*(records(path) for path in files), strict=True)
    else:
        for path in files:
            path.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for n, pair in enumerate(pool.map(one, jobs(folder, split)), 1):
            if verify:
                if list(next(saved)) != json.loads(json.dumps(pair)):
                    raise ValueError("different resampling result")
            else:
                for path, r in zip(files, pair, strict=True):
                    append(path, [r])
            if n % 25 == 0:
                print(split, n, flush=True)
    if verify and next(saved, None) is not None:
        raise ValueError("unexpected trailing rows")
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
