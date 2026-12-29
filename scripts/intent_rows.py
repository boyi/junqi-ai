"""Pre-action predictions for 084's paired data. Do not load any continuation labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.envs.game import rotate
from junqi.models.policy import load_actor
from junqi.search.access import offers
from junqi.search.intent import forecast
from junqi.training.branches import decision
from junqi.training.storage import append, records


def contexts(folder, split):
    games = {}
    for x in records(folder / (split + "-x.jsonl")):
        if x["blocked"]:
            continue
        source, index, f, t = x["key"]
        if source not in games:
            games[source] = list(records(folder / (source + ".jsonl")))
        r = games[source][index]["pair"][f]
        p = x["side"]
        if r["events"][t][0] != p:
            raise ValueError("wrong player")
        v = decision(r, t)
        old = rotate(r["events"][t][1:3], p)
        yield x["key"], v, old, tuple(x["move"]), x["target"]


def setup(root):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(root / "084.pt")


def generate(job):
    key, v, old, m, j = job
    try:
        pred = forecast(actor.search, actor, v, offers(v, old), old, m, j)
    except Exception as exc:
        raise ValueError(f"cannot project {key}") from exc
    return dict(key=key, old=old, move=m, target=j, **asdict(pred))


def run(root, folder, split, output, workers):
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for i, x in enumerate(pool.map(generate, contexts(folder, split)), 1):
            append(output, [x])
            if i % 50 == 0:
                print(i, flush=True)
    print("total", i)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=("fit", "valid"))
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
