"""Continue 088's hypothetical routes with masked search. No match record is a search input."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.camp_reply import event_key
from junqi.search.matched import armies
from junqi.search.paired_reply import COUNT, DEPTH, SAMPLE_SEED, check
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts.check_draws import choose
from scripts.matched_audit import examples
from scripts.search_labels import replay_line


def setup(root):
    global tree, search
    torch.set_num_threads(1)
    tree = load_actor(root / "061.pt")
    search = load_actor(root / "088.pt").search


def continue_route(b, v, m, cache):
    sim = Simulation(b, v.history)
    if sim.decision() != v:
        raise ValueError("inconsistent starting position")
    sim.move(m)
    while not sim.game.is_terminal():
        u = sim.decision()
        check(u)
        if u not in cache:
            cache[u] = choose(tree, u)
        sim.move(cache[u])
    return {"score": (1 + sim.game.get_rewards()[0]) / 2, "events": sim.prefix}


def extend(job):
    (key, v, old, m), saved = job
    check(v)
    cache = {}
    pairs = []
    for k, b in enumerate(armies(search, v, seed=SAMPLE_SEED, count=COUNT)):
        lines = []
        for n, action in enumerate((old, m)):
            line = (
                continue_route(b, v, action, cache)
                if saved is None
                else saved["pairs"][k]["lines"][n]
            )
            replay_line(b, v, action, line)
            lines.append(line)
        pairs.append({"b": b, "lines": lines})
    result = {"key": ["hold85", *key], "pairs": pairs}
    if saved is not None and saved != result:
        raise ValueError("inconsistent history")
    return result


def validate(row, forecast):
    if row["key"] != forecast["key"] or len(row["pairs"]) != COUNT:
        raise ValueError("mismatched position")
    for draw, pair in zip(row["pairs"], forecast["review"]["pairs"], strict=True):
        for arm, line in zip(("left", "right"), draw["lines"], strict=True):
            prefix = [list(event_key(e)) for e in line["events"][:DEPTH]]
            if prefix != pair[arm]["trace"]:
                raise ValueError("masked trajectory changed")


def run(root, folder, workers, verify):
    path = folder / "horizon.jsonl"
    contexts = list(examples(folder))
    saved = records(path) if verify else [None] * len(contexts)
    jobs = zip(contexts, saved, strict=True)
    if not verify:
        path.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for n, row in enumerate(pool.map(extend, jobs), 1):
            if not verify:
                append(path, [row])
            print(n, *row["key"], flush=True)
    forecasts = (
        x for x in records(folder / "history-study.jsonl") if x["key"][0] == "hold85"
    )
    for row, d in zip(records(path), forecasts, strict=True):
        validate(row, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
