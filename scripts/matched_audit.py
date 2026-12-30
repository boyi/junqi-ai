"""A separate comparison of masked neural rollouts with full 061 search on the same armies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.matched import armies, fast
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.check_draws import choose
from scripts.engineer_pairs import finish
from scripts.search_labels import replay_line

FULL_DRAWS = 4
FULL_SEED = 86053


def examples(folder):
    # Include every initial 084 departure against 061, regardless of the result.
    source = records(folder / "hold85.jsonl")
    archive = records(folder / "hold85-arena.jsonl")
    for i, (row, z) in enumerate(zip(source, archive, strict=True), 1):
        if row["key"] != z["key"]:
            raise ValueError("different opening")
        for g in z["games"]:
            if g["mode"] != "reference":
                continue
            f, t, p = g["first"], g["t"], g["side"]
            r = row["pair"][f]
            (d,) = [d for d in z["plans"][f] if d["t"] == t]
            if r["events"][t][0] != p or d["proposal"]["selected"] != g["move"]:
                raise ValueError("incorrect proposal")
            yield [i, f, p, t], decision(r, t), tuple(d["old"]), tuple(g["move"])


def setup(root):
    global base, parent
    torch.set_num_threads(1)
    base = load_actor(root / "061.pt")
    parent = load_actor(root / "084.pt")


def evaluate(job):
    (key, v, old, stage), saved = job
    if choose(base, v) != old or choose(parent, v) != stage:
        raise ValueError("incorrect initial decisions")
    boards = armies(parent.search, v, seed=FULL_SEED, count=FULL_DRAWS)
    # fast() uses the same underlying 061 neural policy, without the search.
    direct = fast(base, v, old, stage, boards)
    results = []
    for n, b in enumerate(boards):
        lines = []
        for k, m in enumerate((old, stage)):
            line = (
                saved["pairs"][n]["lines"][k]
                if saved is not None
                else finish(b, v, m, base, base)
            )
            replay_line(b, v, m, line)
            lines.append(line)
        results.append({"board": b, "fast": direct[n], "lines": lines})
    row = {"key": key, "old": old, "stage": stage, "pairs": results}
    if saved is not None and saved != json.loads(json.dumps(row)):
        raise ValueError("mismatch in paired rollout")
    return row


def run(root, folder, output, workers, verify):
    tasks = examples(folder)
    if verify:
        jobs = zip(tasks, records(output), strict=True)
    else:
        output.touch(exist_ok=False)
        jobs = ((job, None) for job in tasks)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for i, row in enumerate(pool.map(evaluate, jobs), 1):
            if not verify:
                append(output, [row])
            print(i, *row["key"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
