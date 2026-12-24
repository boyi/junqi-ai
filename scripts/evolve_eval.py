"""Blind end-of-run league. Do not use any of these games for selection."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

import torch

from junqi.envs.game import bucket, replay
from junqi.training.games import Table, play
from junqi.training.storage import append
from scripts.evolve import ARMS, SIZE, load, unpack
from scripts.eval_joint_play import select
from scripts.scale_eval import read, metrics
from scripts.scale_play import pool
from scripts.layout_memory import Remember
from scripts.front_audit import audit


def lineups(root, generation):
    cohorts = {a: [] for a in ARMS}
    for g in range(1, generation + 1):
        for r in json.loads((root / f"g{g:02}.json").read_text())["rows"]:
            cohorts[r["arm"]].append(r)
    # Apply the same selection rules to all checkpoints on either side.
    groups = {}
    for arm, rows in cohorts.items():
        if len(rows) != SIZE * generation:
            raise ValueError("missing checkpoints")
        ranking = sorted(rows, key=lambda r: (-r["score"], r["path"]))
        groups[arm] = dict(
            last=[r["path"] for r in rows[-SIZE:]], top=[r["path"] for r in ranking[:4]]
        )
    return groups


def match(left, right, names, actors):
    tables = []
    for i, (ours, theirs) in enumerate(zip(left, right, strict=True)):
        if bucket(ours) != 9 or bucket(theirs) != 9:
            raise ValueError("test partition required")
        initial = [-x for x in theirs[::-1]] + ours
        for first in (0, 1):
            tables.append(Table(2 * i + 1 + first, initial.copy(), first, names))
    play(tables, actors, Random(0))
    for t in tables:
        replay(t.record())
    return [t.record() for t in tables]


@torch.no_grad()
def block(job):
    root, base_path, folder, left, right, seed, index = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    a, la, _ = unpack(load(root / left)["state"])
    b, lb, _ = unpack(load(root / right)["state"])
    base, opening, _ = read(base_path)
    own = la.sample(16, "test")[1]
    enemy = lb.sample(16, "test")[1]
    actors = dict(evo=a, rl=b, base=base)
    # Freeze decisions on both sides independently of hidden initial boards.
    games = dict(
        direct=match(own, enemy, ("evo", "rl"), actors),
        swap=match(own, enemy, ("rl", "evo"), actors),
    )
    opponents = select([pool(rng, "test") for _ in own], opening, [rng.random() for _ in own])
    for arm, layout, halves in (("evo", la, own), ("rl", lb, enemy)):
        familiar = deepcopy(base)
        familiar.search = Remember(layout.sample(100, "train")[1])
        actors["memory"] = familiar
        for name in ("base", "memory"):
            games[arm + "_" + name] = match(halves, opponents, (arm, name), actors)
    scores = {}
    for key, rows in games.items():
        path = folder / f"{index:03}-{key}.jsonl"
        append(path, rows)
        scores[key] = [0.5 if r["result"][0] == 2 else int(r["result"][0] == 0) for r in rows]
    scores["policy"] = [
        (x + 1 - y) / 2 for x, y in zip(scores["direct"], scores["swap"], strict=True)
    ]
    for name in ("base", "memory"):
        scores[name + "_delta"] = [
            x - y for x, y in zip(scores["evo_" + name], scores["rl_" + name], strict=True)
        ]
    for arm in ARMS:
        scores[arm + "_cost"] = [
            x - y for x, y in zip(scores[arm + "_memory"], scores[arm + "_base"], strict=True)
        ]
    return dict(
        left=left,
        right=right,
        seed=seed,
        index=index,
        scores=scores,
        formations=dict(evo=own, rl=enemy),
    )


def jobs(root, base, folder, groups, seed):
    # Four balanced rotations of 16 vs 16, or a full 4 vs 4 repeated four times.
    left, right = groups["evo"], groups["rl"]
    if len(left) != len(right) or len(left) not in (4, 16):
        raise ValueError("unbalanced cohort")
    order = list(right)
    Random(seed).shuffle(order)
    for k in range(64):
        shift, i = divmod(k, len(left))
        yield root, base, folder, left[i], order[(i + shift) % len(order)], seed + k, k


def summarize(rows, seed):
    combined = defaultdict(list)
    for row in rows:
        for key, values in row["scores"].items():
            combined[key].extend(values)
    result = {key: metrics(values, seed) for key, values in combined.items()}
    direct = combined["direct"]
    result["direct"].update(wins=direct.count(1), draws=direct.count(0.5), losses=direct.count(0))
    for arm in ARMS:
        halves = [h for r in rows for h in r["formations"][arm]]
        # Estimate opening predictability by fitting on other blocks only.
        middle = len(halves) // 2
        correct = []
        for train, test in [(halves[:middle], halves[middle:]), (halves[middle:], halves[:middle])]:
            guess = [Counter(col).most_common(1)[0][0] for col in zip(*train)]
            correct.extend(sum(x == y and x != 0 for x, y in zip(h, guess)) for h in test)
        result[arm + "_layouts"] = dict(
            double_engineer=mean(h[1] == h[3] == 1 for h in halves),
            double_bomb=mean(h[5:10].count(10) == 2 for h in halves),
            left_flag=mean(h[26] == 12 for h in halves),
            hits=mean(correct),
        )
    return result


def run(root, base, out, generation, workers, seed):
    cfg = json.loads((root / "config.json").read_text())
    if sha256(base.read_bytes()).hexdigest() != cfg["base"]:
        raise ValueError("baseline mismatch")
    groups = lineups(root, generation)
    out.mkdir(parents=True, exist_ok=False)
    (out / "selection.json").write_text(json.dumps(groups, indent=2))
    seen = set()
    with ProcessPoolExecutor(workers) as executor:
        for kind in ("last", "top"):
            folder = out / kind
            folder.mkdir()
            paths = {arm: groups[arm][kind] for arm in ARMS}
            rows = list(executor.map(block, jobs(root, base, folder, paths, seed)))
            for row in rows:
                for a, b in zip(row["formations"]["evo"], row["formations"]["rl"], strict=True):
                    opening = tuple(a + b)
                    if opening in seen:
                        raise ValueError("duplicate opening")
                    seen.add(opening)
            (folder / "blocks.json").write_text(json.dumps(rows))
            report = summarize(rows, seed)
            for arm in ARMS:
                report[arm + "_bombs"] = audit(sorted(folder.glob(f"*-{arm}_base.jsonl")))
            (folder / "results.json").write_text(json.dumps(report, indent=2))
            print(kind, report["direct"], report["policy"], flush=True)
            seed += 10000


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "base", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--generation", type=int, default=10)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seed", type=int, default=429200)
    run(**vars(parser.parse_args()))
