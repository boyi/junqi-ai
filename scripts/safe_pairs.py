"""Play four games per fixed initial board, swapping only models and initiative."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from random import Random

import torch

from junqi.audit_tactics import inspect_game
from junqi.envs.game import arrange, bucket, deal, replay
from junqi.models.policy import load_actor
from junqi.training.games import Table, play
from junqi.training.storage import append
from scripts.live_belief import Live
from scripts.safe_play import Safe, restore
from scripts.scale_eval import metrics


class Original(Safe):
    refine = Live.refine


def init(path, other):
    global actors
    torch.set_num_threads(1)
    new = (
        load_actor(path)
        if torch.load(path, map_location="cpu", weights_only=True)["kind"] != "guard034"
        else restore(path)
    )
    if other is None:
        old = restore(path)
        old.search = Original(torch.load(path, map_location="cpu", weights_only=True))
    else:
        old = load_actor(other)
    actors = {"new": new, "old": old}


def scattered_board(rng, red, black):
    """Stress test the same opening families with 0, 1 or 2 protected flag entrances."""
    from junqi._engine import formation

    halves = []
    for layout in (red, black):
        n = rng.randint(1, 3)
        while True:
            half = formation(rng.getrandbits(64), 0)[30:]
            arrange(half, layout, rng)
            f = half.index(12)
            shield = (f - 1, f + 1, f - 5)
            spare = sorted(set(range(20, 30)) - set(shield) - {26, 28})
            for i, j in zip(rng.sample(shield, n), rng.sample(spare, n), strict=True):
                half[i], half[j] = half[j], half[i]
            if bucket(half) == 9:
                halves.append(half)
                break
    return [-x for x in reversed(halves[1])] + halves[0]


def openings(rng, index, mixed, scattered, free=False):
    if free:
        for _ in range(8):
            yield deal(rng, "test", "random", "random")
        return
    layouts = ("random", "advanced", "fortress", "screen", "flank", "center", "screen", "random")
    if mixed or scattered:
        # A balanced cross of the two 035 opening families. Keep the
        # original six-family experiment exactly reproducible by default.
        layouts = ("reserve", "screen", "screen", "reserve") * 2
    for i in range(8):
        red, black = layouts[i], layouts[(i + index + 1) % len(layouts)]
        yield scattered_board(rng, red, black) if scattered else deal(rng, "test", red, black)


def batch(job, *, free=False):
    index, out, seed, deep, mixed, scattered = job
    rng = Random(seed + index)
    tables = []
    for board in openings(rng, index, mixed, scattered, free):
        for side in (0, 1):
            for first in (0, 1):
                tables.append(
                    Table(len(tables) + 1, board.copy(), first, ("new", "old")[:: 1 - 2 * side])
                )
    play(tables, actors, rng)
    data = [t.record() for t in tables]
    for r in data:
        replay(r)
    append(out / f"{index:03}.jsonl", data)
    stats = {k: Counter() for k in actors}
    scores = []
    for t, r in zip(tables, data, strict=True):
        scores.append(0.5 if t.result[0] == 2 else int(t.players[t.result[0]] == "new"))
        if deep:
            for k in actors:
                stats[k].update(inspect_game(r, k, deep=True))
    return scores, stats, [tuple(t.initial) for t in tables[::4]]


def run(model, out, other, blocks, seed, workers, deep, mixed=False, scattered=False, free=False):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(model, other)) as pool:
        jobs = [(i, out, seed, deep, mixed, scattered) for i in range(blocks)]
        rows = list(pool.map(partial(batch, free=free), jobs))
    if len({b for _, _, boards in rows for b in boards}) != 8 * blocks:
        raise ValueError("repeated opening")
    scores = [s for values, _, _ in rows for s in values]
    result = metrics(scores, seed)
    result.update(wins=scores.count(1), draws=scores.count(0.5), losses=scores.count(0))
    for key in ("new", "old"):
        result[key] = sum((stats[key] for _, stats, _ in rows), Counter())
    for k, indices in (("first", (0, 3)), ("second", (1, 2)), ("red", (0, 1)), ("black", (2, 3))):
        result[k] = sum(v for i, v in enumerate(scores) if i % 4 in indices) * 2 / len(scores)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--other", type=Path)
    p.add_argument("--blocks", type=int, default=32)
    p.add_argument("--seed", type=int, default=438000)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--deep", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--scattered", action="store_true", help="cross openings with dispersed mines")
    group.add_argument("--mixed", action="store_true", help="cross screen and reserve openings")
    group.add_argument("--free", action="store_true", help="use independent unmodified formations")
    run(**vars(p.parse_args()))
