"""Cross the two independent opening families before swapping sides and initiative."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random

from junqi._engine import formation

from junqi.envs.game import LAYOUTS, arrange, bucket
from junqi.training.storage import append
from scripts.arsenal_games import choose, setup
from scripts.search_arena import play

FAMILIES = ("fixed", "web", "scatter", "free")
SEED = 2311601


def half(family, rng):
    """One test half. Same forward styles for the two different web mine priors."""
    if family not in FAMILIES:
        raise ValueError("unknown family")
    if family == "fixed":
        style = rng.choice(LAYOUTS[1:])
    elif family == "free":
        style = "random"
    else:
        style = rng.choice(("screen", "reserve"))
    n = rng.randint(1, 3) if family == "scatter" else 0
    while True:
        army = formation(rng.getrandbits(64), 0)[30:]
        arrange(army, style, rng)
        if n:
            flag = army.index(12)
            guards = (flag - 1, flag + 1, flag - 5)
            spare = sorted(set(range(20, 30)) - set(guards) - {26, 28})
            for i, j in zip(rng.sample(guards, n), rng.sample(spare, n), strict=True):
                army[i], army[j] = army[j], army[i]
        if bucket(army) == 9:
            return army


def identity(army):
    reflected = tuple(x for i in range(0, 30, 5) for x in army[i : i + 5][::-1])
    return min(tuple(army), reflected)


def boards(seed=SEED, blocks=8):
    if blocks < 1:
        raise ValueError("expected a positive number of blocks")
    rng = Random(seed)
    seen = set()
    for i in range(blocks):
        for j, (a, b) in enumerate(product(FAMILIES, repeat=2)):
            red = half(a, Random(rng.getrandbits(64)))
            black = half(b, Random(rng.getrandbits(64)))
            for army in (red, black):
                key = identity(army)
                if key in seen:
                    raise ValueError("duplicate half or reflection")
                seen.add(key)
            yield (a, b, i, j, [-x for x in black[::-1]] + red)


def control(item):
    _, _, i, j, board = item
    rows = [
        play(4 * j + first + 1, board, first, ("base", "base"), choose)
        for first in (0, 1)
    ]
    return i, j, rows


def run(output, jobs, worker, init, args, workers):
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=init, initargs=args) as pool:
        for n, (i, j, rows) in enumerate(pool.map(worker, jobs)):
            if (i, j) != divmod(n, 16):
                raise ValueError("unexpected board order")
            folder = output / f"{i:03}"
            folder.mkdir(exist_ok=True)
            append(folder / f"{j:03}.jsonl", rows)
            print(n + 1, i, j, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(
        args.output,
        list(boards(args.seed, args.blocks)),
        control,
        setup,
        (args.base,),
        args.workers,
    )
