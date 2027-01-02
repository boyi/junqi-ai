"""Play each deployment twice with opposite flags, then verify both physical seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from random import Random

from junqi.envs.game import bucket
from junqi.formation_pool import SPLITS, WEB, draw
from scripts import flag_location_fresh as fresh
from scripts import flag_location_rows as data
from scripts.crossed_pairs import identity

SIZES = {"train": 512, "dev": 128, "test": 192}
BATCH = 8
VARY = ("wing", "post", "trap", "withdraw")


def families(split, style, n):
    rng = Random(f"signal187-{split}-{style}")
    varied = split == "varied"
    if split in ("confirm", "stress", "varied"):
        split = "test"
    for i in range(n):
        if varied:
            own = draw((rng.choice(VARY), "ring"), split, rng)
            front = VARY[i % len(VARY)]
        else:
            own = draw(rng.choice(WEB), split, rng)
            front = WEB[i % len(WEB)][0]
        arm = "random" if style == "random" else (front, style)
        while True:
            rival = draw(arm, split, rng)
            board = [-r for r in reversed(rival)] + own
            twin = data.swap(board)
            if bucket(data.games.flip(twin)[30:]) in SPLITS[split]:
                break
        yield board, twin


def schedule(seen, confirm=False, *, stress=False, varied=False):
    sizes = SIZES
    if varied:
        sizes = {"varied": 1024}
    elif stress:
        sizes = {"stress": 512}
    elif confirm:
        sizes = {"confirm": 384}
    for split, n in sizes.items():
        styles = fresh.STYLES
        if split in ("stress", "varied"):
            styles += ("loose", "edge", "bomb")
        elif split == "test":
            styles += ("loose",)
        elif split == "confirm":
            styles += ("bomb", "edge")
        for style in styles:
            batch = []
            for i, (b, twin) in enumerate(families(split, style, n)):
                for army in (
                    b[30:],
                    data.games.flip(b)[30:],
                    data.games.flip(twin)[30:],
                ):
                    key = identity(army)
                    if key in seen:
                        raise ValueError("duplicate or reflected army")
                    seen.add(key)
                batch.extend([b, twin])
                if len(batch) == 2 * BATCH or i + 1 == n:
                    yield split, style, i + 1 - len(batch) // 2, batch
                    batch = []


def play(job):
    split, style, start, boards = job
    actor = copy(data.games.ev.web.player.actor)
    del actor.search
    return [
        {
            "key": [split, style, start + t.game // 2, t.first, t.game % 2],
            "board": t.initial,
            "events": t.events,
            "winner": t.result[0],
        }
        for t in fresh.simulate(boards, actor)
    ]


def exclusions(archives):
    seen = set()
    for path in archives:
        with path.open() as src:
            for g in map(json.loads, src):
                b = g["board"]
                seen.update((identity(b[30:]), identity(data.games.flip(b)[30:])))
    for style in fresh.STYLES:
        list(fresh.boards(style, seen))
    return seen


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("archives", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=3)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument(
        "--varied",
        action="store_true",
        help="188 replication with new opening families",
    )
    selection.add_argument(
        "--stress",
        action="store_true",
        help="188 held-out openings, supply previous games in archives",
    )
    selection.add_argument(
        "--confirm",
        type=Path,
        help="exclude the first experiment and use a fresh test seed",
    )
    a = p.parse_args()
    seen = exclusions(a.archives)
    if a.confirm:
        with a.confirm.open() as src:
            for g in map(json.loads, src):
                b = g["board"]
                seen.update((identity(b[30:]), identity(data.games.flip(b)[30:])))
    jobs = list(schedule(seen, bool(a.confirm), stress=a.stress, varied=a.varied))
    with (
        a.output.open("x") as out,
        ProcessPoolExecutor(a.workers, initializer=data.games.ev.web.setup) as pool,
    ):
        for batch in pool.map(play, jobs):
            for game in batch:
                print(json.dumps(game, separators=(",", ":")), file=out)
            out.flush()
