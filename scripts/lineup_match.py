"""Score independent lists of candidate halves, then pair with fresh opponents."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import bucket
from junqi.formation_pool import mixture
from junqi.models.lineup import WIDTH, mirror, select
from scripts import formation_arena as arena
from scripts import lineup_fit as fit
from scripts import reexposure_games as games
from scripts.continuation_eval import POOLS
from scripts.crossed_pairs import identity
from scripts.return_eval import SCHEDULE

(GROUP,) = games.LINEUP
SEED, COUNT = SCHEDULE[GROUP]


def pool():
    return mixture(json.loads(POOLS.read_text())["p4"])


def slates(seed, n, split):
    """The first draw reproduces the ordinary p4 control using only its own RNG."""
    arms = pool()
    seen = set()
    first = arena.sample(arena.stream(seed, ("eval", "p4")), arms, split, n, seen)
    more = arena.stream(seed, "177 extra candidates")
    for half in first:
        yield [half, *arena.sample(more, arms, split, WIDTH - 1, seen)]


def pick(model, options):
    j = select(model, options)
    reflected = [mirror(h) for h in options]
    if j != select(model, reflected):
        raise ValueError("reflection changed choice")
    return j


def check(options, blocked):
    extra = set()
    for slate in options:
        if len(slate) != WIDTH or any(bucket(h) != 9 for h in slate):
            raise ValueError("bad candidate set")
        for half in slate[1:]:
            key = identity(half)
            if key in blocked or key in extra:
                raise ValueError("overlap with existing or mirrored army")
            extra.add(key)


def matched(model):
    # Freeze all choices before constructing any opponent, including their RNG.
    slates_177 = list(slates(SEED, COUNT, "test"))
    choices = [pick(model, slate) for slate in slates_177]
    current = list(games.jobs(games.LINEUP))
    if len(current) != 4 * COUNT:
        raise ValueError("incomplete control schedule")
    old = games.schedule((*fit.TRAIN, *fit.PAST, *games.CAMP))
    used = {identity(a) for _, _, b, _ in old for a in (b[30:], games.flip(b)[30:])}
    for _, _, b, _ in current:
        used.update((identity(b[30:]), identity(games.flip(b)[30:])))
    check(slates_177, used)
    for i, (slate, j) in enumerate(zip(slates_177, choices, strict=True)):
        block = current[4 * i : 4 * i + 4]
        web = block[0][2]
        b = block[2][2]
        if (
            web != block[1][2]
            or b != block[3][2]
            or web[:30] != b[:30]
            or b[30:] != slate[0]
            or [x[3] for x in block] != [0, 1, 0, 1]
        ):
            raise ValueError("wrong matched control")
        yield i, web, b, b[:30] + slate[j], j


def jobs(model):
    for i, _, _, b, _ in matched(model):
        for f in (0, 1):
            yield GROUP, 2 * i + 1 + f, b, f


def read(path, expected):
    with path.open() as data:
        for job, g in zip(expected, map(json.loads, data), strict=True):
            _, _, b, f = job
            if (g["group"], g["game"], g["board"], g["first"]) != job:
                raise ValueError("wrong selected lineup")
            if games.ev.arena.result(b, f, g["events"]) != g["score"]:
                raise ValueError("wrong selected score")
            yield g


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    model = fit.load(a.model)
    games.write(a.output, a.workers, games.reference, jobs(model))
