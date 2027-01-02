"""Matched responses to a relay threat. Split whole formations, including bluffs."""

from functools import lru_cache
from random import Random

from junqi._engine import Game

from junqi.envs.game import bucket, private_setup, reconstruct
from scripts import fresh199
from scripts.branch_audit import unchanged
from scripts.drill198 import half, mirror
from scripts.fresh198 import fresh192

SPLITS = {"dev": (4505199, 12, 8), "test": (4506199, 24, 9)}
ACTIONS = (
    (30, 25),
    (20, 25),
    (32, 27),
    (22, 27),
    (35, 15),
    (10, 40),
    (41, 36),
    (40, 45),
    (33, 26),
    (45, 46),
)
HOME = {
    30: 7,
    31: 8,
    32: 9,
    33: 1,
    34: 1,
    35: 10,
    39: 6,
    40: 3,
    41: 2,
    44: 10,
    45: 3,
    50: 2,
    51: 11,
    52: 5,
    55: 11,
    56: 12,
    57: 11,
}


def prefix(b, right):
    g = Game(b, 0)
    return [g.step((mirror(i), mirror(j)) if right else (i, j)) for i, j in ACTIONS]


def rivals(rng, split, strong):
    # The piece on F4 has never moved. An ordinary officer could take its
    # place without changing the transcript. Keep both halves in the same bucket.
    fixed = {25: 2, 20: 10, 27: 2, 22: 10, 15: 6, 10: 8 if strong else 4, 26: 1, 28: 1}
    for _ in range(512):
        enemy = half(rng, {59 - i: r for i, r in fixed.items()}, False, split)
        for i in range(25):
            if i in fixed or not 2 <= enemy[29 - i] <= 7:
                continue
            swap = enemy.copy()
            swap[1], swap[29 - i] = swap[29 - i], swap[1]
            if bucket(swap) == split:
                return enemy, swap
    raise ValueError("no paired deployment")


def turn(b):
    return [b[mirror(i)] for i in range(60)]


@lru_cache(maxsize=2)
def schedule(split):
    seed, n, group = SPLITS[split]
    rng = Random(seed)
    rows = []
    seen = set()
    for i in range(n):
        strong = i % 2 == 0
        for _ in range(256):
            own = half(rng, HOME, False, group)
            pair = rivals(rng, group, strong)
            boards = [[-r for r in reversed(top)] + own for top in pair]
            layouts = set().union(*(fresh192.check.layout(b) for b in boards))
            if len(layouts) == 3 and not layouts & seen:
                break
        else:
            raise ValueError("not enough distinct formations")
        seen.update(layouts)
        for right in (False, True):
            a, b = (turn(v) if right else v for v in boards)
            h = prefix(a, right)
            v = reconstruct(private_setup(a, 0), 0, 0, h)
            if prefix(b, right) != h:
                raise ValueError("different public outcomes")
            for army in (a, b):
                list(unchanged(v, army, 0, h))
            rows.append((i, right, a, b, h))
    fresh199.check(seen)
    if any(seen & fresh192.check.layout(b) for _, _, b, _ in fresh199.openings()):
        raise ValueError("reused free-play formation")
    return rows
