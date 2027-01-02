"""Out-of-distribution probe calibration under fast (unsearched) self-play."""

import argparse
import json
from copy import copy
from pathlib import Path
from random import Random

from junqi.envs.game import replay
from junqi.formation_pool import WEB, draw
from junqi.training.games import Table, play
from scripts import flag_location_rows as data
from scripts.crossed_pairs import identity
from scripts.formation_eval import verify

STYLES = ("ring", "random", "mirror")


def boards(style, seen, n=256):
    rng = Random("flag186-" + style)
    for i in range(n):
        front, _ = WEB[i % len(WEB)]
        rival = "random" if style == "random" else (front, style)
        own, other = draw(rng.choice(WEB), "test", rng), draw(rival, "test", rng)
        for army in (own, other):
            key = identity(army)
            if key in seen:
                raise ValueError("duplicate or reflected army")
            seen.add(key)
        yield [-r for r in reversed(other)] + own


def simulate(positions, actor):
    tables = []
    for i, b in enumerate(positions):
        for f in (0, 1):
            for seat in (0, 1):
                initial = data.games.flip(b) if seat else b
                tables.append(Table(i, initial, seat ^ f, ("plain", "plain")))
    play(tables, {"plain": actor}, Random(18601))
    for a, b in zip(tables[::2], tables[1::2], strict=True):
        replay(a.record())
        replay(b.record())
        verify(a.record(), b.record())
        yield a


def samples(seen):
    actor = copy(data.games.ev.web.player.actor)
    del actor.search
    for style in STYLES:
        positions = list(boards(style, seen))
        for i in range(0, len(positions), 16):
            for t in simulate(positions[i : i + 16], actor):
                yield {
                    "group": style,
                    "game": 2 * (i + t.game) + t.first + 1,
                    "side": 0,
                    "board": t.initial,
                    "first": t.first,
                    "events": t.events,
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("archives", type=Path, nargs="+")
    a = p.parse_args()
    seen = set()
    for path in a.archives:
        with path.open() as src:
            for g in map(json.loads, src):
                for b in (g["board"], data.games.flip(g["board"])):
                    seen.add(identity(b[30:]))
    data.games.ev.web.setup()
    with a.output.open("x") as out:
        for r in data.rows(samples(seen)):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
