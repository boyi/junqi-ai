"""Replay only the public prefix before comparing the three final-piece moves."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import last_exit
from scripts import open195, rail194
from scripts.branch_audit import unchanged
from scripts.fresh192 import games
from scripts.save_worlds import Prefix


def case(i):
    row = json.loads(
        (Path(__file__).resolve().parents[1] / "tests/sole196.json").read_text()
    )[str(i)]
    _, _, b, f = list(open195.schedule())[i - 1]
    b, f, _ = games.orient(b, f, [], row["seat"])
    if f != row["first"]:
        raise ValueError("different first player")
    h = row["events"]
    v = reconstruct(private_setup(b, 0), 0, f, h)
    return v, b, f, h, tuple(row["move"])


def jobs(n):
    v, b, f, h, _ = case(79)
    armies = [b, *draws(v, n, 19681)]
    if n < 1 or len(set(map(tuple, armies))) != n + 1:
        raise ValueError("repeated opponent")
    for i, army in enumerate(armies):
        list(unchanged(v, army, f, h))
        yield i, army, f, h


class Other:
    def __init__(self, ply):
        self.ply = ply
        self.player = last_exit.Player(rail194.Record().player)

    def step(self, own, seat, first, h, pending=None):
        a, post = self.player.step(own, seat, first, h, pending)
        if len(h) != self.ply:
            return a, post
        m = (48, 53)
        if not isinstance(post, last_exit.Cover) or m not in last_exit.options(
            post.root, (48, 52)
        ):
            raise ValueError("alternate not proved")
        return rotate(m, seat), last_exit.Cover(post.base, post.root, m, 1)


def play(job):
    i, b, f, h = job
    row = {"draw": i}
    for name, make, target in (
        ("old", rail194.Record, 52),
        ("policy", lambda: last_exit.Player(rail194.Record().player), 54),
        ("other", lambda: Other(len(h)), 53),
    ):

        def players(make=make):
            return Prefix(make(), h, 0), Prefix(rail194.Record(), h, 1)

        line, y, *_ = games.verified(b, f, players)
        if line[: len(h)] != h or line[len(h)][1:3] != [48, target]:
            raise ValueError("different public decision")
        if name != "old" and y == 0 and len(line) <= len(h) + 4:
            raise ValueError("broken cover")
        row[name] = {"score": y, "tail": line[len(h) :]}
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, play, jobs(a.count))
