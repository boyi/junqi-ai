"""Hold 20 public plies fixed, then compare the three responses without inherited plans."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import bomb_exit, mine_guard
from junqi.search.rescue import Defence
from scripts import cross193, exit195, rail194
from scripts.branch_audit import unchanged
from scripts.fresh192 import games
from scripts.save_worlds import Prefix


def case():
    b, f = list(cross193.schedule())[78][2:]
    source = Path(__file__).resolve().parents[1] / "tests/public194.json"
    h = json.loads(source.read_text())["79"][:20]
    return reconstruct(private_setup(b, 0), 0, f, h), f, h


class Alternate:
    """Ablation for this position only. Keep the same remaining two-turn promise."""

    def __init__(self):
        self.player = exit195.Record().player

    def step(self, own, seat, first, h, pending=None):
        m, post = self.player.step(own, seat, first, h, pending)
        if len(h) != 20:
            return m, post
        new = (52, 48)
        if not isinstance(post, bomb_exit.Cover) or post.move != (52, 46):
            raise ValueError("unexpected proposal")
        if not mine_guard.holds(Defence(post.root), new, 3, 50000):
            raise ValueError("alternate lacks cover")
        return rotate(new, seat), bomb_exit.Cover(post.base, post.root, new, 2)


def jobs(n):
    v, f, h = case()
    boards = list(draws(v, n, 19501))
    if n < 1 or len(set(map(tuple, boards))) != n:
        raise ValueError("need distinct draws")
    for i, b in enumerate(boards):
        list(unchanged(v, b, f, h))
        yield i, b, f, h


def play(job):
    i, b, f, h = job
    row = {"draw": i}
    for key, create, move in (
        ("old", rail194.Record, [44, 19]),
        ("near", exit195.Record, [52, 46]),
        ("far", Alternate, [52, 48]),
    ):

        def make(create=create):
            return Prefix(create(), h, 0), Prefix(games.ev.web.player, h, 1)

        line, y, *_ = games.verified(b, f, make)
        if line[:20] != h or line[20][1:3] != move:
            raise ValueError("different public start")
        if key != "old" and not y and len(line) <= 26:
            raise ValueError("unfulfilled cover")
        row[key] = {"score": y, "tail": line[20:]}
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, play, jobs(a.count))
