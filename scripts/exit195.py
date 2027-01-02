"""Screen every control, replay affected games in both seats and check substitute armies."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import bomb_exit
from scripts import cross193, fresh192, once192, open195, rail194, relay_trial
from scripts.fresh192 import games


def screen(own, f, line):
    mem = Memory(own, 0, f)
    for k, e in enumerate(line):
        if (
            not e[0]
            and not e[3]
            and bomb_exit.propose(mem.decision(), tuple(e[1:3])) is not None
        ):
            return k
        mem.push(e)


class Record:
    def __init__(self):
        self.player = bomb_exit.Player(rail194.Record().player)
        self.changes = []

    def step(self, own, seat, first, h, pending=None):
        a, post = self.player.step(own, seat, first, h, pending)
        if isinstance(post, bomb_exit.Cover):
            self.changes.append((len(h), rotate(a, seat), pending, post))
        return a, post


def play(job):
    i, r, seat, vs140 = job
    b, f, h = games.orient(r["board"], r["first"], r["events"], seat)
    y = 1 - r["score"] if seat else r["score"]
    t = screen(private_setup(b, 0), f, h)
    row = {"game": i, "seat": seat, "before": y, "score": y, "screen": t, "entries": []}
    if t is None:
        return row

    def make():
        return Record(), games.ev.web.player if vs140 else rail194.Record()

    line, z, a, w = games.verified(b, f, make)
    changes = a[0].changes
    if changes != w[0].changes:
        raise ValueError("asymmetric intervention")
    if not changes:
        if h != line:
            raise ValueError("unexplained change")
        return row
    k = changes[0][0]
    if k < t or h[:k] != line[:k] or h[k] == line[k]:
        raise ValueError("misaligned intervention")
    for change in changes:
        relay_trial.check(change, b, f, a[0].player)
        if not z and len(line) <= change[0] + 6:
            raise ValueError("three turn promise broken")
    row.update(score=z, entries=[c[0] for c in changes], tail=line[k:])
    return row


def earlier(controls, changes, version):
    read = {"192": fresh192.read, "193": cross193.read}[version]
    with changes.open() as src:
        for i, (r, s) in enumerate(
            zip(read(controls), map(json.loads, src), strict=True), 1
        ):
            h = once192.validate(i, r, s)
            yield i, dict(r, events=h, score=s["score"]), 0, True


def both(controls, confirm=False):
    for i, r in enumerate(open195.read(controls, confirm), 1):
        for seat in (0, 1):
            yield i, r, seat, False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("controls", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--earlier", choices=["192", "193"])
    p.add_argument("--changes", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    if a.earlier and a.confirm:
        p.error("--confirm cannot be combined with --earlier")
    if bool(a.earlier) != bool(a.changes):
        p.error("supply --earlier and --changes together")
    jobs = (
        earlier(a.controls, a.changes, a.earlier)
        if a.earlier
        else both(a.controls, a.confirm)
    )
    games.write(a.output, a.workers, play, jobs)
