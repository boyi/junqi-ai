"""Run competing guards separately. Screen all prefixes, then replay actual hits."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models import gate_return
from junqi.search import engineer_watch, rail_escape, rear_entry, relay_pair
from scripts import exit195, fresh198, pairs197, relay_trial
from scripts.fresh198 import games, player


def source(path, archives):
    with path.open() as f:
        for i, (job, r) in enumerate(
            zip(fresh198.schedule(), map(json.loads, f), strict=True), 1
        ):
            if (
                job != (r["block"], tuple(r["styles"]), r["board"], r["first"])
                or games.ev.arena.result(r["board"], r["first"], r["events"])
                != r["score"]
            ):
                raise ValueError("different control")
            for seat in (0, 1):
                yield ("198", i, seat), r, False
    if archives is None:
        return
    d = archives
    for batch, controls, changes in (
        ("192", d / "192/games", d / "194/rp"),
        ("193", d / "193/control", d / "194/rs"),
    ):
        for i, r, s, rival in exit195.earlier(controls, changes, batch):
            yield (batch, i, s), r, rival
    for name, file in (("first", "control"), ("confirm", "confirm")):
        for i, r, s, rival in exit195.both(d / "195" / file, name == "confirm"):
            yield (name, i, s), r, rival


def screen(actor, own, first, line, original):
    mem = Memory(own, 0, first)
    found = {}
    for k, e in enumerate(line):
        if not e[0] and not e[3]:
            old = tuple(e[1:3])
            v = mem.decision()
            if "pair" not in found and relay_pair.proposal(actor, v, old):
                found["pair"] = k
            if (
                original
                and "back" not in found
                and (rail_escape.escapes(v, old) or rear_entry.options(v, old))
            ):
                found["back"] = k
        mem.push(e)
    t = fresh198.confirmed(own, first, line)
    if t is not None:
        found["watch"] = t
    return found


class Log:
    def __init__(self, base):
        self.player = base
        self.changes = []

    def step(self, own, seat, first, h, pending=None):
        a, post = self.player.step(own, seat, first, h, pending)
        if isinstance(post, (rail_escape.Cover, rear_entry.Cover, relay_pair.Cover)):
            self.changes.append((len(h), rotate(a, seat), pending, post))
        return a, post


def run(job):
    key, r, rival = job
    original = key[0] == "198"
    b, f, h = games.orient(r["board"], r["first"], r["events"], key[2])
    y = 1 - r["score"] if key[2] else r["score"]

    def base():
        return player() if original else rail_escape.Player(player())

    def opponent():
        return games.ev.web.player if rival else base()

    out = {"key": key, "score": y, "changes": {}}
    for name, t in screen(player().actor, private_setup(b, 0), f, h, original).items():
        if name == "watch":
            row = pairs197.compare(
                (key, b, f, h, y, t),
                base,
                opponent,
                engineer_watch.threatens,
                gate_return.identified,
            )
            if row.get("take"):
                out["changes"][name] = row
            continue

        def make(name=name):
            p = (
                relay_pair.Player(base())
                if name == "pair"
                else rear_entry.Player(rail_escape.Player(base()))
            )
            return Log(p), opponent()

        line, z, left, right = games.verified(b, f, make)

        # Existing 194 defences are part of the archived control.
        def changes(record, name=name):
            return [
                c
                for c in record.changes
                if name == "back" or isinstance(c[3], relay_pair.Cover)
            ]

        entries = changes(left[0])
        if entries != changes(right[0]):
            raise ValueError("asymmetric defence")
        if not entries:
            if (h, y) != (line, z):
                raise ValueError("different baseline")
            continue
        k = entries[0][0]
        if k < t or h[:k] != line[:k] or h[k] == line[k]:
            raise ValueError("unexpected divergence")
        for change in entries:
            relay_trial.check(change, b, f, left[0].player)
            if not z and len(line) <= change[0] + 2 * (1 + change[3].depth):
                raise ValueError("broken defence")
        out["changes"][name] = {
            "k": k,
            "score": z,
            "tail": line[k:],
            "plies": [c[0] + 1 for c in entries],
        }
    if out["changes"]:
        print(
            key,
            [(n, q["k"] + 1, y, q["score"]) for n, q in out["changes"].items()],
            flush=True,
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--archives", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, run, source(a.source, a.archives))
    totals = Counter()
    with a.output.open() as f:
        for r in map(json.loads, f):
            totals[r["key"][0]] += 1
            for name, row in r["changes"].items():
                totals[r["key"][0], name, row["score"] - r["score"]] += 1
    print(totals)
