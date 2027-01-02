"""Screen both sides and replay each flagged candidate from its actual opening."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import (
    army_retreat,
    rail_escape,
    relay_choice,
    relay_pair,
    vacant_gate,
)
from scripts import audit198, check198, fresh199, relay_trial
from scripts.fresh198 import games, player

POLICIES = {
    "army": (army_retreat.Player, army_retreat.Cover),
    "198": (relay_pair.Player, relay_pair.Cover),
    "choice": (relay_choice.Player, relay_pair.Cover),
    "trade": (vacant_gate.Player, vacant_gate.Cover),
    "194": (rail_escape.Player, rail_escape.Cover),
}


def inputs(path, archives=None):
    for i, r in fresh199.read(path):
        for seat in (0, 1):
            yield ("199", i, seat), r, False
    if archives:
        yield from check198.source(archives / "198/base", archives)


def screen(actor, own, f, h, *, rail=False, army=False):
    mem = Memory(own, 0, f)
    hits = {}
    for k, e in enumerate(h):
        if army:
            if (
                not e[0]
                and not e[3]
                and 8 in mem.board[30:]
                and army_retreat.options(actor, mem.decision(), tuple(e[1:3]))
            ):
                return {"army": k}
        elif not e[0]:
            m = tuple(e[1:3])
            if rail and "194" not in hits and rail_escape.escapes(mem.decision(), m):
                hits["194"] = k
            if not e[3] and -13 in mem.board[45:55]:
                v = mem.decision()
                if "198" not in hits and relay_pair.proposal(actor, v, m):
                    hits["198"] = hits["choice"] = k
                if "trade" not in hits and vacant_gate.proposal(actor, v, m):
                    hits["trade"] = k
        mem.push(e)
    return hits


class Record:
    def __init__(self, engine, kind):
        self.engine = engine
        self.kind = kind
        self.changes = []

    def step(self, own, seat, first, h, pending):
        a, s = self.engine.step(own, seat, first, h, pending)
        if isinstance(s, self.kind):
            self.changes.append((len(h), rotate(a, seat), pending, s))
        return a, s


def run(item, *, army=False):
    key, r, rival = item
    b, f, h = games.orient(r["board"], r["first"], r["events"], key[2])
    y = 1 - r["score"] if key[2] else r["score"]

    def base():
        return player() if key[0] in ("198", "199") else rail_escape.Player(player())

    row = {"key": key, "score": y, "candidates": {}}
    hits = screen(
        player().actor, private_setup(b, 0), f, h, rail=key[0] == "199", army=army
    )
    for name, t in hits.items():
        cls, kind = POLICIES[name]

        def make(cls=cls, kind=kind):
            return Record(cls(base()), kind), games.ev.web.player if rival else base()

        line, z, a, w = games.verified(b, f, make)
        edits = a[0].changes
        if edits != w[0].changes:
            raise ValueError("asymmetric plans")
        if not edits:
            if (h, y) != (line, z):
                raise ValueError("wrong baseline")
            continue
        k = edits[0][0]
        if k < t or h[:k] != line[:k] or h[k] == line[k]:
            raise ValueError("unexplained divergence")
        for edit in edits:
            relay_trial.check(edit, b, f, a[0].engine)
            if not z and len(line) <= edit[0] + 2 * (1 + edit[3].depth):
                raise ValueError("lost within the promised horizon")
        row["candidates"][name] = {
            "plies": [c[0] + 1 for c in edits],
            "tail": line[k:],
            "score": z,
        }
        print(key, name, k + 1, y, z, len(line), flush=True)
    return row


def report(path, output, archives, *, army=False):
    counts = Counter()
    with output.open() as src:
        for (key, r, _), q in zip(
            inputs(path, archives), map(json.loads, src), strict=True
        ):
            b, f, h = games.orient(r["board"], r["first"], r["events"], key[2])
            y = 1 - r["score"] if key[2] else r["score"]
            if q["key"] != list(key) or q["score"] != y:
                raise ValueError("control mismatch")
            counts[key[0]] += 1
            if key[0] == "199" and key[2] == 0:
                end, rows = audit198.review(r)
                counts["end", end] += 1
                counts["first", 1 - y if f else y] += 1
                counts["plies"] += len(h)
                for depth, k, old, lost, safe in rows:
                    if safe:
                        counts["gap", depth, lost] += 1
                        print("gap", key[1], depth, k, old, lost, len(safe))
            candidates = q["candidates"]
            if any((n == "army") != army for n in candidates):
                raise ValueError("wrong evaluation mode")
            if ("198" in candidates) != ("choice" in candidates):
                raise ValueError("unpaired defence edits")
            if (
                "198" in candidates
                and candidates["198"]["plies"][:1] != candidates["choice"]["plies"][:1]
            ):
                raise ValueError("different first warning")
            for name, branch in candidates.items():
                plies = branch["plies"]
                if not plies or not branch["tail"]:
                    raise ValueError("empty intervention")
                k = plies[0] - 1
                line = h[:k] + branch["tail"]
                if (
                    name not in POLICIES
                    or (name == "194" and key[0] != "199")
                    or not 0 <= k < len(h)
                    or k >= len(line)
                    or h[k] == line[k]
                    or plies != sorted(set(plies))
                    or any(not 1 <= t <= len(line) or line[t - 1][0] for t in plies)
                    or games.ev.arena.result(b, f, line) != branch["score"]
                ):
                    raise ValueError("bad branch")
                counts[key[0], name, branch["score"] - y] += 1
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--archives", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--army", action="store_true")
    a = p.parse_args()
    if not a.summary:
        games.write(
            a.output, a.workers, partial(run, army=a.army), inputs(a.path, a.archives)
        )
    report(a.path, a.output, a.archives, army=a.army)
