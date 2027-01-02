"""Replay selected controls from the opening. Keep the referee out of the policy."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import rotate
from junqi.models.flag_signal import draws, public
from junqi.search import relay_guard, secured_attack
from scripts import mine_guard_rival, relay_screen
from scripts.branch_audit import unchanged
from scripts.secured_attack_trial import baseline, games


class Record:
    def __init__(self, simulate):
        self.player = relay_guard.Player(
            secured_attack.Player(baseline()), simulate=simulate
        )
        self.changes = []

    def step(self, own, seat, first, h, pending=None):
        m, after = self.player.step(own, seat, first, h, pending)
        if isinstance(after, relay_guard.Cover):
            self.changes.append((len(h), rotate(m, seat), pending, after))
        return m, after


def check(change, b, f, player):
    k, m, pending, after = change
    v = after.root
    h = public(v)
    if k != len(h) or after.move != m:
        raise ValueError("inconsistent defence")
    for army in (b, *draws(v, 4, 19102)):
        for args in unchanged(v, army, f, h):
            # Pending refers to the same canonical public prefix in both seats.
            move, post = player.step(*args, pending)
            if rotate(move, args[1]) != m or post != after:
                raise ValueError("decision changed with seat or hidden ranks")


def run(g):
    b, f = g["board"], g["first"]
    other = mine_guard_rival.Rival() if g.get("rival") else games.ev.web.player
    old, y, *_ = games.verified(
        b, f, lambda: (secured_attack.Player(baseline()), other)
    )
    row = {
        "key": [g["group"], g["game"], g["side"]],
        "original": g["score"],
        "before": y,
        "length": len(old),
    }
    for name, simulate in [("prior", False), ("rollout", True)]:
        line, z, left, right = games.verified(
            b, f, lambda simulate=simulate: (Record(simulate), other)
        )
        changes = left[0].changes
        if changes != right[0].changes:
            raise ValueError("different plans in the other seat")
        if not changes and line != old:
            raise ValueError("unexplained change")
        result = {"score": z, "length": len(line), "entries": len(changes)}
        if changes:
            k, m, _, _ = changes[0]
            if old[:k] != line[:k] or tuple(old[k][1:3]) == m:
                raise ValueError("invalid first change")
            for change in changes:
                check(change, b, f, left[0].player)
                if z == 0 and len(line) <= change[0] + 6:
                    raise ValueError("cover failed")
            result.update(ply=k, old=old[k][1:3], move=m, tail=line[k:])
        row[name] = result
    return row


def cases(screen, paths, rival=False):
    with screen.open() as src:
        for g, r in zip(
            relay_screen.source(paths, rival), map(json.loads, src), strict=True
        ):
            if r["key"] != [g["group"], g["game"], g["side"]]:
                raise ValueError("misaligned reference")
            if "ply" in r:
                if relay_screen.inspect(g) != r:
                    raise ValueError("different public screen")
                yield dict(g, rival=rival)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("screen", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--rival", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, cases(a.screen, a.paths, a.rival))
