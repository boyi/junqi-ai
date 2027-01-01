"""Two separate counterfactuals on the approach to a revealed flag."""

import argparse
import json
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.entry_value import load
from junqi.search import delayed_entry as policy
from junqi.search.evidence import Evidence, combat
from junqi.search.sampling import supported
from scripts import active_eval as ev


@torch.no_grad()
def run(source):
    ev.web.setup()
    row = ev.arena.rows(source, "142")[0][40]
    b, first, h = row["board"], row["first"], row["events"]
    prefix = h[:75]
    if prefix[-1][:4] != [0, 40, 5, 0] or h[75][1:3] != [54, 49]:
        raise ValueError("expected the B1 sidestep")
    # Examine the defender's own observation. Do not identify B1 to it.
    v = reconstruct(private_setup(b, 1), 1, first, prefix)
    a = rotate((11, 5), 1)
    ranks = supported(Evidence(v.history))[a[1]]
    if a not in v.actions:
        raise ValueError("missing counter")
    print(
        "defender",
        v.board[a[0]],
        "attacker support",
        sorted(ranks),
        "possible outcomes",
        sorted({combat(v.board[a[0]], r) for r in ranks}),
    )
    print(
        "140 defence",
        rotate(ev.web.player.step(private_setup(b, 1), 1, first, prefix)[0], 1),
    )
    ref = Game(b, first)
    for e in prefix:
        if ref.step(tuple(e[1:3])) != e:
            raise ValueError("bad prefix")
    c = ref.step((11, 5))
    for path in (prefix, prefix + [c]):
        # Both continuations use a fresh 140 state at this public prefix.
        args = ev.web.player, b, first
        line, score = ev.arena.play(*args, 0, prefix=path)
        if (line, score) != ev.arena.play(*args, 1, prefix=path) or ev.arena.result(
            b, first, line
        ) != score:
            raise ValueError("inconsistent continuation")
        if path == prefix and line != h:
            raise ValueError("could not reproduce baseline")
        print(score, len(line), json.dumps(line[75:], separators=(",", ":")))


@torch.no_grad()
def staging(source, folder):
    """Return to the public K3 fork first seen in the two branches of 142."""
    ev.web.setup()
    r = ev.arena.rows(source, "138")[0][38]
    b, first, h = r["board"], r["first"], r["events"]
    prefix = h[:152] + [[0, 46, 52, 0, -1, -1], [1, 35, 5, 0, -1, -1]]
    actor = ev.web.player.actor
    features = None
    for seat in (0, 1):
        army = [-k for k in reversed(b)] if seat else b
        start = first ^ seat
        game = Game(army, start)
        events = [game.step(rotate(e[1:3], seat)) for e in prefix]
        v = reconstruct(private_setup(army, seat), seat, start, events)
        c = policy.propose(actor, v, (52, 8))
        if not c or c.wait != (52, 9) or c.certain != (5,):
            raise ValueError("missing B5 approach")
        x = policy.features(actor, v, c)
        if features is not None and features != x:
            raise ValueError("features changed on rotation")
        features = x
    for name in ("scores", "joint"):
        pred = load(folder / f"{name}.pt").forecast(features)
        print(name, pred.attack, pred.wait, pred.lost if name == "joint" else None)
    for m in (c.attack, c.wait):
        game = Game(b, first)
        for e in prefix:
            if game.step(tuple(e[1:3])) != e:
                raise ValueError("incorrect K3 approach")
        path = prefix + [game.step(m)]
        args = ev.web.player, b, first
        line, score = ev.arena.play(*args, 0, prefix=path)
        if (line, score) != ev.arena.play(*args, 1, prefix=path) or ev.arena.result(
            b, first, line
        ) != score:
            raise ValueError("inconsistent approach")
        print(m, score, len(line), line[154:159])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--staging", type=Path)
    args = p.parse_args()
    if args.staging:
        staging(args.source, args.staging)
    else:
        run(args.source)
